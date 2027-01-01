# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A drop-in for ``torch.save`` that writes the file with DeepNVMe."""

import os
import weakref

import torch
from deepspeed.ops.op_builder import AsyncIOBuilder

from .dp_group import DPGroup, step
from .fast_file_writer import (FastFileWriter, FastFileWriterConfig, _default_num_threads, _new_owned_buffer,
                               _piece_bytes, _zip_plan_works)
from .zip_plan import Plan

WINDOW_BYTES = 512 << 20


class FastTorchWriter:
    """``torch.save`` with the file written by DeepNVMe.

    ``FastTorchWriter(...).save(obj, path)`` writes the file that ``torch.save(obj, f)`` writes to a file object ``f``
    (``torch.save(obj, path)`` differs only in the name of the archive's top-level folder, which ``torch.load``
    ignores). This is the torch-specific face of ``FastFileWriter``: each ``save`` writes its file with a new
    ``FastFileWriter``, which owns only the file. ``FastTorchWriter`` exposes only ``save`` and ``close`` (it is also a
    context manager, which closes it), and one object saves any number of files, one at a time.

    Args:
        config: A ``FastFileWriterConfig`` to write with: the DeepNVMe handle (``dnvme_handle``), the page-locked
            buffer (``pinned_tensor``, a multiple of two windows of ``dnvme_handle.get_alignment()`` bytes with
            ``double_buffer``) and ``double_buffer``. They stay the caller's: ``close`` frees nothing, and the buffer
            must outlive the saves. It can be shared with other writers, but not at the same time. Without it, this
            object makes a handle and a buffer from ``**kwargs``, and ``close`` (or garbage collection) frees the
            buffer. Keyword-only, and an error together with ``**kwargs``.
        num_threads: The threads that copy tensors into the buffer. Default: ``min(8, os.cpu_count() or 1)``.
            Keyword-only.
        dp_group: A ``torch.distributed`` process group whose ranks all have the object to save, such as a data parallel
            group. Every rank must then call ``save`` with the same arguments; each copies and writes 1/N of the file,
            which is the one that the first rank would write without a group, to a part of its own, and ``path`` is a
            manifest of the parts. ``torch.load`` cannot read that: load it with ``FastTorchReader``, or make the one
            file with ``deepspeed.io.merge_parts``. The ranks must be on one node or share the file system of the
            file. ``path`` is replaced when every rank has synced its part, and an error on one rank raises on all of
            them (see ``FastFileWriter``). Every rank has a buffer of ``window_bytes``. Default: None, one writer.
            Keyword-only.
        dp_verify: With ``dp_group``, compare a digest of every tensor across the ranks before the file is written, and
            raise on all of them, with the name of the first tensor that differs, if their values are not the same.
            Without it, ranks with different values write parts that do not belong together. Default: False. Keyword-only.
        **kwargs: The handle and buffer to make without ``config``:

            - ``par`` (int, default 4): intra-op parallelism of the DeepNVMe handle. Writes are aligned to
              ``512 * par`` bytes.
            - ``block_size`` (int, default 1 MiB): the size of each I/O request.
            - ``queue_depth`` (int, default 128): the requests in flight.
            - ``window_bytes`` (int, default 512 MiB): the pinned memory that the file is written through. It is
              allocated by the first ``save``, pinned by the accelerator (page-locked by DeepNVMe when the accelerator
              does not pin host memory), and rounded down to whole windows of a multiple of ``512 * par`` bytes.
              It must hold two such windows (one with ``double_buffer=False``), or the constructor raises
              ``ValueError``.
            - ``double_buffer`` (bool, default True): split ``window_bytes`` into two windows, so that the next one is
              filled while the previous one is written. With False, fills and writes take turns.

    Raises:
        TypeError: ``config`` is given together with ``kwargs``, or a keyword is not one of ``kwargs``.
        ValueError: ``window_bytes`` is too small for ``par``."""

    def __init__(self, *, config=None, num_threads=None, dp_group=None, dp_verify=False, **kwargs):
        if config is not None and kwargs:
            raise TypeError(
                "FastTorchWriter takes either a config or the arguments of its handle and buffer, not both")
        self._num_threads = num_threads if num_threads is not None else _default_num_threads()
        self._dp_group, self._dp, self._dp_verify = dp_group, DPGroup.of(dp_group), dp_verify
        self._shared = config
        self._handle = self._window = None
        self._buffer = self._free_buffer = None
        if config is None:
            self._make_handle(**kwargs)

    def _make_handle(self, par=4, block_size=1 << 20, queue_depth=128, window_bytes=WINDOW_BYTES, double_buffer=True):
        self._handle = AsyncIOBuilder().load(verbose=False).aio_handle(block_size=block_size,
                                                                       queue_depth=queue_depth,
                                                                       single_submit=False,
                                                                       overlap_events=False,
                                                                       intra_op_parallelism=par)
        self._double_buffer = double_buffer
        windows = 2 if double_buffer else 1
        align = self._handle.get_alignment()
        self._window = window_bytes // windows // align * align
        if self._window == 0:
            raise ValueError(
                f"window_bytes={window_bytes} cannot hold {windows} window(s) of {align} bytes (par={par})")

    def _config(self):
        if self._shared is not None:
            return self._shared
        if self._buffer is None:
            self._buffer, free = _new_owned_buffer(self._handle, self._window * (2 if self._double_buffer else 1))
            if free is not None:  # the handle's pinned-memory manager, not the tensor, owns the locked pages
                self._free_buffer = weakref.finalize(self, free, self._buffer)
        return FastFileWriterConfig(dnvme_handle=self._handle,
                                    pinned_tensor=self._buffer,
                                    double_buffer=self._double_buffer)

    def _plan(self, obj, path, config):
        """The zip layout of ``obj``, made before the file is opened, so that what cannot be written leaves an existing
        file as it was."""
        windows = 2 if config.double_buffer else 1
        align = config.dnvme_handle.get_alignment()
        numel = config.pinned_tensor.numel()
        window = numel // windows // align * align
        if window == 0:
            raise ValueError(f"the page-locked buffer of {numel} bytes cannot hold {windows} window(s) of {align} "
                             "bytes")
        if numel % (windows * align) != 0:  # FastFileWriter asserts this after it has truncated the file
            raise ValueError(f"the page-locked buffer of {numel} bytes must be a multiple of {windows * align} bytes "
                             f"({windows} window(s) of the handle's alignment of {align} bytes)")
        try:
            return Plan(obj, piece=_piece_bytes(window, self._num_threads))
        except ValueError as e:
            raise ValueError(f"{path}: the zip layout of the object cannot be planned: {e}") from e

    def save(self, obj, path, *, source=None):
        """``torch.save(obj, path)`` with the file written by DeepNVMe.

        Args:
            obj: The object to save, as in ``torch.save``.
            path: The file to write (a ``str`` or ``os.PathLike``; not a file object), on a file system that supports
                O_DIRECT. It is written in the zipfile format that ``torch.save`` writes by default; the legacy format
                is not supported. It is created, or truncated if it exists, once ``obj`` is known to be writable.
            source: Where to read the bytes of tensor records that are not in memory, such as
                ``FastFileReader.mapped_source(src)`` for tensors that are views of the memory-mapped checkpoint
                ``src``. Keyword-only.

        Raises:
            TypeError: ``path`` is not a ``str`` or ``os.PathLike``.
            RuntimeError: the zip self-check fails for this torch (it needs 2.6 or later, with
                ``torch.serialization.skip_data``), or a DeepNVMe write could not be submitted or did not complete.
            ValueError: the page-locked buffer of ``config`` is on a device (a GDS buffer), smaller than the windows
                of the handle's alignment, or not a multiple of them (two windows, or one with
                ``double_buffer=False``), or the object's zip layout cannot be planned.
            MemoryError: the buffer made from ``kwargs`` cannot be locked (``ulimit -l``, memory).
            OSError: the file cannot be created, written or synced, or its file system does not support O_DIRECT.

            There is no fallback to ``torch.save``. These errors, and what ``torch.save`` raises for an object it
            cannot pickle, are raised before ``path`` is touched, except for errors in opening, writing or syncing
            the file (and in ``source``), after which the file is partly written, and closed.

        The file is written, synced and closed when this returns."""
        with step(self._dp, "FastTorchWriter.save, before it opened the file,"):
            config, plan = self._prepare(obj, path)
        writer = FastFileWriter(file_path=os.fspath(path),
                                config=config,
                                num_threads=self._num_threads,
                                dp_group=self._dp_group,
                                dp_verify=self._dp_verify)
        try:
            writer._save_plan(plan, source)
        except BaseException:
            try:
                writer.close()
            except Exception:  # the error of save is the one to raise
                pass
            raise
        writer.close()

    def _prepare(self, obj, path):
        """The config to write with and the plan of the file, before anything is opened."""
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError(f"FastTorchWriter.save needs a file name, not {type(path).__name__}")
        if not _zip_plan_works():
            raise RuntimeError(f"the zip self-check failed for torch {torch.__version__}: FastTorchWriter.save needs "
                               "a torch whose torch.save it can reproduce (2.6 or later)")
        config = self._config()
        if config.pinned_tensor.device.type != "cpu":
            raise ValueError(f"FastTorchWriter.save needs a page-locked buffer in host memory, not on "
                             f"{config.pinned_tensor.device}")
        return config, self._plan(obj, path, config)

    def close(self):
        """Releases the buffer of a writer made from ``kwargs`` (a later ``save`` allocates it again); a shared
        ``config`` is left as it is. A buffer that DeepNVMe locked or that DeepSpeed's native pinning made is freed at
        once. One that torch pinned goes back to torch's pinned-memory cache, which keeps it pinned (and counted against
        ``ulimit -l``) for later allocations, until the cache is emptied."""
        if self._buffer is not None:
            self._buffer = None
            if self._free_buffer is not None:
                self._free_buffer()
                self._free_buffer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
