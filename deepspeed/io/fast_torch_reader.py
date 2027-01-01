# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A drop-in for ``torch.load`` that reads the tensor bytes with DeepNVMe."""

import contextlib
import os
import sys

import torch
from deepspeed.utils.torch import required_torch_version

from .dp_group import step
from .dp_host import memory_file
from .fast_file_reader import FastFileReader, FileMap
from .zip_plan import central_directory


def _load_device(map_location):
    """The one device that ``FastTorchReader.load`` puts every storage on: None for the device each storage was saved
    from."""
    if map_location is None:
        return None
    if isinstance(map_location, (str, torch.device)):
        return torch.device(map_location)
    raise TypeError("FastTorchReader.load needs map_location to be None, a device string or a torch.device, "
                    f"not {type(map_location).__name__}")


def _file_name(path):
    """``path`` as a ``str``. Raises if ``FastTorchReader.load`` can load nothing in this process.

    A ``PathLike`` whose ``__fspath__`` returns ``bytes`` is decoded: ``zipfile`` and ``torch.load`` take bare ``bytes``
    for a file object, not a file name."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"FastTorchReader.load needs a file name, not {type(path).__name__}")
    path = os.fsdecode(path)
    if not required_torch_version(min_version=2.9):
        raise RuntimeError(f"FastTorchReader.load needs torch 2.9 or later, not {torch.__version__}")
    if torch.sparse.check_sparse_tensor_invariants.is_enabled():
        raise NotImplementedError("FastTorchReader.load cannot check sparse tensor invariants: torch checks them "
                                  "before the tensor bytes are read")
    return path


class _Slices:
    """``read(offset, nbytes)`` as the slices that ``central_directory`` takes."""

    def __init__(self, read):
        self.read = read

    def __getitem__(self, key):
        return self.read(key.start, key.stop - key.start)


@contextlib.contextmanager
def _torch_can_open(file):
    """The name of a file that ``torch.load(mmap=True)`` can open and map for ``file`` (a ``LogicalFile``).

    That is the file itself, if it is one. For a file in parts it is a file in memory of the same size and with the same
    bytes, but for those of the tensors, which are a hole that takes no memory: torch does not read them."""
    if file.manifest is None:
        yield file.path
        return
    fd = memory_file(f"deepspeed-parts-{file.manifest.save_id}")
    try:
        os.ftruncate(fd, file.size)
        with file.opened() as read:
            if read(0, min(4, file.size)) == b"PK\x03\x04":  # else it stays empty, which is no zip file either
                start = 0
                records = [(data, size) for name, _, data, size, _ in central_directory(_Slices(read), file.size)
                           if "/data/" in name]
                for data, size in sorted(records) + [(file.size, 0)]:
                    os.pwrite(fd, read(start, data - start), start)
                    start = data + size
        yield f"/proc/self/fd/{fd}"
    finally:
        os.close(fd)


def _check_zip(name, path):
    """Raises if ``FastTorchReader.load`` cannot read the checkpoint ``path``, which torch can open as ``name``."""
    # torch's zip reader, as in torch.load: zipfile rejects a checkpoint saved without CRCs
    with open(name, "rb") as f:
        if not torch.serialization._is_zipfile(f):
            raise ValueError(f"{path} is not in the zipfile format (the legacy torch.save format is not supported)")
        zf = torch._C.PyTorchFileReader(f)
        order = zf.get_record("byteorder").decode() if zf.has_record("byteorder") else None
    if order is None:  # the byte order torch assumes for a checkpoint without a byteorder record
        default = torch.serialization.get_default_load_endianness()
        if default != torch.serialization.LoadEndianness.NATIVE:
            order = "big" if default == torch.serialization.LoadEndianness.BIG else "little"
    if order is not None and order != sys.byteorder:  # torch byteswaps the mapped bytes, not the file
        raise NotImplementedError(f"{path} has {order}-endian tensors, but this machine is {sys.byteorder}-endian")


class FastTorchReader:
    """``torch.load`` with the tensor bytes read by DeepNVMe.

    ``FastTorchReader(...).load(path, ...)`` returns what ``torch.load(path, ...)`` returns. This is the torch-specific
    face of ``FastFileReader``, which does the reading and owns the DeepNVMe handles and the page-locked buffers;
    ``FastTorchReader`` exposes only ``load`` and ``close`` (it is also a context manager, which closes it).

    Args:
        reader: A ``FastFileReader`` to read with. It can be shared with other users, such as ``FastFileWriter.save``
            with ``mapped_source``, but not at the same time: they share its handles. ``close`` leaves it open.
            Without it, this object makes a ``FastFileReader`` from ``**kwargs`` and ``close`` closes it. Keyword-only,
            and an error together with ``**kwargs``.
        **kwargs: The arguments of ``FastFileReader``:

            - ``par`` (int, default 4): intra-op parallelism of the DeepNVMe handles. Reads are aligned to
              ``4096 * par`` bytes.
            - ``block_size`` (int, default 1 MiB): the size of each I/O request.
            - ``queue_depth`` (int, default 128): the requests in flight per handle.
            - ``window_bytes`` (int, default 512 MiB): the page-locked memory (ordinary memory with the CPU
              accelerator) that the reads of storages not read directly (those on an accelerator, and small host ones)
              go through. It is allocated by the first
              ``load`` and never grown, and rounded down to whole windows of a multiple of ``4096 * par`` bytes. It
              must hold two such windows of at least ``2 * 4096 * par`` bytes (one with ``double_buffer=False``), or
              the constructor raises ``ValueError``.
            - ``double_buffer`` (bool, default True): split ``window_bytes`` into two windows, so that the next one
              is read while the previous one is copied to its destinations. With False, reads and copies take turns.
            - ``direct_min_bytes`` (int, default 16 MiB): host storages of at least this many bytes are read straight
              into their memory instead of through the windows. 0 turns this off. Such storages cannot be resized
              (``resize_`` raises).
            - ``direct_par`` (int, default 16): intra-op parallelism of the handles of those direct reads, which is
              how many threads fault in the memory at once.
            - ``dp_group`` (default None): a ``torch.distributed`` process group whose ranks all load the same file, such
              as a data parallel group, on one node or from a shared file system. Every rank must then call ``load``
              with the same arguments (but for the index of the device); each reads 1/N of the tensor bytes and gets
              the rest from the others, and an error on one rank raises on all of them (see ``FastFileReader``).
            - ``dp_chunk_bytes`` (int, default 32 MiB): what each rank reads between two exchanges with ``dp_group``, for
              storages on an accelerator.
            - ``dp_host_shared`` (bool, default False): with ``dp_group``, do not copy host storages out of the memory
              that the ranks read them into, and share. They are copy-on-write: a rank's writes stay its own, and copy the
              page. They cannot be resized, and the memory of the whole load is freed when no rank uses any of it.
            - ``dp_copy_threads`` (int, default a rank's share of the CPUs, at most 16): the threads of that copy.

    Raises:
        TypeError: ``reader`` is given together with ``kwargs``.
        ValueError: ``window_bytes`` is too small for ``par``."""

    def __init__(self, *, reader=None, **kwargs):
        if reader is not None and kwargs:
            raise TypeError("FastTorchReader takes either a reader or the arguments of FastFileReader, not both")
        self._owned = reader is None
        self._reader = FastFileReader(**kwargs) if reader is None else reader

    def load(self, path, map_location=None, pickle_module=None, *, weights_only=None, **pickle_load_args):
        """``torch.load(path, map_location, pickle_module, weights_only=weights_only, **pickle_load_args)`` with the
        tensor bytes read by DeepNVMe.

        Args:
            path: The name of the checkpoint, a file on Linux (a ``str`` or ``os.PathLike``) in the zipfile format that
                ``torch.save`` writes, on a file system that supports O_DIRECT. Or what ``FastTorchWriter`` leaves with
                a ``dp_group``, a file in parts, which ``torch.load`` cannot read; any number of ranks can load it, also
                one without a ``dp_group``.
            map_location: ``None`` (each storage returns to the device it was saved from), a device string, or a
                ``torch.device`` (every storage goes there). Callables, dicts and the like, which ``torch.load``
                accepts, raise ``TypeError``.
            pickle_module: The module that unpickles the checkpoint, as in ``torch.load``. Default: torch's.
            weights_only: As in ``torch.load``. ``None`` is torch's default, including its
                ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`` override.
            **pickle_load_args: Passed to ``torch.load`` as they are (``encoding``, ``errors``, ...). ``mmap`` is not
                among them: ``load`` always sets it.

        Returns:
            What ``torch.load`` returns, with the same views, shared storages and dtypes.

        Raises:
            TypeError: ``map_location`` or ``path`` is of a type that ``load`` does not support.
            RuntimeError: torch is older than 2.9, or a storage is not a mapping of the file, or a part of the file does
                not have the size that it was written with, or a DeepNVMe read failed.
            ValueError: ``path`` is a legacy-format (not zipfile) checkpoint.
            NotImplementedError: the checkpoint's byte order is not this machine's, or sparse tensor invariant
                checking is on (``torch.sparse.check_sparse_tensor_invariants``): torch would check sparse tensors
                before their bytes are read.
            OSError: the file system of ``path`` does not support O_DIRECT.

            All of these except a failed read are raised before anything is read, and there is no fallback to
            ``torch.load``. ``load`` also raises what ``torch.load`` raises, for a missing file (or part), an unsafe global with
            ``weights_only=True``, and tensors that torch cannot rebuild with a ``map_location`` hook (wrapper
            subclasses, numpy-backed device tensors), and ``MemoryError`` or ``torch.OutOfMemoryError`` for an
            allocation that fails. After a failed read, ``load`` has waited for the reads and copies already queued.

        How it works: ``torch.load`` runs with ``mmap=True``, so it builds the object and finds each storage in the
        file without reading its bytes. Its ``map_location`` hook hands every storage an uninitialized storage of the
        same size on the destination device and records where in the file the data is. After ``torch.load`` returns,
        the bytes are read (see ``FastFileReader.batch``) and every copy to a destination has completed. Tensor data
        is therefore not valid while unpickling: with ``weights_only=False``, a ``__setstate__`` that reads tensor
        values sees uninitialized memory. As with ``torch.load(path, mmap=True)``, which also opens the file by name
        more than once, the file must not be replaced or modified while it loads."""
        with step(self._reader.dp, "FastTorchReader.load, before it read the tensors,"):
            obj, batch = self._build(path, map_location, pickle_module, weights_only, pickle_load_args)
        batch.read()
        return obj

    def _build(self, path, map_location, pickle_module, weights_only, pickle_load_args):
        """The object, and the batch that reads the bytes of its storages."""
        device = _load_device(map_location)
        path = _file_name(path)
        kwargs = dict(pickle_load_args, weights_only=weights_only)
        if pickle_module is not None:
            kwargs["pickle_module"] = pickle_module
        batch = self._reader.batch(path)
        with _torch_can_open(batch.file) as name:
            _check_zip(name, path)
            return self._unpickle(name, batch, device, kwargs), batch

    def _unpickle(self, name, batch, device, kwargs):
        fmap = []

        def place(storage, location):
            nbytes = storage.nbytes()
            target = device if device is not None else torch.device(location)
            if not nbytes or target.type == "meta":
                return torch.UntypedStorage(nbytes, device=target)
            if not fmap:
                fmap.append(FileMap(name))
            offset = fmap[0].offset(storage.data_ptr(), nbytes)
            if offset is None:
                raise RuntimeError(f"a storage of {batch.path} is not a mapping of the file")
            return batch.add(offset, nbytes, target)

        return torch.load(name, map_location=place, mmap=True, **kwargs)

    def close(self):
        """Frees the page-locked buffers of a reader that this object made (a later ``load`` allocates them again); a
        shared reader is left as it is."""
        if self._owned:
            self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
