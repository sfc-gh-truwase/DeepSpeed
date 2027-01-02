# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import math
import os
import secrets
import torch
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from deepspeed.accelerator import get_accelerator
from deepspeed.utils import logger
from .constants import *
from .base_file_writer import BaseFileWriter
from .dp_group import DPGroup, require_same, shares
from .dp_verify import require_same_tensors
from .parts import TMP_SUFFIX, PartsSave, crc32
from .single_io_buffer import Single_IO_Buffer
from .double_io_buffer import Double_IO_Buffer

from .utils import tensor_to_bytes, bytes_to_tensor
from .zip_plan import PIECE_BYTES, Plan, crc32_combine, plan_selfcheck

_selfcheck = None


def _zip_plan_works():
    global _selfcheck
    if _selfcheck is None:
        _selfcheck = plan_selfcheck()
    return _selfcheck


DIRECT_BLOCK_BYTES = 512  # the unit of the handle's alignment
MAX_BLOCK_BYTES = 64 << 10  # a larger preferred I/O size (a striped or network filesystem) is not worth the alignment

DP_UNIT_BYTES = 1 << 20  # the shares of a planned file start on multiples of this (or of a larger common alignment)
DP_STRIPE_BYTES = 32 << 20  # the most that a rank writes at once of a stream, whose size is not known
_DP_CHECKED_WRITE_BYTES = 1 << 20  # stream writes smaller than this are compared across the ranks


def _round_up(n, unit):
    return -(-n // unit) * unit


def _default_num_threads():
    return min(8, os.cpu_count() or 1)


PAGE_BYTES = 4096  # what the address of an O_DIRECT buffer must be a multiple of, on any filesystem


def _new_owned_buffer(handle, nbytes):
    """A buffer of ``nbytes`` bytes, 4 KiB-aligned, for the windows of a writer that makes its own, and the function that
    frees it (``None`` when garbage collection does).

    It is pinned by the accelerator (torch or DeepSpeed native pinning), so that copies from a device into it are DMA
    transfers. DeepNVMe page-locks it instead (``MemoryError`` if it cannot: ``ulimit -l``, memory) when the accelerator
    does not pin host memory (the CPU accelerator with torch pinning), or fails to (a warning is logged), for example
    because the device runtime is not usable in this process."""
    accelerator = get_accelerator()
    try:
        # A tiny allocation tells whether the accelerator pins at all, so that nothing is allocated and thrown away.
        if accelerator.is_pinned(accelerator.pin_empty(1, dtype=torch.uint8)):
            # One more page, so that the buffer can start on a page boundary whatever the allocator returns.
            pinned = accelerator.pin_empty(nbytes + PAGE_BYTES, dtype=torch.uint8)
            return pinned.narrow(0, -pinned.data_ptr() % PAGE_BYTES, nbytes), None
    except RuntimeError as e:
        logger.warning(
            f"the accelerator could not pin {nbytes} bytes of host memory ({e}); locking them with DeepNVMe")
    try:
        buffer = handle.new_cpu_locked_tensor(nbytes, torch.empty(0, dtype=torch.uint8))
    except RuntimeError as e:
        raise MemoryError(f"cannot lock {nbytes} bytes of memory: {e}") from e
    return buffer, handle.free_cpu_locked_tensor


def _piece_bytes(window, num_threads):
    """Pieces small enough that the threads share a window out, whatever the buffer size."""
    return max(1 << 20, min(PIECE_BYTES, window // max(1, num_threads)))


FASTIO_STAT_KEYS = [
    AIO_WRITE_SEC_KEY,
    AIO_WRITE_BYTES_KEY,
    AIO_SPEED_KEY,
    SLOW_WRITE_BYTES_KEY,
    SLOW_WRITE_SEC_KEY,
    AIO_FILL_BUFFER_COUNT_KEY,
    AIO_FILL_BUFFER_SEC_KEY,
    AIO_FILL_BUFFER_SPEED_KEY,
    SAVE_STORAGE_KEY,
    SAVE_STORAGE_BYTES_KEY,
]


@dataclass
class FastFileWriterConfig:
    dnvme_handle: object
    pinned_tensor: torch.Tensor
    double_buffer: bool = True
    num_parallel_writers: int = 1
    writer_rank: int = 0
    global_rank: int = 0


class FastFileWriter(BaseFileWriter):
    """Writes one file with DeepNVMe: as a stream (``write``), or as the file of ``torch.save`` (``save``).

    ``dp_group`` is an optional ``torch.distributed`` process group whose ranks all hold the bytes to write, as the ranks
    of a data parallel group hold the same model state. Every rank then makes a writer for the same ``file_path``, writes
    or saves the same thing, and calls ``close``; each copies and writes only its share of the bytes, to a file of its
    own, and ``file_path`` is a small manifest that names these parts (see ``parts.py``). ``FastFileReader``,
    ``FastTorchReader`` and ``FastSafeReader`` read it as the file that a single writer would write (that of the first
    rank of the group: torch records the device of each tensor), with any number of ranks. ``torch.load`` and
    ``safetensors`` do not: ``deepspeed.io.merge_parts`` makes the one file for them. The constructor, ``save`` and
    ``close`` are collective, and the ranks must share the file system of ``file_path``: be on the same node, or use a
    shared file system. A group of one is the same as None.

    With a ``dp_group``:

    - A ``save`` cuts the file, whose size it knows, in one contiguous share per rank. A stream is cut in stripes of up to
      32 MiB assigned round-robin.
    - In ``close``, every rank syncs its part and gives it its name, which no other save uses. Once all have, the first
      rank renames the manifest to ``file_path``, and removes the parts of all other saves of ``file_path``: the one that
      it replaces, and those of jobs that were killed. ``close`` returns after that on every rank. So ``file_path`` is
      always a complete save, the old one or the new, even if the job is killed. Two saves to the same ``file_path`` must
      not run at once.
    - An error on one rank raises on every rank (``DPGroupError`` on the others), from the same call for a ``save``. A
      ``write`` is not collective: after an error in one, the rank must still call ``close``, as the others will, and
      it raises on all of them. Afterwards the new parts are gone, and ``file_path`` and its parts are as they were.
    - The streams must be the same on every rank, which those of ``torch.save(obj, writer)`` are not if ``obj`` has
      tensors on an accelerator (torch pickles ``cuda:0`` on one rank and ``cuda:1`` on another: use ``save``), nor in the
      legacy format (it names storages by their address). ``close`` raises if their small writes differ.
    - What the ranks save is compared, except for the bytes of the tensors: a rank whose tensors have other values goes
      unnoticed, and its part has its values, unless ``dp_verify`` is True. Then every rank also computes
      a digest of all of its tensors, on their device, before anything is written, and a ``save`` raises
      ``DPGroupError`` on every rank, with the name of the first tensor that differs, if the digests do
      (``dp_verify.py`` says what they can miss). It takes the time to read all of the tensors once on every rank. Of a
      stream, all bytes are then compared, in ``close``."""

    def __init__(self, file_path, config, num_threads=None, dp_group=None, dp_verify=False):
        super(FastFileWriter, self).__init__(file_path)
        self._path = self._file_path  # what is open
        self._construction_failed = dp_group is not None  # until it is constructed
        self._dp, self._dp_verify = DPGroup.of(dp_group), dp_verify
        if self._dp is not None:
            self._construct_dp(config, num_threads)
            self._construction_failed = False
            return
        self._construction_failed = False
        # The writer owns the whole file: an earlier, longer file must not leave a tail after the new bytes.
        self._aio_fd = os.open(self._file_path, flags=os.O_DIRECT | os.O_CREAT | os.O_TRUNC | os.O_WRONLY)
        try:
            self._construct(config, num_threads)
        except BaseException:
            self._construction_failed = True  # a writer that cannot be made must not leak its file
            os.close(self._aio_fd)
            raise

    def _construct(self, config, num_threads):
        self._dnvme_handle = config.dnvme_handle
        self._file_offset = 0
        io_buffer_type = Double_IO_Buffer if config.double_buffer else Single_IO_Buffer
        self._io_buffer = io_buffer_type(config.pinned_tensor, self._dnvme_handle)
        self._pinned_tensor = config.pinned_tensor
        self._windows = 2 if config.double_buffer else 1
        # The handle aligns to 512 bytes per thread, the logical block of an O_DIRECT write; a filesystem's blocks
        # are bigger (4 KiB), and ``save`` aligns the shares of its writes to them.
        block = min(max(os.fstat(self._aio_fd).st_blksize, DIRECT_BLOCK_BYTES), MAX_BLOCK_BYTES)
        self._block_multiple = block // DIRECT_BLOCK_BYTES
        self._num_threads = num_threads if num_threads is not None else _default_num_threads()
        self._num_parallel_writers = config.num_parallel_writers
        self._writer_rank = config.writer_rank
        self._global_rank = config.global_rank

        for k in FASTIO_STAT_KEYS:
            self._stats[k] = 0

    def write(self, buffer):
        if self._dp is not None:
            return self._write_dp(buffer)
        assert self._file_offset % self._dnvme_handle.get_alignment() == 0
        buffer_num_bytes = len(buffer)
        num_written_bytes = self._write_from_tensor(bytes_to_tensor(buffer))
        assert buffer_num_bytes == num_written_bytes
        return buffer_num_bytes

    def save(self, obj, use_zipfile=True, source=None):
        """Write ``torch.save(obj, stream)``'s bytes as this writer's whole file.

        On the fast path the file is completely written (not yet synced; ``close`` does that) when this returns. When
        it falls back to the stream path (``use_zipfile=False``, a GDS device buffer, a torch without ``skip_data``, or
        an object the plan cannot lay out), the file is complete only after ``close``, as with
        ``torch.save(obj, writer)``.

        ``source`` supplies the bytes of tensor records from somewhere other than memory (see
        ``FastFileReader.mapped_source``): ``bind(plan)`` is called once, then ``request(pieces)`` for a window one window
        ahead and ``collect(token)`` for the window being filled, which returns one array (or None, meaning take that
        piece from memory) per piece; after an error, ``collect`` is also called for a window already requested. It is
        ignored on the stream path."""
        if self._stats[WRITE_BYTES_KEY] != 0:
            raise RuntimeError(
                f'FastFileWriter.save needs an empty file; {self._stats[WRITE_BYTES_KEY]} bytes already written')
        if self._dp is not None:
            return self._save_dp(obj, use_zipfile, source)
        if not use_zipfile or self._pinned_tensor.device.type != 'cpu':
            return super(FastFileWriter, self).save(obj, use_zipfile)
        plan = self._make_plan(obj)
        if plan is None:
            return super(FastFileWriter, self).save(obj, use_zipfile)
        self._save_plan(plan, source)

    def _make_plan(self, obj):
        """The plan of the fast path, or None (and a warning) for the stream path."""
        plan = None
        if _zip_plan_works():
            try:
                plan = Plan(obj, piece=self._piece_bytes())
            except ValueError as e:
                logger.warning(f'[FastFileWriter] {self._file_path} is saved through the stream path, without the '
                               f'zip fast path: {e}')
        else:
            logger.warning(f'[FastFileWriter] the zip self-check failed for torch {torch.__version__}; saving through '
                           'the stream path, without the zip fast path')
        return plan

    def _window_bytes(self):
        """``(alignment, window)``: with ``double_buffer`` the pinned buffer is two windows, one filled while the other
        is written; without it the whole buffer is one window, filled and then written.

        DeepNVMe splits a write into one equal share per thread, and a share that does not start on a filesystem block
        is a read-modify-write that XFS serializes (5 GiB/s against 30). The handle's own alignment only makes the
        shares multiples of 512 bytes, so windows are multiples of one block per thread."""
        align = self._dnvme_handle.get_alignment()
        per_window = self._pinned_tensor.numel() // self._windows
        if per_window >= align * self._block_multiple:
            align *= self._block_multiple
        return align, per_window // align * align

    def _piece_bytes(self):
        _, window = self._window_bytes()
        return _piece_bytes(window, self._num_threads)

    def _save_plan(self, plan, source=None):
        st = time.time()
        if self._dp is None:
            self._write_windows(plan, source, 0, plan.n)
        else:
            self._write_share(plan, source)
        self._file_offset = plan.n
        sizes = [r.size for r in plan.records]
        self._incr_stats(SAVE_STORAGE_KEY, len(sizes))
        self._incr_stats(SAVE_STORAGE_BYTES_KEY, sum(sizes))
        self._update_write_stats(plan.n, time.time() - st)

    def _write_windows(self, plan, source, start, stop):
        """Writes the bytes ``[start, stop)`` of the file of ``plan``, which are all of the file that is open."""
        align, cap = self._window_bytes()
        if cap == 0:
            raise ValueError(
                f'pinned buffer of {self._pinned_tensor.numel()} bytes is too small for alignment {align}')
        window = min(cap, _round_up(stop - start, align))
        bufs = [self._pinned_tensor.narrow(0, i * cap, cap) for i in range(self._windows)]
        arrays = [b.numpy() for b in bufs]
        windows = [(lo, min(stop, lo + window)) for lo in range(start, stop, window)]
        memory = {}
        pending = False
        token = None
        pool = ThreadPoolExecutor(self._num_threads) if self._num_threads > 1 else None
        tail_fd = os.open(self._path, os.O_WRONLY)  # the O_DIRECT fd cannot write an unaligned tail
        try:
            os.ftruncate(self._aio_fd, stop - start)  # drops what a longer file left and sizes the file up front
            if source is not None:
                source.bind(plan)
                token = source.request(plan.pieces(*windows[0])) if windows else None
            for i, (lo, hi) in enumerate(windows):
                slot = i % self._windows
                if pending and self._windows == 1:  # the one window is still being written, and is filled next
                    t = time.time()
                    pending = False
                    self._wait_for_write()
                    self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - t)
                pieces = plan.pieces(lo, hi)
                fetched = [None] * len(pieces)
                if source is not None:
                    following = source.request(plan.pieces(*windows[i + 1])) if i + 1 < len(windows) else None
                    try:
                        fetched = source.collect(token)
                    finally:
                        token = following
                sources = []
                for (r, a, b), data in zip(pieces, fetched):
                    if data is None:
                        mem = memory.get(id(r))
                        if mem is None:
                            mem = memory[id(r)] = r.memory()
                        data = mem[a:b]
                    sources.append(data)
                t = time.time()
                plan.fill(lo, hi, arrays[slot][:hi - lo], sources, pool)  # overlaps the write of the previous window
                if self._dp is not None:
                    self._dp_part_crc = crc32(arrays[slot][:hi - lo], self._dp_part_crc, pool)
                self._incr_stats(AIO_FILL_BUFFER_SEC_KEY, time.time() - t)
                self._incr_stats(AIO_FILL_BUFFER_COUNT_KEY)
                t = time.time()
                if pending:
                    pending = False
                    self._wait_for_write()
                # Only the last window is short. Its direct write is rounded down to the same unit as the full
                # windows (a filesystem block per thread), or its shares would start off a block and be
                # serialized too; the buffered tail is then less than one unit.
                body = (hi - lo) // align * align
                if hi - lo > body:
                    t1 = time.time()
                    self._pwrite_all(tail_fd, arrays[slot][body:hi - lo].tobytes(), lo - start + body)
                    self._incr_stats(SLOW_WRITE_SEC_KEY, time.time() - t1)
                    self._incr_stats(SLOW_WRITE_BYTES_KEY, hi - lo - body)
                if body:
                    status = self._dnvme_handle.async_pwrite(bufs[slot].narrow(0, 0, body), self._aio_fd, lo - start)
                    if status != 0:
                        raise RuntimeError(f'DeepNVMe could not submit a write to {self._file_path}: status {status}')
                    pending = True
                    self._incr_stats(AIO_WRITE_BYTES_KEY, body)
                self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - t)
            if pending:
                t = time.time()
                pending = False
                self._wait_for_write()
                self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - t)
        finally:
            # ``wait`` drains every write before it raises, and a ``wait`` with none in flight aborts the process, so
            # ``pending`` is cleared before each wait above.
            if pending:
                try:
                    self._wait_for_write()
                except Exception:  # noqa: BLE001 - the error that got us here matters more
                    pass
            if token is not None:  # the reads of a window that will not be filled are still in flight
                try:
                    source.collect(token)
                except Exception:  # noqa: BLE001 - the error that got us here matters more
                    pass
            os.close(tail_fd)
            if pool is not None:
                pool.shutdown()

    def _pwrite_all(self, fd, data, offset):
        """``os.pwrite`` may write less than asked (full device, quota) without raising."""
        view = memoryview(data)
        while len(view) > 0:
            written = os.pwrite(fd, view, offset)
            view = view[written:]
            offset += written

    def _wait_for_write(self):
        if self._dnvme_handle.wait() != 1:
            raise RuntimeError(f'DeepNVMe write to {self._file_path} did not complete')

    def close(self):
        if self._dp is None:
            self._fini()
        else:
            self._close_dp()
        self._incr_stats(CLOSE_COUNT_KEY)

    # -- with a dp_group -------------------------------------------------------------------------------------------------

    def _construct_dp(self, config, num_threads):
        dp = self._dp
        self._aio_fd = INVALID_FD
        self._dp_files = None
        self._dp_part_bytes = self._dp_part_crc = 0  # of what this rank has written, or has in its buffer
        self._dp_striped = True  # unless ``save`` knows the size of the file
        self._dp_failed = False  # raised on every rank: there is nothing more to do together
        self._dp_error = None  # an error of this rank that the others do not know of yet
        self._dp_crc = 0  # of the small writes of a stream, or of all with dp_verify
        self._dp_filled = self._dp_slot = 0  # bytes in the current buffer of a stream, and which one it is
        self._dp_writing = False  # the other buffer (the only one, without double_buffer) is being written
        try:
            with dp.step(f"creating the first part of {self._file_path}") as step:
                step.value = path, save_id = os.path.realpath(self._file_path), secrets.token_hex(8)
                if dp.rank == 0:
                    self._open_part(path, save_id)
            paths, save_ids = zip(*step.values)
            require_same(paths, "file_path")
            with dp.step(f"creating the parts of {self._file_path}") as step:
                if dp.rank != 0:
                    self._open_part(path, save_ids[0])
                    first = self._dp_files.names[0] + TMP_SUFFIX
                    if not os.path.exists(first):  # found out now, and not by who loads the checkpoint
                        raise RuntimeError(f"{first}, which rank {dp.ranks[0]} has made, is not there: the ranks of "
                                           "dp_group do not share its file system")
                self._construct(config, num_threads)
                align, _ = self._window_bytes()
                step.value = align, self._pinned_tensor.numel() // self._windows
            self._dp_aligns, buffers = zip(*step.values)
            # Readers read pages of a part into pages of memory, so the stripes start on pages.
            unit = math.lcm(PAGE_BYTES, *self._dp_aligns)
            self._dp_stripe = min(DP_STRIPE_BYTES, *buffers) // unit * unit
            self._dp_bufs = [self._pinned_tensor.narrow(0, i * buffers[dp.rank], buffers[dp.rank])
                             for i in range(self._windows)]  # yapf: disable
        except BaseException:
            self._discard_dp()
            raise

    def _open_part(self, path, save_id):
        self._dp_files = PartsSave(path, self._dp.rank, self._dp.size, save_id)
        self._path = self._dp_files.tmp
        self._aio_fd = os.open(self._path, flags=os.O_DIRECT | os.O_CREAT | os.O_EXCL | os.O_WRONLY)

    def _discard_dp(self, keep_part=False):
        """Closes the part of this rank and removes it. Not collective."""
        self._dp_failed = True
        if self._dp_writing:
            try:
                self._wait_dp()
            except Exception:  # noqa: BLE001 - the error that got us here matters more
                pass
        fd, self._aio_fd = self._aio_fd, INVALID_FD
        if fd != INVALID_FD:
            os.close(fd)
        if self._dp_files is not None:
            self._dp_files.discard(keep_part)

    def _save_dp(self, obj, use_zipfile, source):
        try:
            with self._dp.step(f"planning {self._file_path}") as step:
                fast = use_zipfile and self._pinned_tensor.device.type == 'cpu'
                plan = self._make_plan(obj) if fast else None
                step.value = plan is not None
        except BaseException:
            self._dp_failed = True
            raise
        if all(step.values):
            return self._save_plan(plan, source)
        try:
            super(FastFileWriter, self).save(obj, use_zipfile)
        except BaseException as e:
            self._dp_error = self._dp_error or e
            raise

    def _write_share(self, plan, source):
        dp, path = self._dp, self._file_path
        try:
            with dp.step(f"comparing what to save to {path}") as step:
                step.value = plan.identity()
            require_same([same for same, _ in step.values], f"object to save to {path}")
            structure = None
            if any(identity != step.values[0] for identity in step.values):  # pickled on cuda:0, cuda:1, ...
                with dp.step(f"laying out {path}") as step:
                    step.value = plan.structure() if dp.rank == 0 else None
                structure = step.values[0]
            if self._dp_verify:
                require_same_tensors(dp, plan, path, self._num_threads)
            with dp.step(f"laying out {path}"):
                if structure is not None and dp.rank != 0:
                    plan.adopt(structure)
                lo, hi = shares(plan.n, dp.size, math.lcm(DP_UNIT_BYTES, *self._dp_aligns))[dp.rank]
                plan.share()
            with dp.step(f"writing {path}") as step:
                if lo < hi:
                    self._write_windows(plan, source, lo, hi)
                self._dp_part_bytes, self._dp_striped = hi - lo, False
                step.value = plan.partial()
            with dp.step(f"completing {path}"):
                patches = plan.complete(step.values, lo, hi)
                if patches:
                    self._patch_part([(offset - lo, data) for offset, data in patches])
        except BaseException:
            self._dp_failed = True
            raise

    def _patch_part(self, patches):
        """Writes ``patches`` (``[(offset in the part, bytes)]``) over what the part has there."""
        fd = os.open(self._path, os.O_RDWR)
        try:
            for offset, data in patches:
                old = os.pread(fd, len(data), offset)
                self._pwrite_all(fd, data, offset)
                # A CRC is linear: that of the part changes by that of the changes, moved over the bytes that follow.
                change = zlib.crc32(old) ^ zlib.crc32(data)
                self._dp_part_crc ^= crc32_combine(change, 0, self._dp_part_bytes - offset - len(data))
        finally:
            os.close(fd)

    def _write_dp(self, buffer):
        """``write`` for a stream whose size is not known: this rank copies and writes every N-th stripe."""
        if self._dp_failed or self._dp_error is not None or self._aio_fd == INVALID_FD:
            raise RuntimeError(f"cannot write to {self._file_path}: it is closed, or an earlier write failed")
        st = time.time()
        try:
            stripe = self._dp_stripe
            if stripe == 0:
                raise ValueError(f"the page-locked buffers of dp_group are too small for alignments {self._dp_aligns}")
            view = memoryview(buffer).cast("B")
            if self._dp_verify or len(view) < _DP_CHECKED_WRITE_BYTES:
                self._dp_crc = zlib.crc32(view, self._dp_crc)
            done = 0
            while done < len(view):
                index, at = divmod(self._file_offset, stripe)
                n = min(len(view) - done, stripe - at)
                if index % self._dp.size == self._dp.rank:
                    if self._dp_writing and self._windows == 1:
                        self._wait_dp()
                    t = time.time()
                    data = bytes_to_tensor(view[done:done + n])
                    self._dp_bufs[self._dp_slot].narrow(0, at, n).copy_(data)
                    self._dp_part_crc = crc32(data.numpy(), self._dp_part_crc)
                    self._dp_part_bytes += n
                    self._incr_stats(AIO_FILL_BUFFER_SEC_KEY, time.time() - t)
                    self._incr_stats(AIO_FILL_BUFFER_COUNT_KEY)
                    self._dp_filled = at + n
                    if self._dp_filled == stripe:
                        self._submit_dp(stripe, self._dp_part_bytes - stripe)
                        self._dp_filled = 0
                done += n
                self._file_offset += n
        except BaseException as e:
            self._dp_error = e
            raise
        self._update_write_stats(done, time.time() - st)
        return done

    def _submit_dp(self, nbytes, offset):
        t = time.time()
        if self._dp_writing:
            self._wait_dp()
        status = self._dnvme_handle.async_pwrite(self._dp_bufs[self._dp_slot].narrow(0, 0, nbytes), self._aio_fd,
                                                 offset)
        if status != 0:
            raise RuntimeError(f"DeepNVMe could not submit a write to {self._file_path}: status {status}")
        self._dp_writing = True
        self._dp_slot = (self._dp_slot + 1) % self._windows
        self._incr_stats(AIO_WRITE_BYTES_KEY, nbytes)
        self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - t)

    def _wait_dp(self):
        self._dp_writing = False  # first: a wait with no write in flight aborts the process
        self._wait_for_write()

    def _finish_stream_dp(self):
        """Writes what is left in the buffer: the last stripe, if it is this rank's and not full."""
        filled, self._dp_filled = self._dp_filled, 0
        if filled:
            start = self._dp_part_bytes - filled
            rest = self._dp_bufs[self._dp_slot]
            body = filled // self._dp_aligns[self._dp.rank] * self._dp_aligns[self._dp.rank]
            if body < filled:
                fd = os.open(self._path, os.O_WRONLY)
                try:
                    self._pwrite_all(fd, tensor_to_bytes(rest[body:filled].cpu()), start + body)
                finally:
                    os.close(fd)
                self._incr_stats(SLOW_WRITE_BYTES_KEY, filled - body)
            if body:
                self._submit_dp(body, start)
        if self._dp_writing:
            self._wait_dp()

    def _close_dp(self):
        """Puts the manifest in place once every rank has written and synced its part. Collective, unless an earlier step
        failed, on every rank."""
        if self._aio_fd == INVALID_FD:
            return
        if self._dp_failed:
            self._discard_dp()
            return
        dp = self._dp
        try:
            with dp.step(f"writing {self._file_path}") as step:
                if self._dp_error is not None:
                    raise RuntimeError(f"an earlier write failed: {self._dp_error}") from self._dp_error
                self._finish_stream_dp()
                os.fsync(self._aio_fd)
                size = os.fstat(self._aio_fd).st_size
                if size != self._dp_part_bytes:
                    raise RuntimeError(f"{self._path} has {size} bytes, not {self._dp_part_bytes}")
                step.value = (self._file_offset, self._dp_crc), (size, self._dp_part_crc)
            written, parts = zip(*step.values)
            require_same(written, f"bytes to write to {self._file_path}")
        except BaseException:
            self._discard_dp()
            raise
        try:
            with dp.step(f"naming the parts of {self._file_path}"):
                self._dp_files.publish()
            with dp.step(f"writing the manifest {self._file_path}"):
                if dp.rank == 0:
                    self._dp_files.commit(self._file_offset, self._dp_stripe if self._dp_striped else 0, parts)
        except BaseException:
            # When a rank dies, the others cannot know if the first rank got as far as the manifest, which would name
            # their parts.
            self._discard_dp(keep_part=dp.broken)
            raise
        fd, self._aio_fd = self._aio_fd, INVALID_FD
        os.close(fd)
        with dp.step(f"removing the previous parts of {self._file_path}"):
            if dp.rank == 0:
                self._dp_files.remove_old_parts()

    def fileno(self):
        self._incr_stats(FILENO_COUNT_KEY)
        return INVALID_FD  # self._aio_fd

    def flush(self):
        self._incr_stats(FLUSH_COUNT_KEY)

    def __del__(self):
        if getattr(self, '_construction_failed', False):
            return  # the constructor closed the file, and there is nothing to drain
        if self._dp is not None:
            if self._aio_fd != INVALID_FD:  # nothing collective here: the other ranks may not be collecting theirs
                logger.warning(f'[FastFileWriter] {self._file_path} was not closed, and is not written')
                self._discard_dp()
            return
        self._fini()
        assert self._aio_fd == INVALID_FD
        assert self._io_buffer.get_offset() == 0, \
            f'__del__ assert: pinned_offset {self._io_buffer.get_offset()} != 0'
        assert self._file_offset == self._stats[WRITE_BYTES_KEY], \
            f'__del__ assert: file_offset != write_bytes - {self._file_offset} != {self._stats[WRITE_BYTES_KEY]}'

    def _fini(self):
        if not self._io_buffer_is_empty():
            self._force_drain()
        self._io_buffer.reset()
        fd = self._aio_fd
        self._aio_fd = INVALID_FD
        if fd != INVALID_FD:
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _fill_io_buffer(self, src_tensor, src_offset):
        st = time.time()
        copy_bytes = self._io_buffer.fill(src_tensor, src_offset)
        self._incr_stats(AIO_FILL_BUFFER_SEC_KEY, time.time() - st)
        self._incr_stats(AIO_FILL_BUFFER_COUNT_KEY)
        return copy_bytes

    def _drain_io_buffer(self, num_bytes):
        st = time.time()
        self._io_buffer.drain(num_bytes, self._aio_fd, self._file_offset)
        self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - st)
        self._incr_stats(AIO_WRITE_BYTES_KEY, num_bytes)
        self._file_offset += num_bytes

    def _io_buffer_is_full(self):
        return self._io_buffer.is_full()

    def _io_buffer_is_empty(self):
        return self._io_buffer.is_empty()

    def _force_drain(self):
        st = time.time()
        aligned_num_bytes = self._io_buffer.get_aligned_num_bytes()
        # Important to retrieve unaligned drain bytes and tensor before doing aligned drain because of the side effects.
        # TODO: Need to eliminate this dependency
        unaligned_num_bytes = self._io_buffer.get_unaligned_num_bytes()
        unaligned_tensor = torch.narrow(self._io_buffer.get_buffer(), 0, aligned_num_bytes, unaligned_num_bytes)

        if aligned_num_bytes > 0:
            self._drain_io_buffer(aligned_num_bytes)

        self._io_buffer.complete_ongoing_drain()
        self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - st)

        if unaligned_num_bytes > 0:
            self._unaligned_drain(unaligned_tensor)
        self._incr_stats(WRITE_SEC_KEY, time.time() - st)

    def _unaligned_drain(self, unaligned_tensor):
        os.close(self._aio_fd)
        st = time.time()
        fp = open(self._file_path, 'ab')
        fp.write(tensor_to_bytes(unaligned_tensor.cpu()))
        fp.close()
        self._file_offset += unaligned_tensor.numel()
        self._incr_stats(SLOW_WRITE_SEC_KEY, time.time() - st)
        self._incr_stats(SLOW_WRITE_BYTES_KEY, unaligned_tensor.numel())
        self._aio_fd = os.open(self._file_path, flags=os.O_DIRECT | os.O_WRONLY | os.O_APPEND)

    def _dump_state(self):
        if self._stats[AIO_WRITE_SEC_KEY] > 0:
            self._stats[AIO_SPEED_KEY] = (self._stats[AIO_WRITE_BYTES_KEY] / self._stats[AIO_WRITE_SEC_KEY] /
                                          (1024**3))
        if self._stats[AIO_FILL_BUFFER_SEC_KEY] > 0:
            self._stats[AIO_FILL_BUFFER_SPEED_KEY] = (self._stats[AIO_WRITE_BYTES_KEY] /
                                                      self._stats[AIO_FILL_BUFFER_SEC_KEY] / (1024**3))
        super()._dump_state()

    def _update_write_stats(self, num_bytes, secs_latency):
        self._incr_stats(WRITE_COUNT_KEY)
        self._incr_stats(WRITE_BYTES_KEY, num_bytes)
        self._incr_stats(WRITE_SEC_KEY, secs_latency)

    def _write_from_tensor(self, buffer_tensor):
        st = time.time()
        buffer_offset = 0
        while (buffer_offset < buffer_tensor.numel()):
            num_copied_bytes = self._fill_io_buffer(buffer_tensor, buffer_offset)
            if self._io_buffer_is_full():
                self._drain_io_buffer(self._io_buffer.get_offset())
            buffer_offset += num_copied_bytes

        self._update_write_stats(buffer_offset, time.time() - st)

        return buffer_offset
