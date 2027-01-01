# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Read file ranges and the tensors of memory-mapped checkpoints with DeepNVMe O_DIRECT reads.

``FastFileReader.read_ranges`` and ``read_tensors`` return views of a page-locked buffer that the next read reuses, so
reading a large file moves its bytes once, without filling the page cache. ``FastFileReader.mapped_source`` is a ``source`` for
``FastFileWriter.save``: tensors that are views of a memory-mapped file (a checkpoint loaded with ``mmap=True``) are read
from that file window by window while the previous window is written, so re-saving a loaded checkpoint faults in none of
its pages. Such tensors must not have been modified in place. ``FastFileReader.batch`` reads ranges of a file into new
storages (host memory or an accelerator); ``FastTorchReader.load`` uses it to read the tensors of a checkpoint.

``batch`` and ``read_ranges`` also read a file that the ranks of a ``dp_group`` saved in parts (see ``parts.py``), by the name
of its manifest: offsets are then those in the file that the parts make up. They raise, before anything is read, if a part
is missing or does not have its size.
"""

import ctypes
import errno
import functools
import hashlib
import mmap
import os
import time

import numpy as np
import torch
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.op_builder import AsyncIOBuilder

from .dp_group import DPExchange, DPGroup, DPGroupError, require_same
from .dp_host import HostImage, SharedBytes, copy_threads, node_id, spans_of, split
from .parts import LogicalFile

BLOCK = 4096
_GAP = 1 << 20  # source ranges this close together are read as one
WINDOW_BYTES = 512 << 20  # page-locked bytes of the windows of FastFileReader.batch
_HUGE_PAGE = 2 << 20
_MADV_HUGEPAGE = 14  # Linux
DIRECT_MIN_BYTES = 16 << 20  # host storages at least this large are read straight into their memory by a batch
DIRECT_PAR = 16  # intra-op parallelism of the handles of those reads: how many threads fault in the memory at once
DP_CHUNK_BYTES = 32 << 20  # what each rank of a dp_group reads between two exchanges
_DIRECT_BATCH_OPS, _DIRECT_BATCH_BYTES = 16, 512 << 20  # a batch of direct reads: the reads in flight on one handle


def _round_up(n, unit):
    return -(-n // unit) * unit


@functools.lru_cache(maxsize=None)
def _madvise():
    madvise = ctypes.CDLL(None, use_errno=True).madvise
    madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return madvise


def _advise_huge_pages(ptr, nbytes):
    """Asks for transparent huge pages for the 2 MiB-aligned part of host memory that nothing has written yet. The
    first-touch faults of 4 KiB pages are what limits copies into fresh memory (25 GiB/s against 48 GiB/s with huge pages
    on an H200 node). Only a hint: the kernel can refuse it (huge pages disabled), and the result is the same."""
    start = _round_up(ptr, _HUGE_PAGE)
    end = (ptr + nbytes) // _HUGE_PAGE * _HUGE_PAGE
    if end > start:
        _madvise()(start, end - start, _MADV_HUGEPAGE)


def _require_direct_io(path):
    """Raises if the file system of ``path`` does not support O_DIRECT (a missing file raises as in ``open``)."""
    try:
        os.close(os.open(path, os.O_RDONLY | os.O_DIRECT))
    except OSError as e:
        if e.errno == errno.EINVAL:
            raise OSError(e.errno, f"the file system of {path} does not support O_DIRECT") from e
        raise


def _wait(handle, submitted):
    """Wait for the ``submitted`` reads of ``handle``, raising if not all of them completed."""
    completed = handle.wait()
    if completed != submitted:
        raise RuntimeError(f"DeepNVMe completed {completed} of {submitted} reads")


class FileMap:
    """Where ``path`` is memory-mapped in this process (any number of mappings), for finding the file offset of a
    tensor's memory."""

    def __init__(self, path):
        real, self.spans = os.path.realpath(path), []
        self.size = os.path.getsize(path)
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split(maxsplit=5)
                if len(parts) == 6 and parts[5].rstrip("\n") == real:
                    start, end = (int(x, 16) for x in parts[0].split("-"))
                    self.spans.append((start, end, int(parts[2], 16)))

    def offset(self, ptr, nbytes):
        """File offset of ``[ptr, ptr + nbytes)``, or None if that memory is not one mapping of the file."""
        for start, end, off in self.spans:
            if start <= ptr and ptr + nbytes <= end:
                pos = ptr - start + off
                return pos if pos + nbytes <= self.size else None
        return None


class _ReadBatch:
    """Ranges of one file, read with O_DIRECT into new storages: ``add`` each range, then ``read`` them all. Made by
    ``FastFileReader.batch``.

    ``add(offset, nbytes, device)`` returns the uninitialized storage that holds the bytes after ``read``. Bytes of an
    accelerator are read into the reader's page-locked windows, with ``double_buffer`` one window ahead of the copies
    into the storages (asynchronous on the current stream of the device, and complete when ``read`` returns). A host
    storage of at least ``direct_min_bytes`` (16 MiB; 0 turns this off) is not copied: it is an anonymous mapping, placed
    so that DeepNVMe reads the file straight into it, from the page that holds its first byte, in a read rounded up to a
    multiple of ``4096 * direct_par`` bytes (``direct_par`` is 16 by default: that many threads fault in its memory as
    they submit their shares, while the reads they submitted before are running). These storages cannot be resized
    (``resize_`` raises). Smaller host storages are copied from the windows with torch's intra-op threads.

    ``add`` raises for a range that is not within the file, so every error but a failed read raises before anything is
    read. A batch is read once: ``add`` and ``read`` raise after ``read``, even if it failed. The storages must be left
    alone until ``read`` returns, and the file must not be replaced or modified until then: it is opened by name for
    every read. ``read`` raises for every failed DeepNVMe read, after waiting for the reads and copies
    already queued.

    With the ``dp_group`` of the reader, every rank must ``add`` the same ranges (to its own device) and call ``read``,
    which is collective: each rank reads 1/N of the bytes, and the ranks exchange or share them (see ``FastFileReader``).
    A failed read on one rank raises on every rank."""

    def __init__(self, reader, path):
        self.reader, self.path, self.file = reader, path, LogicalFile(path)
        self.size = self.file.size
        self.items, self.directs, self.done = [], [], False
        self.image = None  # where the host storages are with dp_host_shared

    def _check_open(self):
        if self.done:
            raise RuntimeError(f"this batch of {self.path} has been read; make another with FastFileReader.batch")

    def add(self, offset, nbytes, device):
        self._check_open()
        device = torch.device(device)
        if device.type == "meta":
            raise ValueError("a batch cannot read into meta storages")
        if offset < 0 or nbytes < 0 or offset + nbytes > self.size:
            raise ValueError(f"bytes [{offset}, {offset + nbytes}) are not within {self.path} ({self.size} bytes)")
        if not nbytes:
            return torch.UntypedStorage(0, device=device)
        reader = self.reader
        if device.type == "cpu" and reader.dp is not None and reader.dp_host_shared:
            if self.image is None:
                self.image = HostImage(self.size)
            out = self.image.storage(offset, nbytes)
            self.items.append((offset, nbytes, out))
            return out
        if device.type == "cpu" and reader.direct_min_bytes and nbytes >= reader.direct_min_bytes:
            out, whole = reader._direct_storage(nbytes, offset % BLOCK)
            if reader.dp is None:
                self.directs.append((offset, nbytes, whole))
            else:  # the same storage, filled from the memory that the ranks share
                self.items.append((offset, nbytes, out))
            return out
        out = torch.UntypedStorage(nbytes, device=device)
        self.items.append((offset, nbytes, out))
        return out

    def read(self):
        """Reads the bytes of every range into its storage."""
        self._check_open()
        self.done = True
        items, directs, self.items, self.directs = self.items, self.directs, None, None
        if self.reader.dp is None:
            self.reader._fill(self.file, items, directs)
        else:
            image, self.image = self.image, None
            self.reader._fill_dp(self.file, items, image)


class FastFileReader:
    """Per-process read handles and page-locked buffers. ``par`` is the handles' intra-op parallelism: reads are aligned
    to ``4096 * par`` bytes. The buffers of ``read_ranges``, ``read_tensors`` and ``mapped_source`` grow on demand and
    never shrink; ``batch`` reads through ``window_bytes`` of page-locked memory (pinned by the accelerator runtime),
    allocated by the first read and never grown: two windows of half of it with ``double_buffer`` (reads overlap
    copies), one window otherwise (reads and copies take turns). Windows are rounded down to ``4096 * par`` bytes.
    Host storages of ``direct_min_bytes`` or more are read without the windows (see ``_ReadBatch``).

    ``dp_group`` is an optional ``torch.distributed`` process group whose ranks all read the same ranges of the same
    files with ``batch``, as the ranks of a data parallel group load the same model state. Each rank then reads 1/N of
    the bytes, whether one rank wrote the file or any number of them did, in parts. The ranks must be on one node or
    share the file system of the files.

    - Storages on an accelerator: a rank reads chunks of ``dp_chunk_bytes`` and gets the rest from the others in an
      all-gather per N chunks, on the accelerator if the group has a backend for it (NCCL), which takes
      ``(N + 1) * dp_chunk_bytes`` more of its memory while it reads. With gloo, which moves about 1 GiB/s within a node,
      it is slower than reading the whole file.
    - Storages on the host: a rank reads its part of the file straight into memory that all of them share (see
      ``dp_host``), and then copies all of it to its storages, with ``dp_copy_threads`` threads (default: its share of
      the CPUs, at most 16). The group only says when the parts are there. All of its ranks must be on one node, in one
      container, or ``read`` raises. The node needs memory for one more copy of what is loaded until ``read`` returns.
    - Storages on the host with ``dp_host_shared``: they are not copied. The storages of a rank are a copy-on-write mapping
      of the shared memory, of which there is one copy on the node. They behave as private memory: a write is not seen by
      the other ranks, and gives the rank a copy of the 4 KiB page. But they cannot be resized (``resize_`` raises), storages
      of overlapping ranges overlap, the pages are mapped by ``read`` (with ``dp_copy_threads`` threads), writing to all
      of them (or pinning them) costs the copy that was saved, and more memory than without ``dp_host_shared``: the shared memory is freed as a whole,
      once no rank has a storage of the load left.

    ``read_ranges``, ``read_tensors`` and ``mapped_source`` do not use the group, and a group of one is the same
    as None.

    Reads are O_DIRECT into private memory, as with DeepNVMe's page-locked buffers, so the process must not ``fork()``
    while a read is in flight (``open(2)``, NOTES)."""

    def __init__(self,
                 par=4,
                 block_size=1 << 20,
                 queue_depth=128,
                 window_bytes=WINDOW_BYTES,
                 double_buffer=True,
                 direct_min_bytes=DIRECT_MIN_BYTES,
                 direct_par=DIRECT_PAR,
                 dp_group=None,
                 dp_chunk_bytes=DP_CHUNK_BYTES,
                 dp_host_shared=False,
                 dp_copy_threads=None):
        if dp_chunk_bytes < 1:
            raise ValueError(f"dp_chunk_bytes={dp_chunk_bytes} must be positive")
        if dp_copy_threads is not None and dp_copy_threads < 1:
            raise ValueError(f"dp_copy_threads={dp_copy_threads} must be positive")
        self.dp, self.dp_chunk_bytes = DPGroup.of(dp_group), dp_chunk_bytes
        self.dp_host_shared, self.dp_copy_threads = dp_host_shared, dp_copy_threads
        self.dp_phases = {}  # seconds of the parts of the last load to the host with dp_group
        self.par = par
        self.direct_min_bytes, self.direct_par = direct_min_bytes, direct_par
        self.dhandles = None  # two handles for the direct reads of a batch, made by the first one
        self.unit = BLOCK * par
        self.lcount = 2 if double_buffer else 1
        self.lwin = window_bytes // self.lcount // self.unit * self.unit
        if self.lwin < 2 * self.unit:
            raise ValueError(f"window_bytes={window_bytes} makes windows of {self.lwin} bytes; each needs "
                             f"at least {2 * self.unit} (2 * 4096 * par)")
        self.block_size, self.queue_depth = block_size, queue_depth
        self.handles = [self._new_handle() for _ in range(2)]  # one per slot of a source or window of a batch
        self.sbuf, self.snp, self.scap = [None, None], [None, None], [0, 0]  # one per slot of a source
        self.xbuf, self.xnp, self.xcap = None, None, 0  # read_ranges and read_tensors
        self.lbuf, self.lnp, self.llocked = None, None, None  # windows of a batch
        self.stat = dict(read=0.0, bytes=0)

    def _new_handle(self, par=None, queue_depth=None):
        return AsyncIOBuilder().load(verbose=False).aio_handle(block_size=self.block_size,
                                                               queue_depth=queue_depth or self.queue_depth,
                                                               single_submit=False,
                                                               overlap_events=True,
                                                               intra_op_parallelism=par or self.par)

    # -- buffers -------------------------------------------------------------------------------------------------------

    def _alloc(self, nbytes):
        """``MemoryError`` if the buffer cannot be locked (``ulimit -l``, memory)."""
        try:
            return self.handles[0].new_cpu_locked_tensor(nbytes, torch.empty(0, dtype=torch.uint8))
        except RuntimeError as e:
            raise MemoryError(f"cannot lock {nbytes} bytes of memory: {e}") from e

    def _free(self, t):
        if t is not None:
            self.handles[0].free_cpu_locked_tensor(t)

    def _ensure_lbuf(self):
        """One allocation for the windows of a batch, each page-aligned so that DeepNVMe reads into it directly. Pinned by the
        accelerator (torch or DeepSpeed native pinning), so that copies to a device are asynchronous, when the
        accelerator pins host memory; locked by DeepNVMe when it does not. With the CPU accelerator every copy is
        host to host, so the windows are an anonymous mapping, which locks no memory (``ulimit -l``)."""
        if self.lbuf is not None:
            return
        nbytes, base = self.lwin * self.lcount, None
        accelerator = get_accelerator()
        if accelerator.device_name() != "cpu":
            pinned = accelerator.pin_empty(nbytes, dtype=torch.uint8)
            if accelerator.is_pinned(pinned):
                if pinned.data_ptr() % BLOCK:  # pinned allocations need not be page-aligned
                    pinned = accelerator.pin_empty(nbytes + BLOCK, dtype=torch.uint8)
                base = pinned.narrow(0, -pinned.data_ptr() % BLOCK, nbytes)
        else:
            mapping = mmap.mmap(-1,
                                nbytes,
                                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                                prot=mmap.PROT_READ | mmap.PROT_WRITE)
            base = torch.frombuffer(mapping, dtype=torch.uint8)
        if base is None:
            base = self.llocked = self._alloc(nbytes)
        self.lbuf = [base.narrow(0, k * self.lwin, self.lwin) for k in range(self.lcount)]
        self.lnp = [b.numpy() for b in self.lbuf]

    def _ensure_sbuf(self, i, nbytes):
        if nbytes <= self.scap[i]:
            return
        self._free(self.sbuf[i])
        self.sbuf[i], self.snp[i], self.scap[i] = None, None, 0
        self.sbuf[i] = self._alloc(nbytes)
        self.snp[i], self.scap[i] = self.sbuf[i].numpy(), nbytes

    def _ensure_xbuf(self, nbytes):
        if nbytes <= self.xcap:
            return
        self._free(self.xbuf)
        self.xbuf, self.xnp, self.xcap = None, None, 0
        self.xbuf = self._alloc(nbytes)
        self.xnp, self.xcap = self.xbuf.numpy(), nbytes

    def close(self):
        """Free the page-locked buffers (a later read allocates them again)."""
        for t in self.sbuf + [self.xbuf, self.llocked]:
            self._free(t)
        self.sbuf, self.snp, self.scap = [None, None], [None, None], [0, 0]
        self.xbuf, self.xnp, self.xcap = None, None, 0
        self.lbuf, self.lnp, self.llocked = None, None, None

    # -- reads ---------------------------------------------------------------------------------------------------------

    def _submit(self, handle, buf, npbuf, ensure, jobs):
        """``jobs``: ``[(key, path, offset, nbytes)]``. Reads each job's bytes (ranges of one file that are close
        together share one aligned read) and returns ``({key: position in the buffer}, number of reads submitted)``.
        ``ensure(n)`` sizes the buffer before anything is submitted; ``buf()`` and ``npbuf()`` return it afterwards."""
        unit = self.unit
        groups = []  # [path, start, end, [(key, offset)]]
        for key, path, off, nbytes in sorted(jobs, key=lambda j: (j[1], j[2])):
            g = groups[-1] if groups else None
            if g is not None and g[0] == path and g[1] <= off <= g[2] + _GAP:
                g[2] = max(g[2], off + nbytes)
                g[3].append((key, off))
            else:
                groups.append([path, off, off + nbytes, [(key, off)]])
        plan, pos = [], 0
        for path, start, end, members in groups:
            a = start // BLOCK * BLOCK
            span = _round_up(end - a, unit)
            plan.append((path, a, end, span, pos, members))
            pos += span
        ensure(pos)
        out, submitted, sizes = {}, 0, {}

        def submit(nbytes, p, path, a):
            nonlocal submitted
            status = handle.async_pread(buf().narrow(0, p, nbytes), path, a)
            if status != 0:
                raise RuntimeError(f"DeepNVMe could not submit a read of {path} at byte {a}: status {status}")
            submitted += 1

        try:
            for path, a, end, span, p, members in plan:
                size = sizes.get(path)
                if size is None:
                    size = sizes[path] = os.path.getsize(path)
                if a + span > size:  # DeepNVMe rejects reads past the end of the file; read the sub-unit rest buffered
                    n_al = (size - a) // unit * unit
                    if n_al:
                        submit(n_al, p, path, a)
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        rest = os.pread(fd, end - a - n_al, a + n_al) if end - a > n_al else b""
                    finally:
                        os.close(fd)
                    if len(rest) != end - a - n_al:
                        raise RuntimeError(f"{path} ends before byte {end}")
                    npbuf()[p + n_al:p + n_al + len(rest)] = np.frombuffer(rest, np.uint8)
                else:
                    submit(span, p, path, a)
                for key, off in members:
                    out[key] = p + off - a
        except BaseException:
            if submitted:  # the reads already queued write into the buffer: let them finish before it is reused
                try:
                    handle.wait()
                except Exception:
                    pass
            raise
        return out, submitted

    def read_jobs(self, jobs):
        """``jobs``: ``[(key, path, offset, nbytes)]``. Returns ``{key: position in the page-locked buffer}`` (``xnp``) after
        the reads complete; the buffer is reused by the next read."""
        place, submitted = self._submit(self.handles[0], lambda: self.xbuf, lambda: self.xnp, self._ensure_xbuf, jobs)
        if submitted:
            t = time.monotonic()
            _wait(self.handles[0], submitted)
            self.stat["read"] += time.monotonic() - t
        self.stat["bytes"] += sum(j[3] for j in jobs)
        return place

    def read_ranges(self, path, ranges):
        """``ranges``: ``[(offset, nbytes)]`` of ``path``. Returns one uint8 array per range, views of a page-locked
        buffer that the next read reuses, or a copy for a range that is in more than one part of the file."""
        file = LogicalFile(path)
        extents = [file.extents(off, n) for off, n in ranges]
        place = self.read_jobs([((i, k), *extent) for i, pieces in enumerate(extents)
                                for k, extent in enumerate(pieces)])
        out = []
        for i, pieces in enumerate(extents):
            views = [self.xnp[place[i, k]:place[i, k] + n] for k, (_, _, n) in enumerate(pieces)]
            out.append(views[0] if len(views) == 1 else np.concatenate([np.empty(0, np.uint8), *views]))
        return out

    def read_tensors(self, tensors, src_path):
        """Copies of ``tensors`` (views of the memory-mapped ``src_path``) read with O_DIRECT, as views of a page-locked
        buffer that the next read reuses; None for any tensor that is not a contiguous view of the mapped file."""
        fmap = FileMap(src_path)
        jobs = []
        for i, t in enumerate(tensors):
            n = t.numel() * t.element_size()
            off = fmap.offset(t.data_ptr(), n) if t.is_contiguous() and n else None
            if off is not None:
                jobs.append((i, src_path, off, n))
        place = self.read_jobs(jobs)
        out = [None] * len(tensors)
        for i, _, _, n in jobs:
            t = tensors[i]
            out[i] = torch.from_numpy(self.xnp[place[i]:place[i] + n]).view(t.dtype).view(t.shape)
        return out

    # -- reads into new storages --------------------------------------------------------------------------------------

    def batch(self, path):
        """A batch of reads of ranges of the file ``path`` (a ``str`` or ``os.PathLike``) into new storages: ``add``
        each range, then ``read`` them all (see ``_ReadBatch``). Raises, before anything is read, for a missing file
        and for a file system without O_DIRECT. Not thread-safe, and not to be used while a ``mapped_source`` of this
        reader is being read: they share its handles."""
        path = os.fspath(path)
        _require_direct_io(path)
        return _ReadBatch(self, path)

    def _direct_storage(self, nbytes, head):
        """A host storage of ``nbytes`` bytes whose memory DeepNVMe can read the file into directly, and the whole uint8
        mapping it is part of. The mapping is page-aligned and ``head`` bytes before the storage, so that a read of the
        file from the page that holds the storage's first byte puts the file's bytes at the storage's addresses, and as
        long as a multiple of ``4096 * direct_par`` so that every thread of the read gets an aligned share; the extra bytes at
        its ends hold the neighboring bytes of the file. The storage is not resizable."""
        mapping = mmap.mmap(-1,
                            _round_up(head + nbytes, BLOCK * self.direct_par),
                            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                            prot=mmap.PROT_READ | mmap.PROT_WRITE)  # not the default MAP_SHARED: that is shmem
        whole = torch.frombuffer(mapping, dtype=torch.uint8)
        _advise_huge_pages(whole.data_ptr(), whole.numel())
        return torch.frombuffer(mapping, dtype=torch.uint8, count=nbytes, offset=head).untyped_storage(), whole

    def _direct_reads(self, file, directs):
        """``directs`` (see ``_fill_direct``) as ``[(file name, offset, nbytes, memory)]``, of which all but the last of a
        storage that is in more than one part of the file must not write past ``nbytes``."""
        reads = []
        for off, nbytes, whole in sorted(directs, key=lambda d: d[0]):
            head = off % BLOCK
            extents, position = file.extents(off - head, head + nbytes), 0
            for path, a, n in extents:
                last = position + n == head + nbytes
                reads.append((path, a, n, whole[position:] if last else whole[position:position + n]))
                position += n
        return reads

    def _fill_direct(self, file, directs):
        """Reads ``directs`` (``[(file offset, nbytes, mapping from _direct_storage)]``) straight into their storages.
        The memory is not faulted in beforehand: the threads of the handles fault it in as they submit their shares of a
        read, so that many of them (``direct_par``) do it at once, while the reads they submitted earlier are running.
        Reads go to two handles in batches, one batch in flight while the next is submitted."""
        if self.dhandles is None:
            # Each thread of a handle has its own AIO context of queue_depth events, counted against fs.aio-max-nr
            # (65536 by default for all processes of the machine). A thread of these handles has at most its share of
            # a batch in flight, so a context of that many blocks is enough: 32 events instead of 128 for 16 threads.
            depth = min(self.queue_depth, max(1, _DIRECT_BATCH_BYTES // (self.direct_par * self.block_size)))
            self.dhandles = [self._new_handle(self.direct_par, depth) for _ in range(2)]
        sizes, unit = {path: os.path.getsize(path) for path, _ in file.files}, BLOCK * self.direct_par
        queued = [0, 0]  # reads in flight on each handle
        batch = batch_ops = batch_bytes = 0

        def drain(h):
            if queued[h]:
                submitted, queued[h] = queued[h], 0  # wait() completes them all, also when it raises
                t = time.monotonic()
                _wait(self.dhandles[h], submitted)
                self.stat["read"] += time.monotonic() - t

        def submit(buf, path, a):
            h = batch % 2
            status = self.dhandles[h].async_pread(buf, path, a)
            if status != 0:
                raise RuntimeError(f"DeepNVMe could not submit a read of {path} at byte {a}: status {status}")
            queued[h] += 1

        try:
            for path, a, n, memory in self._direct_reads(file, directs):
                if not batch_ops:
                    drain(batch % 2)  # the handle's previous batch must be done before this one starts
                n_al = _round_up(n, unit)
                if n_al > memory.numel() or a + n_al > sizes[path]:
                    # DeepNVMe rejects reads past the end of the file, and what follows in the memory may be another
                    # read's: read the rest buffered
                    n_al = n // unit * unit
                if n_al:
                    submit(memory.narrow(0, 0, n_al), path, a)
                if n > n_al:
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        rest = os.pread(fd, n - n_al, a + n_al)
                    finally:
                        os.close(fd)
                    if len(rest) != n - n_al:
                        raise RuntimeError(f"{path} ends before byte {a + n}")
                    memory.numpy()[n_al:n] = np.frombuffer(rest, np.uint8)
                batch_ops, batch_bytes = batch_ops + 1, batch_bytes + n
                if batch_ops >= _DIRECT_BATCH_OPS or batch_bytes >= _DIRECT_BATCH_BYTES:
                    batch, batch_ops, batch_bytes = batch + 1, 0, 0
            drain(0)
            drain(1)
            self.stat["bytes"] += sum(nbytes for _, nbytes, _ in directs)
        except BaseException:
            for h, n in zip(self.dhandles, queued):  # reads already queued write into the memory of the storages
                if n:
                    try:
                        h.wait()
                    except Exception:
                        pass
            raise

    def _windows(self, file, items):
        """``items`` (``[(offset in file, nbytes, destination storage)]``) as windows of pieces ``(file name, offset, nbytes,
        destination uint8 tensor, offset in it)`` whose reads, merged and aligned as ``_submit`` does, fit a window."""
        views = []
        for off, nbytes, storage in items:
            dst = torch.empty(0, dtype=torch.uint8, device=storage.device)
            dst.set_(storage, 0, (nbytes, ))
            views.append((off, nbytes, dst, 0))
        return self._pack(file, views)

    def _pack(self, file, views):
        """``_windows`` for ``[(offset in file, nbytes, destination uint8 tensor, offset in it)]``."""
        size, unit = self.lwin, self.unit
        pieces = []
        for off, nbytes, dst, base in views:
            for path, at, n in file.extents(off, nbytes):
                pieces.append((path, at, n, dst, base))
                base += n
        windows, cur = [], []
        last, used, start, end = None, 0, 0, 0  # [start, end) of file last is the window's last read, after used bytes
        for path, off, nbytes, dst, base in sorted(pieces, key=lambda p: p[:2]):
            a = 0
            while a < nbytes:
                pos = off + a
                if cur and path == last and pos < start:
                    # an overlapping range: _submit would merge it with reads past the window
                    windows.append(cur)
                    cur, used = [], 0
                join = cur and path == last and pos <= end + _GAP
                before = used + _round_up(end - start, unit) if cur and not join else used
                first = start if join else pos // BLOCK * BLOCK
                n = min(nbytes - a, first + size - before - pos)  # the read [first, pos + n) ends within the window
                if n <= 0:
                    windows.append(cur)
                    cur, used = [], 0
                    continue
                last, used, start, end = path, before, first, max(end, pos + n) if join else pos + n
                cur.append((path, pos, n, dst, base + a))
                a += n
        if cur:
            windows.append(cur)
        return windows

    def _fill(self, file, items, directs=()):
        """Reads ``items`` (``[(offset in file, nbytes, destination storage)]``) into their storages, and ``directs``."""
        if directs:
            self._fill_direct(file, directs)
        windows = self._windows(file, items)
        if windows:
            self._fill_windows(windows)

    def _fill_dp(self, file, items, image=None):
        """``_fill`` with the ranks of the group. ``image``: where the host storages are, if they are to be mapped."""
        path, items = file.path, sorted(items, key=lambda it: it[0])
        with self.dp.step(f"preparing to read {path}") as step:
            ranges = [(off, nbytes, storage.device.type) for off, nbytes, storage in items]
            step.value = file.identity(), hashlib.sha256(repr(ranges).encode()).hexdigest()
        require_same(step.values, f"file, ranges or devices to read from {path}")
        host = [it for it in items if it[2].device.type == "cpu"]
        if host:
            self._fill_host(file, host, image)
        if len(host) < len(items):
            self._fill_exchange(file, [it for it in items if it[2].device.type != "cpu"])

    def _fill_host(self, file, items, image):
        """Each rank reads its part of the file into memory that all of them share, and then copies the bytes to its
        storages, or maps them there (``image``)."""
        dp, path, shared, phases, unit = self.dp, file.path, None, {}, BLOCK * self.direct_par
        before = self.stat["bytes"]
        start = time.monotonic()
        try:
            with dp.step(f"allocating shared memory to load {path}") as step:
                spans = spans_of([(off, nbytes) for off, nbytes, _ in items])
                bounds = split(spans, dp.size)
                shared = SharedBytes(bounds, dp.rank, unit)
                step.value = node_id(), shared.name()
            nodes, names = zip(*step.values)
            if len(set(nodes)) > 1:
                raise DPGroupError(f"the ranks of dp_group must be on one node to load to the host, but they are on "
                                   f"{', '.join(sorted({host for host, _ in nodes}))}: load to an accelerator, or use "
                                   "a group per node")
            phases["allocate"] = time.monotonic() - start
            with dp.step(f"reading {path}"):
                shared.open(names)
                self._fill_direct(file, shared.reads(spans, file.size, unit))
                shared.whole = None
                phases["read"] = time.monotonic() - start - phases["allocate"]
            # What this rank read of the items, without the bytes between them
            lo, hi = bounds[dp.rank:dp.rank + 2]
            self.stat["bytes"] = before + sum(max(0, min(off + n, hi) - max(off, lo)) for off, n, _ in items)
            read = time.monotonic()
            phases["wait"] = read - start - phases["allocate"] - phases["read"]
            with dp.step(f"copying {path} from shared memory"):
                if image is None:
                    shared.copy(items, self.dp_copy_threads or copy_threads(dp.size))
                else:
                    shared.map_into(image, self.dp_copy_threads or copy_threads(dp.size))
                shared.close_others()
                phases["copy" if image is None else "map"] = time.monotonic() - read
            copied = time.monotonic()
        finally:
            if shared is not None:
                shared.close()
        phases["free"] = time.monotonic() - copied
        self.dp_phases = phases

    def _fill_exchange(self, file, items):
        """The ranks send each other what they read, for storages on an accelerator: every round of the
        exchange is one or more windows of its own, so that with two windows a rank reads its chunk of the next round
        while this one is exchanged."""
        dp, path = self.dp, file.path
        with dp.step(f"preparing to read {path}") as step:
            exchange = DPExchange(dp, items, self.dp_chunk_bytes)
            windows, last = [], []
            for k in range(len(exchange.rounds)):
                mine = self._pack(file, exchange.own(k)) or [[]]  # a rank with nothing to read still joins the round
                windows += mine
                last += [False] * (len(mine) - 1) + [True]
            if windows:
                self._ensure_lbuf()
            step.value = exchange.signature()
        require_same(step.values, f"file, ranges or devices to read from {path}")
        with dp.step(f"reading {path}"):
            try:
                if windows:
                    self._fill_windows(windows, lambda i: exchange.run() if last[i] else None)
                exchange.synchronize()
            except BaseException:
                exchange.drain()
                raise

    def _fill_windows(self, windows, copied=None):
        """``copied(i)`` is called once the copies of window ``i`` are done, or queued for an accelerator."""
        self._ensure_lbuf()
        bufs, nps, count = self.lbuf, self.lnp, self.lcount

        used_streams = {}  # every stream a device copy was queued on

        def copy(w, place, slot):
            """Host copies complete here, one at a time: each is already spread over torch's intra-op threads, and
            concurrent copies were slower on an H200 node. Returns events for the asynchronous device copies."""
            streams = {}
            for k, (_, _, n, dst, a) in enumerate(w):
                src = bufs[slot][place[k]:place[k] + n]
                if dst.device.type == "cpu":
                    dst[a:a + n].copy_(src)
                else:
                    s = get_accelerator().current_stream(dst.device.index)
                    streams[dst.device] = used_streams[dst.device] = s
                    dst[a:a + n].copy_(src, non_blocking=True)
            return [s.record_event() for s in streams.values()]

        def release(events):
            for event in events or ():
                event.synchronize()

        reads = [None] * count  # (place, number of reads) of the window whose reads are queued in each slot
        pending = [None] * count  # the copies that still read each slot's buffer

        def ensure(nbytes):
            if nbytes > self.lwin:
                raise RuntimeError(f"internal error: a window needs {nbytes} bytes, more than its {self.lwin}")

        def request(i):  # queue the reads of window i into its slot, once the copies from that slot are done
            slot = i % count
            release(pending[slot])
            pending[slot] = None
            jobs = [(k, path, off, n) for k, (path, off, n, _, _) in enumerate(windows[i])]
            reads[slot] = self._submit(self.handles[slot], lambda: bufs[slot], lambda: nps[slot], ensure, jobs)

        try:
            queued = 0
            for i, w in enumerate(windows):
                while queued < min(i + count, len(windows)):  # with two windows, also the reads of window i + 1
                    request(queued)
                    queued += 1
                slot = i % count
                (place, submitted), reads[slot] = reads[slot], None
                if submitted:
                    t = time.monotonic()
                    _wait(self.handles[slot], submitted)
                    self.stat["read"] += time.monotonic() - t
                self.stat["bytes"] += sum(n for _, _, n, _, _ in w)
                pending[slot] = copy(w, place, slot)
                if copied is not None:
                    copied(i)
            for slot in range(count):
                release(pending[slot])
                pending[slot] = None
        except BaseException:
            for slot, r in enumerate(reads):  # reads already queued write into a buffer: let them finish
                if r is not None and r[1]:
                    try:
                        self.handles[slot].wait()
                    except Exception:
                        pass
            for p in pending:  # copies already queued read the buffers and write the destinations
                try:
                    release(p)
                except Exception:
                    pass
            for s in used_streams.values():  # including those of a window that raised before its events were recorded
                try:
                    s.synchronize()
                except Exception:
                    pass
            raise

    # -- source for FastFileWriter.save ----------------------------------------------------------------------------------

    def mapped_source(self, src_path):
        """A ``source`` for ``FastFileWriter.save``: tensor records whose storage is a mapping of ``src_path`` are read
        from the file."""
        return _MappedSource(self, src_path)


class _MappedSource:
    """``bind(plan)``, then ``request(pieces)`` for a window (starts its reads) and ``collect(token)`` (waits for them),
    one window ahead: successive requests alternate between two buffers."""

    def __init__(self, reader, src_path):
        self.reader, self.src_path, self.slot = reader, src_path, 0
        self.src_bytes = 0

    def bind(self, plan):
        fmap = FileMap(self.src_path)
        self.src = {}
        for r in plan.records:
            if r.size:
                off = fmap.offset(r.storage.data_ptr(), r.size)
                if off is not None:
                    self.src[id(r)] = off
                    self.src_bytes += r.size

    def request(self, pieces):
        jobs = [(k, self.src_path, self.src[id(r)] + a, b - a) for k, (r, a, b) in enumerate(pieces)
                if id(r) in self.src]
        if not jobs:
            return pieces, {}, 0, False
        slot, self.slot = self.slot, self.slot ^ 1
        rd = self.reader
        place, submitted = rd._submit(rd.handles[slot], lambda: rd.sbuf[slot], lambda: rd.snp[slot],
                                      lambda m: rd._ensure_sbuf(slot, m), jobs)
        return pieces, place, slot, submitted

    def collect(self, token):
        """One array per requested piece: its bytes read from the file, or None for a piece to take from memory."""
        pieces, place, slot, submitted = token
        rd = self.reader
        if submitted:
            t = time.monotonic()
            _wait(rd.handles[slot], submitted)
            rd.stat["read"] += time.monotonic() - t
        out = [None] * len(pieces)
        for k, pos in place.items():
            _, a, b = pieces[k]
            out[k] = rd.snp[slot][pos:pos + b - a]
        return out
