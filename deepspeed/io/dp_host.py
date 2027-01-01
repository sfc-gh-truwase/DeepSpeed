# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Host memory that the ranks of a node share while they load a file together (``FastFileReader`` with a ``dp_group``).

Each rank reads its share of the file into a memory file (``memfd_create``) of its own, and the others open it as
``/proc/<pid>/fd/<fd>``. The bytes then reach the storages of a rank by a copy from the memory files (``copy``), or the
memory files are mapped where the storages are (``map_into``).

Why memory files: they have no name, so the kernel frees them when the last rank closes or unmaps them, however the ranks
end, and they are not subject to the size of ``/dev/shm`` (64 MiB in many containers, where writing past it kills the
process with SIGBUS). Why one per rank: the page faults of one file take turns at its page index, so that 8 ranks faulted in
one shared file 5 times slower than a file each."""

import ctypes
import functools
import mmap
import os
import socket
from concurrent.futures import ThreadPoolExecutor

import torch

BLOCK = 4096
HUGE_PAGE = 2 << 20
GAP = 1 << 20  # ranges of the file this close together are read as one
READ_BYTES = 64 << 20  # the size of a read
COPY_BYTES = 16 << 20  # what a thread copies at a time
POPULATE_BYTES = 64 << 20  # what a thread maps at a time
MAX_COPY_THREADS = 16
_MFD_CLOEXEC = 1
_MAP_FIXED = 0x10
_MAP_NORESERVE = 0x4000
_MAP_FAILED = ctypes.c_void_p(-1).value
_MADV_POPULATE_READ = 22  # Linux 5.14; not in the mmap module of Python 3.12


@functools.lru_cache(maxsize=None)
def _libc():
    """``os.memfd_create`` is missing in a Python built for an old glibc, and ``mmap`` cannot map at an address."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.memfd_create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return libc


def _os_error(what):
    code = ctypes.get_errno()
    return OSError(code, f"{what}: {os.strerror(code)}")


def _round_up(n, unit):
    return -(-n // unit) * unit


def node_id():
    """The same on all processes of one machine (in one container), and on no others."""
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot = f.read().strip()
    except OSError:
        boot = ""
    return socket.gethostname(), boot


def copy_threads(ranks):
    """A share of the CPUs of this process, which the ranks of the node usually have in common."""
    return max(1, min(MAX_COPY_THREADS, len(os.sched_getaffinity(0)) // ranks))


def spans_of(ranges):
    """The pages of the file that hold ``ranges`` (``[(offset, nbytes)]``), as ``[[start, end]]`` in order; ranges that are
    close together share one."""
    spans = []
    for offset, nbytes in sorted(ranges):
        start, end = offset // BLOCK * BLOCK, _round_up(offset + nbytes, BLOCK)
        if spans and start <= spans[-1][1] + GAP:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return spans


def split(spans, size):
    """``size + 1`` offsets of the file that cut ``spans`` into parts of nearly equal size, on multiples of 2 MiB if the
    parts are large, so that huge pages can back them, else of 4 KiB."""
    total = sum(end - start for start, end in spans)
    unit = HUGE_PAGE if total // size >= 8 * HUGE_PAGE else BLOCK
    bounds, before = [spans[0][0] // unit * unit], 0
    parts = iter(spans)
    start, end = next(parts)
    for rank in range(1, size):
        target = total * rank // size
        while target > before + end - start:
            before += end - start
            start, end = next(parts)
        bounds.append(max(bounds[-1], (start + target - before) // unit * unit))
    return bounds + [spans[-1][1]]


def populate(address, nbytes, threads):
    """Maps the pages of ``[address, address + nbytes)`` for reading. Not for writing, which would copy the pages of a
    copy-on-write mapping, as ``MAP_POPULATE`` does."""
    start = address // BLOCK * BLOCK
    end = address + nbytes
    jobs = [(a, min(POPULATE_BYTES, end - a)) for a in range(start, end, POPULATE_BYTES)]

    def run(job):
        if _libc().madvise(job[0], job[1], _MADV_POPULATE_READ):
            raise _os_error("madvise(MADV_POPULATE_READ)")

    if threads > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(min(threads, len(jobs))) as pool:
            list(pool.map(run, jobs))
    else:
        for job in jobs:
            run(job)


def memory_file(name):
    """The descriptor of a new file in memory, which is freed when no process has it open or mapped."""
    fd = _libc().memfd_create(name.encode(), _MFD_CLOEXEC)
    if fd < 0:
        raise _os_error("memfd_create")
    return fd


class HostImage:
    """The addresses for the bytes of a file of ``size`` bytes, at which ``SharedBytes.map_into`` later puts the bytes. Until
    then they read as zeros. The memory is unmapped when the last storage is gone."""

    def __init__(self, size):
        nbytes = _round_up(size, BLOCK) + HUGE_PAGE
        self.mapping = mmap.mmap(-1,
                                 nbytes,
                                 flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | _MAP_NORESERVE,
                                 prot=mmap.PROT_READ | mmap.PROT_WRITE)
        address = torch.frombuffer(self.mapping, dtype=torch.uint8).data_ptr()
        self.head = -address % HUGE_PAGE  # addresses are congruent to file offsets modulo a huge page
        self.address = address + self.head

    def storage(self, offset, nbytes):
        return torch.frombuffer(self.mapping, dtype=torch.uint8, count=nbytes,
                                offset=self.head + offset).untyped_storage()


class SharedBytes:
    """The bytes of the file from ``bounds[0]`` to ``bounds[-1]``, of which rank r reads those from ``bounds[r]`` to
    ``bounds[r + 1]`` into its memory file. ``slack``: what a read may write past the end of that."""

    def __init__(self, bounds, rank, slack):
        self.bounds, self.rank = bounds, rank
        self.fds = [None] * (len(bounds) - 1)
        self.whole = None  # this rank's memory file, while it is read into
        fd = self.fds[rank] = memory_file("deepspeed-dp-load")
        start, end = bounds[rank], bounds[rank + 1]
        try:
            if start < end:
                nbytes = _round_up(end - start, slack) + slack
                os.ftruncate(fd, nbytes)
                mapping = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                if hasattr(mmap,
                           "MADV_HUGEPAGE"):  # a hint, for /sys/kernel/mm/transparent_hugepage/shmem_enabled=advise
                    try:
                        mapping.madvise(mmap.MADV_HUGEPAGE)
                    except OSError:
                        pass
                self.whole = torch.frombuffer(mapping, dtype=torch.uint8)
        except BaseException:
            self.close()
            raise

    def name(self):
        """What the other ranks need to open this rank's memory file."""
        stat = os.fstat(self.fds[self.rank])
        return os.getpid(), self.fds[self.rank], (stat.st_dev, stat.st_ino)

    def open(self, names):
        """Opens the memory files of the other ranks, for reading only."""
        for rank, (pid, fd, inode) in enumerate(names):
            if rank == self.rank:
                continue
            where = f"/proc/{pid}/fd/{fd}"
            try:
                self.fds[rank] = os.open(where, os.O_RDONLY | os.O_CLOEXEC)
                stat = os.fstat(self.fds[rank])
                found = (stat.st_dev, stat.st_ino) == inode
            except FileNotFoundError:
                found = False
            if not found:
                raise RuntimeError(f"{where} is not the memory of rank {rank} of dp_group: loads to the host need its "
                                   "ranks to see each other's processes, as in one container")

    def reads(self, spans, size, unit):
        """``[(file offset, nbytes, memory)]`` for ``FastFileReader._fill_direct``: this rank's part of ``spans``, in a
        file of ``size`` bytes. The memory is a multiple of ``unit`` bytes, which divides ``READ_BYTES``."""
        out, start, end = [], self.bounds[self.rank], self.bounds[self.rank + 1]
        for a, b in spans:
            a, b = max(a, start), min(b, end, size)
            for offset in range(a, b, READ_BYTES):
                nbytes = min(READ_BYTES, b - offset)
                out.append((offset, nbytes, self.whole.narrow(0, offset - start, _round_up(nbytes, unit))))
        return out

    def _pieces(self, offset, nbytes):
        """``(rank, offset in its memory file, nbytes, position)`` of the parts of a range of the file, for one copy each."""
        position = 0
        for rank, (start, end) in enumerate(zip(self.bounds, self.bounds[1:])):
            while position < nbytes and start <= offset + position < end:
                n = min(COPY_BYTES, nbytes - position, end - offset - position)
                yield rank, offset + position - start, n, position
                position += n

    def copy(self, items, threads):
        """Copies the bytes of ``items`` (``[(file offset, nbytes, storage)]``) to their storages. The kernel copies from the
        memory files (``preadv``), so nothing is mapped, and the threads fault in the storages as they write them."""
        jobs, job, size = [], [], 0
        for offset, nbytes, storage in items:
            # Not Tensor.numpy(), after which the storage cannot be resized
            dst = memoryview((ctypes.c_char * nbytes).from_address(storage.data_ptr())).cast("B")
            for rank, at, n, position in self._pieces(offset, nbytes):
                job.append((self.fds[rank], at, dst[position:position + n]))
                size += n
                if size >= COPY_BYTES:  # small storages share a job
                    jobs.append(job)
                    job, size = [], 0
        if job:
            jobs.append(job)

        def run(job):
            for fd, at, dst in job:
                done = 0
                while done < len(dst):
                    n = os.preadv(fd, [dst[done:]], at + done)
                    if n == 0:
                        raise RuntimeError("the memory of another rank ends early")
                    done += n

        if threads > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(min(threads, len(jobs))) as pool:
                list(pool.map(run, jobs))
        else:
            for job in jobs:
                run(job)

    def map_into(self, image, threads):
        """Maps the memory files at the addresses of the bytes in ``image``, copy-on-write: the ranks share the pages that
        they only read, and a page that a rank writes to becomes its own. The pages are mapped here, by ``threads``
        threads, so that the first access to the loaded tensors is not a page fault."""
        for fd, start, end in zip(self.fds, self.bounds, self.bounds[1:]):
            if start < end:
                address = image.address + start
                got = _libc().mmap(address, end - start, mmap.PROT_READ | mmap.PROT_WRITE,
                                   mmap.MAP_PRIVATE | _MAP_FIXED | _MAP_NORESERVE, fd, 0)
                if got == _MAP_FAILED:
                    raise _os_error("mmap of the shared memory")
        populate(image.address + self.bounds[0], self.bounds[-1] - self.bounds[0], threads)

    def close_others(self):
        for rank, fd in enumerate(self.fds):
            if rank != self.rank and fd is not None:
                self.fds[rank] = None
                os.close(fd)

    def close(self):
        """This rank's memory file last, when the others have closed it: freeing its pages then falls to this rank, and
        each rank frees its own at the same time."""
        self.close_others()
        self.whole = None
        fd, self.fds[self.rank] = self.fds[self.rank], None
        if fd is not None:
            os.close(fd)
