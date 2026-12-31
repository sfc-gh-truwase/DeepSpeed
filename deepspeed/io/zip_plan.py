# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Lay out ``torch.save(obj, stream)`` without its tensor data, so the data can be written by other means.

``torch.save`` spends most of its time in miniz's single-threaded CRC32 of each tensor record (about 2.4 GB/s) and copies
every tensor through a Python ``write``. Here the zip structure and the pickle come from ``torch.save`` under
``torch.serialization.skip_data()``, which writes every tensor record's header but leaves the data region a hole with
CRC 0. The caller then fills the holes window by window (``Plan.fill``), copying and checksumming the tensor bytes
itself, and ``Plan`` patches the three places that depend on a record's CRC: its data descriptor, its central-directory
entry and ``.data/serialization_id`` (which ``torch`` derives from the records' CRCs, with its own CRC in a descriptor and
a central-directory entry). The result is byte-identical to ``torch.save(obj, stream)``.

Nothing is guessed at run time: ``Plan`` raises ``ValueError`` if the zip is not laid out as expected, and
``plan_selfcheck`` serializes a small object both ways and compares the bytes, so callers can fall back to
``torch.save`` on a ``torch`` whose zip writer works differently.
"""

import bisect
import contextlib
import functools
import hashlib
import pickle
import re
import struct
import types
import zlib

import numpy as np
import torch
import torch.utils._pytree as pytree

from deepspeed.accelerator import get_accelerator

_M64 = (1 << 64) - 1
ID_RECORD = ".data/serialization_id"
PIECE_BYTES = 64 << 20  # default size of the pieces a tensor record is filled in, so a thread pool can share them out


class SeekSink:
    """Seekable file-like over a numpy uint8 buffer."""

    def __init__(self, buf):
        self.buf, self.pos, self.end = buf, 0, 0

    def write(self, data):
        m = len(data)
        if self.pos + m > len(self.buf):
            raise OverflowError("serialized object does not fit the output buffer")
        self.buf[self.pos:self.pos + m] = np.frombuffer(data, np.uint8)
        self.pos += m
        self.end = max(self.end, self.pos)
        return m

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.end + offset
        return self.pos

    def tell(self):
        return self.pos

    def flush(self):
        pass

    def seekable(self):
        return True


def hash_combine(seed, value):
    """``c10::hash_combine`` on a 64-bit ``size_t``."""
    return (seed ^ ((value + 0x9e3779b9 + ((seed << 6) & _M64) + (seed >> 2)) & _M64)) & _M64


_POLY = 0xedb88320


def _multmodp(a, b):
    """Product of two polynomials modulo the CRC-32 polynomial (zlib's ``multmodp``)."""
    m, p = 1 << 31, 0
    while True:
        if a & m:
            p ^= b
            if not a & (m - 1):
                break
        m >>= 1
        b = (b >> 1) ^ _POLY if b & 1 else b >> 1
    return p


def _x2n_table():
    p, table = 1 << 30, []
    for _ in range(32):
        table.append(p)
        p = _multmodp(p, p)
    return table


_X2N = _x2n_table()


@functools.lru_cache(maxsize=256)
def _x8nmodp(n):
    """x^(8n) modulo the CRC-32 polynomial (zlib's ``x2nmodp(n, 3)``)."""
    p, k = 1 << 31, 3
    while n:
        if n & 1:
            p = _multmodp(_X2N[k & 31], p)
        n >>= 1
        k += 1
    return p


def crc32_combine(crc1, crc2, len2):
    """CRC32 of ``A + B`` from the CRC32s of ``A`` and ``B`` and the length of ``B`` (zlib's ``crc32_combine``)."""
    return _multmodp(_x8nmodp(len2), crc1) ^ crc2


def _zip64_fields(extra, values):
    """Replace each 0xFFFFFFFF in ``values`` (usize, csize, local header offset) by its 8-byte value from the zip64
    extra field."""
    pos = 0
    while pos + 4 <= len(extra):
        field, size = struct.unpack_from("<HH", extra, pos)
        if field == 1:
            at, out = pos + 4, list(values)
            for i, v in enumerate(values):
                if v == 0xFFFFFFFF:
                    out[i] = struct.unpack_from("<Q", extra, at)[0]
                    at += 8
            return out
        pos += 4 + size
    return list(values)


def central_directory(buf, n):
    """Entries of the zip in ``buf[:n]`` in file order: ``(name, crc_offset, data_offset, size, descriptor_crc_offset)``.

    ``torch.save`` writes records in streaming mode (flag bit 3): the local header holds no CRC or sizes and a data
    descriptor (signature, CRC, sizes, 8-byte sizes for zip64 records) follows the data, so the layout comes from the
    central directory. An empty record is written whole (no descriptor, ``descriptor_crc_offset`` is None)."""
    e = n - 22
    if bytes(buf[e:e + 4]) != b"PK\x05\x06":
        raise ValueError("no end-of-central-directory record where expected")
    entries, cd_size, cd_off = struct.unpack("<HII", bytes(buf[e + 10:e + 20]))
    if 0xFFFF == entries or 0xFFFFFFFF in (cd_size, cd_off):
        loc = e - 20
        if bytes(buf[loc:loc + 4]) != b"PK\x06\x07":
            raise ValueError("no zip64 locator")
        z64 = struct.unpack("<Q", bytes(buf[loc + 8:loc + 16]))[0]
        if bytes(buf[z64:z64 + 4]) != b"PK\x06\x06":
            raise ValueError("no zip64 end-of-central-directory record")
        entries, cd_size, cd_off = struct.unpack("<QQQ", bytes(buf[z64 + 32:z64 + 56]))
    out, pos = [], cd_off
    for _ in range(entries):
        if bytes(buf[pos:pos + 4]) != b"PK\x01\x02":
            raise ValueError("bad central directory entry")
        flags, method, _t, _d, crc, csize, usize = struct.unpack("<HHHHIII", bytes(buf[pos + 8:pos + 28]))
        nlen, elen, clen = struct.unpack("<HHH", bytes(buf[pos + 28:pos + 34]))
        (lhoff, ) = struct.unpack("<I", bytes(buf[pos + 42:pos + 46]))
        name = bytes(buf[pos + 46:pos + 46 + nlen]).decode()
        extra = bytes(buf[pos + 46 + nlen:pos + 46 + nlen + elen])
        usize, csize, lhoff = _zip64_fields(extra, (usize, csize, lhoff))
        if method != 0 or csize != usize or not (flags & 8 or usize == 0):
            raise ValueError("zip record that is compressed or has no data descriptor")
        if bytes(buf[lhoff:lhoff + 4]) != b"PK\x03\x04":
            raise ValueError("bad local header")
        lnlen, lelen = struct.unpack("<HH", bytes(buf[lhoff + 26:lhoff + 30]))
        data = lhoff + 30 + lnlen + lelen
        desc = data + csize
        if flags & 8:
            if bytes(buf[desc:desc + 4]) != b"PK\x07\x08":
                raise ValueError("no data descriptor signature")
            desc_crc = desc + 4
        else:
            desc_crc = None
        out.append((name, pos + 16, data, csize, desc_crc))
        pos += 46 + nlen + elen + clen
    return out


def _put_crc(buf, offset, crc):
    buf[offset:offset + 4] = struct.pack("<I", crc)


# The location of an accelerator storage in a pickle: BINUNICODE (X and a 4-byte length) and the text
_DEVICE_TAG = re.compile(rb"X.\0\0\0(cuda|xpu|hpu|npu|mlu|mps|sdaa|supa):\d+", re.DOTALL)


def _get_crc(buf, offset):
    return struct.unpack("<I", bytes(buf[offset:offset + 4]))[0]


class _SparseSink:
    """Seekable file-like that keeps only the bytes written, as runs; what ``seek`` skips over stays a hole."""

    def __init__(self):
        self.starts, self.runs, self.pos, self.end = [], [], 0, 0

    def write(self, data):
        m = len(data)
        if not m:
            return 0
        last = self.starts[-1] + len(self.runs[-1]) if self.runs else 0
        if self.pos < last:
            raise ValueError("zip writer wrote over earlier bytes")
        if self.runs and self.pos == last:
            self.runs[-1] += data
        else:
            self.starts.append(self.pos)
            self.runs.append(bytearray(data))
        self.pos += m
        self.end = max(self.end, self.pos)
        return m

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.end + offset
        return self.pos

    def tell(self):
        return self.pos

    def flush(self):
        pass

    def seekable(self):
        return True

    def _overlaps(self, a, b):
        i = max(0, bisect.bisect_right(self.starts, a) - 1)
        while i < len(self.starts) and self.starts[i] < b:
            s, run = self.starts[i], self.runs[i]
            lo, hi = max(a, s), min(b, s + len(run))
            if lo < hi:
                yield lo, hi, run, s
            i += 1

    def __getitem__(self, key):
        out = bytearray(key.stop - key.start)
        for lo, hi, run, s in self._overlaps(key.start, key.stop):
            out[lo - key.start:hi - key.start] = run[lo - s:hi - s]
        return bytes(out)

    def __setitem__(self, key, value):
        value = bytes(value)
        for lo, hi, run, s in self._overlaps(key.start, key.stop):
            if lo != key.start or hi != key.stop:
                raise ValueError("patch spans a hole")
            run[lo - s:hi - s] = value
            return
        raise ValueError("patch lands in a hole")

    def copy_into(self, lo, hi, out):
        """Copy the written bytes in ``[lo, hi)`` to ``out[:hi - lo]``; holes are left as they are."""
        for a, b, run, s in self._overlaps(lo, hi):
            out[a - lo:b - lo] = np.frombuffer(run, np.uint8, b - a, a - s)


def _recording_pickle(found, pickled):
    """A ``pickle_module`` for ``torch.save`` that records which storage each persistent id ``('storage', type, key,
    ...)`` stands for, and calls ``pickled()`` once the pickle is made, before ``torch`` writes the tensor records.
    ``torch`` subclasses ``pickle_module.Pickler`` to install its ``persistent_id``; wrapping that subclass's method
    leaves the pickle itself as ``torch.save`` makes it."""

    class Pickler(pickle.Pickler):

        def dump(self, obj):
            super().dump(obj)
            pickled()

        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            inner = cls.persistent_id

            def persistent_id(self, obj):
                pid = inner(self, obj)
                if isinstance(pid, tuple) and len(pid) > 2 and pid[0] == "storage":
                    found.setdefault(pid[2],
                                     obj._untyped_storage if isinstance(obj, torch.storage.TypedStorage) else obj)
                return pid

            cls.persistent_id = persistent_id

    module = types.ModuleType("deepspeed_zip_plan_pickle")
    module.Pickler, module.Unpickler, module.load = Pickler, pickle.Unpickler, pickle.load
    return module


class Record:
    """One tensor record: its storage, where its data goes in the file, and the running CRC of what was written."""

    def __init__(self, name, storage, data, size, central_crc, desc_crc):
        self.name, self.storage, self.data, self.size = name, storage, data, size
        self.central_crc, self.desc_crc = central_crc, desc_crc
        self.crc, self.pos = 0, 0  # crc is that of the bytes [start, pos)
        self.start = 0  # not 0 only in a shared plan (None: nothing filled yet)

    def memory(self):
        """The storage's bytes: a uint8 numpy array (no copy) for a CPU storage, else a uint8 tensor on its device."""
        if self.size == 0:
            return np.empty(0, np.uint8)
        view = torch.empty(0, dtype=torch.uint8, device=self.storage.device).set_(self.storage, 0, (self.size, ),
                                                                                  (1, ))
        return view.numpy() if view.device.type == "cpu" else view


def _copy(dst, src):
    """``dst[:] = src`` for a numpy ``dst`` and a numpy or (possibly device) tensor ``src``."""
    if isinstance(src, torch.Tensor):
        torch.from_numpy(dst).copy_(src)
    else:
        dst[:] = src


FAST_CRC_MIN_BYTES = 4096  # below this, calling into the extension costs more than zlib saves
_FAST_CRC = []  # the aio module if its crc32 runs on this CPU, else None; set on first use


def _fast_crc():
    """The DeepNVMe extension if it has the PCLMULQDQ ``copy_crc32`` for this CPU, else None. The checksum of a save is
    its bottleneck: zlib.crc32 runs at 2 GiB/s per thread and the extension at 8, fused with the copy."""
    if not _FAST_CRC:
        module = None
        try:
            from deepspeed.ops.op_builder import AsyncIOBuilder
            loaded = AsyncIOBuilder().load(verbose=False)
            if loaded.has_fast_crc32():
                module = loaded
        except Exception:  # no libaio, no compiler, or an extension built before crc32 existed
            pass
        _FAST_CRC.append(module)
    return _FAST_CRC[0]


def _copy_crc32(dst, src, fast):
    """``_copy(dst, src)``, then ``zlib.crc32(dst)``, with ``fast`` (the result of ``_fast_crc()``) if it is not
    None."""
    if fast is None or len(dst) < FAST_CRC_MIN_BYTES:
        _copy(dst, src)
        return zlib.crc32(dst)
    if isinstance(src, np.ndarray) and src.dtype == np.uint8 and src.flags.c_contiguous:
        return fast.copy_crc32(torch.from_numpy(dst), torch.from_numpy(src), 0, True)
    _copy(dst, src)  # a device tensor: the copy is the device's, the checksum is ours
    return fast.crc32(torch.from_numpy(dst), 0)


class Plan:
    """``torch.save(obj, stream)`` laid out without its tensor data, for writing in windows of any size.

    The holes are filled window by window: ``pieces`` says which record bytes a window holds, ``fill`` copies and
    checksums them and adds the zip structure. Each record's CRC is complete once its last piece is filled, which is
    always before the window that holds its data descriptor, its central-directory entry or ``.data/serialization_id``,
    so every patch is in place when that window is filled. Windows must be filled in file order. Raises ``ValueError`` if
    the zip is not laid out as expected.

    Several ranks with the same ``obj`` can fill one contiguous share of the file each. No rank then sees all the bytes
    of a record that crosses from one share to the next, so it cannot know its CRC: each rank calls ``share`` before it
    fills, the ranks exchange their ``partial()`` CRCs after, and ``complete`` returns the bytes of a share that were
    filled before their CRCs were known."""

    def __init__(self, obj, piece=PIECE_BYTES):
        self.piece = piece
        found = {}
        sink = _SparseSink()
        # The data is skipped only once the pickle is made: a torch.save made while pickling (by an object's
        # __reduce__, say) puts its whole output, data included, in the pickle.
        with contextlib.ExitStack() as stack:
            skip_data = functools.partial(stack.enter_context, torch.serialization.skip_data())
            torch.save(obj, sink, pickle_module=_recording_pickle(found, skip_data))
        self.obj, self.storages, self.shared = obj, found, False
        self._lay_out(sink, central_directory(sink, sink.end))

    def _lay_out(self, sink, entries):
        found = self.storages
        self.entries = entries
        self.sink, self.n = sink, sink.end
        n = self.n
        self.records, self.id_rec = [], None
        for name, central_crc, data, size, desc_crc in entries:
            if name.endswith(ID_RECORD):
                self.id_rec = (name, central_crc, data, size, desc_crc)
            if "/data/" not in name:
                continue
            key = name.rsplit("/data/", 1)[1]
            storage = found.get(key)
            if storage is None or storage.nbytes() != size:
                raise ValueError(f"no storage of {size} bytes for record {name}")
            self.records.append(Record(name, storage, data, size, central_crc, desc_crc))
        self.records.sort(key=lambda r: r.data)
        self.starts = [r.data for r in self.records]
        self.names = [e[0] for e in entries]
        self.central = {e[0]: e[1] for e in entries}
        self.empty = {e[0] for e in entries if e[3] == 0}
        # every byte of the file is either written by torch or tensor data, so a reused window needs no clearing
        spans = sorted([(s, s + len(r)) for s, r in zip(sink.starts, sink.runs)] + [(r.data, r.data + r.size)
                                                                                    for r in self.records if r.size])
        pos = 0
        for a, b in spans:
            if a != pos:
                raise ValueError("zip has bytes that are neither written nor tensor data")
            pos = b
        if pos != n:
            raise ValueError("zip does not end where expected")
        if self.id_rec is not None and any(r.data > self.id_rec[2] for r in self.records):
            raise ValueError("tensor record after the serialization id")
        self.id_done = False
        for r in self.records:
            if r.size == 0:
                self._finish(r)

    def pieces(self, lo, hi):
        """``[(record, start, end)]``: the parts of tensor records in file bytes ``[lo, hi)``, at most ``piece`` bytes each."""
        out = []
        i = max(0, bisect.bisect_right(self.starts, lo) - 1)
        while i < len(self.records) and self.records[i].data < hi:
            r = self.records[i]
            a, b = max(lo, r.data) - r.data, min(hi, r.data + r.size) - r.data
            for x in range(a, b, self.piece):
                out.append((r, x, min(b, x + self.piece)))
            i += 1
        return out

    def _finish(self, r):
        if r.desc_crc is None:
            return
        _put_crc(self.sink, r.central_crc, r.crc)
        _put_crc(self.sink, r.desc_crc, r.crc)

    def _finish_id(self):
        name, central_crc, data, size, desc_crc = self.id_rec
        combined = 0
        for rec_name in self.names:
            if rec_name != name and rec_name not in self.empty:  # torch leaves empty records out of the hash
                combined = hash_combine(combined, _get_crc(self.sink, self.central[rec_name]))
        old = self.sink[data:data + size].decode()
        new = (old[:20] + str(combined).zfill(20)).encode()
        if len(new) != size:
            raise ValueError("unexpected serialization id")
        self.sink[data:data + size] = new
        crc = zlib.crc32(new)
        _put_crc(self.sink, central_crc, crc)
        _put_crc(self.sink, desc_crc, crc)
        self.id_done = True

    def fill(self, lo, hi, out, arrays, pool=None):
        """Fill the numpy uint8 buffer ``out[:hi - lo]`` with file bytes ``[lo, hi)``. ``arrays[i]`` holds the bytes of
        ``pieces(lo, hi)[i]``, as a numpy array or a tensor (of any device)."""
        pieces = self.pieces(lo, hi)
        if len(arrays) != len(pieces):
            raise ValueError("one array per piece expected")
        fast = _fast_crc()  # loaded here, before the pool threads would each load it

        def one(job):
            (r, a, b), src = job
            dst = out[r.data + a - lo:r.data + b - lo]
            return _copy_crc32(dst, src, fast)

        jobs = list(zip(pieces, arrays))
        if pool is not None and len(jobs) > 1:
            # Pool threads copy on the default stream, but the producer of a device tensor may still be running on the
            # stream the caller is in, as it is for the copies ``torch.save`` makes on the caller's thread.
            devices = {a.device for a in arrays if isinstance(a, torch.Tensor) and a.device.type != "cpu"}
            for device in devices:
                get_accelerator().current_stream(device.index).synchronize()
            crcs = list(pool.map(one, jobs))
        else:
            crcs = [one(j) for j in jobs]
        for (r, a, b), c in zip(pieces, crcs):
            if r.start is None:  # the share of this rank may start within the record
                r.start = r.pos = a
            if a != r.pos:
                raise ValueError("record pieces filled out of order")
            r.crc, r.pos = crc32_combine(r.crc, c, b - a), b
            if b == r.size and r.start == 0:
                self._finish(r)
        if not self.shared and self.id_rec is not None and not self.id_done and self.id_rec[2] < hi:
            if any(r.pos != r.size for r in self.records):
                raise ValueError("serialization id reached before every tensor record")
            self._finish_id()
        self.sink.copy_into(lo, hi, out)

    # -- one share of the file per rank ------------------------------------------------------------------------------

    def identity(self):
        """``(digest of the object, digest of the structure bytes)``. Plans of the same object on two ranks have the same
        first digest, although torch pickles the device of each storage (``cuda:0`` on one rank, ``cuda:1`` on the
        other): it ignores the indices of devices. If the second digests differ, all must ``adopt`` one structure."""
        same = hashlib.sha256(repr([(r.name, r.size) for r in self.records]).encode())
        for name, _, data, size, _ in self.entries:
            if name.endswith("/data.pkl"):
                same.update(_DEVICE_TAG.sub(rb"\1", self.sink[data:data + size]))
        exact = hashlib.sha256(repr(self.sink.starts).encode())
        for run in self.sink.runs:
            exact.update(run)
        return same.hexdigest(), exact.hexdigest()

    def views(self, record):
        """``[(name, start, end)]``: the tensors in the object that are views of the storage of ``record``, and the bytes
        of it that they span. Only those that dicts, lists and tuples lead to; if there are none, the record itself."""
        out = []
        for path, x in pytree.tree_flatten_with_path(self.obj)[0]:
            if not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.numel() == 0:
                continue
            if x.untyped_storage()._cdata == record.storage._cdata:
                start = x.storage_offset() * x.element_size()
                last = sum((n - 1) * stride for n, stride in zip(x.shape, x.stride()))
                out.append((pytree.keystr(path), start, start + (last + 1) * x.element_size()))
        return out or [(record.name, 0, record.size)]

    def structure(self):
        """Everything of the file but the tensor data, for ``adopt`` on the other ranks."""
        return self.sink.starts, self.sink.runs, self.sink.end, self.entries

    def adopt(self, structure):
        """Lays out this rank's storages as in the ``structure`` of another rank's plan of the same object."""
        sink = _SparseSink()
        sink.starts, sink.runs, sink.end, entries = structure
        self._lay_out(sink, entries)

    def share(self):
        """This rank will fill only one contiguous share of the file."""
        self.shared = True
        for r in self.records:
            r.start = None

    def partial(self):
        """``[(record index, start, end, crc)]``: the CRCs of the parts of records in the share that was filled."""
        return [(i, r.start, r.pos, r.crc) for i, r in enumerate(self.records) if r.start is not None]

    def complete(self, partials, lo, hi):
        """``[(file offset, bytes)]``: what to write over the filled share ``[lo, hi)``, given the ``partial()`` of every
        rank: the CRCs of the records that cross shares, and the end of the file, which depends on every CRC."""
        whole = {}
        for i, a, b, crc in sorted(part for partial in partials for part in partial):
            pos, total = whole.get(i, (0, 0))
            if a != pos:
                raise ValueError(f"the shares leave out or repeat bytes of {self.records[i].name}")
            whole[i] = b, crc32_combine(total, crc, b - a)
        patches = []
        for i, r in enumerate(self.records):
            if not r.size:
                continue
            pos, crc = whole.get(i, (0, 0))
            if pos != r.size:
                raise ValueError(f"the shares leave out bytes of {r.name}")
            if r.start != 0 or r.pos != r.size:  # else the descriptor was right when it was filled, if it was
                patches.append((r.desc_crc, r.desc_crc + 4))
            r.crc = crc
            self._finish(r)
        tail = min(self.central.values())
        if self.id_rec is not None:
            self._finish_id()
            tail = min(tail, self.id_rec[2])
        patches.append((tail, self.n))
        clipped = [(max(a, lo), min(b, hi)) for a, b in patches]
        return [(a, self.sink[a:b]) for a, b in clipped if a < b]


def plan_selfcheck():
    """True if ``Plan`` reproduces ``torch.save`` to a stream here: several dtypes, a view of a larger storage, two
    tensors sharing a storage, an empty tensor and plain Python values, filled in small uneven windows."""
    try:
        base = torch.arange(50000, dtype=torch.float32)
        obj = {
            "a": base[100:40000],
            "b": base,
            "c": torch.arange(777, dtype=torch.bfloat16),
            "d": torch.empty(0, dtype=torch.int64),
            "e": [1, "x", {
                "f": torch.ones(3, 5, dtype=torch.float16)
            }],
        }
        ref = np.zeros(1 << 20, np.uint8)
        sink = SeekSink(ref)
        torch.save(obj, sink)
        plan = Plan(obj)
        out = np.full(plan.n, 0xCD, np.uint8)
        window = 12345
        for lo in range(0, plan.n, window):
            hi = min(plan.n, lo + window)
            arrays = [r.memory()[a:b] for r, a, b in plan.pieces(lo, hi)]
            plan.fill(lo, hi, out[lo:hi], arrays)
        return plan.n == sink.end and bytes(out) == bytes(ref[:sink.end])
    except Exception:  # noqa: BLE001 - any failure means: use torch.save
        return False
