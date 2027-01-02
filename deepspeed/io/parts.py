# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A file in parts: what the fast writers leave when the ranks of a ``dp_group`` save a file together.

Each rank writes a part of its own, so that no two ranks write to one file, on a local or a shared file system. The name of
the checkpoint, ``<path>``, is that of a small text file, the manifest, which says how the bytes of the file that one writer
would have written (the *logical* file) are laid out over the parts. It is a first line with a magic and a version, and JSON:

- ``save_id``: 16 hexadecimal digits that the first rank draws for each save;
- ``size``: the bytes of the logical file;
- ``layout``: ``contiguous`` if the parts follow each other, or ``striped`` if the logical file is cut in stripes of
  ``stripe`` bytes that were dealt to the parts in turn;
- ``parts``: the ``name`` (in the directory of the manifest), ``size`` and ``crc32`` of each part, in the order of the ranks.

A part is named ``<path>.part-<rank>-of-<ranks>.<save_id>``. It ends in neither ``.pt`` nor ``.safetensors``, so that no
pattern for checkpoints matches it, and it does not look like the ``<path>-<writer>.<writers>`` of the other data parallel
writers of the checkpoint engine, which are complete files that can be loaded on their own. With the id of the save in the
name, a save never touches a part of another one, and a manifest cannot be read with the parts of another one.

A save becomes visible in one step, when the manifest is renamed to ``<path>``, after every part is complete and synced.
Until then ``<path>`` and the parts it names are those of the previous save. Afterwards the first rank removes every other
file of a save of ``<path>``: the parts of the previous one, and what saves that were killed have left, which nothing reads.
This assumes that no two saves to the same ``<path>`` run at once: one would remove the parts of the other.

Only the fast readers of ``deepspeed.io``, and the checkpoint engine with a ``FAST`` writer, read a file in parts. For anything
else, such as ``torch.load``, ``safetensors``, ``zero_to_fp32.py`` and ``ds_to_universal.py``, make it one ordinary file with
``merge_parts`` first."""

import bisect
import contextlib
import errno
import json
import os
import re
from dataclasses import asdict, dataclass

import numpy as np

from deepspeed.utils import logger

from .dp_verify import HOST_PIECE_BYTES, _crc32
from .zip_plan import _fast_crc, crc32_combine

MAGIC = b"deepspeed-checkpoint-parts "
VERSION = 1
TMP_SUFFIX = ".tmp"  # of a part or a manifest that is not complete
_PART_INFIX = ".part-"
_MERGE_BYTES = 64 << 20  # what ``merge_parts`` holds in memory


def crc32(data, crc=0, pool=None):
    """``zlib.crc32(data, crc)`` of a uint8 numpy array, by the threads of ``pool``."""
    fast = _fast_crc()  # loaded here, before the threads would each load it
    pieces = [data[start:start + HOST_PIECE_BYTES] for start in range(0, len(data), HOST_PIECE_BYTES)]
    for piece, value in zip(pieces, (map if pool is None else pool.map)(lambda piece: _crc32(fast, piece), pieces)):
        crc = crc32_combine(crc, value, len(piece))
    return crc


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    except OSError as e:
        if e.errno != errno.EINVAL:  # a file system that does not sync directories
            raise
    finally:
        os.close(fd)


@dataclass
class Part:
    name: str
    size: int
    crc32: int


@dataclass
class Manifest:
    save_id: str
    size: int
    stripe: int  # 0 if the parts are contiguous
    parts: list

    def to_bytes(self):
        fields = {"save_id": self.save_id, "size": self.size, "layout": "striped" if self.stripe else "contiguous"}
        if self.stripe:
            fields["stripe"] = self.stripe
        fields["parts"] = [asdict(part) for part in self.parts]
        return MAGIC + b"%d\n" % VERSION + json.dumps(fields, indent=1).encode() + b"\n"

    @classmethod
    def read(cls, path):
        """The manifest ``path``, or None if that is another file."""
        with open(path, "rb") as f:
            if f.read(len(MAGIC)) != MAGIC:
                return None
            version = f.readline().strip().decode()
            if version != str(VERSION):
                raise ValueError(f"{path} is a manifest of version {version}; this DeepSpeed reads version {VERSION}")
            fields = json.loads(f.read())
        return cls(save_id=fields["save_id"],
                   size=fields["size"],
                   stripe=fields.get("stripe", 0),
                   parts=[Part(**part) for part in fields["parts"]])


class LogicalFile:
    """The bytes that were saved as ``path``, wherever they are: in that file, or in the parts that it names, all of which
    are then known to be there with the right sizes. ``files`` is ``[(file name, size)]``."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self.manifest = Manifest.read(path)
        if self.manifest is None:
            self.size = os.path.getsize(path)
            self.files = [(self.path, self.size)]
            return
        directory = os.path.dirname(os.path.realpath(path))
        self.size = self.manifest.size
        self.files = [(os.path.join(directory, part.name), part.size) for part in self.manifest.parts]
        self._starts, start = [], 0
        for file, size in self.files:
            self._starts.append(start)
            start += size
            try:
                found = os.path.getsize(file)
            except FileNotFoundError as e:
                raise FileNotFoundError(e.errno, f"a part of the checkpoint {path} is missing", file) from e
            if found != size:
                raise RuntimeError(f"{file}, a part of the checkpoint {path}, has {found} bytes, not {size}")
        if start != self.size:
            raise RuntimeError(f"the parts of the checkpoint {path} have {start} bytes, not {self.size}")

    def identity(self):
        """The same on all ranks that are about to read the same file."""
        return self.size, self.manifest and self.manifest.save_id

    def extents(self, offset, nbytes):
        """``[(file name, offset in it, nbytes)]``: where the bytes ``[offset, offset + nbytes)`` are, in order."""
        if self.manifest is None:
            return [(self.path, offset, nbytes)]
        end = offset + nbytes
        if end > self.size:
            raise RuntimeError(f"{self.path} ends before byte {end}")
        out = []
        while offset < end:
            part, at, left = self._locate(offset)
            n = min(left, end - offset)
            out.append((self.files[part][0], at, n))
            offset += n
        return out

    def _locate(self, offset):
        """``(part, offset in it, bytes that follow there)``."""
        stripe = self.manifest.stripe
        if stripe:
            index, at = divmod(offset, stripe)
            turn, part = divmod(index, len(self.files))
            return part, turn * stripe + at, stripe - at
        part = bisect.bisect_right(self._starts, offset) - 1
        at = offset - self._starts[part]
        return part, at, self.files[part][1] - at

    @contextlib.contextmanager
    def opened(self):
        """A function ``read(offset, nbytes)`` that returns bytes, for the small parts of a file that are not tensors."""
        fds = {}

        def read(offset, nbytes):
            out = []
            for file, at, n in self.extents(offset, nbytes):
                if file not in fds:
                    fds[file] = os.open(file, os.O_RDONLY)
                out.append(os.pread(fds[file], n, at))
                if len(out[-1]) != n:
                    raise RuntimeError(f"{file} ends before byte {at + n}")
            return b"".join(out)

        try:
            yield read
        finally:
            for fd in fds.values():
                os.close(fd)


def _files_of_saves(name):
    """A pattern for the whole names of the files, besides the manifest, that saves of the checkpoint ``name`` make: parts,
    and parts and manifests that are not complete. It matches no file of a checkpoint with another name."""
    save_id, tmp = "[0-9a-f]{16}", re.escape(TMP_SUFFIX)
    return re.compile(
        rf"{re.escape(name)}({re.escape(_PART_INFIX)}\d{{5,}}-of-\d{{5,}}\.{save_id}({tmp})?|\.{save_id}{tmp})")


class PartsSave:
    """The files of one save of ``path`` by ``size`` ranks, of which this is ``rank``. Nothing here is collective:
    ``FastFileWriter`` calls each method once every rank has done what comes before it."""

    def __init__(self, path, rank, size, save_id):
        self.path, self.rank, self.save_id = path, rank, save_id
        self.names = [f"{path}{_PART_INFIX}{r:05d}-of-{size:05d}.{save_id}" for r in range(size)]
        self.part, self.tmp = self.names[rank], self.names[rank] + TMP_SUFFIX
        self.manifest_tmp = f"{path}.{save_id}{TMP_SUFFIX}"

    def publish(self):
        """Gives the part, which is complete and synced, its name."""
        os.rename(self.tmp, self.part)
        sync_directory(os.path.dirname(self.path))

    def commit(self, size, stripe, sizes_and_crcs):
        """Puts the manifest in place. The rename comes last: if this raises, the previous save is still there."""
        parts = [Part(os.path.basename(name), *values) for name, values in zip(self.names, sizes_and_crcs)]
        with open(self.manifest_tmp, "xb") as f:
            f.write(Manifest(self.save_id, size, stripe, parts).to_bytes())
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.manifest_tmp, self.path)

    def remove_old_parts(self):
        """Removes the files of all other saves of ``path``: the previous one, and those that were killed. Only after
        ``commit``: until then the previous save is the checkpoint."""
        directory, name = os.path.split(self.path)
        sync_directory(directory)  # first, or a crash could bring the old manifest back without its parts
        pattern, ours = _files_of_saves(name), {os.path.basename(part) for part in self.names}
        for file in os.listdir(directory):
            if file not in ours and pattern.fullmatch(file):
                try:
                    os.unlink(os.path.join(directory, file))
                except FileNotFoundError:
                    pass
                except OSError as e:  # the save is complete all the same
                    logger.warning(f"could not remove {file}, of an earlier save of {self.path}: {e}")

    def discard(self, keep_part=False):
        """Removes what this rank has written."""
        names = [self.tmp] if keep_part else [self.tmp, self.part]
        if self.rank == 0:
            names.append(self.manifest_tmp)
        for name in names:
            with contextlib.suppress(OSError):
                os.unlink(name)


def merge_parts(path, out):
    """Writes the checkpoint ``path``, which the ranks of a ``dp_group`` saved in parts, as the one ordinary file ``out``,
    the same that a single writer writes, for ``torch.load``, ``safetensors`` and other tools that cannot read parts.

    It needs no process group and 64 MiB of memory. ``out`` appears once it is complete and synced, and may be ``path``
    itself. The parts are left alone; if ``out`` is ``path``, nothing needs them any more. Raises ``ValueError`` if
    ``path`` is not a checkpoint in parts, and ``FileNotFoundError`` or ``RuntimeError`` if a part is missing or does not
    have the size or the CRC-32 that it was written with."""
    file = LogicalFile(path)
    if file.manifest is None:
        raise ValueError(f"{path} is not a checkpoint in parts")
    out = os.path.realpath(out)
    tmp, buffer = out + TMP_SUFFIX, np.empty(_MERGE_BYTES, np.uint8)
    with contextlib.ExitStack() as stack:
        files = {name: stack.enter_context(open(name, "rb", buffering=0)) for name, _ in file.files}
        crcs = dict.fromkeys(files, 0)
        target = stack.enter_context(open(tmp, "wb", buffering=0))
        try:
            for start in range(0, file.size, _MERGE_BYTES):
                for name, _, nbytes in file.extents(start, min(_MERGE_BYTES, file.size - start)):
                    _copy_next(files[name], target, buffer[:nbytes])
                    crcs[name] = crc32(buffer[:nbytes], crcs[name])  # the extents of a part are in its order
            for (name, _), part in zip(file.files, file.manifest.parts):
                if crcs[name] != part.crc32:
                    raise RuntimeError(
                        f"{name}, a part of the checkpoint {path}, is not as it was written: its CRC-32 "
                        f"is {crcs[name]:08x}, not {part.crc32:08x}")
            os.fsync(target.fileno())
            os.replace(tmp, out)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
    sync_directory(os.path.dirname(out))


def _copy_next(source, target, buffer):
    """Copies the next ``len(buffer)`` bytes of ``source``, and leaves them in ``buffer``."""
    view = memoryview(buffer)
    while view:
        n = source.readinto(view)
        if n == 0:
            raise RuntimeError(f"{source.name} ends early")
        view = view[n:]
    view = memoryview(buffer)
    while view:
        view = view[target.write(view):]
