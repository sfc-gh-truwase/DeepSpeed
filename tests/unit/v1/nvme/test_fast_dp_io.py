# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The ``dp_group`` of the fast writers and readers: the ranks of a group write the parts of a file, which together are the
file that one writer writes, and load a file together, in parts or not, with the same result on every rank as a load on
its own. On the CPU, with gloo."""
import contextlib
import gc
import os
import pathlib
import re
import resource
import socket
import subprocess
import sys
import textwrap
import time

import pytest
import torch
import torch.distributed as dist

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.io import (FastFileReader, FastFileWriter, FastFileWriterConfig, FastSafeReader, FastSafeWriter,
                          FastTorchReader, FastTorchWriter, merge_parts)
from deepspeed.io import dp_group as dp_module
from deepspeed.io import (dp_host, dp_verify, fast_file_reader, fast_file_writer, fast_safe_writer, fast_torch_writer,
                          parts, safetensors_format, zip_plan)
from deepspeed.io.constants import AIO_WRITE_BYTES_KEY, SLOW_WRITE_BYTES_KEY
from deepspeed.io.dp_group import DPExchange, DPGroupError, shares
from deepspeed.io.dp_host import SharedBytes, spans_of, split
from deepspeed.io.parts import LogicalFile, Manifest, PartsSave
from deepspeed.ops.op_builder import AsyncIOBuilder

from unit.common import DistributedTest

pytestmark = pytest.mark.sequential

MIB = 1 << 20
WINDOWS = dict(par=2, window_bytes=2 * MIB)  # several windows per share
READS = dict(par=2, window_bytes=2 * MIB, direct_par=2)


def _require_aio():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT is Linux-only")


def _bytes(n, seed):
    return torch.randint(0, 256, (n, ), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def _states():
    """Files smaller than one unit of a share, of sizes that are no multiple of anything, and of many units; with tensors
    that cross from one share to the next, and with many small ones."""
    many = {f"layer.{i}.weight": _bytes(4 * (1 + 997 * i % 9001), i).view(torch.float32) for i in range(400)}
    return {
        "tiny": {
            "a": _bytes(1001, 1),
            "empty": torch.empty(0, 3)
        },
        "no_tensor": {},
        "around_a_unit": {
            "a": _bytes(MIB + 13, 2)
        },
        "unaligned": {
            "a": _bytes(3 * MIB + 13, 3),
            "b": _bytes(4099 * 2, 4).view(torch.bfloat16),
            "c": _bytes(2 * MIB + 1, 5)
        },
        "many_small": many,
        "many_units": {
            "big": _bytes(37 * MIB + 4, 6).view(torch.float32),
            **many, "last": _bytes(5 * MIB + 7, 7)
        },
    }


def _save(face, obj, path, dp_group=None, **kwargs):
    with (FastTorchWriter if face == "torch" else FastSafeWriter)(dp_group=dp_group, **{**WINDOWS, **kwargs}) as w:
        w.save(obj, path)


def _reader(face, dp_group=None, **kwargs):
    return (FastTorchReader if face == "torch" else FastSafeReader)(dp_group=dp_group, **{**READS, **kwargs})


def _shared_path(tmpdir, name):
    """The same new path on every rank, whatever ``tmpdir`` is, removed by the first rank before the test."""
    path = [os.path.join(str(tmpdir), name)]
    dist.broadcast_object_list(path)
    if dist.get_rank() == 0:
        for p in pathlib.Path(path[0]).parent.glob(name + "*"):
            p.unlink()
    dist.barrier()
    return path[0]


def _reference(face, obj, path):
    """The file that the first rank writes on its own."""
    if dist.get_rank() == 0:
        _save(face, obj, path)
    dist.barrier()
    return pathlib.Path(path).read_bytes()


def _files(path):
    """The files of the checkpoint ``path``, and whatever else a save may have left next to it, by name."""
    path = pathlib.Path(path)
    return {
        p.name: p.read_bytes()
        for p in path.parent.glob(path.name + "*")
        if not p.name.startswith((path.name + ".one", path.name + ".merged"))
    }


def _settled(path):
    """``_files`` when no rank is changing them: every rank must call it."""
    dist.barrier()
    files = _files(path)
    dist.barrier()
    return files


def _merged(path):
    """What every rank gets when it makes the one file of the checkpoint ``path`` for itself: its name, and its bytes."""
    out = f"{path}.merged{dist.get_rank()}"
    merge_parts(path, out)
    return out, pathlib.Path(out).read_bytes()


def _assert_equal(got, want):
    assert list(got) == list(want)
    for name in want:
        assert got[name].dtype == want[name].dtype and got[name].shape == want[name].shape, name
        assert torch.equal(got[name].view(-1).view(torch.uint8), want[name].view(-1).view(torch.uint8)), name


def _check_save(face, obj, tmpdir, name="ckpt", **kwargs):
    """Saves ``obj`` with all ranks and returns the name of the checkpoint. The name of its one file is that of ``_merged``."""
    path = _shared_path(tmpdir, name)
    _save(face, obj, path, dist.group.WORLD, **kwargs)
    _, data = _merged(path)  # before any barrier: complete when save returns on any rank
    want = _reference(face, obj, path + ".one")
    assert len(data) == len(want)
    assert data == want
    names = [os.path.basename(file) for file, _ in LogicalFile(path).files]
    assert len(names) == dist.get_world_size() and sorted(_settled(path)) == sorted([name, *names])
    return path


def _check_load(face, obj, tmpdir, dp, one, slack=None, in_parts=False):
    """``dp`` and ``one`` are readers with and without the group. ``slack``: how much more than 1/N a rank may read."""
    path = _shared_path(tmpdir, "ckpt")
    if in_parts:
        _save(face, obj, path, dist.group.WORLD)
    else:
        _reference(face, obj, path)
    dp._reader.stat["bytes"] = one._reader.stat["bytes"] = 0
    got, want = dp.load(path), one.load(path)
    _assert_equal(got, want)
    _assert_equal({k: got[k] for k in obj}, obj)
    dp_bytes, one_bytes = dp._reader.stat["bytes"], one._reader.stat["bytes"]
    total = torch.tensor([dp_bytes])
    dist.all_reduce(total)
    assert total.item() == one_bytes  # every byte is read once
    assert dp_bytes <= one_bytes // dist.get_world_size() + (slack or dp._reader.dp_chunk_bytes)
    return got


def _raises_everywhere(call, own, own_rank=1):
    """``call`` raises ``own`` on ``own_rank``, and on the other ranks ``DPGroupError`` that names that rank."""
    if dist.get_rank() == own_rank:
        with pytest.raises(own):
            call()
    else:
        with pytest.raises(DPGroupError, match=f"rank {own_rank}: "):
            call()


def _fail(*args, **kwargs):
    raise OSError("injected")


def _shared_memory():
    """The memory files of loads that this process has open or mapped. The kernel frees one that no process has."""
    gc.collect()  # a caught exception can keep the frames of a load
    links = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            links.append(os.readlink(f"/proc/self/fd/{fd}"))
        except FileNotFoundError:  # that of the listing
            pass
    return [x for x in links + pathlib.Path("/proc/self/maps").read_text().splitlines() if "deepspeed-dp-load" in x]


class _GlooTest(DistributedTest):
    backend = "gloo"
    requires_cuda_env = False
    reuse_dist_env = True
    world_size = [2, 4]

    def __call__(self, request):
        with pytest.MonkeyPatch.context() as patch:
            if get_accelerator().device_name() == "cpu":  # its devices are the sockets, and there may be only one
                patch.setenv("LOCAL_SIZE", "4")
            super().__call__(request)


@pytest.mark.parametrize("face", ["torch", "safe"])
class TestDPSave(_GlooTest):

    @pytest.mark.parametrize("double_buffer", [True, False])
    def test_the_file_is_that_of_one_writer(self, face, double_buffer, tmpdir):
        _require_aio()
        for name, obj in _states().items():
            merged, _ = _merged(_check_save(face, obj, tmpdir, name, double_buffer=double_buffer))
            if face == "torch":  # torch checks the CRC of the pickle; the bytes were compared above
                _assert_equal(torch.load(merged), obj)
            else:
                got = pytest.importorskip("safetensors.torch").load_file(merged)
                _assert_equal({k: got[k] for k in obj}, obj)

    def test_other_tools_do_not_take_the_manifest_for_a_checkpoint(self, face, tmpdir):
        _require_aio()
        path = _check_save(face, {"a": _bytes(5000, 1)}, tmpdir)
        load = torch.load if face == "torch" else pytest.importorskip("safetensors.torch").load_file
        with pytest.raises(Exception):  # of a type of their own
            load(path)

    def test_each_rank_copies_and_writes_only_its_share(self, face, tmpdir):
        _require_aio()
        writers, filled = [], []

        class Recorder(FastFileWriter):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                writers.append(self)

        module = fast_torch_writer if face == "torch" else fast_safe_writer
        fill = module.Plan.fill

        def recording_fill(self, lo, hi, *args, **kwargs):
            filled.append(hi - lo)
            return fill(self, lo, hi, *args, **kwargs)

        obj = _states()["many_units"]
        path = _shared_path(tmpdir, "ckpt")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module, "FastFileWriter", Recorder)
            patch.setattr(module.Plan, "fill", recording_fill)
            _save(face, obj, path, dist.group.WORLD)
        size, ranks = LogicalFile(path).size, dist.get_world_size()
        stats = writers[0]._stats
        written = stats[AIO_WRITE_BYTES_KEY] + stats[SLOW_WRITE_BYTES_KEY]
        assert written == sum(filled)
        assert abs(written - size / ranks) <= MIB
        total = torch.tensor([written])
        dist.all_reduce(total)
        assert total.item() == size

    def test_an_existing_longer_file_is_replaced(self, face, tmpdir):
        _require_aio()
        path = _check_save(face, _states()["many_small"], tmpdir)
        small = {"a": _bytes(5000, 1)}
        old = set(_settled(path)) - {"ckpt"}
        _save(face, small, path, dist.group.WORLD)
        assert _merged(path)[1] == _reference(face, small, path + ".one")
        new = set(_settled(path)) - {"ckpt"}
        assert len(old) == len(new) == dist.get_world_size() and not old & new

    def _manifest_comes_last(self, face, tmpdir, publish):
        """Whether every part is complete and has its name, and the old save is still there, when the first rank puts the
        manifest in place. ``publish`` is what the ranks do to name their parts."""
        path = _check_save(face, {"old": _bytes(3 * MIB, 1)}, tmpdir)
        old, replace, seen = _settled(path), os.replace, []

        def check_and_replace(source, target):
            now = _files(path)
            whole = all(len(now.get(part.name, b"")) == part.size for part in Manifest.read(source).parts)
            seen.append(whole and old.items() <= now.items())
            replace(source, target)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "replace", check_and_replace)
            patch.setattr(PartsSave, "publish", publish)
            _save(face, _states()["unaligned"], path, dist.group.WORLD)
        dist.broadcast_object_list(seen := seen or [None])
        return seen == [True]

    def test_the_manifest_comes_last(self, face, tmpdir):
        """The negative control is a rank that says that its part is there when it is not."""
        _require_aio()
        publish, last = PartsSave.publish, dist.get_world_size() - 1

        def slowly(self):
            time.sleep(0.5 * self.rank)
            publish(self)

        assert self._manifest_comes_last(face, tmpdir, slowly)
        assert not self._manifest_comes_last(face, tmpdir, lambda self: self.rank == last or publish(self))

    def test_an_error_on_one_rank_raises_on_all_and_leaves_the_old_file(self, face, tmpdir):
        _require_aio()
        obj, rank = _states()["unaligned"], dist.get_rank()
        path = _check_save(face, {"old": _bytes(100, 1)}, tmpdir)
        old = _settled(path)
        module = fast_torch_writer if face == "torch" else fast_safe_writer
        for owner, name, failing in [(module, "_piece_bytes", 1), (FastFileWriter, "_construct", 1),
                                     (FastFileWriter, "_write_windows", 1), (module.Plan, "complete", 1),
                                     (os, "fsync", 1), (os, "rename", 1), (parts, "sync_directory", 1),
                                     (Manifest, "to_bytes", 0), (os, "replace", 0)]:
            with pytest.MonkeyPatch.context() as patch:
                if rank == failing:
                    patch.setattr(owner, name, _fail)
                _raises_everywhere(lambda: _save(face, obj, path, dist.group.WORLD), OSError, failing)
            assert _settled(path) == old, name
        _check_save(face, obj, tmpdir)  # the group still works

    def test_a_failed_save_needs_names_of_its_own(self, face, tmpdir):
        """Negative control of the test above: if two saves used the same names, the failed one would take the parts of
        the other with it."""
        _require_aio()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(fast_file_writer.secrets, "token_hex", lambda n: "0" * 2 * n)
            path = _check_save(face, {"old": _bytes(100, 1)}, tmpdir)
            old = _settled(path)
            if dist.get_rank() == 0:
                patch.setattr(os, "replace", _fail)
            _raises_everywhere(lambda: _save(face, _states()["unaligned"], path, dist.group.WORLD), OSError, 0)
        assert _settled(path) != old

    def _leftovers_and_others(self, face, tmpdir):
        """Saves over a checkpoint next to what killed saves of it have left, and files that are not of its saves. Returns
        which of the two are still there afterwards."""
        path, first = _check_save(face, {"old": _bytes(3 * MIB, 1)}, tmpdir), dist.get_rank() == 0
        part, tmp, save_id = ".part-00001-of-00008.", ".tmp", "0123456789abcdef"
        obj = _states()["unaligned"]
        leftovers = [part + save_id, part + save_id + tmp, f".part-123456-of-123457.{save_id}", f".{save_id}{tmp}"]
        others = [
            "2" + part + save_id, "2" + part + save_id + tmp, f"2.{save_id}{tmp}", ".pt" + part + save_id,
            f".pt.{save_id}{tmp}", part + save_id + ".bak", part + "notes", tmp, "-0.1"
        ]
        names = {
            kind: ["ckpt" + name for name in of_kind]
            for kind, of_kind in (("left", leftovers), ("other", others))
        }
        names["other"] += ["a_ckpt" + part + save_id, "a_ckpt." + save_id + tmp]
        if first:
            for name in names["left"] + names["other"]:
                pathlib.Path(path).with_name(name).write_bytes(b"x")
        before = _settled(path)
        with pytest.MonkeyPatch.context() as patch:
            if first:
                patch.setattr(os, "replace", _fail)
            _raises_everywhere(lambda: _save(face, obj, path, dist.group.WORLD), OSError, 0)
        assert _settled(path) == before  # a save that fails removes nothing but its own files
        listdir = os.listdir
        with pytest.MonkeyPatch.context() as patch:
            if first:  # a file that is gone by the time it is removed is not worth a warning
                patch.setattr(os, "listdir", lambda *a: [*listdir(*a), "ckpt" + part + "f" * 16])
                patch.setattr(parts.logger, "warning", lambda message, *a: "could not remove" in message and _fail())
            _save(face, obj, path, dist.group.WORLD)
        with _reader(face) as reader:
            got = reader.load(path)
        _assert_equal({k: got[k] for k in obj}, obj)
        dist.barrier()
        there = set(listdir(os.path.dirname(path)))
        dist.barrier()
        return there & set(names["left"]), there & set(names["other"]), set(names["left"]), set(names["other"])

    def test_a_save_removes_what_killed_saves_left_and_nothing_else(self, face, tmpdir):
        """The negative controls are a save that removes nothing, and one that goes by the start of the names."""
        _require_aio()
        left, others, _, all_others = self._leftovers_and_others(face, tmpdir)
        assert not left and others == all_others
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parts, "_files_of_saves", lambda name: re.compile("(?!)"))
            left, others, all_left, _ = self._leftovers_and_others(face, tmpdir)
            assert left == all_left and others == all_others
            patch.setattr(parts, "_files_of_saves", lambda name: re.compile(re.escape(name) + r".*(\.part-.*|\.tmp)"))
            left, others, _, _ = self._leftovers_and_others(face, tmpdir)
            assert not left and others < all_others

    def test_ranks_that_do_not_share_the_directory_raise(self, face, tmpdir):
        _require_aio()
        path, exists = _shared_path(tmpdir, "ckpt"), os.path.exists
        with pytest.MonkeyPatch.context() as patch:
            if dist.get_rank() == 1:  # which has a directory of the same name on another disk
                patch.setattr(os.path, "exists", lambda p: exists(p) and ".part-00000" not in str(p))
            _raises_everywhere(lambda: _save(face, {"a": _bytes(5000, 1)}, path, dist.group.WORLD), RuntimeError)
        assert not _settled(path)

    def test_a_copy_of_the_manifest_does_not_own_the_parts(self, face, tmpdir):
        """A save over the copy leaves the parts to the original."""
        _require_aio()
        obj = {"a": _bytes(3 * MIB, 1)}
        path, copy = _check_save(face, obj, tmpdir), _shared_path(tmpdir, "copy")
        if dist.get_rank() == 0:
            pathlib.Path(copy).write_bytes(pathlib.Path(path).read_bytes())
        dist.barrier()
        with _reader(face) as reader:
            _assert_equal(reader.load(copy), obj)
            dist.barrier()
            _save(face, {"b": _bytes(5000, 2)}, copy, dist.group.WORLD)
            _assert_equal(reader.load(path), obj)

    def test_ranks_that_save_different_things_raise(self, face, tmpdir):
        _require_aio()
        path, rank = _shared_path(tmpdir, "ckpt"), dist.get_rank()
        a, b = _bytes(5000, 1), _bytes(5000, 2)
        for obj in ({f"name{rank}": a}, {"a": _bytes(5000 + rank, 1)}, {"a": a} if rank else {"a": a, "b": b}):
            with pytest.raises(DPGroupError, match="do not have the same object"):
                _save(face, obj, path, dist.group.WORLD)
            assert not _settled(path)
        with pytest.raises(DPGroupError, match="do not have the same file_path"):
            _save(face, {"a": a}, path + str(rank), dist.group.WORLD)

    @pytest.mark.parametrize("broken", ["share", "patch"])
    def test_negative_control(self, face, broken, tmpdir):
        """The comparison with the file of one writer fails if a rank does not write its share, or if the ranks leave out
        what depends on each other's CRCs."""
        _require_aio()
        if broken == "patch" and face == "safe":
            pytest.skip("nothing in a safetensors file depends on the tensors' bytes")
        write_windows = FastFileWriter._write_windows
        with pytest.MonkeyPatch.context() as patch:
            if broken == "patch":
                patch.setattr(zip_plan.Plan, "complete", lambda self, partials, lo, hi: [])
            elif dist.get_rank() == 0:

                def skip(self, plan, source, lo, hi):
                    write_windows(self, plan, source, lo, hi)
                    with open(self._path, "r+b") as f:
                        f.write(bytes(hi - lo))

                patch.setattr(FastFileWriter, "_write_windows", skip)
            with pytest.raises(AssertionError if broken == "patch" else RuntimeError):  # the latter for the CRC
                _check_save(face, _states()["many_units"], tmpdir)


@pytest.fixture(params=["host", "device"])
def digest(request):
    return request.param


@contextlib.contextmanager
def _digested_on(where):
    """With "device", the tensors, which are on the CPU, are digested the way those on an accelerator are."""
    with pytest.MonkeyPatch.context() as patch:
        if where == "device":
            for module in (zip_plan, safetensors_format):
                memory = module.Record.memory
                patch.setattr(module.Record, "memory", lambda self, memory=memory: torch.from_numpy(memory(self)))
        yield patch


@pytest.mark.parametrize("face", ["torch", "safe"])
class TestDPVerify(_GlooTest):
    """``dp_verify``: ranks whose tensors do not have the same values do not save."""

    def _check_drift(self, face, tmpdir):
        """One byte differs on the last rank, in a tensor that the first rank writes."""
        rank, last = dist.get_rank(), dist.get_world_size() - 1
        obj = {name: _bytes(2 * MIB, i) for i, name in enumerate("abcd")}
        drifted = {name: t.clone() for name, t in obj.items()}
        if rank == last:
            drifted["a"][MIB // 3] ^= 1
        path = _shared_path(tmpdir, "ckpt")
        for old in (None, _reference(face, {"old": _bytes(100, 1)}, path + ".one")):
            if old is not None and rank == 0:
                pathlib.Path(path).write_bytes(old)
            dist.barrier()
            with pytest.raises(DPGroupError, match=rf"\ba\b.* is different on rank {last} than on rank 0"):
                _save(face, drifted, path, dist.group.WORLD, dp_verify=True)
            assert _settled(path) == ({} if old is None else {"ckpt": old})
        _check_save(face, obj, tmpdir, dp_verify=True)  # the group still works

    def test_equal_replicas_write_the_file_of_one_writer(self, face, digest, tmpdir):
        _require_aio()
        with _digested_on(digest):
            for name, obj in _states().items():
                _check_save(face, obj, tmpdir, name, dp_verify=True)

    def test_a_value_that_differs_on_one_rank_raises_on_all(self, face, digest, tmpdir):
        _require_aio()
        with _digested_on(digest):
            self._check_drift(face, tmpdir)

    def test_negative_control(self, face, tmpdir):
        _require_aio()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(fast_file_writer, "require_same_tensors", lambda *args: None)
            with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
                self._check_drift(face, tmpdir)

    def test_an_error_on_one_rank_raises_on_all(self, face, tmpdir):
        _require_aio()
        path = _shared_path(tmpdir, "ckpt")
        with pytest.MonkeyPatch.context() as patch:
            if dist.get_rank() == 1:
                patch.setattr(dp_verify, "digests", _fail)
            _raises_everywhere(lambda: _save(face, {"a": _bytes(5000, 1)}, path, dist.group.WORLD, dp_verify=True),
                               OSError)
        assert not _settled(path)


class TestDPSaveTorch(_GlooTest):

    def test_verify_names_the_tensor_of_a_shared_storage(self, tmpdir):
        """The parameters of a model under ZeRO are views of one flat buffer."""
        _require_aio()
        path, flat = _shared_path(tmpdir, "ckpt"), _bytes(MIB, 1).view(torch.float32)
        flat[-1] = dist.get_rank()
        obj = {"module": {"l.weight": flat[:1000].view(10, 100), "l.bias": flat[1000:]}, "step": 7}
        with pytest.raises(DPGroupError, match=r"\['module'\]\['l.bias'\] is different"):
            _save("torch", obj, path, dist.group.WORLD, dp_verify=True)

    def test_the_devices_of_the_first_rank_are_saved(self, tmpdir):
        """The pickles of tensors on cuda:9, cuda:10, ... differ, also in length."""
        _require_aio()
        obj = _states()["unaligned"]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.serialization, "location_tag", lambda storage: f"cuda:{9 + dist.get_rank()}")
            path = _check_save("torch", obj, tmpdir)
        merged, data = _merged(path)
        assert b"cuda:9" in data
        _assert_equal(torch.load(merged, map_location="cpu"), obj)

    def test_shared_storages_and_python_values(self, tmpdir):
        _require_aio()
        base = _bytes(6 * MIB, 1)
        obj = {"base": base, "view": base[MIB:3 * MIB], "tied": base, "step": 7, "args": {"lr": [0.1, None, "x"]}}
        path = _check_save("torch", obj, tmpdir)
        with _reader("torch") as reader:
            for got in (torch.load(_merged(path)[0]), reader.load(path)):
                assert got["step"] == 7 and got["args"] == obj["args"] and torch.equal(got["view"], obj["view"])
                assert got["view"].untyped_storage().data_ptr() == got["base"].untyped_storage().data_ptr()


class TestDPStream(_GlooTest):
    """``FastFileWriter`` itself: ``write``, whose size is not known, and ``save``."""

    def _config(self, stripe, double_buffer=True):
        handle = AsyncIOBuilder().load(verbose=False).aio_handle(MIB, 8, False, False, 1)
        pinned = handle.new_cpu_locked_tensor(stripe * (2 if double_buffer else 1), torch.empty(0, dtype=torch.uint8))
        return FastFileWriterConfig(dnvme_handle=handle, pinned_tensor=pinned, double_buffer=double_buffer)

    @pytest.mark.parametrize("double_buffer", [True, False])
    def test_a_stream_is_written_as_by_one_writer(self, double_buffer, tmpdir):
        _require_aio()
        config, stripe = self._config(64 << 10, double_buffer), 64 << 10
        for n in (0, 1, 4096, stripe - 1, stripe, stripe + 1, 5 * stripe, 9 * stripe + 4097, 3 * MIB + 11):
            for chunk in (max(1, n), 50_001):
                data = _bytes(n, n).numpy().tobytes()
                path = _shared_path(tmpdir, "stream")
                writer = FastFileWriter(path, config, dp_group=dist.group.WORLD)
                for at in range(0, n, chunk):
                    assert writer.write(data[at:at + chunk]) == len(data[at:at + chunk])
                assert not os.path.exists(path)
                writer.close()
                assert _merged(path)[1] == data and len(_settled(path)) == 1 + dist.get_world_size()
                written = writer._stats[AIO_WRITE_BYTES_KEY] + writer._stats[SLOW_WRITE_BYTES_KEY]
                assert written <= (n // stripe // dist.get_world_size() + 1) * stripe

    def test_save_and_torch_save(self, tmpdir):
        _require_aio()
        config, obj = self._config(MIB), _states()["unaligned"]
        for save in (lambda w: w.save(obj), lambda w: torch.save(obj, w)):
            path = _shared_path(tmpdir, "save")
            for name, group in ((path, dist.group.WORLD), (path + ".one", None)):
                if group is not None or dist.get_rank() == 0:
                    writer = FastFileWriter(name, config, dp_group=group)
                    save(writer)
                    writer.close()
                dist.barrier()
            merged, data = _merged(path)
            assert data == pathlib.Path(path + ".one").read_bytes()
            _assert_equal(torch.load(merged), obj)
            with _reader("torch", dist.group.WORLD) as dp, _reader("torch") as one:
                _assert_equal(dp.load(path), obj)
                _assert_equal(one.load(path), obj)

    @pytest.mark.parametrize("direct_min_bytes", [0, 1])
    def test_any_range_of_a_stream_can_be_read(self, direct_min_bytes, tmpdir):
        """Within a stripe, and over several, which are in turn in the parts of all ranks: through the windows, and straight
        into the memory of the storages."""
        _require_aio()
        stripe, path = 64 << 10, _shared_path(tmpdir, "stream")
        data = _bytes(21 * stripe + 4321, 1)
        writer = FastFileWriter(path, self._config(stripe), dp_group=dist.group.WORLD)
        writer.write(data.numpy().tobytes())
        writer.close()
        ranges = [(0, len(data)), (0, 1), (stripe - 1, 2), (stripe, stripe), (3 * stripe + 5, 9 * stripe), (70_001, 300_007),
                  (21 * stripe + 1, 4320), (len(data), 0)]  # yapf: disable
        for group in (None, dist.group.WORLD):
            reader = FastFileReader(dp_group=group, direct_min_bytes=direct_min_bytes, **READS)
            batch = reader.batch(path)
            storages = [batch.add(off, n, "cpu") for off, n in ranges]
            batch.read()
            views = reader.read_ranges(path, ranges)
            for (off, n), storage, view in zip(ranges, storages, views):
                assert bytes(storage) == bytes(view) == data[off:off + n].numpy().tobytes(), (off, n)
            with pytest.raises(ValueError, match="not within"):
                reader.batch(path).add(len(data), 1, "cpu")
            reader.close()

    def test_the_legacy_format_is_rejected(self, tmpdir):
        """It names storages by their address, so the streams of the ranks differ."""
        _require_aio()
        path = _shared_path(tmpdir, "save")
        keep = [torch.empty(1000 + i) for i in range(50 * dist.get_rank())]  # so that the addresses do differ
        writer = FastFileWriter(path, self._config(MIB), dp_group=dist.group.WORLD)
        writer.save(_states()["unaligned"], use_zipfile=False)
        with pytest.raises(DPGroupError, match="do not have the same bytes"):
            writer.close()
        assert not _settled(path) and len(keep) == 50 * dist.get_rank()

    def test_a_failed_write_raises_on_every_rank_in_close(self, tmpdir):
        _require_aio()
        config, path = self._config(64 << 10), _shared_path(tmpdir, "stream")
        writer = FastFileWriter(path, config, dp_group=dist.group.WORLD)
        with pytest.MonkeyPatch.context() as patch:
            if dist.get_rank() == 1:
                patch.setattr(writer, "_submit_dp", _fail)
                with pytest.raises(OSError):
                    writer.write(bytes(MIB))
            else:
                writer.write(bytes(MIB))
            _raises_everywhere(writer.close, RuntimeError)
        assert not _settled(path)

    def test_streams_that_differ_raise(self, tmpdir):
        _require_aio()
        config, path = self._config(64 << 10), _shared_path(tmpdir, "stream")
        for data in (bytes(5000 + dist.get_rank()), bytes([dist.get_rank()]) * 5000):
            writer = FastFileWriter(path, config, dp_group=dist.group.WORLD)
            writer.write(data)
            with pytest.raises(DPGroupError, match="do not have the same bytes"):
                writer.close()
            assert not _settled(path)

    def test_large_writes_that_differ_raise_with_verify(self, tmpdir):
        _require_aio()
        config, path = self._config(64 << 10), _shared_path(tmpdir, "stream")
        writer = FastFileWriter(path, config, dp_group=dist.group.WORLD, dp_verify=True)
        writer.write(bytes(2 * MIB) + bytes([dist.get_rank()]))
        with pytest.raises(DPGroupError, match="do not have the same bytes"):
            writer.close()
        assert not _settled(path)


@contextlib.contextmanager
def _exchanged():
    """Loads to the host take the path of those to an accelerator, which the CPU has not."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FastFileReader, "_fill_host", lambda self, file, items, image: self._fill_exchange(file, items))
        patch.setattr(SharedBytes, "__init__", _fail)
        yield


@pytest.mark.parametrize("face", ["torch", "safe"])
class TestDPLoadExchange(_GlooTest):
    """The path of loads to an accelerator: the ranks send each other what they read."""

    def run(self, **kwargs):
        """Runs a test in a rank. A fixture would patch only the process that starts the ranks."""
        with _exchanged():
            super().run(**kwargs)

    @pytest.mark.parametrize("double_buffer", [True, False])
    @pytest.mark.parametrize("chunk", [100_003, 4 * MIB])
    @pytest.mark.parametrize("in_parts", [False, True])
    def test_every_rank_gets_what_it_loads_on_its_own(self, face, in_parts, chunk, double_buffer, tmpdir):
        """Chunks that are aligned to nothing and smaller than a window, and chunks of several windows; the big tensor of
        "many_units" is read directly without the group."""
        _require_aio()
        kwargs = dict(dp_chunk_bytes=chunk, double_buffer=double_buffer)
        with _reader(face, dist.group.WORLD, **kwargs) as dp, _reader(face, **kwargs) as one:
            for obj in _states().values():
                _check_load(face, obj, tmpdir, dp, one, in_parts=in_parts)

    def test_an_error_on_one_rank_raises_on_all(self, face, tmpdir):
        _require_aio()
        obj, path = _states()["many_units"], _shared_path(tmpdir, "ckpt")
        _reference(face, obj, path)
        with _reader(face, dist.group.WORLD, dp_chunk_bytes=MIB) as reader:
            submit, calls = reader._reader._submit, []

            def fail_later(*args):
                calls.append(1)
                if len(calls) == 4:
                    raise OSError("injected")
                return submit(*args)

            for owner, name, broken in [(FastFileReader, "batch", _fail), (DPExchange, "own", _fail),
                                        (reader._reader, "_submit", fail_later)]:
                with pytest.MonkeyPatch.context() as patch:
                    if dist.get_rank() == 1:
                        patch.setattr(owner, name, broken)
                    _raises_everywhere(lambda: reader.load(path), OSError)
            got = reader.load(path)  # the group and the reader still work
        _assert_equal({k: got[k] for k in obj}, obj)

    def test_ranks_that_load_different_files_raise(self, face, tmpdir):
        _require_aio()
        path = _shared_path(tmpdir, "ckpt")
        for rank in range(dist.get_world_size()):
            _reference(face, {"a": _bytes(5000 + 100 * rank, 1)}, path + str(rank))
        with _reader(face, dist.group.WORLD) as reader:
            with pytest.raises(DPGroupError, match="do not have the same file, ranges or devices"):
                reader.load(path + str(dist.get_rank()))

    @pytest.mark.parametrize("broken", ["exchange", "read"])
    def test_negative_control(self, face, broken, tmpdir):
        """The comparison with a load without the group fails if the ranks do not exchange what they read, or if one of
        them reads the wrong bytes."""
        _require_aio()
        with pytest.MonkeyPatch.context() as patch:
            if broken == "exchange":

                def keep_own(self, recv, send):
                    recv.zero_()
                    recv[self.rank * len(send):(self.rank + 1) * len(send)] = send

                patch.setattr(dp_module.DPGroup, "all_gather", keep_own)
            elif dist.get_rank() == 1:
                own = DPExchange.own
                patch.setattr(DPExchange, "own", lambda self, k: [(off - 1, *rest) for off, *rest in own(self, k)])
            with _reader(face, dist.group.WORLD) as dp, _reader(face) as one, pytest.raises(AssertionError):
                _check_load(face, _states()["many_units"], tmpdir, dp, one)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("face", ["torch", "safe"])
class TestDPLoadHost(_GlooTest):
    """Loads to the host: the ranks read into shared memory, and copy the bytes from there or map them (``shared``)."""

    @pytest.mark.parametrize("in_parts", [False, True])
    def test_every_rank_gets_what_it_loads_on_its_own(self, face, in_parts, shared, tmpdir):
        _require_aio()
        with _reader(face, dist.group.WORLD, dp_host_shared=shared) as dp, _reader(face) as one:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(dp_module.DPGroup, "all_gather", _fail)  # no collective carries the bytes
                for name, obj in _states().items():
                    slack = dp_host.HUGE_PAGE if name == "many_units" else MIB // 8
                    got = _check_load(face, obj, tmpdir, dp, one, slack, in_parts)
                    assert bool(_shared_memory()) == (shared and name != "no_tensor")
                    del got
                    assert not _shared_memory()

    def test_the_tensors_are_in_memory_when_load_returns(self, face, shared, tmpdir):
        """Reading all of them takes (nearly) no page faults: the cost of the load is not left for their first use."""
        _require_aio()
        obj, path = {"big": _bytes(64 * MIB, 8)}, _shared_path(tmpdir, "ckpt")
        _reference(face, obj, path)
        with _reader(face, dist.group.WORLD, dp_host_shared=shared) as reader:
            got = reader.load(path)["big"]
            torch.zeros(1 << 20, dtype=torch.uint8).max()  # the first call of a kernel faults in its code and threads
            before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
            got.max()
            faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before
        # Unmapped, it would be a fault per 16 pages or so (the kernel maps the pages around a fault of a file)
        pages = got.numel() // dp_host.BLOCK
        assert faults < pages // 100, f"{faults} page faults reading {pages} pages"

    def test_a_rank_can_write_to_its_tensors(self, face, shared, tmpdir):
        _require_aio()
        rank, obj, path = dist.get_rank(), _states()["many_units"], _shared_path(tmpdir, "ckpt")
        _reference(face, obj, path)
        with _reader(face, dist.group.WORLD, dp_host_shared=shared) as reader:
            got = reader.load(path)
            _assert_equal({k: got[k] for k in obj}, obj)
            for r in range(dist.get_world_size()):  # one after the other
                if r == rank:
                    got["last"].fill_(r)
                    got["big"][::1000] = r
                dist.barrier()
            again = reader.load(path)
        # Only now, so that a rank that fails does not leave the others in a collective
        want = obj["big"].clone()
        want[::1000] = rank
        assert (got["last"] == rank).all()
        assert torch.equal(got["big"].view(torch.uint8), want.view(torch.uint8))
        assert torch.equal(got["layer.0.weight"], obj["layer.0.weight"])
        _assert_equal({k: again[k] for k in obj}, obj)

    def test_resize(self, face, shared, tmpdir):
        """As without the group, unless the memory is shared."""
        _require_aio()
        path = _shared_path(tmpdir, "ckpt")
        _reference(face, {"a": _bytes(5000, 1)}, path)
        with _reader(face, dist.group.WORLD, dp_host_shared=shared) as reader:
            storage = reader.load(path)["a"].untyped_storage()
        if shared:
            with pytest.raises(RuntimeError, match="not resizable"):
                storage.resize_(10_000)
        else:
            storage.resize_(10_000)

    def test_an_error_on_one_rank_raises_on_all_and_leaves_no_memory(self, face, shared, tmpdir):
        _require_aio()
        obj, path = _states()["many_units"], _shared_path(tmpdir, "ckpt")
        _reference(face, obj, path)
        shm = set(os.listdir("/dev/shm"))
        with _reader(face, dist.group.WORLD, dp_host_shared=shared) as reader:
            wait = fast_file_reader._wait

            def wait_and_fail(handle, submitted):
                wait(handle, submitted)
                raise OSError("injected")

            for owner, name, broken in [(FastFileReader, "batch", _fail), (dp_host.mmap, "mmap", _fail),
                                        (SharedBytes, "name", _fail), (SharedBytes, "open", _fail),
                                        (fast_file_reader, "_wait", wait_and_fail),
                                        (SharedBytes, "map_into" if shared else "copy", _fail)]:
                with pytest.MonkeyPatch.context() as patch:
                    if dist.get_rank() == 1:
                        patch.setattr(owner, name, broken)
                    _raises_everywhere(lambda: reader.load(path), OSError)
                assert not _shared_memory(), name
            got = reader.load(path)  # the group and the reader still work
        _assert_equal({k: got[k] for k in obj}, obj)
        del got
        assert not _shared_memory()
        dist.barrier()
        assert not [f for f in set(os.listdir("/dev/shm")) - shm if "deepspeed-dp" in f]

    def test_ranks_on_two_nodes_raise(self, face, shared, tmpdir):
        _require_aio()
        obj, path = _states()["unaligned"], _shared_path(tmpdir, "ckpt")
        _reference(face, obj, path)
        with _reader(face, dist.group.WORLD, dp_host_shared=shared) as reader:
            with pytest.MonkeyPatch.context() as patch:
                if dist.get_rank() == 1:
                    patch.setattr(socket, "gethostname", lambda: "elsewhere")
                error = ""
                try:  # not pytest.raises, whose failure is no Exception, and hangs the test
                    reader.load(path)
                except DPGroupError as e:
                    error = str(e)
            assert "must be on one node" in error and "elsewhere" in error
            assert not _shared_memory()
            got = reader.load(path)
        _assert_equal({k: got[k] for k in obj}, obj)

    def test_ranks_that_load_different_files_raise(self, face, shared, tmpdir):
        _require_aio()
        path = _shared_path(tmpdir, "ckpt")
        for rank in range(dist.get_world_size()):
            _reference(face, {"a": _bytes(5000 + 100 * rank, 1)}, path + str(rank))
        with _reader(face, dist.group.WORLD, dp_host_shared=shared) as reader:
            with pytest.raises(DPGroupError, match="do not have the same file, ranges or devices"):
                reader.load(path + str(dist.get_rank()))

    @pytest.mark.parametrize("broken", ["nothing", "wrong_bytes"])
    def test_negative_control(self, face, shared, broken, tmpdir):
        """The comparison with a load without the group fails, on every rank, if one rank does not read its part or reads
        the wrong bytes."""
        _require_aio()
        reads = SharedBytes.reads
        with pytest.MonkeyPatch.context() as patch:
            if dist.get_rank() == 1:
                patch.setattr(
                    SharedBytes, "reads", lambda self, *args: []
                    if broken == "nothing" else [(off - 4096, n, m) for off, n, m in reads(self, *args)])
            with _reader(face, dist.group.WORLD, dp_host_shared=shared) as dp, _reader(face) as one:
                with pytest.raises(AssertionError):
                    _check_load(face, _states()["many_units"], tmpdir, dp, one)


class TestDPLoadHostTorch(_GlooTest):

    @pytest.mark.parametrize("shared", [False, True])
    def test_shared_storages_and_strides(self, shared, tmpdir):
        _require_aio()
        base = _bytes(6 * MIB, 1)
        obj = {"base": base, "view": base[MIB:3 * MIB], "tied": base, "t": base[:MIB].view(1024, 1024).t(), "step": 7}
        path = _shared_path(tmpdir, "ckpt")
        _reference("torch", obj, path)
        with _reader("torch", dist.group.WORLD, dp_host_shared=shared) as reader:
            got = reader.load(path)
        assert got.pop("step") == 7
        for name, t in got.items():
            assert torch.equal(t, obj[name]) and t.stride() == obj[name].stride()
            assert t.untyped_storage().data_ptr() == got["base"].untyped_storage().data_ptr()
        got["base"][MIB] = 1 + obj["view"][0] % 2
        assert got["view"][0] == got["tied"][MIB] == 1 + obj["view"][0] % 2

    def test_there_is_one_copy_until_all_ranks_drop_it(self, tmpdir):
        """What the ranks only read is in memory once (``Pss`` is a page's size over the number of processes that map it),
        and stays for the others when a rank drops its tensors."""
        _require_aio()
        obj, path = {"a": _bytes(24 * MIB, 1), "b": _bytes(8 * MIB, 2)}, _shared_path(tmpdir, "ckpt")
        _reference("torch", obj, path)
        with _reader("torch", dist.group.WORLD, dp_host_shared=True) as reader:
            got = reader.load(path)
        _assert_equal(got, obj)  # which maps every page
        dist.barrier()
        sizes, inside = {"Rss": 0, "Pss": 0}, False
        for line in pathlib.Path("/proc/self/smaps").read_text().splitlines():
            name, _, rest = line.partition(":")
            if "-" in line.split()[0]:
                inside = "deepspeed-dp-load" in line
            elif inside and name in sizes:
                sizes[name] += int(rest.split()[0]) << 10
        dist.barrier()
        assert sizes["Rss"] >= 32 * MIB
        assert sizes["Pss"] <= 1.1 * sizes["Rss"] / dist.get_world_size()
        if dist.get_rank() == 0:
            got = None
            assert not _shared_memory()
        dist.barrier()
        if got is not None:
            _assert_equal(got, obj)
            del got["a"]  # any tensor keeps the memory
            assert _shared_memory()
            _assert_equal(got, {"b": obj["b"]})


def _raises(call, kind, match):
    """What is wrong with what ``call`` raises, or None. It does not raise, which would leave the other ranks waiting."""
    try:
        call()
    except Exception as e:
        return None if isinstance(e, kind) and match in str(e) else repr(e)
    return "nothing raised"


@pytest.mark.parametrize("face", ["torch", "safe"])
class TestDPParts(_GlooTest):
    """Files in parts that are not whole."""

    def _loads(self, face, path):
        """Every way to read the checkpoint ``path``."""
        world = dist.group.WORLD
        for group, shared in ((None, False), (world, False), (world, True)):
            with _reader(face, group, dp_host_shared=shared) as reader:
                yield lambda: reader.load(path)
        with _exchanged(), _reader(face, world) as reader:
            yield lambda: reader.load(path)
        with contextlib.closing(FastFileReader(**READS)) as reader:
            yield lambda: reader.read_ranges(path, [(0, 1)])
        yield lambda: merge_parts(path, f"{path}.merged{dist.get_rank()}")

    def _check_raises(self, face, path, kind, name):
        wrong = [_raises(load, kind, os.path.basename(name)) for load in self._loads(face, path)]
        wrong.append("merged" if os.path.exists(f"{path}.merged{dist.get_rank()}") else None)
        everywhere = [None] * dist.get_world_size()
        dist.all_gather_object(everywhere, wrong)
        assert not any(map(any, everywhere)), everywhere

    def test_a_part_that_is_missing_or_not_whole_or_of_another_save_raises(self, face, tmpdir):
        _require_aio()
        path, other = _shared_path(tmpdir, "ckpt"), _shared_path(tmpdir, "other")
        obj = _states()["many_units"]
        _save(face, obj, path, dist.group.WORLD)
        _save(face, obj, other, dist.group.WORLD)
        part, foreign = LogicalFile(path).files[1][0], LogicalFile(other).files[1][0]
        aside, first = pathlib.Path(other + ".aside"), dist.get_rank() == 0
        dist.barrier()  # every rank has found the parts
        for kind, damage in (
            (FileNotFoundError, lambda: os.rename(part, aside)),
            (RuntimeError, lambda: pathlib.Path(part).write_bytes(aside.read_bytes()[:-1])),
            (RuntimeError, lambda: pathlib.Path(part).write_bytes(aside.read_bytes() + b"x")),
            # The part of the same rank in a save of the same state: it has the right size, but the wrong name
            (FileNotFoundError, lambda: (os.unlink(part), os.rename(foreign, part.rpartition(".")[0] + pathlib.Path(foreign).suffix))),
        ):  # yapf: disable
            if first:
                damage()
            dist.barrier()
            self._check_raises(face, path, kind, part)
        if first:
            os.rename(aside, part)
        dist.barrier()
        with _reader(face, dist.group.WORLD) as reader:  # the group still works
            got = reader.load(path)
        _assert_equal({k: got[k] for k in obj}, obj)

    def test_merging_checks_the_bytes(self, face, tmpdir):
        """A load does not: no rank reads a whole part."""
        _require_aio()
        path = _check_save(face, _states()["unaligned"], tmpdir)
        dist.barrier()
        part = LogicalFile(path).files[-1][0]
        dist.barrier()
        if dist.get_rank() == 0:
            with open(part, "r+b") as f:
                f.seek(MIB // 2)
                byte = f.read(1)[0]
                f.seek(MIB // 2)
                f.write(bytes([byte ^ 1]))
        dist.barrier()
        out = f"{path}.merged{dist.get_rank()}"
        os.unlink(out)
        with pytest.raises(RuntimeError, match=f"{os.path.basename(part)}.*CRC-32"):
            merge_parts(path, out)
        assert not [name for name in os.listdir(os.path.dirname(path)) if name.startswith(os.path.basename(out))]

    def test_merging_in_pieces_and_in_place(self, face, tmpdir):
        _require_aio()
        path = _check_save(face, _states()["many_units"], tmpdir)
        want = pathlib.Path(path + ".one").read_bytes()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(parts, "_MERGE_BYTES", 1_000_003)
            assert _merged(path)[1] == want
        dist.barrier()
        if dist.get_rank() == 0:
            merge_parts(path, path)
        dist.barrier()
        assert pathlib.Path(path).read_bytes() == want
        with pytest.raises(ValueError, match="not a checkpoint in parts"):
            merge_parts(path, path + ".merged")


@pytest.mark.parametrize("face", ["torch", "safe"])
class TestDPGroups(_GlooTest):
    # With gloo on a machine with GPUs, which DeepSpeed binds to the process group, new_group raises in the other ranks
    backend = DistributedTest.backend
    reuse_dist_env = False
    world_size = 4

    def test_a_group_of_one_is_no_group(self, face, tmpdir):
        _require_aio()
        rank, obj = dist.get_rank(), _states()["unaligned"]
        alone = [dist.new_group([r]) for r in range(dist.get_world_size())][rank]
        path = os.path.join(_shared_path(tmpdir, "ckpt") + str(rank))
        _save(face, obj, path + ".none")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dp_module.DPGroup, "__init__", _fail)
            _save(face, obj, path, alone)
            with _reader(face, alone) as reader:
                assert reader._reader.dp is None
                got = reader.load(path)
        assert pathlib.Path(path).read_bytes() == pathlib.Path(path + ".none").read_bytes()
        _assert_equal({k: got[k] for k in obj}, obj)

    def test_two_groups_at_once(self, face, tmpdir):
        """Two groups that are not the world, each with a file of its own, as with two model parallel ranks."""
        _require_aio()
        rank = dist.get_rank()
        groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        group, obj = groups[rank % 2], {"a": _bytes(3 * MIB + rank % 2, rank % 2)}
        path = _shared_path(tmpdir, "ckpt") + str(rank % 2)
        _save(face, obj, path, group)
        with _reader(face, group) as reader, _reader(face) as one:
            _assert_equal(reader.load(path), obj)
            _assert_equal(one.load(path), obj)
        with pytest.raises(ValueError, match="not in dp_group"):
            _save(face, obj, path, groups[1 - rank % 2])

    def test_a_save_replaces_that_of_another_number_of_ranks(self, face, tmpdir):
        _require_aio()
        path, pair = _shared_path(tmpdir, "ckpt"), dist.new_group([0, 1])
        for i, (group, ranks) in enumerate([(dist.group.WORLD, 4), (pair, 2), (dist.group.WORLD, 4)]):
            obj = {"a": _bytes(5 * MIB + i, i)}
            if dist.get_rank() < ranks:
                _save(face, obj, path, group)
            assert len(_settled(path)) == 1 + ranks
            with _reader(face) as reader:
                _assert_equal(reader.load(path), obj)
            dist.barrier()


@pytest.mark.parametrize("face", ["torch", "safe"])
class TestDPReaders(_GlooTest):
    """Files in parts that other ranks wrote than those that load them."""
    backend = DistributedTest.backend
    reuse_dist_env = False
    world_size = 8

    def __call__(self, request):
        with pytest.MonkeyPatch.context() as patch:
            if get_accelerator().device_name() == "cpu":
                patch.setenv("LOCAL_SIZE", "8")
            DistributedTest.__call__(self, request)

    def test_any_number_of_ranks_loads_what_four_wrote(self, face, tmpdir):
        _require_aio()
        rank, obj, path = dist.get_rank(), _states()["many_units"], _shared_path(tmpdir, "ckpt")
        groups = {n: dist.new_group(list(range(n))) for n in (1, 2, 4, 8)}
        if rank < 4:
            _save(face, obj, path, groups[4])
        dist.barrier()
        sizes = [size for _, size in LogicalFile(path).files]
        assert len(sizes) == 4 and max(sizes) < 37 * MIB  # so the largest tensor is in several parts
        for n, group in groups.items():
            for how in ("copied", "shared", "exchanged"):
                if rank < n:
                    with _exchanged() if how == "exchanged" and n > 1 else contextlib.nullcontext():
                        with _reader(face, group, dp_host_shared=how == "shared", dp_chunk_bytes=MIB) as reader:
                            got = reader.load(path)
                            read = reader._reader.stat["bytes"]
                    _assert_equal({k: got[k] for k in obj}, obj)
                    assert read <= sum(sizes) / n + 2 * MIB, (n, how)
                dist.barrier()


@pytest.mark.parametrize("as_array", [torch.Tensor.numpy, lambda t: t], ids=["host", "device"])
def test_a_digest_changes_with_the_bytes_and_their_order(as_array, monkeypatch):
    monkeypatch.setattr(dp_verify, "DEVICE_CHUNK_BYTES", 4096)
    monkeypatch.setattr(dp_verify, "HOST_PIECE_BYTES", 5000)

    def digest(t):
        return dp_verify.digests([as_array(t)], num_threads=2)[0]

    base = _bytes(3 * 4096 + 5, 1)
    seen = [digest(base)]
    for at in (0, 7, 4095, 4096, 9999, len(base) - 1):  # in the first and the last chunk, and around their ends
        for bit in (0, 7):
            changed = base.clone()
            changed[at] ^= 1 << bit
            seen.append(digest(changed))
    values = base[:3 * 4096].clone().view(torch.float32)
    values[10], values[11], values[2000] = 1.5, -1.5, -1.5  # they differ in the sign bit only
    seen.append(digest(values.view(torch.uint8)))
    for other in (11, 2000):
        swapped = values.clone()
        swapped[10], swapped[other] = values[other], values[10]
        seen.append(digest(swapped.view(torch.uint8)))
    assert len(set(seen)) == len(seen)
    # The same bytes give the same digest wherever they are in memory
    assert digest(torch.cat([base[:3], base])[3:]) == seen[0]


def test_shares_cover_the_file_in_order():
    for n in (0, 1, 999, 1000, 1001, 12_345, 8000):
        for size in (1, 2, 3, 8):
            got = shares(n, size, 1000)
            assert len(got) == size and got[0][0] == 0 and got[-1][1] == n
            assert all(a[1] == b[0] for a, b in zip(got, got[1:]))
            assert all(lo % 1000 == 0 for lo, _ in got if lo != n)
            assert all(abs((hi - lo) - n / size) <= 1000 for lo, hi in got)


def test_split_covers_the_spans_in_equal_parts():
    huge, block = dp_host.HUGE_PAGE, dp_host.BLOCK
    for ranges in ([(0, 1)], [(5000, 100), (4096 * 9, 1)], [(7, 100 * MIB)], [(10 * MIB, 90 * MIB), (500 * MIB, 3),
                                                                              (900 * MIB + 1, 200 * MIB)]):
        spans = spans_of(ranges)
        assert all(any(a <= off and off + n <= b for a, b in spans) for off, n in ranges)
        total = sum(b - a for a, b in spans)
        for size in (2, 3, 8):
            bounds = split(spans, size)
            unit = huge if total // size >= 8 * huge else block
            assert len(bounds) == size + 1 and bounds == sorted(bounds)
            assert bounds[0] <= spans[0][0] and bounds[-1] == spans[-1][1]
            assert all(b % unit == 0 for b in bounds[:-1])
            for lo, hi in zip(bounds, bounds[1:]):
                assert sum(max(0, min(b, hi) - max(a, lo)) for a, b in spans) <= total / size + unit


@pytest.mark.parametrize("shared", [False, True])
def test_a_rank_that_dies_in_a_load_leaves_no_memory(shared, tmpdir):
    """The others raise, and have nothing of the shared memory; what the dead rank had, the kernel has freed."""
    _require_aio()
    path = str(tmpdir.join("ckpt"))
    _save("torch", {"a": _bytes(20 * MIB, 1)}, path)
    script = tmpdir.join("die.py")
    script.write(
        textwrap.dedent("""
        import gc, os, sys, torch, torch.distributed as dist
        from deepspeed.io import FastFileReader, FastTorchReader
        rank = int(sys.argv[1])
        dist.init_process_group("gloo", init_method="file://" + sys.argv[2], rank=rank, world_size=2)
        if rank == int(sys.argv[4]):
            FastFileReader._fill_direct = lambda *a: os.kill(os.getpid(), 9)
        reader = FastTorchReader(par=1, direct_par=2, dp_group=dist.group.WORLD, dp_host_shared=sys.argv[5] == "True")
        try:
            reader.load(sys.argv[3])
        except RuntimeError as e:
            print("raised", type(e).__name__, flush=True)
        else:
            os._exit(0)
        gc.collect()
        fds = [os.readlink(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd") if os.path.lexists(f"/proc/self/fd/{fd}")]
        left = [x for x in fds + open("/proc/self/maps").read().splitlines() if "deepspeed-dp-load" in x]
        os._exit(4 if left else 3)
        """))
    env = dict(os.environ, PYTHONPATH=str(pathlib.Path(deepspeed.__file__).parents[1]))
    for dying in (0, 1):
        store = str(tmpdir.join(f"store{dying}"))
        ranks = [
            subprocess.Popen(
                [sys.executable, str(script),
                 str(rank), store, path, str(dying),
                 str(shared)], env=env) for rank in range(2)
        ]
        try:
            codes = [p.wait(timeout=240) for p in ranks]
        finally:
            for p in ranks:
                p.kill()
        assert codes[dying] == -9 and codes[1 - dying] == 3


@pytest.mark.parametrize("dying", [0, 1])
@pytest.mark.parametrize("when", ["writing", "naming", "manifest"])
def test_a_rank_that_dies_in_a_save_leaves_a_whole_checkpoint(when, dying, tmpdir):
    """With gloo the others raise at once. The name of the checkpoint is then that of the previous save, whose parts are
    still there, or of the new one. In "manifest", the second rank dies while the first writes the manifest, which then
    names the parts of both: the first must not take its part away, although it cannot tell the other that it is done.
    The next job that saves the checkpoint removes what this one left."""
    _require_aio()
    script = tmpdir.join("die.py")
    script.write(
        textwrap.dedent("""
        import os, sys, threading, time, torch, torch.distributed as dist
        from deepspeed.io import FastFileWriter, FastTorchWriter
        from deepspeed.io.parts import PartsSave
        rank, store, path, dying, when = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
        dist.init_process_group("gloo", init_method="file://" + store, rank=rank, world_size=2)
        writer = FastTorchWriter(par=1, window_bytes=1 << 20, dp_group=dist.group.WORLD)
        writer.save({"a": torch.zeros(1 << 20)}, path)
        publish, commit = PartsSave.publish, PartsSave.commit

        def publish_and_die_soon(self):
            publish(self)
            threading.Timer(1, os._exit, [7]).start()

        def commit_slowly(self, *args):
            time.sleep(3)
            commit(self, *args)

        if when == "writing" and rank == dying:
            FastFileWriter._write_windows = lambda *a: os._exit(7)
        if when == "naming" and rank == dying:
            PartsSave.publish = lambda self: os._exit(7)
        if when == "manifest":
            PartsSave.commit = (lambda *a: os._exit(7)) if dying == 0 else commit_slowly
            if rank == dying == 1:
                PartsSave.publish = publish_and_die_soon
        try:
            writer.save({"a": torch.ones(1 << 20)}, path)
        except RuntimeError as e:
            print("raised", type(e).__name__, flush=True)
            os._exit(3)
        os._exit(0)
        """))
    env = dict(os.environ, PYTHONPATH=str(pathlib.Path(deepspeed.__file__).parents[1]))
    path = str(tmpdir.join("ckpt"))

    def job(dying, when):
        args = [str(tmpdir.join(f"store_{when}")), path, str(dying), when]
        ranks = [subprocess.Popen([sys.executable, str(script), str(rank), *args], env=env) for rank in range(2)]
        try:
            return [p.wait(timeout=240) for p in ranks]
        finally:
            for p in ranks:
                p.kill()

    def unnamed():
        return set(_files(path)) - {"ckpt", *(part.name for part in Manifest.read(path).parts)}

    codes = job(dying, when)
    assert codes[dying] == 7 and codes[1 - dying] == 3
    new = when == "manifest" and dying == 1
    with _reader("torch") as reader:
        assert torch.equal(reader.load(path)["a"], torch.full((1 << 20, ), float(new)))
    assert unnamed()
    assert job(-1, "never") == [0, 0]
    assert not unnamed()
