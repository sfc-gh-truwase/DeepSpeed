# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``"data_parallel": "parts"`` of the FAST checkpoint writer: the ranks that hold the same state save its file in parts, and
load it together. Without an accelerator, on the CPU with gloo."""
import contextlib
import os
import pathlib
import re
import socket
import sys

import pytest
import torch

import deepspeed
from deepspeed import comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.io import FastFileReader, FastFileWriter, merge_parts
from deepspeed.io.dp_group import DPGroupError
from deepspeed.io.parts import Manifest
from deepspeed.moe.utils import split_params_into_different_moe_groups_for_optimizer
from deepspeed.ops.op_builder import AsyncIOBuilder
from deepspeed.runtime.checkpoint_engine import create_checkpoint_engine
from deepspeed.runtime.config import DeepSpeedConfig
from deepspeed.runtime.model_checkpointing import CheckpointWriterFactory
from deepspeed.utils import groups

from unit.common import DistributedTest
from unit.simple_model import LinearStackPipe, SimpleModel, SimpleMoEModel, random_dataloader, sequence_dataloader

pytestmark = pytest.mark.sequential

HIDDEN = 512  # the model states with the optimizer are 9 MiB: every rank writes a share, which are multiples of 1 MiB
MOE_HIDDEN = 16
TAG = "step"
MODEL_STATES = "mp_rank_00_model_states.pt"


def _config(stage=0, data_parallel="parts", checkpoint=None, **writer):
    config = {
        "train_batch_size": 8 * dist.get_world_size(),
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3,
                "torch_adam": True
            }
        },
        "zero_optimization": {
            "stage": stage
        },
        "checkpoint": {
            "writer": {
                "type": "FAST",
                "data_parallel": data_parallel,
                **writer
            },
            **(checkpoint or {})
        }
    }
    if stage:
        config["bf16"] = {"enabled": True}
    return config


@contextlib.contextmanager
def _environment():
    """What the launcher sets, and, without an accelerator, a buffer that DeepNVMe locks: the writer factory can only make
    one that an accelerator pins."""

    def setup(self, aio_config):
        self._dnvme_handle = AsyncIOBuilder().load(verbose=False).aio_handle(1 << 20, 8, False, False, 1)
        self._io_buffer = self._dnvme_handle.new_cpu_locked_tensor(1 << 20, torch.empty(0, dtype=torch.uint8))

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CROSS_SIZE", "1")
        patch.setenv("CROSS_RANK", "0")
        if get_accelerator().device_name() == "cpu":
            patch.setattr(CheckpointWriterFactory, "_setup_for_aio", setup)
        yield patch


def _engine(config, moe=False, steps=0):
    """An engine whose model has other values than that of any engine before it, after ``steps`` steps of training."""
    if moe:
        model = SimpleMoEModel(MOE_HIDDEN, num_experts=2, ep_size=2)
        params = split_params_into_different_moe_groups_for_optimizer({
            "params": list(model.parameters()),
            "name": "all"
        })
        del config["optimizer"]
        engine, *_ = deepspeed.initialize(config=config, model=model, optimizer=torch.optim.AdamW(params))
    else:
        model = SimpleModel(HIDDEN, nlayers=2)
        engine, *_ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
    dtype = next(model.parameters()).dtype
    dataloader, hidden = (sequence_dataloader, MOE_HIDDEN) if moe else (random_dataloader, HIDDEN)
    for x, y in dataloader(engine, steps * 8, hidden, engine.device, dtype=dtype) if steps else ():
        engine.backward(engine(x, y))
        engine.step()
    return engine


def _shared_dir(tmpdir):
    path = [str(tmpdir)]
    dist.broadcast_object_list(path, src=0)
    return pathlib.Path(path[0])


def _tensors(tree):
    if isinstance(tree, torch.Tensor):
        return [tree]
    if isinstance(tree, dict):
        tree = list(tree.values())
    return [t for x in tree for t in _tensors(x)] if isinstance(tree, (list, tuple)) else []


def _assert_same_state(engine, other):
    for name, t in other.module.state_dict().items():
        assert torch.equal(engine.module.state_dict()[name], t), name
    got, want = _tensors(engine.optimizer.state_dict()), _tensors(other.optimizer.state_dict())
    assert len(got) == len(want) > 0
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def _whole(path):
    """The name of one ordinary file with what the checkpoint file ``path`` holds, in parts or not."""
    if Manifest.read(path) is None:
        return path
    out = path.with_name(f"{path.name}.merged{dist.get_rank()}")
    merge_parts(path, out)
    return out


def _whole_files(directory):
    """The bytes of the checkpoint files in ``directory`` by name, each as one file."""
    return {path.name: _whole(path).read_bytes() for path in directory.glob("*.pt")}


def _raw_files(directory, pattern):
    """The files themselves, when no rank is changing them: every rank must call it."""
    dist.barrier()
    files = {path.name: path.read_bytes() for path in directory.glob(pattern)}
    dist.barrier()
    return files


def _files_of_one_writer(engine, save_dir):
    """Saves ``engine`` again with a writer per rank, each of which writes its files on its own, and returns the bytes of
    the files by name, those of replicated state from the first writer."""
    engine._config.checkpoint_config["writer"]["data_parallel"] = "REPLICA"
    engine._configure_checkpointing()
    engine.save_checkpoint(str(save_dir), tag=TAG)
    files = {}
    for path in sorted((save_dir / TAG).glob("*.pt-*")):
        name = re.sub(r"-\d+\.\d+$", "", path.name)
        files.setdefault(name, path.read_bytes())
    return files


def _raises_everywhere(call, own, own_rank):
    """``call`` raises ``own`` on ``own_rank`` and ``DPGroupError`` on the others. Not with ``pytest.raises``, whose failure
    in one rank would leave the others waiting for it."""
    error = None
    try:
        call()
    except Exception as e:
        error = e
    dist.barrier()
    assert isinstance(error, own if dist.get_rank() == own_rank else DPGroupError), error


def _fail(*args, **kwargs):
    raise OSError("injected")


class _PartsTest(DistributedTest):
    requires_cuda_env = False
    world_size = [2, 4]

    def __call__(self, request):
        if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME] or not sys.platform.startswith("linux"):
            pytest.skip("needs the async_io op and O_DIRECT")
        with pytest.MonkeyPatch.context() as patch:
            if get_accelerator().device_name() == "cpu":  # its devices are the sockets, and there may be only one
                patch.setenv("LOCAL_SIZE", "4")
            super().__call__(request)

    def run(self, **kwargs):
        with _environment():
            super().run(**kwargs)


class TestEngine(_PartsTest):
    """Through ``save_checkpoint`` and ``load_checkpoint``."""

    @pytest.mark.parametrize("stage", [0, 2])
    def test_the_files_are_those_of_one_writer_and_load(self, stage, tmpdir):
        save_dir = _shared_dir(tmpdir) / f"{dist.get_world_size()}"
        engine = _engine(_config(stage), steps=2)
        engine.save_checkpoint(str(save_dir), tag=TAG)
        ranks = dist.get_world_size()
        files = _whole_files(save_dir / TAG)
        assert len(files) == 1 + (ranks if stage else 0)
        assert len(list((save_dir / TAG).glob("*.part-*"))) == ranks  # of the model states: the others have one writer

        fresh = _engine(_config(stage))
        assert fresh.load_checkpoint(str(save_dir), tag=TAG)[0] is not None
        _assert_same_state(fresh, engine)
        saved = torch.load(_whole(save_dir / TAG / MODEL_STATES), map_location=engine.device,
                           weights_only=False)["module"]
        for name, t in engine.module.state_dict().items():
            assert torch.equal(saved[name], t), name

        assert files == _files_of_one_writer(engine, save_dir.with_name(save_dir.name + ".one"))

    def test_an_engine_without_the_option_loads_the_parts(self, tmpdir):
        save_dir = _shared_dir(tmpdir) / f"{dist.get_world_size()}"
        engine = _engine(_config(2), steps=1)
        engine.save_checkpoint(str(save_dir), tag=TAG)
        fresh = _engine(_config(2, "replica"))
        assert fresh.load_checkpoint(str(save_dir), tag=TAG)[0] is not None
        _assert_same_state(fresh, engine)

    def test_an_error_on_one_rank_raises_on_all(self, tmpdir):
        # The last rank, which writes all of a file that is too small to share
        save_dir, last = _shared_dir(tmpdir) / f"{dist.get_world_size()}", dist.get_world_size() - 1
        engine, other = _engine(_config(2), steps=1), _engine(_config(2))
        engine.save_checkpoint(str(save_dir), tag=TAG)
        old = _raw_files(save_dir / TAG, "mp_rank*")
        assert len(old) == 1 + dist.get_world_size()
        for target, name, call in [(FastFileWriter, "_write_windows",
                                    lambda: other.save_checkpoint(str(save_dir), tag=TAG)),
                                   (FastFileReader, "__init__", lambda: other.load_checkpoint(str(save_dir), tag=TAG)),
                                   (FastFileReader, "batch", lambda: other.load_checkpoint(str(save_dir), tag=TAG))]:
            with pytest.MonkeyPatch.context() as patch:
                if dist.get_rank() == last:
                    patch.setattr(target, name, _fail)
                _raises_everywhere(call, OSError, last)
            assert _raw_files(save_dir / TAG, "mp_rank*") == old
        other.load_checkpoint(str(save_dir), tag=TAG)  # the group still works
        _assert_same_state(other, engine)

    def test_replicas_that_differ_raise_unless_not_verified(self, tmpdir):
        save_dir, last = _shared_dir(tmpdir) / f"{dist.get_world_size()}", dist.get_world_size() - 1
        for verify in (True, False, None):  # None: not configured, which does not verify
            engine = _engine(_config(**({} if verify is None else {"data_parallel_verify": verify})))
            if dist.get_rank() == last:
                engine.module.linears[1].weight.data[0, 0] += 1
            error = ""
            try:
                engine.save_checkpoint(str(save_dir), tag=TAG)
            except DPGroupError as e:
                error = str(e)
            dist.barrier()
            assert ("linears.1.weight" in error) == bool(verify)
            assert os.path.exists(save_dir / TAG / MODEL_STATES) == (not verify)


class TestMoE(_PartsTest):
    world_size = 4

    def test_expert_files(self, tmpdir):
        """Two experts, each on two ranks, which save and load its files together."""
        save_dir = _shared_dir(tmpdir) / "moe"
        engine = _engine(_config(), moe=True, steps=2)
        engine.save_checkpoint(str(save_dir), tag=TAG)
        files = _whole_files(save_dir / TAG)
        assert len([name for name in files if "expert" in name]) == 4  # of two layers
        assert len([name for name in files if "optim" in name]) == 2

        fresh = _engine(_config(), moe=True)
        loads, load = [], FastFileReader._fill_dp

        def recording_load(self, file, *args):
            loads.append(os.path.basename(file.path))
            return load(self, file, *args)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(FastFileReader, "_fill_dp", recording_load)
            assert fresh.load_checkpoint(str(save_dir), tag=TAG)[0] is not None
        _assert_same_state(fresh, engine)
        expert = dist.get_rank() % 2
        assert {f"layer_{i}_expert_{expert}_{MODEL_STATES}" for i in range(2)} < set(loads)
        assert f"expp_rank_{expert}_mp_rank_00_optim_states.pt" in loads

        assert files == _files_of_one_writer(engine, save_dir.with_name("moe.one"))


class TestPipeline(_PartsTest):
    world_size = 4

    def test_a_partitioned_optimizer_in_the_model_states(self, tmpdir):
        """Without ZeRO, the bf16 optimizer of a pipeline puts the partition of its rank in the model states, which are
        then not the same on the ranks of a data parallel group."""
        config = {**_config(), "bf16": {"enabled": True}}
        model = LinearStackPipe(num_stages=2)
        engine, *_ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
        save_dir = _shared_dir(tmpdir) / "pipe"
        engine.save_checkpoint(str(save_dir), tag=TAG)
        for mp_rank in range(2):
            assert torch.load(save_dir / TAG / f"mp_rank_{mp_rank:02d}_model_states.pt",
                              weights_only=False)["optimizer"]
        want = {name: t.clone() for name, t in engine.module.state_dict().items()}
        for p in engine.module.parameters():
            p.data.zero_()
        assert engine.load_checkpoint(str(save_dir), tag=TAG, load_optimizer_states=False)[0] is not None
        for name, t in engine.module.state_dict().items():
            assert torch.equal(t, want[name]), name


class TestNodes(_PartsTest):
    """The checkpoint engine on its own, with the ranks on two nodes: a node is what has a host name."""
    world_size = 4

    @pytest.mark.parametrize("node_local", [False, True])
    def test_two_nodes(self, node_local, tmpdir):
        rank, root = dist.get_rank(), _shared_dir(tmpdir)
        config = DeepSpeedConfig(_config(checkpoint={"use_node_local_storage": node_local}))
        state = {"module": {"w": torch.arange(3_000_001, dtype=torch.float32)}, "step": 7}
        path = str(root / (f"disk{rank // 2}" if node_local else "ckpt"))  # the name of the file on two nodes' disks
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(socket, "gethostname", lambda: f"node{rank // 2}")
            engine = create_checkpoint_engine(config,
                                              groups,
                                              zero_stage=0,
                                              has_moe_layers=False,
                                              optimize_dp_state=True)
            replicated = engine.replicated(dist.get_world_group())
            pathlib.Path(f"{path}.part-00000-of-00004.{'0' * 16}.tmp").touch()  # of a save that was killed
            replicated.save(state, path)
            assert len(_raw_files(root, os.path.basename(path) + ".*")) == (2 if node_local else 4)
            if rank == 0:
                engine.save(state, str(root / "one"))
            dist.barrier()
            assert len(Manifest.read(path).parts) == (2 if node_local else 4)
            assert _whole(pathlib.Path(path)).read_bytes() == (root / "one").read_bytes()
            got = replicated.load(path, map_location="cpu")
            assert got["step"] == 7 and torch.equal(got["module"]["w"], state["module"]["w"])
            # An error raises on the other node too
            for target, name, call in [(FastFileWriter, "_write_windows", lambda: replicated.save(state, path)),
                                       (FastFileReader, "batch", lambda: replicated.load(path))]:
                with pytest.MonkeyPatch.context() as broken:
                    if rank == 1:
                        broken.setattr(target, name, _fail)
                    _raises_everywhere(call, OSError, own_rank=1)

    def test_only_one_of_the_groups_is_on_two_nodes(self, tmpdir):
        rank, root = dist.get_rank(), _shared_dir(tmpdir)
        group = [dist.new_group([0, 1]), dist.new_group([2, 3])][rank // 2]
        state, path = {"w": torch.full((1_000_001, ), rank // 2, dtype=torch.float32)}, str(root / f"ckpt{rank // 2}")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(socket, "gethostname", lambda: f"node{rank // 3}")
            engine = create_checkpoint_engine(DeepSpeedConfig(_config()),
                                              groups,
                                              zero_stage=0,
                                              has_moe_layers=False,
                                              optimize_dp_state=True)
            replicated = engine.replicated(group)
            replicated.save(state, path)
            assert torch.equal(replicated.load(path, map_location="cpu")["w"], state["w"])

    @pytest.mark.parametrize("name,checkpoint,writer,aio", [
        ("decoupled", {}, {"decoupled": True}, {}),
        ("type", {}, {"type": "PYTHON"}, {}),
        ("checkpoint_serialization", {"checkpoint_serialization": False}, {}, {}),
        ("use_gds", {}, {}, {"use_gds": True}),
    ])  # yapf: disable
    def test_what_it_cannot_be_combined_with(self, name, checkpoint, writer, aio):
        config = DeepSpeedConfig(_config(checkpoint=checkpoint, **writer))
        config.aio_config.update(aio)  # the configuration rejects GDS itself without CUDA
        with pytest.raises(ValueError, match=f'"parts".* does not support "{name}"'):
            create_checkpoint_engine(config, groups, zero_stage=0, has_moe_layers=False, optimize_dp_state=True)
