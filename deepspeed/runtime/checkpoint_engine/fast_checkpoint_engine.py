# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
from deepspeed.io import FastTorchReader
from deepspeed.io.dp_group import DPGroup, node_group, step
from deepspeed.io.parts import Manifest
from deepspeed.runtime.checkpoint_engine.checkpoint_engine import \
    CheckpointEngine, CheckpointCommitInfo
from deepspeed.runtime.model_checkpointing import (
    CHECKPOINT_WRITER,
    CHECKPOINT_DATA_PARALLEL,
    CHECKPOINT_DATA_PARALLEL_VERIFY,
    CHECKPOINT_SERIALIZATION,
    CheckpointDataParallel,
    CheckpointWriterFactory,
)


class _ReplicatedState:
    """``FastCheckpointEngine.replicated`` with ``"data_parallel": "parts"``: every rank of ``dp_group`` must call ``save``
    and ``load``, with the same state and path. Each writes a part of the file, or reads its share of it, and an error on
    one rank raises on all of them.

    The ranks of a node load a file together, because they exchange it through shared memory. They also save it together
    if the storage is local to the node (``node_local``), so that each node has all parts; otherwise all ranks do."""

    def __init__(self, dp_group, ranks_on_node, writer_factory, verify, node_local):
        self._dp_group, self._ranks_on_node = dp_group, ranks_on_node
        self._save_group = ranks_on_node if node_local else dp_group
        self._writer_factory, self._verify = writer_factory, verify
        self._reader = None  # kept from load to load: releasing the AIO contexts of its threads takes seconds

    def _step(self, group, what):
        """The ranks of ``group`` fail together; if there are others, on other nodes, they must too."""
        return step(None if group is self._dp_group else DPGroup.of(self._dp_group), what)

    def is_data_parallel_writer(self, dp_rank):
        return True

    def preserves_storage_sharing(self):
        return True

    def save(self, state_dict, path: str):
        with self._step(self._save_group, f"saving {path}"):
            self._writer_factory.create_dp_writer(self._save_group, self._verify).save(state_dict, path)

    def load(self, path: str, map_location=None):
        with self._step(self._ranks_on_node, f"loading {path}"):
            if self._reader is None:
                with step(DPGroup.of(self._ranks_on_node), f"making a reader to load {path}"):
                    reader = FastTorchReader(dp_group=self._ranks_on_node)
                self._reader = reader  # only once every rank has one, so that all or none make it in the next load
            try:
                return self._reader.load(path, map_location, weights_only=False)
            finally:
                self._reader.close()  # frees its page-locked memory


class FastCheckpointEngine(CheckpointEngine):

    def __init__(self, config_params, dp_writer_config, optimize_dp_state):
        super().__init__(config_params)
        self.name = 'FastCheckpointEngine'
        self.serialization_enabled = config_params.checkpoint_config[CHECKPOINT_SERIALIZATION]
        self.optimize_dp_state = optimize_dp_state
        writer_config = config_params.checkpoint_config[CHECKPOINT_WRITER]
        self._in_parts = writer_config[CHECKPOINT_DATA_PARALLEL] == CheckpointDataParallel.PARTS
        self._verify = writer_config[CHECKPOINT_DATA_PARALLEL_VERIFY]
        self._node_local = config_params.use_node_local_storage
        self._replicated = {}  # by the group given to ``replicated``
        self._reader = None  # of files in parts, kept from load to load as in ``_ReplicatedState``
        if dp_writer_config is None:
            self._writer = None
        else:
            self._writer = CheckpointWriterFactory(writer_config=writer_config,
                                                   aio_config=config_params.aio_config,
                                                   dp_writer_config=dp_writer_config)

    def create(self, info: CheckpointCommitInfo):
        pass

    def save(self, state_dict, path: str):
        if self._writer is None:
            return

        self._writer.create_writer(path, self.optimize_dp_state).save(state_dict,
                                                                      use_zipfile=self.serialization_enabled)
        self._writer.release_writer()

    def load(self, path: str, map_location=None):
        if Manifest.read(path) is not None:  # saved by an engine for which the state in it was replicated
            if self._reader is None:
                self._reader = FastTorchReader()
            try:
                return self._reader.load(path, map_location, weights_only=False)
            finally:
                self._reader.close()  # frees its page-locked memory
        sd = torch.load(path, map_location=map_location, weights_only=False)
        return sd

    def commit(self, info: CheckpointCommitInfo):
        return True

    def is_data_parallel_writer(self, dp_rank):
        if self._in_parts:  # files that are not saved through ``replicated`` have one writer
            return dp_rank == 0
        return self._writer is not None

    def replicated(self, dp_group):
        """With ``"data_parallel": "parts"`` the ranks of ``dp_group`` save and load a file together. Every rank of
        the job must call this at the same point, each with its own group (see ``node_group``), and every rank of a group
        ``save`` or ``load`` of the result."""
        if not self._in_parts:
            return self
        if dp_group not in self._replicated:
            self._replicated[dp_group] = _ReplicatedState(dp_group, node_group(dp_group), self._writer, self._verify,
                                                          self._node_local)
        return self._replicated[dp_group]
