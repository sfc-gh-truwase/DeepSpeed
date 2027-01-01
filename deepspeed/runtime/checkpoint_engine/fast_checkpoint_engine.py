# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
from deepspeed.io import FastTorchReader
from deepspeed.io.dp_group import DPGroup, node_group, step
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
    """``FastCheckpointEngine.replicated`` with ``"data_parallel": "single_file"``: every rank of ``dp_group`` must call
    ``save`` and ``load``, with the same state and path. Each writes, or reads, its share of the one file, and an error
    on one rank raises on all of them.

    The ranks of a node load a file together, because they exchange it through shared memory. They also save it together
    if the storage is local to the node (``node_local``), so that each node has the file; otherwise all ranks do."""

    def __init__(self, dp_group, ranks_on_node, writer_factory, verify, node_local):
        self._dp_group, self._ranks_on_node = dp_group, ranks_on_node
        self._save_group = ranks_on_node if node_local else dp_group
        self._writer_factory, self._verify = writer_factory, verify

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
            with FastTorchReader(dp_group=self._ranks_on_node) as reader:
                return reader.load(path, map_location, weights_only=False)


class FastCheckpointEngine(CheckpointEngine):

    def __init__(self, config_params, dp_writer_config, optimize_dp_state):
        super().__init__(config_params)
        self.name = 'FastCheckpointEngine'
        self.serialization_enabled = config_params.checkpoint_config[CHECKPOINT_SERIALIZATION]
        self.optimize_dp_state = optimize_dp_state
        writer_config = config_params.checkpoint_config[CHECKPOINT_WRITER]
        self._single_file = writer_config[CHECKPOINT_DATA_PARALLEL] == CheckpointDataParallel.SINGLE_FILE
        self._verify = writer_config[CHECKPOINT_DATA_PARALLEL_VERIFY]
        self._node_local = config_params.use_node_local_storage
        self._node_groups = {}  # the ranks on this node of each group given to ``replicated``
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
        sd = torch.load(path, map_location=map_location, weights_only=False)
        return sd

    def commit(self, info: CheckpointCommitInfo):
        return True

    def is_data_parallel_writer(self, dp_rank):
        if self._single_file:  # files that are not saved through ``replicated`` have one writer
            return dp_rank == 0
        return self._writer is not None

    def replicated(self, dp_group):
        """With ``"data_parallel": "single_file"`` the ranks of ``dp_group`` save and load a file together. Every rank of
        the group must call this, and then ``save`` or ``load`` of the result."""
        if not self._single_file:
            return self
        if dp_group not in self._node_groups:
            self._node_groups[dp_group] = node_group(dp_group)
        return _ReplicatedState(dp_group, self._node_groups[dp_group], self._writer, self._verify, self._node_local)
