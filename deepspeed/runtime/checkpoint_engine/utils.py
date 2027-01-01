# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from deepspeed.runtime.model_checkpointing.constants import *
from deepspeed.runtime.swap_tensor.constants import AIO_USE_GDS
from deepspeed.runtime.model_checkpointing.utils import create_data_parallel_writer_config
from deepspeed.utils import logger
from deepspeed import comm as dist
from .decoupled_checkpoint_engine import DecoupledCheckpointEngine
from .fast_checkpoint_engine import FastCheckpointEngine
from .torch_checkpoint_engine import TorchCheckpointEngine


def _check_single_file_config(config_params):
    """Raises for what ``"data_parallel": "single_file"`` cannot be combined with."""
    writer_config = config_params.checkpoint_config[CHECKPOINT_WRITER]
    conflicts = {
        f'"{CHECKPOINT_WRITER_TYPE}" other than "fast"': writer_config[CHECKPOINT_WRITER_TYPE]
        != CheckpointWriterType.FAST,
        # The process that writes has no process groups
        f'"{CHECKPOINT_WRITER_DECOUPLED}"': writer_config[CHECKPOINT_WRITER_DECOUPLED],
        # Both write what torch.save streams, which is not the same on every rank
        f'"{CHECKPOINT_SERIALIZATION}": false': not config_params.checkpoint_config[CHECKPOINT_SERIALIZATION],
        f'"{AIO_USE_GDS}"': config_params.aio_config[AIO_USE_GDS],
    }
    found = [name for name, is_set in conflicts.items() if is_set]
    if found:
        raise ValueError(f'"{CHECKPOINT_DATA_PARALLEL}": "single_file" of the checkpoint writer does not support '
                         f'{", ".join(found)}')


def create_checkpoint_engine(config_params, groups, zero_stage, has_moe_layers, optimize_dp_state):
    if config_params is not None:
        if config_params.checkpoint_config[CHECKPOINT_WRITER] is not None:
            writer_config = config_params.checkpoint_config[CHECKPOINT_WRITER]
            if writer_config[CHECKPOINT_DATA_PARALLEL] == CheckpointDataParallel.SINGLE_FILE:
                _check_single_file_config(config_params)
                optimize_dp_state = False  # which names a file after its writer: here each has its usual name
            dp_writer_config = create_data_parallel_writer_config(
                groups=groups,
                parallel_unit=writer_config[CHECKPOINT_DATA_PARALLEL],
                zero_stage=zero_stage,
                has_moe_layers=has_moe_layers)
            if writer_config[CHECKPOINT_WRITER_DECOUPLED]:
                return DecoupledCheckpointEngine(config_params, dp_writer_config, optimize_dp_state)
            else:
                return FastCheckpointEngine(config_params, dp_writer_config, optimize_dp_state)

        if config_params.datastates_config.enabled:
            try:
                from .datastates_checkpoint_engine import DataStatesCheckpointEngine
                return DataStatesCheckpointEngine(deepspeed_config=config_params, rank=dist.get_rank())
            except ImportError as err:
                logger.error(
                    f"No datastates engine found! Install from https://github.com/DataStates/datastates-llm. Will fall back to torch.save. Details: {err}"
                )
                return TorchCheckpointEngine(config_params)

    return TorchCheckpointEngine(config_params)
