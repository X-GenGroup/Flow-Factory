# Copyright 2026 Jayce-Ping
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration for online representation distribution matching."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

from ...contracts.sampler import (
    RANK_LOCAL_SAMPLER_SELECTION,
    SamplerSelectionContract,
    get_sampler_layout_contract,
)
from ._base import TrainingArguments

if TYPE_CHECKING:
    from ..args import Arguments


@dataclass
class FlowRDMTrainingArguments(TrainingArguments):
    """Replay velocities against reward-weighted endpoint directions."""

    sampler_selection_contract: ClassVar[SamplerSelectionContract] = RANK_LOCAL_SAMPLER_SELECTION
    trainer_type: Literal["flowrdm"] = "flowrdm"
    group_size: int = 4
    ema_decay: float = 0.0
    latent_storage_dtype: str = "float32"
    gradient_step_per_epoch: int = 2
    global_std: bool = False
    advantage_aggregation: Literal["sum", "gdpo"] = "sum"
    flowrdm_kernel: Literal["gaussian", "linear"] = "gaussian"
    flowrdm_representation: Literal["latent", "backbone"] = "latent"
    flowrdm_bandwidth_multiplier: float = 0.5
    flowrdm_guidance_scale: float = 1.0
    flowrdm_kl_threshold: float = 1e-5
    flowrdm_reference_noise_level: float = 0.8
    flowrdm_feature_batch_size: int = 2
    flowrdm_restore_zero_signal: bool = False

    @property
    def requires_ref_model(self) -> bool:
        """Declare the frozen base weights used by the backbone representation."""
        return self.flowrdm_representation == "backbone"

    def __post_init__(self) -> None:
        if self.trainer_type != "flowrdm":
            raise ValueError("FlowRDMTrainingArguments requires trainer_type='flowrdm'")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError(f"FlowRDM requires group_size >= 2, received {self.group_size!r}")
        if self.flowrdm_kernel not in {"gaussian", "linear"}:
            raise ValueError(f"Invalid FlowRDM kernel {self.flowrdm_kernel!r}")
        if self.flowrdm_representation not in {"latent", "backbone"}:
            raise ValueError(f"Invalid FlowRDM representation {self.flowrdm_representation!r}")
        if type(self.flowrdm_feature_batch_size) is not int or self.flowrdm_feature_batch_size < 1:
            raise ValueError("flowrdm_feature_batch_size must be a positive integer")
        for name in (
            "flowrdm_bandwidth_multiplier",
            "flowrdm_guidance_scale",
            "flowrdm_kl_threshold",
            "flowrdm_reference_noise_level",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, received {value!r}")
        super().__post_init__()

    def validate_configuration(self, args: "Arguments") -> None:
        """Require complete groups and replayable rollout velocities."""
        if not get_sampler_layout_contract(args.data_args.sampler_type).groups_are_rank_local:
            raise ValueError("FlowRDM requires a rank_local/group_contiguous sampler")
        if args.acceleration_args.rollout:
            raise ValueError("FlowRDM requires identical rollout and replay model forwards")
        args.scheduler_args.validate_replay_selection(self.num_inference_steps)

    def get_num_train_timesteps(self, args: "Arguments") -> int:
        return args.scheduler_args.get_num_replay_steps(self.num_inference_steps)
