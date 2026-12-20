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

"""Configuration for rank-local DiffusionART."""

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from ...contracts.sampler import (
    RANK_LOCAL_SAMPLER_SELECTION,
    SamplerSelectionContract,
    get_sampler_layout_contract,
)
from ...contracts.scheduler import (
    EULER_ODE_REPLAY_SCHEDULER_REQUIREMENT,
    SchedulerRequirement,
)
from ._base import TrainingArguments

if TYPE_CHECKING:
    from ..args import Arguments


@dataclass
class ARTTrainingArguments(TrainingArguments):
    """Scalar-reward ART; step indices refer to the actual ODE rollout."""

    sampler_selection_contract: ClassVar[SamplerSelectionContract] = RANK_LOCAL_SAMPLER_SELECTION
    scheduler_requirement: ClassVar[SchedulerRequirement] = EULER_ODE_REPLAY_SCHEDULER_REQUIREMENT
    algorithm_display_name: ClassVar[str] = "ART"
    trainer_type: Literal["art"] = field(default="art")
    group_size: int = field(default=4)
    ema_decay: float = field(default=0.0)
    latent_storage_dtype: str = field(default="float32")
    gradient_step_per_epoch: int = field(default=2)
    num_inner_epochs: int = field(default=1)
    global_std: bool = field(default=False)
    advantage_aggregation: Literal["sum", "gdpo"] = field(default="gdpo")
    endpoint_guidance_scale: float = field(
        default=1.0, metadata={"help": "Magnitude of normalized endpoint covariance guidance."}
    )
    kl_threshold: float = field(
        default=1e-5,
        metadata={"help": "Reference-transition KL threshold for the directional trust mask."},
    )
    reference_noise_level: float = field(
        default=0.8,
        metadata={
            "help": "Virtual Flow-SDE noise for the ODE trust metric; does not change sampling."
        },
    )
    epsilon: float = field(
        default=1e-5,
        metadata={"help": "Numerical floor for reward direction and transition variance."},
    )
    kl_beta: float = field(
        default=0.0,
        metadata={
            "help": "Coefficient of the frozen-reference velocity MSE; 0 disables the term "
            "and its reference forward."
        },
    )
    kl_type: Literal["v-based"] = field(
        default="v-based",
        metadata={"help": "Reference comparison space; ART regresses velocity, so 'v-based'."},
    )

    def __post_init__(self) -> None:
        if self.trainer_type != "art":
            raise ValueError("ARTTrainingArguments requires trainer_type='art'")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError(f"ART requires group_size >= 2, received {self.group_size!r}")
        if self.kl_type != "v-based":
            raise ValueError(f"ART supports kl_type='v-based' only, received {self.kl_type!r}")
        for name in (
            "endpoint_guidance_scale",
            "kl_threshold",
            "reference_noise_level",
            "epsilon",
            "kl_beta",
        ):
            value = float(getattr(self, name))
            positive = name in ("reference_noise_level", "epsilon")
            if not math.isfinite(value) or value < 0 or (positive and value == 0):
                domain = "positive" if positive else "non-negative"
                raise ValueError(f"{name} must be finite and {domain}, received {value!r}")
            setattr(self, name, value)
        super().__post_init__()

    def validate_configuration(self, args: "Arguments") -> None:
        """Require matching rollout/replay forwards and complete local groups."""
        super().validate_configuration(args)
        if args.acceleration_args.rollout:
            raise ValueError(
                "ART requires matching rollout/replay forwards; rollout-only accelerators are unsupported"
            )
        if not get_sampler_layout_contract(args.data_args.sampler_type).groups_are_rank_local:
            raise ValueError("ART requires a rank_local/group_contiguous sampler")

    def get_num_train_timesteps(self, args: Any) -> int:
        """Count selected replay positions for shared accumulation geometry."""
        return args.scheduler_args.get_num_replay_steps(self.num_inference_steps)
