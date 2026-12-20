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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal

from ...contracts.sampler import (
    RANK_LOCAL_SAMPLER_SELECTION,
    SamplerSelectionContract,
    get_sampler_layout_contract,
)
from ...contracts.scheduler import (
    STEP_VELOCITY_REPLAY_SCHEDULER_REQUIREMENT,
    SchedulerRequirement,
)
from ._backbone_taps import (
    VALID_POOL_KINDS,
    VALID_STREAM_KINDS,
    BackboneTapConfig,
    PoolKind,
    StreamKind,
    coerce_backbone_taps,
    require_positive_int,
    require_real,
)
from ._base import TrainingArguments

if TYPE_CHECKING:
    from ..args import Arguments

__all__ = [
    "BackboneTapConfig",
    "FlowRDMTrainingArguments",
    "PoolKind",
    "StreamKind",
    "VALID_POOL_KINDS",
    "VALID_STREAM_KINDS",
]


@dataclass
class FlowRDMTrainingArguments(TrainingArguments):
    """Replay velocities against reward-weighted endpoint directions."""

    sampler_selection_contract: ClassVar[SamplerSelectionContract] = RANK_LOCAL_SAMPLER_SELECTION
    scheduler_requirement: ClassVar[SchedulerRequirement] = (
        STEP_VELOCITY_REPLAY_SCHEDULER_REQUIREMENT
    )
    trainer_type: Literal["flowrdm"] = "flowrdm"
    group_size: int = 4
    ema_decay: float = 0.0
    latent_storage_dtype: str = "float32"
    gradient_step_per_epoch: int = 2
    global_std: bool = False
    advantage_aggregation: Literal["sum", "gdpo"] = "sum"
    kernel: Literal["gaussian", "linear"] = "gaussian"
    latent_weight: float = 1.0
    backbone_taps: tuple[BackboneTapConfig, ...] = field(default_factory=tuple)
    feature_normalization: Literal["joint", "per_tap"] = "joint"
    bandwidth_multiplier: float = 0.5
    endpoint_guidance_scale: float = 1.0
    kl_threshold: float = 1e-5
    reference_noise_level: float = 0.8
    feature_batch_size: int | None = None

    @property
    def requires_ref_model(self) -> bool:
        """Declare the frozen base weights whenever backbone taps are configured."""
        return bool(self.backbone_taps)

    def __post_init__(self) -> None:
        if self.trainer_type != "flowrdm":
            raise ValueError("FlowRDMTrainingArguments requires trainer_type='flowrdm'")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError(f"FlowRDM requires group_size >= 2, received {self.group_size!r}")
        if self.kernel not in {"gaussian", "linear"}:
            raise ValueError(f"Invalid FlowRDM kernel {self.kernel!r}")
        self.latent_weight = require_real(self.latent_weight, "latent_weight")
        if self.latent_weight < 0.0:
            raise ValueError(f"latent_weight must be >= 0, received {self.latent_weight!r}")
        self.backbone_taps = coerce_backbone_taps(self.backbone_taps)
        for index, tap in enumerate(self.backbone_taps):
            if tap.sigma is None:
                raise ValueError(
                    f"FlowRDM backbone_taps[{index}] requires an explicit sigma in (0, 1), "
                    "received sigma=None"
                )
        if self.latent_weight == 0.0 and not self.backbone_taps:
            raise ValueError(
                "FlowRDM requires at least one representation: set latent_weight > 0 "
                "or provide one or more entries in backbone_taps"
            )
        if self.feature_normalization not in {"joint", "per_tap"}:
            raise ValueError(
                f"Invalid feature_normalization {self.feature_normalization!r}; "
                "expected 'joint' or 'per_tap'"
            )
        if self.feature_batch_size is not None:
            require_positive_int(self.feature_batch_size, "feature_batch_size")
        for name in (
            "bandwidth_multiplier",
            "endpoint_guidance_scale",
            "kl_threshold",
            "reference_noise_level",
        ):
            value = require_real(getattr(self, name), name)
            if value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, received {value!r}")
            setattr(self, name, value)
        super().__post_init__()

    def validate_configuration(self, args: "Arguments") -> None:
        """Require complete groups, replayable velocities, and valid backbone taps."""
        super().validate_configuration(args)
        if not get_sampler_layout_contract(args.data_args.sampler_type).groups_are_rank_local:
            raise ValueError("FlowRDM requires a rank_local/group_contiguous sampler")
        if args.acceleration_args.rollout:
            raise ValueError("FlowRDM requires identical rollout and replay model forwards")
        if self.backbone_taps:
            # Circular import guard: models.abc imports hparams at module load time.
            from ...models.backbone_features import validate_backbone_taps_for_adapter_class
            from ...models.registry import get_model_adapter_class

            adapter_cls = get_model_adapter_class(args.model_args.model_type)
            validate_backbone_taps_for_adapter_class(adapter_cls, self.backbone_taps)

    def get_num_train_timesteps(self, args: "Arguments") -> int:
        return args.scheduler_args.get_num_replay_steps(self.num_inference_steps)
