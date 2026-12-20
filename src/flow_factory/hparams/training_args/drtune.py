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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal

from ...contracts.execution import DIFFERENTIABLE_REWARD_EXECUTION_CONTRACT, ExecutionContract
from ...contracts.scheduler import (
    EULER_ODE_UNROLL_SCHEDULER_REQUIREMENT,
    SchedulerRequirement,
)
from ._base import TrainingArguments

if TYPE_CHECKING:
    from ..args import Arguments


@dataclass
class DRTuneTrainingArguments(TrainingArguments):
    """Differentiate K equally spaced Euler predictions."""

    execution_contract: ClassVar[ExecutionContract] = DIFFERENTIABLE_REWARD_EXECUTION_CONTRACT
    scheduler_requirement: ClassVar[SchedulerRequirement] = EULER_ODE_UNROLL_SCHEDULER_REQUIREMENT
    trainer_type: Literal["drtune"] = "drtune"
    group_size: int = 1
    ema_decay: float = 0.0
    latent_storage_dtype: str = "float32"
    drtune_backprop_steps: int = field(
        default=1,
        metadata={
            "help": "Number of equally spaced Euler denoiser predictions with parameter gradients."
        },
    )
    drtune_stop_step_range: tuple[int, int] | None = field(
        default=None,
        metadata={
            "help": "Inclusive range of visited Euler prediction counts for clean projection."
        },
    )

    def validate_configuration(self, args: "Arguments") -> None:
        """Validate Euler ODE reward-gradient requirements before model loading."""
        super().validate_configuration(args)
        steps = self.drtune_backprop_steps
        if type(steps) is not int or not 1 <= steps <= self.num_inference_steps:
            raise ValueError(
                f"drtune_backprop_steps must be in [1, {self.num_inference_steps}], received {steps!r}"
            )
        stop = self.drtune_stop_step_range
        if stop is not None and (
            not isinstance(stop, (tuple, list))
            or len(stop) != 2
            or any(type(count) is not int for count in stop)
            or not steps <= stop[0] <= stop[1] <= self.num_inference_steps
        ):
            raise ValueError(
                "drtune_stop_step_range must contain two inclusive prediction counts "
                f"with {steps} <= minimum <= maximum <= {self.num_inference_steps}, "
                f"received {stop!r}"
            )
        if args.acceleration_args.rollout:
            raise ValueError("DRTune requires matching generation and differentiable sampling")
        # Circular import: models.abc imports hparams.
        from ...models.registry import get_model_adapter_class

        adapter_cls = get_model_adapter_class(args.model_args.model_type)
        targeted_decoders = set(args.model_args.target_components).intersection(
            adapter_cls.differentiable_decode_modules
        )
        if targeted_decoders:
            raise ValueError(
                f"DRTune requires frozen decoders, targeted={sorted(targeted_decoders)}"
            )

    def get_reward_gradient_fields(self, args: "Arguments") -> tuple[str, ...]:
        """Use the selected adapter's qualified differentiable media fields."""
        # Circular import: models.abc imports hparams.
        from ...models.registry import get_model_adapter_class

        return get_model_adapter_class(args.model_args.model_type).differentiable_decode_fields
