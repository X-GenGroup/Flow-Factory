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

"""DRaFT-K on an Euler flow sampling chain."""

from collections.abc import Callable
from typing import overload

import torch

from ...contracts.execution import DIFFERENTIABLE_REWARD_EXECUTION_CONTRACT
from ...data_utils.loader import coordinated_sharded_preprocessing
from ...models.auxiliary_fsdp import (
    prepare_reward_gradient_auxiliaries,
    prepare_sharded_preprocessing,
    sharded_preprocessing_roots,
)
from ...samples import BaseSample, LatentState, StackedSampleBatch
from ..abc import BaseTrainer
from ..common.context_parallel import ContextParallelTrainingCapability
from ..common.euler_reward import (
    EulerSchedule,
    acquire_euler_inputs,
    detach_latent_state,
    optimize_euler_reward,
    sample_euler_endpoint,
    validate_euler_ode_schedulers,
)
from ..common.reward_gradient import scorer_identity


@overload
def unroll_sampling_suffix(
    initial: torch.Tensor,
    timesteps: torch.Tensor,
    steps: int,
    advance: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor: ...


@overload
def unroll_sampling_suffix(
    initial: LatentState,
    timesteps: EulerSchedule,
    steps: int,
    advance: Callable[..., LatentState],
) -> LatentState: ...


def unroll_sampling_suffix(initial, timesteps, steps: int, advance):
    """Apply one policy across the schedule, preserving only suffix derivatives."""
    if isinstance(timesteps, EulerSchedule):
        total = timesteps.num_steps
        if not 1 <= steps <= total:
            raise ValueError(f"expected DRaFT-K in [1, {total}], received {steps}")
        state = detach_latent_state(initial)
        cut = total - steps
        for index in range(total):
            step_times = timesteps.times_at(index, terminal=index + 1 == total)
            if index < cut:
                with torch.no_grad():
                    state = advance(state, step_times)
            else:
                state = advance(state, step_times)
        return state

    total = timesteps.shape[-1]
    if not 1 <= steps <= total:
        raise ValueError(f"expected DRaFT-K in [1, {total}], received {steps}")
    latent = initial.detach()
    cut = total - steps
    for index in range(total):
        current = timesteps[..., index]
        following = timesteps[..., index + 1] if index + 1 < total else torch.zeros_like(current)
        if index < cut:
            with torch.no_grad():
                latent = advance(latent, current, following)
        else:
            latent = advance(latent, current, following)
    return latent


class DRaFTTrainer(BaseTrainer):
    """Score the differentiably sampled endpoint through frozen auxiliaries."""

    execution_contract = DIFFERENTIABLE_REWARD_EXECUTION_CONTRACT
    paradigm = "decoupled"
    context_parallel_training_capability = ContextParallelTrainingCapability()

    @classmethod
    def validate_adapter_class_execution_contract(cls, adapter_cls: type) -> None:
        """Require qualified model-owned input-gradient decoding before loading."""
        super().validate_adapter_class_execution_contract(adapter_cls)
        if not adapter_cls.differentiable_decode_fields:
            raise ValueError(
                f"DRaFT-K requires declared input-gradient decoding, received {adapter_cls.__name__}"
            )

    def _validate_paradigm_dynamics(self) -> None:
        validate_euler_ode_schedulers(self.adapter, algorithm_name="DRaFT-K")

    def runtime_execution_identity_payload(self) -> dict:
        """Bind the realized differentiable score and initial-state acquisition."""
        identity = super().runtime_execution_identity_payload()
        identity["differentiable_scorers"] = scorer_identity(self.reward_models)
        identity["differentiable_decode_fields"] = self.adapter.differentiable_decode_fields
        identity["draft_acquisition"] = "initial_latent_and_euler_schedule"
        if getattr(self, "_sharded_auxiliaries", ()):
            identity["sharded_auxiliaries"] = self._sharded_auxiliaries
        return identity

    def _initialize_snapshots(self) -> None:
        super()._initialize_snapshots()
        for name in self.adapter.differentiable_decode_modules:
            self.adapter._require_component(name).eval().requires_grad_(False)
        self._sharded_auxiliaries = prepare_reward_gradient_auxiliaries(self)

    def _init_dataloader(self):
        roots = sharded_preprocessing_roots(self.adapter)
        if not roots:
            return super()._init_dataloader()
        with coordinated_sharded_preprocessing(
            lambda: prepare_sharded_preprocessing(self.adapter, roots)
        ):
            return super()._init_dataloader()

    def sample(self) -> list[BaseSample]:
        """Acquire only initial noise, conditioning and the native schedule."""
        return acquire_euler_inputs(self)

    def _sample_endpoint(self, batch: StackedSampleBatch) -> LatentState:
        def unroll(initial: LatentState, schedule: EulerSchedule, advance):
            return unroll_sampling_suffix(
                initial, schedule, self.training_args.draft_backprop_steps, advance
            )

        return sample_euler_endpoint(self, batch, unroll)

    def optimize(self, samples: list[BaseSample]) -> None:
        """Differentiate one complete suffix and reward per accumulated microstep."""
        optimize_euler_reward(
            self,
            samples,
            lambda batch, _inner_epoch, _batch_index: (self._sample_endpoint(batch), {}),
        )
