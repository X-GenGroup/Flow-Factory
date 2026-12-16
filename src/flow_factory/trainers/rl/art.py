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

"""DiffusionART on complete rank-local groups and stored ODE trajectories."""

from collections import defaultdict
from dataclasses import replace
from typing import ClassVar

import torch

from ...contracts.reward_overlap import RANK_LOCAL_REWARD_OPTIMIZATION_OVERLAP
from ...samples import BaseSample
from ...samples.identity import GroupKey, sample_group_key
from ...scheduler.minimax_h3 import MiniMaxH3SDEScheduler
from ..abc import BaseTrainer
from ..common.context_parallel import ContextParallelTrainingCapability
from ..common.euler_reward import validate_euler_ode_schedulers
from .art_objective import endpoint_guidance
from .velocity_replay import (
    VelocityReplayLoss,
    complete_groups,
    optimize_velocity_replay,
    sample_velocity_trajectory,
    velocity_replay_identity,
    velocity_replay_terminal_state,
)


def _group_key(sample: BaseSample) -> GroupKey:
    """Use the sampler's identity, never prompt text or rank-local batch position."""
    if sample.sampling_group_id is None:
        raise ValueError("ART requires a planned sampling_group_id on every sample")
    return sample_group_key(sample)


class DiffusionARTTrainer(BaseTrainer):
    """Configurable replay passes against one frozen rollout anchor.

    This is ODE velocity regression, not a transition likelihood objective. The
    existing decoupled execution category is used, with stricter rollout parity
    checks because ART consumes actual rollout states and their saved velocities.
    Only acquisition-boundary checkpoints are resumable; guidance is ephemeral.
    """

    reward_optimization_overlap_contract = RANK_LOCAL_REWARD_OPTIMIZATION_OVERLAP
    _art_velocity_sign = 1.0
    paradigm = "decoupled"
    context_parallel_training_capability: ClassVar[ContextParallelTrainingCapability] = (
        ContextParallelTrainingCapability()
    )

    def _validate_paradigm_dynamics(self):
        """The trust metric is defined for this concrete Euler ODE convention."""
        validate_euler_ode_schedulers(self.adapter, algorithm_name="ART")

        # Stored H3 velocity points toward data; normalize both policy and anchor
        # to dx/dsigma before applying the shared loss and virtual transition metric.
        self._art_velocity_sign = (
            -1.0 if isinstance(self.adapter.scheduler, MiniMaxH3SDEScheduler) else 1.0
        )

    def runtime_execution_identity_payload(self) -> dict:
        return {
            **super().runtime_execution_identity_payload(),
            **velocity_replay_identity(self.adapter),
        }

    def sample(self) -> list[BaseSample]:
        """Store selected states, terminal endpoints and the actual rollout velocity."""
        return sample_velocity_trajectory(self)

    def _group_guidance(
        self, samples: list[BaseSample], component: str = "latent"
    ) -> dict[GroupKey, torch.Tensor]:
        """Aggregate complete groups before shuffling or optimizer microbatching."""
        groups = complete_groups(samples, self.training_args.group_size, "ART")
        result = {}
        for key, members in groups.items():
            # A terminal view may retain its entire stacked CPU trajectory.
            # Copy each endpoint before stacking the next member, bounding that
            # temporary residency to one trajectory plus the group endpoints.
            endpoints, masks = [], []
            for sample in members:
                state = velocity_replay_terminal_state(self.adapter, sample)
                latent = state.components[component]
                endpoints.append(latent.detach().to("cpu", copy=True))
                masks.append(
                    None
                    if state.active_masks is None
                    else torch.broadcast_to(state.active_masks[component], latent.shape).to(
                        "cpu", copy=True
                    )
                )
                del state, latent
            if any(m is not None for m in masks) and not all(m is not None for m in masks):
                raise ValueError(f"ART group {key} mixes masked and unmasked endpoints")
            mask = None if masks[0] is None else torch.cat(masks)
            endpoints = torch.cat(endpoints)
            rewards = torch.stack(
                [
                    torch.as_tensor(s.extra_kwargs["advantage"]).detach().cpu().reshape(())
                    for s in members
                ]
            )
            result[key] = endpoint_guidance(
                endpoints, rewards, epsilon=self.training_args.art_epsilon, active_mask=mask
            )
        return result

    def optimize(self, samples: list[BaseSample]) -> None:
        """Replay each configured inner epoch using the shared optimizer schedule."""
        expected_rows = (
            self.training_args.num_batches_per_epoch * self.training_args.per_device_batch_size
        )
        if len(samples) != expected_rows:
            raise ValueError(
                f"ART requires {expected_rows} acquired samples, received {len(samples)}"
            )
        loss_info = defaultdict(list)
        for inner_epoch in range(self.training_args.num_inner_epochs):
            ordered = self._order_samples_for_optimize(samples, inner_epoch)
            _, loss_info = self._optimize_partition(ordered, loss_info)

    @classmethod
    def reward_optimization_overlap_geometry(cls, config):
        """Let group tiles share an acquisition-wide accumulation window."""
        return replace(
            super().reward_optimization_overlap_geometry(config), accumulation_scope="acquisition"
        )

    def _prepare_reward_optimization_overlap(self, samples, plan):
        """Keep one update counter across complete-group reward tiles."""
        return {"updates": 0, "rows": 0, "loss_info": defaultdict(list)}

    def _optimize_reward_overlap_tile(self, tile, samples, context):
        """Accumulate a ready group tile without closing an artificial update window."""
        updates, metrics = self._optimize_partition(samples, context["loss_info"])
        context["updates"] += updates
        context["rows"] += len(samples)
        context["loss_info"] = metrics

    def _finalize_reward_optimization_overlap(self, context, samples):
        """Check the resolved accumulation schedule and one visit per acquired row."""
        expected_updates = (
            self.training_args.num_batches_per_epoch * len(self.adapter.get_train_step_indices())
        ) // self.training_args.gradient_accumulation_steps
        if context["updates"] != expected_updates or context["rows"] != len(samples):
            raise RuntimeError(
                f"ART incomplete tile stream: {context['updates']} updates, {context['rows']}/{len(samples)} rows"
            )
        return {}

    def _optimize_partition(self, ordered, loss_info):
        """Consume complete groups using saved anchors and the shared accumulator."""
        components = self.adapter.trajectory_component_order
        guidance = {name: self._group_guidance(ordered, name) for name in components}

        def directions_for_batch(batch):
            return {
                name: torch.cat([guidance[name][_group_key(s)] for s in batch.samples]).to(
                    self.accelerator.device
                )
                for name in components
            }

        args = self.training_args
        return optimize_velocity_replay(
            self,
            ordered,
            directions_for_batch,
            VelocityReplayLoss(
                args.art_guidance_scale,
                args.art_kl_threshold,
                args.art_reference_noise_level,
                args.art_epsilon,
                args.kl_beta,
            ),
            loss_info,
            metric_prefix="art",
            velocity_sign=self._art_velocity_sign,
        )
