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

"""Online FlowRDM with complete prompt groups and cached velocity regression.

The trainer is defined at the package root to preserve its exact-resume identity.
"""

from collections import defaultdict
from dataclasses import replace

import torch

from ....contracts.reward_overlap import RANK_LOCAL_REWARD_OPTIMIZATION_OVERLAP
from ....models.backbone_features import ResolvedBackboneTap, resolve_backbone_taps
from ....samples import BaseSample, LatentState
from ....utils.dist import data_parallel_geometry
from ...abc import BaseTrainer
from ...common.context_parallel import ContextParallelTrainingCapability
from ..velocity_replay import (
    VelocityReplayLoss,
    complete_groups,
    optimize_velocity_replay,
    sample_velocity_trajectory,
    velocity_replay_identity,
    velocity_replay_terminal_state,
)
from .backbone import collect_backbone_features, pull_back_backbone
from .objective import (
    BandwidthState,
    centered_reward_weights,
    feature_matrix,
    normalize_direction,
    pair_distances,
    witness_direction,
)


def terminal_group(adapter, members: list[BaseSample]) -> LatentState:
    """Copy endpoints without retaining their source trajectories."""
    components, masks = defaultdict(list), defaultdict(list)
    for sample in members:
        state = velocity_replay_terminal_state(adapter, sample)
        for name, value in state.components.items():
            components[name].append(value.detach().to("cpu", copy=True))
        if state.active_masks is not None:
            for name, mask in state.active_masks.items():
                masks[name].append(mask.detach().to("cpu", copy=True))
    if any(len(values) != len(members) for values in masks.values()):
        raise ValueError("FlowRDM cannot mix masked and unmasked endpoints in one group")
    return LatentState(
        {name: torch.cat(values) for name, values in components.items()},
        {name: torch.cat(values) for name, values in masks.items()} if masks else None,
    )


class FlowRDMTrainer(BaseTrainer):
    """Fit sampled velocities to detached, reward-weighted MMD directions."""

    paradigm = "decoupled"
    context_parallel_training_capability = ContextParallelTrainingCapability()
    reward_optimization_overlap_contract = RANK_LOCAL_REWARD_OPTIMIZATION_OVERLAP
    runtime_child_names = ("flowrdm_bandwidth",)

    def _algorithm_runtime_child_names(self):
        return (
            type(self).runtime_child_names
            if self.training_args.flowrdm_kernel == "gaussian"
            else ()
        )

    def _initialize_snapshots(self) -> None:
        self._flowrdm_bandwidth = BandwidthState()
        self._resolved_backbone_taps: tuple[ResolvedBackboneTap, ...] = ()
        if self._algorithm_runtime_child_names():
            self.register_runtime_child("flowrdm_bandwidth", self._flowrdm_bandwidth)

    def _get_resolved_backbone_taps(self) -> tuple[ResolvedBackboneTap, ...]:
        """Return resolved taps lazily so lightweight test harnesses stay valid."""
        configured = self.training_args.flowrdm_backbone_taps
        if not configured:
            return ()
        resolved = getattr(self, "_resolved_backbone_taps", ())
        if len(resolved) != len(configured):
            resolved = resolve_backbone_taps(self.adapter, configured)
            self._resolved_backbone_taps = resolved
        return resolved

    def _validate_paradigm_dynamics(self):
        if self.training_args.flowrdm_backbone_taps:
            self._resolved_backbone_taps = resolve_backbone_taps(
                self.adapter, self.training_args.flowrdm_backbone_taps
            )

    def runtime_execution_identity_payload(self) -> dict:
        payload = {
            **super().runtime_execution_identity_payload(),
            **velocity_replay_identity(self.adapter),
            "flowrdm_latent_weight": float(self.training_args.flowrdm_latent_weight),
            "flowrdm_feature_normalization": self.training_args.flowrdm_feature_normalization,
        }
        taps = self._get_resolved_backbone_taps()
        if taps:
            payload["flowrdm_backbone_taps"] = [tap.identity_dict() for tap in taps]
        return payload

    def sample(self) -> list[BaseSample]:
        return sample_velocity_trajectory(self)

    def _groups(self, samples):
        return complete_groups(samples, self.training_args.group_size, "FlowRDM").values()

    def _representation(self, members):
        state = terminal_group(self.adapter, members)
        masks = state.active_masks or {}
        features: dict[str, torch.Tensor] = {}
        if self.training_args.flowrdm_latent_weight > 0.0:
            for name, latent in state.components.items():
                features[name] = feature_matrix(latent, masks.get(name))
        taps = self._get_resolved_backbone_taps()
        if taps:
            features.update(collect_backbone_features(self, members, state, taps))
        return state, features

    def _calibrate(self, groups) -> None:
        """Fit one bandwidth per replica and publish the complete table for resume."""
        if not self._algorithm_runtime_child_names() or self._flowrdm_bandwidth.values:
            return
        distances = defaultdict(list)
        for members in groups:
            _, features = self._representation(members)
            for name, feature in features.items():
                distances[name].append(pair_distances(feature))
        replicas, replica = data_parallel_geometry(self.accelerator)
        keys = tuple(distances)
        ratio = self.training_args.flowrdm_bandwidth_multiplier
        widths = [max(float(torch.cat(distances[name]).median()) * ratio, 1e-6) for name in keys]
        local = torch.tensor(
            [[replica, *widths]], dtype=torch.float64, device=self.accelerator.device
        )
        gathered = self.accelerator.gather(local).cpu().tolist()
        by_replica = {}
        for rank, *values in gathered:
            by_replica.setdefault(int(rank), values)
        if sorted(by_replica) != list(range(replicas)):
            raise RuntimeError(
                f"FlowRDM expected bandwidths for {replicas} replicas, received {by_replica}"
            )
        self._flowrdm_bandwidth.load_state_dict(
            {
                "values": {
                    name: [by_replica[rank][index] for rank in range(replicas)]
                    for index, name in enumerate(keys)
                }
            }
        )

    def _group_directions(self, members, replica):
        state, features = self._representation(members)
        masks = state.active_masks or {}
        rewards = torch.stack(
            [
                torch.as_tensor(sample.extra_kwargs["advantage"]).detach().cpu().reshape(())
                for sample in members
            ]
        )
        weights = centered_reward_weights(rewards)
        bandwidths = self._flowrdm_bandwidth.values
        feature_directions = {
            name: witness_direction(
                feature, weights, bandwidths[name][replica] if bandwidths else None
            )
            for name, feature in features.items()
        }
        taps = self._get_resolved_backbone_taps()
        backbone = (
            pull_back_backbone(self, members, state, feature_directions, taps) if taps else {}
        )
        latent_weight = self.training_args.flowrdm_latent_weight
        directions = {}
        for name, latent in state.components.items():
            mask = masks.get(name)
            direction = torch.zeros_like(latent, dtype=torch.float32)
            if latent_weight > 0.0:
                direction = direction + latent_weight * normalize_direction(
                    feature_directions[name].reshape_as(latent), mask
                )
            if name in backbone:
                direction = direction + backbone[name]
            directions[name] = normalize_direction(direction, mask)
        return directions

    def _prepare_directions(self, groups):
        _, replica = data_parallel_geometry(self.accelerator)
        by_sample = {}
        for members in groups:
            directions = self._group_directions(members, replica)
            for index, sample in enumerate(members):
                by_sample[sample.sampling_sample_id] = {
                    name: value[index : index + 1] for name, value in directions.items()
                }
        return by_sample

    def _optimize_partition(self, samples, loss_info, by_sample):
        components = self.adapter.trajectory_component_order

        def directions_for_batch(batch):
            return {
                name: torch.cat([by_sample[s.sampling_sample_id][name] for s in batch.samples]).to(
                    self.accelerator.device
                )
                for name in components
            }

        args = self.training_args
        return optimize_velocity_replay(
            self,
            samples,
            directions_for_batch,
            VelocityReplayLoss(
                args.flowrdm_guidance_scale,
                args.flowrdm_kl_threshold,
                args.flowrdm_reference_noise_level,
            ),
            loss_info,
            metric_prefix="flowrdm",
            velocity_sign=-1.0 if self.adapter.flow_velocity_direction == "data" else 1.0,
            restore_zero_signal=args.flowrdm_restore_zero_signal,
        )

    def optimize(self, samples: list[BaseSample]) -> None:
        groups = self._groups(samples)
        self._calibrate(groups)
        directions = self._prepare_directions(groups)
        loss_info = defaultdict(list)
        for inner_epoch in range(self.training_args.num_inner_epochs):
            ordered = self._order_samples_for_optimize(samples, inner_epoch)
            _, loss_info = self._optimize_partition(ordered, loss_info, directions)

    @classmethod
    def reward_optimization_overlap_geometry(cls, config):
        return replace(
            super().reward_optimization_overlap_geometry(config), accumulation_scope="acquisition"
        )

    def _prepare_reward_optimization_overlap(self, samples, plan):
        self._calibrate(self._groups(samples))
        return {"updates": 0, "rows": 0, "loss_info": defaultdict(list)}

    def _optimize_reward_overlap_tile(self, tile, samples, context):
        directions = self._prepare_directions(self._groups(samples))
        updates, context["loss_info"] = self._optimize_partition(
            samples, context["loss_info"], directions
        )
        context["updates"] += updates
        context["rows"] += len(samples)

    def _finalize_reward_optimization_overlap(self, context, samples):
        args = self.training_args
        expected = args.num_batches_per_epoch * len(self.adapter.get_train_step_indices())
        expected //= args.gradient_accumulation_steps
        if context["updates"] != expected or context["rows"] != len(samples):
            raise RuntimeError(
                f"FlowRDM incomplete tile stream: {context['updates']} updates, "
                f"{context['rows']}/{len(samples)} rows"
            )
        return {}
