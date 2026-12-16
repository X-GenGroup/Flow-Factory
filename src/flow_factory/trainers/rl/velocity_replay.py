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

"""Replay on-policy velocities against frozen endpoint directions."""

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ...samples import BaseSample, LatentState, StackedSampleBatch
from ...samples.identity import GroupKey, sample_group_key
from ...utils.noise_schedule import flow_match_sigma
from ...utils.trajectory_collector import compute_trajectory_indices
from ..common.forward_kwargs import reference_forward_kwargs, replay_forward_kwargs
from .art_objective import art_objective, reference_velocity_mse

if TYPE_CHECKING:
    from ...models.abc import BaseAdapter
    from ..abc import BaseTrainer


def sample_velocity_trajectory(trainer: "BaseTrainer") -> list[BaseSample]:
    indices = compute_trajectory_indices(
        train_timestep_indices=trainer.adapter.get_train_step_indices(),
        num_inference_steps=trainer.training_args.num_inference_steps,
        include_terminal=True,
    )
    return trainer.generate_samples(
        reward_buffer=trainer.reward_buffer,
        compute_log_prob=False,
        trajectory_indices=indices,
        extra_call_back_kwargs=["velocity"],
    )


def velocity_replay_state(
    adapter: "BaseAdapter", batch: StackedSampleBatch, state: LatentState
) -> LatentState:
    """Bind adapter-declared active coordinates to the velocity matching objective."""
    fields: Mapping[str, str] = getattr(adapter, "velocity_replay_mask_fields", {})
    if not fields:
        return state
    masks = dict(state.active_masks or {})
    for component, field in fields.items():
        mask = batch[field].to(device=state.components[component].device, dtype=torch.bool)
        masks[component] = mask if component not in masks else masks[component] & mask
    return LatentState(state.components, active_masks=masks)


def velocity_replay_terminal_state(adapter: "BaseAdapter", sample: BaseSample) -> LatentState:
    """Read the terminal state and apply the same mask as the velocity loss."""
    batch = BaseSample.stack([sample])
    return velocity_replay_state(adapter, batch, adapter.get_terminal_state(batch))


def velocity_replay_identity(adapter: "BaseAdapter") -> dict:
    """Include additional objective masks in the exact-resume identity."""
    fields: Mapping[str, str] = getattr(adapter, "velocity_replay_mask_fields", {})
    return {"velocity_replay_mask_fields": dict(fields)} if fields else {}


def complete_groups(
    samples: list[BaseSample], group_size: int, algorithm: str
) -> dict[GroupKey, list[BaseSample]]:
    groups = defaultdict(list)
    for sample in samples:
        if sample.sampling_group_id is None:
            raise ValueError(f"{algorithm} requires a planned sampling_group_id on every sample")
        groups[sample_group_key(sample)].append(sample)
    expected = list(range(group_size))
    for key, members in groups.items():
        member_ids = [sample.sampling_group_member_id for sample in members]
        if any(member is None for member in member_ids) or sorted(member_ids) != expected:
            raise ValueError(
                f"{algorithm} requires exactly one member 0..K-1 for group {key}; received {member_ids}"
            )
    return groups


@dataclass(frozen=True)
class VelocityReplayLoss:
    """Scalar controls shared by the two endpoint-guided regression objectives."""

    guidance_scale: float
    kl_threshold: float
    reference_noise_level: float
    epsilon: float = 1e-5
    kl_beta: float = 0.0


def optimize_velocity_replay(
    trainer: "BaseTrainer",
    samples: list[BaseSample],
    directions_for_batch: Callable[[StackedSampleBatch], dict[str, torch.Tensor]],
    settings: VelocityReplayLoss,
    loss_info: dict,
    *,
    metric_prefix: str,
    velocity_sign: float,
    restore_zero_signal: bool = False,
) -> tuple[int, dict]:
    """Run the same cached-velocity replay and gradient windows for ART and FlowRDM."""
    adapter = trainer.adapter
    components = adapter.trajectory_component_order
    indices = adapter.get_train_step_indices().tolist()
    adapter.train()
    updates = 0
    for batch in trainer._iter_prefetched_batches(
        samples, trainer.training_args.per_device_batch_size
    ):
        directions = directions_for_batch(batch)
        for index in indices:
            with trainer.accumulate_gradients():
                replay = adapter.get_replay_step(batch, index)
                old = adapter.get_replay_callback(batch, index, "velocity")
                with trainer.autocast():
                    output = adapter.forward_state(
                        batch=batch,
                        state=replay.state,
                        times=replay.times,
                        next_state=replay.next_state,
                        compute_log_prob=False,
                        return_fields=("velocity", "dt"),
                        **replay_forward_kwargs(trainer, batch),
                    )
                reference = None
                if settings.kl_beta > 0:
                    with torch.no_grad(), adapter.use_ref_parameters(), trainer.autocast():
                        reference = adapter.forward_state(
                            batch=batch,
                            state=replay.state,
                            times=replay.times,
                            next_state=replay.next_state,
                            compute_log_prob=False,
                            return_fields=("velocity",),
                            **reference_forward_kwargs(trainer, batch),
                        ).velocity
                component_losses, component_kl = [], []
                masks = velocity_replay_state(adapter, batch, replay.state).active_masks or {}
                for name in components:
                    mask = masks.get(name)
                    terms = art_objective(
                        velocity_sign * output.velocity.components[name],
                        velocity_sign * old.components[name],
                        directions[name],
                        flow_match_sigma(replay.times.timestep[name]),
                        output.dt[name],
                        guidance_scale=settings.guidance_scale,
                        kl_threshold=settings.kl_threshold,
                        reference_noise_level=settings.reference_noise_level,
                        epsilon=settings.epsilon,
                        active_mask=mask,
                        restore_zero_signal=restore_zero_signal,
                    )
                    component_losses.append(terms["per_sample_loss"])
                    loss_info[f"{metric_prefix}_keep_fraction/{name}"].append(
                        terms["keep"].float().mean()
                    )
                    loss_info[f"{metric_prefix}_reference_kl/{name}"].append(terms["kl"].mean())
                    if reference is not None:
                        component_kl.append(
                            reference_velocity_mse(
                                velocity_sign * output.velocity.components[name],
                                velocity_sign * reference.components[name],
                                mask,
                            )
                        )
                loss = torch.stack(component_losses).mean()
                if reference is not None:
                    kl_div = torch.stack(component_kl).mean()
                    kl_loss = settings.kl_beta * kl_div
                    loss = loss + kl_loss
                    loss_info["kl_div"].append(kl_div.detach())
                    loss_info["kl_loss"].append(kl_loss.detach())
                loss_info["loss"].append(loss.detach())
                trainer._backward_full_output_loss(loss)
                if trainer.accelerator.sync_gradients:
                    loss_info = trainer._apply_optimizer_step(loss_info)
                    updates += 1
    return updates, loss_info
