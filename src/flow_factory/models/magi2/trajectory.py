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

"""Independent video/audio clocks, stochastic transitions and sparse replay storage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ...samples import (
    ComponentTimes,
    LatentState,
    MultiModalStepOutput,
    StructuredTrajectory,
    unstack_structured_trajectories,
)
from ...scheduler import SchedulerGroup
from ...utils.noise_schedule import flow_match_sigma
from ..component_reduction import reduce_component_log_probs

ORDER = ("video", "audio")
VIDEO_SHIFT = 7.0
AUDIO_SHIFT = 3.0
CALLBACKS = {
    "next_latents": "next_state",
    "next_latents_mean": "next_state_mean",
    "velocity": "velocity",
}


def training_times(t: torch.Tensor) -> ComponentTimes:
    """Undo the primary shift before applying the audio shift to the same noise clock."""
    if t.ndim != 1:
        raise ValueError(f"MAGI-2 expects one primary timestep per sample, received {t.shape}")
    video = flow_match_sigma(t)
    audio = AUDIO_SHIFT * video / (VIDEO_SHIFT + (AUDIO_SHIFT - VIDEO_SHIFT) * video)
    zeros = {name: torch.zeros_like(video) for name in ORDER}
    return ComponentTimes(
        {"video": t, "audio": audio * 1000}, zeros, {"video": video, "audio": audio}, zeros
    )


def step(
    schedulers: SchedulerGroup,
    state: LatentState,
    times: ComponentTimes,
    velocity: LatentState,
    next_state: LatentState | None,
    compute_log_prob: bool,
    return_fields: Sequence[str],
    noise_level: float | None,
) -> MultiModalStepOutput:
    """Use the same transition math and precision for generation and replay."""
    if not compute_log_prob and next_state is None and tuple(return_fields) == ("velocity",):
        return MultiModalStepOutput(velocity=velocity)
    fields = list(
        return_fields or ("next_latents", "next_latents_mean", "std_dev_t", "dt", "velocity")
    )
    if compute_log_prob and "log_prob" not in fields:
        fields.append("log_prob")
    results = {}
    for name in ORDER:
        latent = state.components[name]
        results[name] = schedulers[name].step(
            velocity=velocity.components[name].to(latent),
            latents=latent,
            timestep=times.timestep[name],
            timestep_next=times.next_timestep[name],
            sigma=times.sigma[name],
            sigma_next=times.next_sigma[name],
            next_latents=None if next_state is None else next_state.components[name],
            compute_log_prob=compute_log_prob,
            noise_level=noise_level,
            return_kwargs=fields,
        )

    def collect(field: str):
        if field not in fields:
            return None
        return {name: getattr(results[name], field) for name in ORDER}

    probs = collect("log_prob") if compute_log_prob else None
    dofs = {n: state.components[n][0].numel() for n in ORDER}
    return MultiModalStepOutput(
        velocity=velocity,
        next_state=LatentState(collect("next_latents")) if "next_latents" in fields else None,
        next_state_mean=(
            LatentState(collect("next_latents_mean")) if "next_latents_mean" in fields else None
        ),
        std_dev_t=collect("std_dev_t"),
        dt=collect("dt"),
        component_log_probs=probs,
        log_prob=None if probs is None else reduce_component_log_probs(probs, dofs),
    )


def _index_map(length: int, positions: list[int]) -> torch.Tensor:
    result = torch.full((length,), -1, dtype=torch.long)
    result[positions] = torch.arange(len(positions))
    return result


def _stack(values: list[LatentState]) -> dict[str, torch.Tensor]:
    return {name: torch.stack([v.components[name] for v in values], dim=1) for name in ORDER}


def denoise(
    adapter: Any,
    state: LatentState,
    prompt_embeds: torch.Tensor,
    frame_rate: float,
    steps: int,
    indices: list[int] | str | None,
    compute_log_prob: bool,
    callback_fields: Sequence[str],
    initial_state_only: bool,
) -> tuple[LatentState, StructuredTrajectory | None]:
    """Collect states at T+1 boundaries and likelihoods/callbacks at T transitions."""
    if indices == "all":
        positions = list(range(steps + 1))
    elif indices is None:
        positions = []
    elif isinstance(indices, list) and all(
        type(i) is int and -steps - 1 <= i <= steps for i in indices
    ):
        positions = sorted(i % (steps + 1) for i in indices)
        if len(set(positions)) != len(positions):
            raise ValueError(f"Duplicate MAGI-2 trajectory positions in {indices}")
    else:
        raise ValueError(f"Invalid trajectory_indices={indices!r} for {steps} transitions")
    if unknown := set(callback_fields) - CALLBACKS.keys():
        raise ValueError(f"Unknown MAGI-2 trajectory callback fields {unknown}")
    if initial_state_only and (positions != [0] or compute_log_prob or callback_fields):
        raise ValueError(
            "MAGI-2 initial_state_only requires trajectory_indices=[0] without transition data"
        )
    transitions = [i for i in positions if i < steps]
    schedule = {}
    for name, scheduler in adapter.scheduler_group.items():
        scheduler.set_timesteps(steps, device=state.components[name].device)
        if len(scheduler.sigmas) != steps + 1:
            raise ValueError(
                f"Expected {steps+1} {name} sigma boundaries, got {len(scheduler.sigmas)}"
            )
        schedule[name] = (scheduler.sigmas * 1000, scheduler.sigmas)
    states, logs, component_logs = [], [], {n: [] for n in ORDER}
    callbacks = {field: [] for field in callback_fields}
    for i in range(steps):
        if i in positions:
            states.append(state)
        if initial_state_only:
            break

        def at(column: int, position: int) -> dict[str, torch.Tensor]:
            return {n: schedule[n][column][position : position + 1] for n in ORDER}

        times = ComponentTimes(at(0, i), at(0, i + 1), at(1, i), at(1, i + 1))
        output = adapter.forward(
            state=state,
            times=times,
            prompt_embeds=prompt_embeds,
            frame_rate=frame_rate,
            compute_log_prob=compute_log_prob,
            return_fields=tuple(dict.fromkeys(("next_latents", *callbacks))),
        )
        state = adapter.cast_latent_state(output.next_state)
        if i in transitions:
            if compute_log_prob:
                logs.append(output.log_prob)
                for name in ORDER:
                    component_logs[name].append(output.component_log_probs[name])
            for field in callbacks:
                callbacks[field].append(getattr(output, CALLBACKS[field]))
    if steps in positions:
        states.append(state)
    if not states:
        return state, None
    transition_map = _index_map(steps, transitions)
    trajectory = unstack_structured_trajectories(
        component_order=ORDER,
        schedule=schedule,
        states=_stack(states),
        state_index_maps={name: _index_map(steps + 1, positions) for name in ORDER},
        log_probs=torch.stack(logs, dim=1) if logs else None,
        component_log_probs=(
            {name: torch.stack(component_logs[name], dim=1) for name in ORDER} if logs else None
        ),
        log_prob_index_map=transition_map if logs else None,
        callbacks=(
            {field: _stack(values) for field, values in callbacks.items()}
            if callbacks and transitions
            else None
        ),
        callback_index_maps=(
            {name: transition_map for name in ORDER} if callbacks and transitions else None
        ),
    )[0]
    return state, trajectory
