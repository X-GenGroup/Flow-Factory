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

"""Unified progressive multi-scale sampling engine shared by Pyramid-Flow and SwD.

Ensures strict train-inference consistency: both multi-step Pyramid-Flow evaluation
(generalized ``SeparableJump`` + optional independent audio clock) and few-step SwD
evaluation (single-step ``x0_hat`` + clean upsampling + re-noise) execute through the
same stateless stage driver and adapter ``MultiScaleSurface``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal, Optional

import torch

from ...models.multiscale import (
    MultiScaleSurface,
    ScaleGeometry,
    ScaleSchedule,
    default_restore_conditioned_state,
    get_separable_jump,
    randn_for_generator,
    renoise_upscaled_clean,
    resample_spatial_grid,
    resolve_schedule_for_adapter,
)
from ...samples import ComponentTimes, LatentState, StackedSampleBatch
from ...utils.noise_schedule import TIMESTEP_MAX

AudioClockMode = Literal["auto", "independent", "shared"]


def _project_clean_state(
    adapter: Any,
    state: LatentState,
    times: ComponentTimes,
    velocity: LatentState,
) -> LatentState:
    """Delegate clean ``x0_hat`` projection to ``adapter.project_velocity_to_clean_state``."""
    project = getattr(adapter, "project_velocity_to_clean_state", None)
    if callable(project):
        return project(state, times, velocity)
    flow_velocity_direction = getattr(adapter, "flow_velocity_direction", "noise")
    sign = -1.0 if flow_velocity_direction == "noise" else 1.0
    x0_components: dict[str, torch.Tensor] = {}
    for name, x_t in state.components.items():
        sigma = times.sigma[name]
        view_shape = (sigma.shape[0],) + (1,) * (x_t.ndim - 1)
        s = sigma.to(device=x_t.device, dtype=torch.float32).reshape(view_shape)
        v = velocity.components[name].float()
        x0 = (x_t.float() + sign * s * v).to(x_t.dtype)
        if state.active_masks is not None and name in state.active_masks:
            mask = state.active_masks[name].to(device=x_t.device, dtype=torch.bool)
            x0 = torch.where(mask, x0, x_t)
        x0_components[name] = x0
    return LatentState(x0_components, active_masks=state.active_masks)


def _euler_step(
    state: LatentState,
    velocity: LatentState,
    times: ComponentTimes,
    *,
    flow_velocity_direction: str,
) -> LatentState:
    """Advance ``state`` by one Euler ODE step from ``sigma`` to ``next_sigma``."""
    # For noise direction (v = eps - x0): dx/dsigma = v, dsigma = next_sigma - sigma < 0
    # => x_next = x + (next_sigma - sigma) * v.
    # For data direction (v = x0 - eps): dx/dsigma = -v => x_next = x - (next_sigma - sigma) * v.
    sign = 1.0 if flow_velocity_direction == "noise" else -1.0
    next_components: dict[str, torch.Tensor] = {}
    for name, x_t in state.components.items():
        sigma = times.sigma[name]
        next_sigma = times.next_sigma[name]
        view_shape = (sigma.shape[0],) + (1,) * (x_t.ndim - 1)
        ds = (next_sigma - sigma).to(device=x_t.device, dtype=torch.float32).reshape(view_shape)
        v = velocity.components[name].float()
        updated = (x_t.float() + sign * ds * v).to(x_t.dtype)
        if state.active_masks is not None and name in state.active_masks:
            mask = state.active_masks[name].to(device=x_t.device, dtype=torch.bool)
            updated = torch.where(mask, updated, x_t)
        next_components[name] = updated
    return LatentState(next_components, active_masks=state.active_masks)


def _build_stage_times(
    adapter: Any,
    batch: StackedSampleBatch,
    *,
    batch_size: int,
    device: torch.device,
    primary_sigma: float,
    primary_next_sigma: float,
    non_spatial_components: tuple[str, ...],
    non_spatial_sigma: Optional[float],
    non_spatial_next_sigma: Optional[float],
) -> ComponentTimes:
    """Construct ``ComponentTimes`` with optional independent clock for non-spatial streams."""
    primary_t = torch.full(
        (batch_size,), primary_sigma * TIMESTEP_MAX, device=device, dtype=torch.float32
    )
    next_t = torch.full(
        (batch_size,), primary_next_sigma * TIMESTEP_MAX, device=device, dtype=torch.float32
    )
    times = adapter.build_training_component_times(primary_t, batch=batch)
    timestep = dict(times.timestep)
    next_timestep = dict(times.next_timestep)
    sigma_map = dict(times.sigma)
    next_sigma_map = dict(times.next_sigma)

    for comp in list(sigma_map):
        if comp in non_spatial_components and non_spatial_sigma is not None:
            assert non_spatial_next_sigma is not None
            timestep[comp] = torch.full(
                (batch_size,), non_spatial_sigma * TIMESTEP_MAX, device=device, dtype=torch.float32
            )
            next_timestep[comp] = torch.full(
                (batch_size,),
                non_spatial_next_sigma * TIMESTEP_MAX,
                device=device,
                dtype=torch.float32,
            )
            sigma_map[comp] = torch.full(
                (batch_size,), non_spatial_sigma, device=device, dtype=torch.float32
            )
            next_sigma_map[comp] = torch.full(
                (batch_size,), non_spatial_next_sigma, device=device, dtype=torch.float32
            )
        else:
            timestep[comp] = primary_t
            next_timestep[comp] = next_t
            sigma_map[comp] = torch.full(
                (batch_size,), primary_sigma, device=device, dtype=torch.float32
            )
            next_sigma_map[comp] = torch.full(
                (batch_size,), primary_next_sigma, device=device, dtype=torch.float32
            )
    return ComponentTimes(
        timestep=timestep,
        next_timestep=next_timestep,
        sigma=sigma_map,
        next_sigma=next_sigma_map,
    )


def _has_inactive_coordinates(state: LatentState) -> bool:
    """Return whether ``state.active_masks`` marks any conditioned (inactive) coordinates."""
    if state.active_masks is None:
        return False
    return any(
        not bool(mask.to(dtype=torch.bool).all().item()) for mask in state.active_masks.values()
    )


def _restore_conditioned(
    adapter: Any,
    surface: MultiScaleSurface,
    state: LatentState,
    stage_batch: StackedSampleBatch,
    geometry: ScaleGeometry,
    *,
    anchor_state: Optional[LatentState] = None,
) -> LatentState:
    """Restore fixed conditioned coordinates through the adapter surface or default mask owner."""
    if surface.restore_conditioned_state is not None:
        return surface.restore_conditioned_state(
            adapter, state, stage_batch, geometry, anchor_state=anchor_state
        )
    return default_restore_conditioned_state(
        adapter, state, stage_batch, geometry, anchor_state=anchor_state
    )


def _resolve_autocast_dtype(adapter: Any, explicit: Optional[torch.dtype]) -> Optional[torch.dtype]:
    """Use explicit caller precision when supplied, else adapter's canonical inference dtype."""
    if explicit is not None:
        return explicit
    inferred = getattr(adapter, "_inference_dtype", None)
    if inferred in (torch.float16, torch.bfloat16):
        return inferred
    return None


def _jump_non_spatial_shared_clock(
    state: LatentState,
    non_spatial_components: tuple[str, ...],
    *,
    transition: str,
    exit_sigma: float,
    start_sigma: float,
    generator: Optional[torch.Generator],
) -> LatentState:
    """Keep non-spatial components aligned with a shared rolled-back spatial clock.

    Under ``corrected_noise`` (Theorem 4.1b with identity operator U=I, rho=1),
    lifting from ``exit_sigma`` to ``start_sigma >= exit_sigma`` preserves exact
    marginal N((1 - start_sigma) * a0, start_sigma^2 I). Under ``re_noise_x0``,
    clean ``a0_hat`` is re-noised directly to ``start_sigma``.
    """
    if not non_spatial_components:
        return state
    updated = dict(state.components)
    for comp in non_spatial_components:
        if comp not in updated:
            continue
        tensor = updated[comp]
        if transition == "corrected_noise":
            if start_sigma <= exit_sigma + 1e-7:
                continue
            kappa = (1.0 - start_sigma) / (1.0 - exit_sigma)
            add_var = max(0.0, start_sigma * start_sigma - (kappa * exit_sigma) ** 2)
            noise = randn_for_generator(
                tuple(tensor.shape), device=tensor.device, dtype=torch.float32, generator=generator
            )
            updated[comp] = (kappa * tensor.float() + math.sqrt(add_var) * noise).to(tensor.dtype)
        else:
            if start_sigma == 0.0:
                continue
            noise = randn_for_generator(
                tuple(tensor.shape), device=tensor.device, dtype=torch.float32, generator=generator
            )
            updated[comp] = ((1.0 - start_sigma) * tensor.float() + start_sigma * noise).to(
                tensor.dtype
            )
    return LatentState(updated, active_masks=state.active_masks)


@torch.no_grad()
def progressive_sample_latents(
    adapter: Any,
    batch: StackedSampleBatch,
    schedule: ScaleSchedule,
    *,
    initial_state: LatentState,
    initial_geometry: Optional[ScaleGeometry] = None,
    generator: Optional[torch.Generator] = None,
    forward_kwargs: Optional[Mapping[str, Any]] = None,
    audio_clock: AudioClockMode = "auto",
    autocast_dtype: Optional[torch.dtype] = None,
) -> LatentState:
    """Execute coarse-to-fine progressive sampling over ``schedule``.

    Args:
        adapter: Model adapter declaring ``multiscale_surface``.
        batch: Base conditioning batch for the target generation.
        schedule: Coarse-to-fine ``ScaleSchedule``.
        initial_state: Initial noisy ``LatentState`` at ``schedule.stages[0].geometry``
            (or a template ``LatentState`` at ``initial_geometry`` whose spatial grid
            will be initialized with fresh i.i.d. unit-variance Gaussian noise at
            stage-0 geometry so white-noise variance is never degraded by area averaging).
        initial_geometry: Geometry of ``initial_state`` if different from stage 0.
        generator: Optional RNG for deterministic sampling and re-noising across stages.
        forward_kwargs: Extra kwargs forwarded to ``adapter.forward_state`` (e.g. guidance).
        audio_clock: ``"independent"`` advances non-spatial components (e.g. LTX-2 audio)
            monotonically from ``1.0 -> 0.0`` across all stages without rolling back at
            video jumps; ``"shared"`` mirrors the spatial stage sigma.
        autocast_dtype: Optional explicit autocast dtype for ``adapter.forward_state``.

    Returns:
        Final clean ``LatentState`` at ``schedule.target_geometry``.
    """
    surface = getattr(adapter, "multiscale_surface", None)
    if not isinstance(surface, MultiScaleSurface):
        raise ValueError(f"{type(adapter).__name__} does not declare a multiscale_surface")
    if audio_clock not in ("auto", "independent", "shared"):
        raise ValueError(
            f"invalid audio_clock {audio_clock!r}; expected 'auto', 'independent', or 'shared'"
        )
    if audio_clock == "auto":
        resolved_audio_clock = (
            "independent" if surface.supports_independent_non_spatial_clock else "shared"
        )
    elif audio_clock == "independent" and not surface.supports_independent_non_spatial_clock:
        raise ValueError(
            f"{type(adapter).__name__} does not support independent non-spatial timesteps; "
            "use audio_clock='shared' or 'auto'"
        )
    else:
        resolved_audio_clock = audio_clock

    resolved = resolve_schedule_for_adapter(adapter, schedule)
    batch_size = len(batch.samples)
    first_tensor = next(iter(initial_state.components.values()))
    device = first_tensor.device
    velocity_direction = getattr(adapter, "flow_velocity_direction", "noise")

    merged_kwargs = dict(getattr(adapter, "offline_training_forward_overrides", None) or {})
    if forward_kwargs is not None:
        merged_kwargs.update(forward_kwargs)

    state = initial_state
    stage0_geom = resolved.stages[0].geometry
    current_geometry = initial_geometry or stage0_geom
    conditioned_anchor = initial_state if _has_inactive_coordinates(initial_state) else None
    anchor_geometry = current_geometry
    if current_geometry != stage0_geom:
        # Never area-downsample white noise (which shrinks variance by 1 / (r_h * r_w)).
        # Sample fresh unit-variance Gaussian noise directly at stage-0 spatial resolution
        # while preserving active masks and non-spatial components.
        state = surface.apply_spatial_transform(
            adapter,
            state,
            current_geometry,
            stage0_geom,
            lambda grid, hw: randn_for_generator(
                (*grid.shape[:-2], hw[0], hw[1]),
                device=grid.device,
                dtype=grid.dtype,
                generator=generator,
            ),
        )

    total_steps = sum(stage.num_steps for stage in resolved.stages)
    global_step = 0
    has_non_spatial = bool(surface.non_spatial_components)

    resolved_autocast = _resolve_autocast_dtype(adapter, autocast_dtype)
    for stage_idx, stage in enumerate(resolved.stages):
        stage_batch = surface.build_scale_forward_context(adapter, batch, stage.geometry)
        if conditioned_anchor is None:
            stage_anchor: Optional[LatentState] = None
        elif stage.geometry == anchor_geometry:
            stage_anchor = conditioned_anchor
        else:
            stage_anchor = surface.apply_spatial_transform(
                adapter,
                conditioned_anchor,
                anchor_geometry,
                stage.geometry,
                lambda grid, hw: resample_spatial_grid(grid, hw, mode="area"),
            )

        if stage_idx == 0:
            state = _restore_conditioned(
                adapter, surface, state, stage_batch, stage.geometry, anchor_state=stage_anchor
            )
        else:
            prev_stage = resolved.stages[stage_idx - 1]
            src_hw = surface.resolve_latent_grid(adapter, prev_stage.geometry)
            dst_hw = surface.resolve_latent_grid(adapter, stage.geometry)
            assert isinstance(stage.sigma_start, float)
            if stage.transition == "corrected_noise":
                jump = get_separable_jump(src_hw, dst_hw, stage.jump_spec)
                state = surface.apply_spatial_transform(
                    adapter,
                    state,
                    prev_stage.geometry,
                    stage.geometry,
                    lambda grid, _hw, j=jump, e=prev_stage.sigma_end, s=stage.sigma_start: j.jump(
                        grid, exit_sigma=e, start_sigma=s, generator=generator
                    )[0],
                )
            else:
                state = surface.apply_spatial_transform(
                    adapter,
                    state,
                    prev_stage.geometry,
                    stage.geometry,
                    lambda grid, hw, s=stage.sigma_start, m=stage.clean_upsample_mode: (
                        renoise_upscaled_clean(grid, hw, sigma_next=s, mode=m, generator=generator)
                    ),
                )
            if resolved_audio_clock == "shared" and has_non_spatial:
                state = _jump_non_spatial_shared_clock(
                    state,
                    surface.non_spatial_components,
                    transition=stage.transition,
                    exit_sigma=prev_stage.sigma_end,
                    start_sigma=stage.sigma_start,
                    generator=generator,
                )
            state = _restore_conditioned(
                adapter, surface, state, stage_batch, stage.geometry, anchor_state=stage_anchor
            )

        assert isinstance(stage.sigma_start, float)
        sigmas = torch.linspace(stage.sigma_start, stage.sigma_end, stage.num_steps + 1).tolist()
        is_last_stage = stage_idx == resolved.num_stages - 1
        next_stage = None if is_last_stage else resolved.stages[stage_idx + 1]

        for step_idx in range(stage.num_steps):
            sigma_curr = float(sigmas[step_idx])
            sigma_next = float(sigmas[step_idx + 1])
            if has_non_spatial and resolved_audio_clock == "independent":
                ns_curr = 1.0 - global_step / total_steps
                ns_next = 1.0 - (global_step + 1) / total_steps
            else:
                ns_curr = None
                ns_next = None

            times = _build_stage_times(
                adapter,
                stage_batch,
                batch_size=batch_size,
                device=device,
                primary_sigma=sigma_curr,
                primary_next_sigma=sigma_next,
                non_spatial_components=surface.non_spatial_components,
                non_spatial_sigma=ns_curr,
                non_spatial_next_sigma=ns_next,
            )
            with torch.autocast(
                device.type,
                dtype=resolved_autocast if resolved_autocast is not None else torch.bfloat16,
                enabled=resolved_autocast in (torch.float16, torch.bfloat16),
            ):
                output = adapter.forward_state(
                    batch=stage_batch,
                    state=state,
                    times=times,
                    next_state=None,
                    compute_log_prob=False,
                    return_fields=("velocity",),
                    noise_level=0.0,
                    **merged_kwargs,
                )

            # SwD re_noise_x0 transition projects spatial components to clean x0_hat at the end
            # of a non-final stage. Independent-clock non-spatial components (e.g. LTX-2 audio)
            # must keep stepping smoothly along their monotonic Euler clock rather than collapsing
            # prematurely to x0.
            if (
                step_idx == stage.num_steps - 1
                and next_stage is not None
                and next_stage.transition == "re_noise_x0"
            ):
                x0_state = _project_clean_state(adapter, state, times, output.velocity)
                if has_non_spatial and resolved_audio_clock == "independent":
                    euler_state = _euler_step(
                        state, output.velocity, times, flow_velocity_direction=velocity_direction
                    )
                    merged_components = dict(x0_state.components)
                    for comp in surface.non_spatial_components:
                        if comp in euler_state.components:
                            merged_components[comp] = euler_state.components[comp]
                    state = LatentState(merged_components, active_masks=state.active_masks)
                else:
                    state = x0_state
            else:
                state = _euler_step(
                    state, output.velocity, times, flow_velocity_direction=velocity_direction
                )
            state = _restore_conditioned(
                adapter, surface, state, stage_batch, stage.geometry, anchor_state=stage_anchor
            )
            global_step += 1

    return state
