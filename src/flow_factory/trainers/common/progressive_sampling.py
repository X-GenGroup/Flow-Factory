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
from collections.abc import Mapping, Sequence
from numbers import Real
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
    resolve_schedule_for_adapter,
)
from ...samples import (
    BaseSample,
    ComponentTimes,
    I2AVSample,
    I2VSample,
    LatentState,
    Ref2AVSample,
    StackedSampleBatch,
    T2AVSample,
    T2VSample,
    V2VSample,
)
from ...utils.base import standardize_video_batch
from ...utils.media import pixels_to_unit
from ...utils.noise_schedule import TIMESTEP_MAX

AudioClockMode = Literal["auto", "independent", "shared"]

_VIDEO_SAMPLE_TYPES = (
    T2VSample,
    I2VSample,
    V2VSample,
    T2AVSample,
    I2AVSample,
    Ref2AVSample,
)


def assign_progressive_decoded_outputs(
    base_samples: Sequence[BaseSample],
    decoded: Any,
    *,
    geometry: ScaleGeometry,
    final_latent: torch.Tensor,
) -> None:
    """Assign progressively decoded media onto ``base_samples`` in canonical format.

    Video generations (5D spatial latent, ``geometry.num_frames`` set, or video sample
    subclasses) populate ``sample.video`` as a canonical CPU ``(T, C, H, W)`` float tensor
    in ``[0, 1]`` and clear ``sample.image`` so downstream video reward models and loggers
    never see stale Stage-0 clips or dual image+video fields. Image generations populate
    ``sample.image`` and clear ``sample.video``.
    """
    is_video = (
        final_latent.ndim == 5
        or geometry.num_frames is not None
        or any(isinstance(sample, _VIDEO_SAMPLE_TYPES) for sample in base_samples)
    )
    for idx, sample in enumerate(base_samples):
        sample.height = geometry.height
        sample.width = geometry.width
        item = decoded[idx]
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu()
        if is_video:
            sample.video = pixels_to_unit(
                standardize_video_batch(item, "pt")[0],
                source=f"{type(sample).__name__}.video",
            )
            sample.image = None
        else:
            sample.image = item
            sample.video = None
        sample.all_latents = None


def _validate_time_shift(time_shift: float) -> float:
    if isinstance(time_shift, bool) or not isinstance(time_shift, Real):
        raise TypeError(
            f"expected finite positive real number for time_shift, received "
            f"{type(time_shift).__name__}: {time_shift!r}"
        )
    shift = float(time_shift)
    if not math.isfinite(shift) or shift <= 0.0:
        raise ValueError(f"expected finite time_shift > 0, received {time_shift!r}")
    return shift


def warp_stage_sigma(
    sigma_start: float,
    sigma_end: float,
    progress: torch.Tensor,
    *,
    time_shift: float = 1.0,
) -> torch.Tensor:
    """Map stage progress in ``[0, 1]`` to ``sigma`` in ``[sigma_end, sigma_start]``.

    Applies the rectified-flow noise-odds shift ``sigma(u) = s*u / (1 + (s - 1)*u)``
    restricted to ``[sigma_end, sigma_start]`` so both endpoints are preserved exactly
    for any finite ``time_shift > 0``. When ``time_shift == 1.0``, reduces identically
    to linear interpolation ``sigma_start - progress * (sigma_start - sigma_end)``.
    """
    shift = _validate_time_shift(time_shift)
    s0 = float(sigma_start)
    s1 = float(sigma_end)
    if not (0.0 <= s1 < s0 <= 1.0):
        raise ValueError(
            f"warp_stage_sigma requires 0 <= sigma_end < sigma_start <= 1, "
            f"received sigma_start={sigma_start!r}, sigma_end={sigma_end!r}"
        )
    p = progress.to(torch.float64).clamp(0.0, 1.0)
    if shift == 1.0:
        return (s0 - p * (s0 - s1)).to(torch.float32)

    u_start = s0 / (shift - (shift - 1.0) * s0)
    u_end = s1 / (shift - (shift - 1.0) * s1)
    u = u_start - p * (u_start - u_end)
    sigma = (shift * u) / (1.0 + (shift - 1.0) * u)
    return sigma.clamp(min=s1, max=s0).to(torch.float32)


def shifted_stage_sigma_grid(
    sigma_start: float,
    sigma_end: float,
    num_steps: int,
    *,
    time_shift: float = 1.0,
) -> list[float]:
    """Return ``num_steps + 1`` monotone stage sigmas from ``sigma_start`` to ``sigma_end``."""
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError(f"expected positive int for num_steps, received {num_steps!r}")
    progress = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    sigmas = warp_stage_sigma(sigma_start, sigma_end, progress, time_shift=time_shift).tolist()
    sigmas[0] = float(sigma_start)
    sigmas[-1] = float(sigma_end)
    return sigmas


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


def _restore_conditioned(
    adapter: Any,
    surface: MultiScaleSurface,
    state: LatentState,
    stage_batch: StackedSampleBatch,
    geometry: ScaleGeometry,
) -> LatentState:
    """Restore fixed conditioned coordinates through the adapter surface or default mask owner."""
    if surface.restore_conditioned_state is not None:
        return surface.restore_conditioned_state(adapter, state, stage_batch, geometry)
    return default_restore_conditioned_state(adapter, state, stage_batch, geometry)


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
    time_shift: float = 1.0,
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

        if stage_idx == 0:
            state = _restore_conditioned(adapter, surface, state, stage_batch, stage.geometry)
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
            state = _restore_conditioned(adapter, surface, state, stage_batch, stage.geometry)

        assert isinstance(stage.sigma_start, float)
        sigmas = shifted_stage_sigma_grid(
            stage.sigma_start, stage.sigma_end, stage.num_steps, time_shift=time_shift
        )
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
            state = _restore_conditioned(adapter, surface, state, stage_batch, stage.geometry)
            global_step += 1

    return state
