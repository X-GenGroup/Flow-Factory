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
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from typing import Any, Literal, Optional

import torch

from ...models.multiscale import (
    GeneratorLike,
    MultiScaleSurface,
    ScaleGeometry,
    ScaleSchedule,
    default_restore_conditioned_state,
    get_separable_jump,
    randn_for_generator,
    renoise_upscaled_clean,
    resample_spatial_grid,
    resolve_effective_schedule_for_batch,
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
    StructuredTrajectory,
    T2AVSample,
    T2VSample,
    V2VSample,
)
from ...utils.base import (
    audio_to_tensor,
    map_tensor_leaves,
    stable_text_id,
    standardize_image_batch,
    standardize_video_batch,
)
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


def eval_init_geometry(
    adapter: Any,
    schedule: ScaleSchedule,
    batch: Mapping[str, Any],
) -> ScaleGeometry:
    """Resolve initial evaluation geometry from the adapter's ``MultiScaleSurface``."""
    del batch
    surface = getattr(adapter, "multiscale_surface", None)
    if isinstance(surface, MultiScaleSurface) and surface.eval_init_at_target_geometry:
        return schedule.target_geometry
    return schedule.stages[0].geometry


def move_stacked_batch_to_device(
    stacked: StackedSampleBatch,
    device: torch.device,
) -> StackedSampleBatch:
    """Move all tensor leaves inside ``stacked`` (including nested dicts) to ``device``."""
    for key in list(stacked.keys()):
        if key in ("all_latents", "trajectory", "image", "video", "audio"):
            continue
        stacked[key] = map_tensor_leaves(stacked[key], lambda t: t.to(device))
    return stacked


def extract_initial_latent_state(
    adapter: Any,
    stacked: StackedSampleBatch,
    base_samples: Sequence[BaseSample],
    *,
    device: torch.device,
) -> LatentState:
    """Extract Step-0 ``LatentState`` from structured multi-modal or single-latent rollouts."""
    trajectory = stacked.get("trajectory")
    if isinstance(trajectory, StructuredTrajectory):
        comp_order = getattr(
            adapter, "trajectory_component_order", tuple(trajectory.components.keys())
        )
        components: dict[str, torch.Tensor] = {}
        active_masks: dict[str, torch.Tensor] = {}
        for name in comp_order:
            comp = trajectory.components[name]
            step0_pos = int(comp.state_index_map[0].item())
            if step0_pos < 0 or step0_pos >= comp.states.shape[1]:
                raise RuntimeError(
                    f"initial trajectory state_index_map[0]={step0_pos} out of bounds for "
                    f"component {name!r} with shape {tuple(comp.states.shape)}"
                )
            components[name] = comp.states[:, step0_pos].to(device)
            if comp.active_mask is not None:
                active_masks[name] = comp.active_mask.to(device)
        if 0 < len(active_masks) < len(comp_order):
            missing = tuple(n for n in comp_order if n not in active_masks)
            raise ValueError(
                f"StructuredTrajectory provided partial active_mask across components; "
                f"missing active_mask for {missing!r}"
            )
        return LatentState(
            components,
            active_masks=active_masks if active_masks else None,
        )

    comp = adapter.multiscale_surface.spatial_components[0]
    if not all(getattr(s, "all_latents", None) is not None for s in base_samples):
        raise RuntimeError(
            f"{type(adapter).__name__} progressive sample_batch requires adapter.inference to "
            "return initial all_latents or trajectory when trajectory_indices=[0]"
        )
    init_tensors: list[torch.Tensor] = []
    for sample in base_samples:
        index_map = getattr(sample, "latent_index_map", None)
        if index_map is not None:
            step0_pos = (
                int(index_map[0].item())
                if isinstance(index_map, torch.Tensor)
                else int(index_map[0])
            )
        else:
            step0_pos = 0
        init_tensors.append(sample.all_latents[step0_pos].to(device))
    init_tensor = torch.stack(init_tensors, dim=0)
    active_masks_single: Optional[dict[str, torch.Tensor]] = None
    first_frame_mask = stacked.get("first_frame_mask")
    if isinstance(first_frame_mask, torch.Tensor):
        active_masks_single = {comp: first_frame_mask.to(device=device, dtype=torch.bool)}
    return LatentState({comp: init_tensor}, active_masks=active_masks_single)


def progressive_eval_guidance_kwargs(adapter: Any, guidance_scale: float) -> dict[str, Any]:
    """Build adapter-owned guidance kwargs for progressive evaluation."""
    ref_fn = getattr(adapter, "reference_guidance_kwargs", None)
    if callable(ref_fn):
        return dict(ref_fn(float(guidance_scale)))
    return {"guidance_scale": float(guidance_scale)}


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
        if geometry.num_frames is not None and hasattr(sample, "num_frames"):
            sample.num_frames = geometry.num_frames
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
        sample.trajectory = None


@torch.no_grad()
def decode_and_assign_progressive_outputs(
    adapter: Any,
    base_samples: Sequence[BaseSample],
    stacked: StackedSampleBatch,
    final_state: LatentState,
    *,
    geometry: ScaleGeometry,
) -> None:
    """Decode ``final_state`` via the adapter's canonical decoder and assign onto ``base_samples``.

    Prefers ``adapter.decode_differentiable_state(final_state, batch=finest_batch)`` so every
    adapter's required geometry, packing (``latent_ids``, ``img_shapes``, ``video_coords``,
    ``layout``), and multi-modal outputs (``image`` / ``video`` / ``audio``) are handled
    uniformly across all 19 adapters. Falls back to single-component ``adapter.decode_latents``
    only for lightweight mock adapters that do not declare ``differentiable_decode_fields``.
    """
    surface = adapter.multiscale_surface
    finest_batch = surface.build_scale_forward_context(adapter, stacked, geometry)
    decode_fields = getattr(adapter, "differentiable_decode_fields", ())
    decode_state_fn = getattr(adapter, "decode_differentiable_state", None)
    if decode_fields and callable(decode_state_fn):
        media = decode_state_fn(final_state, batch=finest_batch)
        for idx, sample in enumerate(base_samples):
            sample.height = geometry.height
            sample.width = geometry.width
            if geometry.num_frames is not None and hasattr(sample, "num_frames"):
                sample.num_frames = geometry.num_frames
            if "image" in media:
                sample.image = pixels_to_unit(
                    standardize_image_batch(media["image"][idx].detach().cpu(), "pt")[0],
                    source=f"{type(sample).__name__}.image",
                )
            else:
                sample.image = None
            if "video" in media:
                sample.video = pixels_to_unit(
                    standardize_video_batch(media["video"][idx].detach().cpu(), "pt")[0],
                    source=f"{type(sample).__name__}.video",
                )
            else:
                sample.video = None
            if "audio" in media:
                sample.audio = audio_to_tensor(media["audio"][idx].detach().cpu())
            else:
                sample.audio = None
            sample.all_latents = None
            sample.trajectory = None
        return

    comp = surface.spatial_components[0]
    decoded = adapter.decode_latents(final_state.components[comp], output_type="pt")
    assign_progressive_decoded_outputs(
        base_samples,
        decoded,
        geometry=geometry,
        final_latent=final_state.components[comp],
    )


def _build_per_sample_jump_generators(
    trainer: Any,
    base_samples: Sequence[BaseSample],
    eval_gen: Any,
) -> list[torch.Generator]:
    """Derive one independent CPU RNG per sample so batching/order never alters outputs."""
    base_seed = int(
        trainer.eval_args.seed if trainer.eval_args.seed is not None else trainer.training_args.seed
    )
    if (
        isinstance(eval_gen, Sequence)
        and not isinstance(eval_gen, (str, bytes))
        and len(eval_gen) == len(base_samples)
        and all(isinstance(g, torch.Generator) for g in eval_gen)
    ):
        return [
            torch.Generator(device="cpu").manual_seed((int(g.initial_seed()) & 0x7FFFFFFF) + 10007)
            for g in eval_gen
        ]
    if isinstance(eval_gen, torch.Generator):
        seed_root = int(eval_gen.initial_seed()) & 0x7FFFFFFF
    else:
        seed_root = base_seed & 0x7FFFFFFF
    generators: list[torch.Generator] = []
    for idx, sample in enumerate(base_samples):
        sample_id = getattr(sample, "sampling_sample_id", None)
        prompt = getattr(sample, "prompt", None)
        if isinstance(sample_id, int) and not isinstance(sample_id, bool):
            offset = int(sample_id)
        elif isinstance(prompt, str) and prompt:
            offset = int(stable_text_id(prompt)) & 0x7FFFFFFF
        else:
            offset = idx
        generators.append(
            torch.Generator(device="cpu").manual_seed((seed_root + 10007 + offset) & 0x7FFFFFFF)
        )
    return generators


@torch.no_grad()
def run_progressive_sample_batch(
    trainer: Any,
    batch: dict[str, Any],
    *,
    init_samples_fn: Callable[[dict[str, Any]], list[BaseSample]],
    reward_buffer: Optional[Any] = None,
    extra_inference_kwargs: Mapping[str, Any],
) -> list[BaseSample]:
    """Unified ``evaluate()`` / ``sample_batch()`` driver shared by Pyramid-Flow and SwD.

    Acquires Step-0 initial state (at target geometry when the adapter's surface declares
    target-scale conditioning, else stage 0), runs ``trainer.sample_progressive`` with
    per-sample deterministic jump RNG and adapter-owned guidance kwargs, decodes final
    target-scale media onto ``base_samples``, and feeds ``reward_buffer`` when provided.
    """
    # Pass nominal stage geometry into init_samples_fn so adapters with auto_resize=True
    # (e.g. Qwen-Image-Edit-Plus) apply calculate_dimensions exactly once, yielding the
    # exact effective_schedule target geometry without double aspect-ratio rounding.
    unresolved_schedule = trainer.training_args.resolved_scale_schedule
    guidance_scale = extra_inference_kwargs.get("guidance_scale", trainer.eval_args.guidance_scale)
    eval_gen = extra_inference_kwargs.get("generator")

    nominal_init_geom = eval_init_geometry(trainer.adapter, unresolved_schedule, batch)
    init_kwargs: dict[str, Any] = {
        **extra_inference_kwargs,
        "height": nominal_init_geom.height,
        "width": nominal_init_geom.width,
        "num_inference_steps": 1,
        "trajectory_indices": [0],
        "initial_state_only": True,
        "compute_log_prob": False,
    }
    if nominal_init_geom.num_frames is not None:
        init_kwargs["num_frames"] = nominal_init_geom.num_frames

    base_samples = init_samples_fn(init_kwargs)
    stacked = BaseSample.stack(base_samples)
    device = trainer.accelerator.device
    move_stacked_batch_to_device(stacked, device)
    # Preserve input-batch reference size metadata (e.g. condition_image_sizes / condition_images)
    # that BaseSample.stack does not copy, so effective aspect-ratio schedule never reverts.
    if extra_inference_kwargs.get("auto_resize") is False:
        effective_schedule = trainer._resolved_schedule()
    else:
        merged_meta = {**batch, **stacked}
        effective_schedule = resolve_effective_schedule_for_batch(
            trainer.adapter, unresolved_schedule, merged_meta
        )
    finest = effective_schedule.target_geometry
    init_geom = (
        finest
        if nominal_init_geom == unresolved_schedule.target_geometry
        else effective_schedule.stages[0].geometry
    )
    init_state = extract_initial_latent_state(trainer.adapter, stacked, base_samples, device=device)

    jump_generators = _build_per_sample_jump_generators(trainer, base_samples, eval_gen)

    # Pass effective_schedule directly when trainer.sample_progressive supports it.
    prog_kwargs: dict[str, Any] = {
        "initial_geometry": init_geom,
        "generator": jump_generators,
        "forward_kwargs": progressive_eval_guidance_kwargs(trainer.adapter, float(guidance_scale)),
    }
    if effective_schedule != unresolved_schedule:
        prog_kwargs["schedule"] = effective_schedule
    final_state = trainer.sample_progressive(stacked, init_state, **prog_kwargs)
    decode_and_assign_progressive_outputs(
        trainer.adapter,
        base_samples,
        stacked,
        final_state,
        geometry=finest,
    )
    if reward_buffer is not None:
        reward_buffer.add_samples(base_samples)
    return base_samples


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
        projected = project(state, times, velocity)
        if state.active_masks is None:
            return projected
        preserved: dict[str, torch.Tensor] = {}
        for name, x0 in projected.components.items():
            if name in state.active_masks:
                mask = state.active_masks[name].to(device=x0.device, dtype=torch.bool)
                preserved[name] = torch.where(mask, x0, state.components[name].to(x0.dtype))
            else:
                preserved[name] = x0
        return LatentState(preserved, active_masks=state.active_masks)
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
    generator: GeneratorLike,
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
    generator: GeneratorLike = None,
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
        generator: Optional single or per-sample RNG sequence for deterministic sampling
            and re-noising across stages.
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
    # Capture clean conditioned anchor before replacing spatial coordinates with fresh stage-0
    # noise so inactive coordinates (e.g. I2AV/I2V first frame) survive every stage transition.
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
                adapter,
                surface,
                state,
                stage_batch,
                stage.geometry,
                anchor_state=stage_anchor,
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
                adapter,
                surface,
                state,
                stage_batch,
                stage.geometry,
                anchor_state=stage_anchor,
            )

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
                merged_components = {
                    comp: tensor.to(state.components[comp].dtype)
                    for comp, tensor in x0_state.components.items()
                }
                if has_non_spatial and resolved_audio_clock == "independent":
                    euler_state = _euler_step(
                        state, output.velocity, times, flow_velocity_direction=velocity_direction
                    )
                    for comp in surface.non_spatial_components:
                        if comp in euler_state.components:
                            merged_components[comp] = euler_state.components[comp]
                state = LatentState(merged_components, active_masks=state.active_masks)
            else:
                state = _euler_step(
                    state, output.velocity, times, flow_velocity_direction=velocity_direction
                )
            state = _restore_conditioned(
                adapter,
                surface,
                state,
                stage_batch,
                stage.geometry,
                anchor_state=stage_anchor,
            )
            global_step += 1

    return state
