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

"""Offline multi-scale piecewise flow-matching trainer (Pyramid-Flow)."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from typing import Any, ClassVar, Dict, Iterator, List, Literal, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ...contracts import OFFLINE_EXECUTION_CONTRACT, MediaType
from ...data_utils.offline_dataset import DecodedMedia, DemonstrationOutputBatch, OfflineBatch
from ...data_utils.offline_train_data import build_offline_train_dataloader
from ...models.condition_state import PreparedConditionState
from ...models.multiscale import (
    MultiScaleSurface,
    ScaleGeometry,
    ScaleSchedule,
    get_separable_jump,
    randn_for_generator,
    resample_spatial_grid,
    resolve_schedule_for_adapter,
)
from ...models.output_state import DecodedMediaBatch
from ...models.sft_dropout import resolve_sft_dropout
from ...samples import BaseSample, ComponentTimes, LatentState, NoisedState, StackedSampleBatch
from ...utils.noise_schedule import TIMESTEP_MAX
from ..abc import BaseTrainer
from ..common.context_parallel import ContextParallelTrainingCapability
from ..common.flow_matching import flow_matching_per_sample_loss
from ..common.group_noise import (
    STREAM_FORWARD_NOISE,
    STREAM_OUTPUT_ENCODING,
    identity_timestep_generator,
    independent_batch_generator,
    record_noise_ids,
)
from ..common.offline_batch import bind_prepared_condition_output, resolve_offline_condition
from ..common.progressive_sampling import (
    progressive_sample_latents,
    run_progressive_sample_batch,
    warp_stage_sigma,
)
from ..forward_process import forward_velocity_state


def _resize_video_payload(payload: Any, geometry: ScaleGeometry) -> Any:
    """Resize one decoded video payload (list of PIL images, ndarray, or tensor) to ``geometry``."""
    from PIL import Image

    if isinstance(payload, list):
        return [
            (
                frame.resize((geometry.width, geometry.height), Image.Resampling.BOX)
                if isinstance(frame, Image.Image)
                else frame
            )
            for frame in payload
        ]
    if isinstance(payload, np.ndarray) and payload.ndim == 4:
        # (T, H, W, C) uint8/float video array -> resize each frame with exact BOX area filter.
        frames = [
            np.asarray(
                Image.fromarray(frame).resize(
                    (geometry.width, geometry.height), Image.Resampling.BOX
                )
            )
            for frame in payload
        ]
        return np.stack(frames, axis=0)
    if isinstance(payload, torch.Tensor) and payload.ndim >= 3:
        if payload.ndim == 3:
            return (
                F.interpolate(
                    payload.unsqueeze(0).float(),
                    size=(geometry.height, geometry.width),
                    mode="area",
                )
                .squeeze(0)
                .to(payload.dtype)
            )
        return resample_spatial_grid(payload, (geometry.height, geometry.width), mode="area")
    raise TypeError(
        "pixel_encode video resizing requires list[PIL.Image], 4D ndarray, or tensor payload, "
        f"received {type(payload).__name__}"
    )


def resize_decoded_media_batch(
    target_media: DecodedMediaBatch,
    geometry: ScaleGeometry,
) -> DecodedMediaBatch:
    """Resize a ``DecodedMediaBatch`` in pixel space for ``stage_encoding_mode='pixel_encode'``.

    Preserves exact ``Tuple[Tuple[DecodedMedia, ...], ...]`` structure, audio payloads,
    frame rates, and sample rates so every adapter's ``encode_output_state`` consumes
    resized targets identically to full-resolution targets.
    """
    from PIL import Image

    resized_batch: list[tuple[DecodedMedia, ...]] = []
    for sample_media in target_media:
        resized_sample: list[DecodedMedia] = []
        for item in sample_media:
            if not isinstance(item, DecodedMedia):
                raise TypeError(
                    "resize_decoded_media_batch expected DecodedMedia entries inside "
                    f"DecodedMediaBatch, received {type(item).__name__}"
                )
            if item.type == MediaType.IMAGE:
                if not isinstance(item.payload, Image.Image):
                    raise TypeError(
                        "pixel_encode image DecodedMedia expected PIL.Image payload, "
                        f"received {type(item.payload).__name__}"
                    )
                resized_payload = item.payload.resize(
                    (geometry.width, geometry.height), Image.Resampling.BOX
                )
                resized_sample.append(
                    DecodedMedia(
                        type=item.type,
                        path=item.path,
                        payload=resized_payload,
                        fps=item.fps,
                        sample_rate=item.sample_rate,
                    )
                )
            elif item.type == MediaType.VIDEO:
                resized_payload = _resize_video_payload(item.payload, geometry)
                resized_sample.append(
                    DecodedMedia(
                        type=item.type,
                        path=item.path,
                        payload=resized_payload,
                        fps=item.fps,
                        sample_rate=item.sample_rate,
                    )
                )
            else:
                # Non-spatial media (e.g. MediaType.AUDIO) passes through untouched.
                resized_sample.append(item)
        resized_batch.append(tuple(resized_sample))
    return tuple(resized_batch)


@contextmanager
def stage_output_geometry(adapter: Any, geometry: ScaleGeometry) -> Iterator[None]:
    """Scope ``adapter.training_args`` target geometry for stage-resolution VAE encoding."""
    training_args = getattr(adapter, "training_args", None)
    if training_args is None:
        yield
        return
    saved: dict[str, Any] = {}
    updates: dict[str, Any] = {
        "height": geometry.height,
        "width": geometry.width,
        "resolution": (geometry.height, geometry.width),
    }
    if geometry.num_frames is not None:
        updates["num_frames"] = geometry.num_frames
    for key, value in updates.items():
        if hasattr(training_args, key):
            saved[key] = getattr(training_args, key)
            object.__setattr__(training_args, key, value)
    try:
        yield
    finally:
        for key, value in saved.items():
            object.__setattr__(training_args, key, value)


_STAGE_COUPLED_CONDITION_KEYS = (
    "position_ids",
    "layout",
    "first_frame_mask",
    "latent_condition",
    "conditioning_mask",
    "condition_video_latents",
    "video_coords",
    "latent_ids",
)


def _align_rebuilt_tensor_rank(orig: Any, rebuilt: Any) -> Any:
    """Preserve leading singleton batch axis when a surface helper unbatches B=1 layout tensors."""
    if (
        isinstance(orig, torch.Tensor)
        and isinstance(rebuilt, torch.Tensor)
        and orig.ndim == rebuilt.ndim + 1
        and orig.shape[0] == 1
    ):
        return rebuilt.unsqueeze(0)
    return rebuilt


def _stage_prepared_condition(
    prepared_condition: Any,
    geometry: ScaleGeometry,
    *,
    adapter: Any = None,
    batch_size: Optional[int] = None,
) -> Any:
    """Return a stage-resolution copy of ``prepared_condition`` for VAE output encoding.

    Updates only keys already owned by ``prepared_condition`` so adapters whose output codec
    owns ``height``/``width``/``num_frames`` (e.g. LTX-2) never see key-ownership collisions.
    When ``adapter`` is provided and stage-coupled layout/mask keys are present, rebuilds
    them through ``adapter.multiscale_surface`` and resamples LTX-2 ``condition_video_latents``.
    """
    updates: dict[str, Any] = {"height": geometry.height, "width": geometry.width}
    if geometry.num_frames is not None:
        updates["num_frames"] = geometry.num_frames

    surface = getattr(adapter, "multiscale_surface", None) if adapter is not None else None
    if isinstance(prepared_condition, PreparedConditionState):
        cond = dict(prepared_condition.condition)
        fwd = dict(prepared_condition.forward_context)
        out = dict(prepared_condition.output_context)
        merged: dict[str, Any] = {**cond, **fwd, **out}
        if isinstance(surface, MultiScaleSurface) and any(
            merged.get(k) is not None for k in _STAGE_COUPLED_CONDITION_KEYS
        ):
            inferred_bs = batch_size if batch_size is not None else 1
            rebuilt = surface.build_scale_forward_context(
                adapter, _as_stacked_batch(merged, inferred_bs), geometry
            )
            for key in list(rebuilt.keys()):
                if key in updates:
                    continue
                val = rebuilt[key]
                if key in fwd:
                    fwd[key] = _align_rebuilt_tensor_rank(fwd[key], val)
                if key in out:
                    out[key] = _align_rebuilt_tensor_rank(out[key], val)
                if key in cond:
                    cond[key] = _align_rebuilt_tensor_rank(cond[key], val)
            target_hw = surface.resolve_latent_grid(adapter, geometry)
            for partition in (out, cond, fwd):
                cvl = partition.get("condition_video_latents")
                if (
                    isinstance(cvl, torch.Tensor)
                    and cvl.ndim == 5
                    and tuple(cvl.shape[-2:]) != target_hw
                ):
                    partition["condition_video_latents"] = resample_spatial_grid(
                        cvl, target_hw, mode="area"
                    )
        for key, value in updates.items():
            if key in fwd:
                fwd[key] = value
            if key in out:
                out[key] = value
            if key in cond:
                cond[key] = value
        return PreparedConditionState(condition=cond, forward_context=fwd, output_context=out)

    updated = dict(prepared_condition)
    if isinstance(surface, MultiScaleSurface) and any(
        updated.get(k) is not None for k in _STAGE_COUPLED_CONDITION_KEYS
    ):
        inferred_bs = batch_size if batch_size is not None else 1
        rebuilt = surface.build_scale_forward_context(
            adapter, _as_stacked_batch(updated, inferred_bs), geometry
        )
        for key in list(rebuilt.keys()):
            if key in updated:
                updated[key] = _align_rebuilt_tensor_rank(updated[key], rebuilt[key])
        target_hw = surface.resolve_latent_grid(adapter, geometry)
        cvl = updated.get("condition_video_latents")
        if isinstance(cvl, torch.Tensor) and cvl.ndim == 5 and tuple(cvl.shape[-2:]) != target_hw:
            updated["condition_video_latents"] = resample_spatial_grid(cvl, target_hw, mode="area")
    for key, value in updates.items():
        if key in updated:
            updated[key] = value
    return updated


def _as_stacked_batch(batch: Mapping[str, Any], batch_size: int) -> StackedSampleBatch:
    """Wrap an offline condition dict in ``StackedSampleBatch`` for ``MultiScaleSurface``."""
    if isinstance(batch, StackedSampleBatch):
        return batch
    height = batch.get("height")
    width = batch.get("width")
    samples = [
        BaseSample(
            sampling_sample_id=i,
            sampling_group_id=0,
            sampling_group_member_id=i,
            height=height[i] if isinstance(height, list) else height,
            width=width[i] if isinstance(width, list) else width,
        )
        for i in range(batch_size)
    ]
    wrapped = StackedSampleBatch(samples)
    for key, value in batch.items():
        wrapped[key] = value
    return wrapped


def build_pyramid_stage_training_batch(
    adapter: Any,
    clean_full_state: LatentState,
    schedule: ScaleSchedule,
    *,
    stage_index: int,
    local_u: torch.Tensor,
    noise_generator: Optional[torch.Generator] = None,
    audio_u: Optional[torch.Tensor] = None,
    audio_clock: Literal["auto", "independent", "shared"] = "auto",
    clean_prev_state: Optional[LatentState] = None,
    clean_is_stage_encoded: bool = False,
    time_shift: float = 1.0,
) -> Tuple[NoisedState, ComponentTimes]:
    """Construct stage-``stage_index`` ``NoisedState`` and ``ComponentTimes``.

    Pure function shared between ``PyramidFlowTrainer`` and unit tests:
    - Uses ``clean_full_state`` (already at ``stage_k`` when ``clean_prev_state`` is
      supplied by ``pixel_encode``, or downsampled from ``schedule.target_geometry``
      with exact fractional-overlap ``area``).
    - Upsamples ``clean_{k-1}`` with the **exact same** ``SeparableJump`` linear
      operator ``U`` used at inference so stage start means match Theorem 4.1.
    - Draws fresh i.i.d. noise directly at stage ``k``'s resolution (never
      downsampled from fine noise, preserving unit isotropic variance at arbitrary
      rational ratios).
    - Couples start and end endpoints with the same noise ``z`` and computes the
      exact piecewise straight-line ODE velocity ``(x_start - x_end) / (sigma_start - sigma_end)``
      (negated when ``adapter.flow_velocity_direction == 'data'``).
    """
    surface = getattr(adapter, "multiscale_surface", None)
    if not isinstance(surface, MultiScaleSurface):
        raise ValueError(f"{type(adapter).__name__} does not declare a multiscale_surface")
    resolved = resolve_schedule_for_adapter(adapter, schedule)
    if not (0 <= stage_index < resolved.num_stages):
        raise ValueError(
            f"stage_index={stage_index} out of range for schedule with {resolved.num_stages} stages"
        )

    full_geom = resolved.target_geometry
    stage = resolved.stages[stage_index]
    assert isinstance(stage.sigma_start, float)
    sigma_start = float(stage.sigma_start)
    sigma_end = float(stage.sigma_end)
    delta_sigma = sigma_start - sigma_end
    if delta_sigma <= 0.0:
        raise ValueError(
            f"stage {stage_index} requires sigma_start > sigma_end, "
            f"received {sigma_start} <= {sigma_end}"
        )

    # Stage-k clean target latent.
    if clean_is_stage_encoded or clean_prev_state is not None or stage.geometry == full_geom:
        clean_k = clean_full_state
    else:
        clean_k = surface.apply_spatial_transform(
            adapter,
            clean_full_state,
            full_geom,
            stage.geometry,
            lambda grid, hw: resample_spatial_grid(grid, hw, mode="area"),
        )

    # Stage-k blurred start anchor (coarse -> fine via the exact same operator as inference).
    if stage_index == 0:
        clean_start_k = clean_k
    else:
        prev_stage = resolved.stages[stage_index - 1]
        if clean_prev_state is not None:
            clean_prev = clean_prev_state
        elif prev_stage.geometry == full_geom:
            clean_prev = clean_full_state
        else:
            clean_prev = surface.apply_spatial_transform(
                adapter,
                clean_full_state,
                full_geom,
                prev_stage.geometry,
                lambda grid, hw: resample_spatial_grid(grid, hw, mode="area"),
            )
        src_hw = surface.resolve_latent_grid(adapter, prev_stage.geometry)
        dst_hw = surface.resolve_latent_grid(adapter, stage.geometry)
        jump = get_separable_jump(src_hw, dst_hw, stage.jump_spec)
        clean_start_k = surface.apply_spatial_transform(
            adapter,
            clean_prev,
            prev_stage.geometry,
            stage.geometry,
            lambda grid, _hw, j=jump: j.up(grid),
        )

    if audio_clock == "auto":
        use_indep_audio = surface.supports_independent_non_spatial_clock
    elif audio_clock == "independent":
        if not surface.supports_independent_non_spatial_clock:
            raise ValueError(
                f"{type(adapter).__name__} does not support independent non-spatial timesteps"
            )
        use_indep_audio = True
    else:
        use_indep_audio = False

    u = local_u.float().clamp(0.0, 1.0)
    sigma_spatial = warp_stage_sigma(sigma_start, sigma_end, u, time_shift=time_shift)
    # Parameterize the straight-line segment linearly in sigma so exact constant velocity
    # (x_start - x_end) / delta_sigma holds for any time_shift > 0.
    line_frac = ((sigma_start - sigma_spatial) / delta_sigma).clamp(0.0, 1.0)
    velocity_sign = 1.0 if getattr(adapter, "flow_velocity_direction", "noise") == "noise" else -1.0

    noised_components: dict[str, torch.Tensor] = {}
    target_components: dict[str, torch.Tensor] = {}
    noise_components: dict[str, torch.Tensor] = {}
    timestep_map: dict[str, torch.Tensor] = {}
    next_timestep_map: dict[str, torch.Tensor] = {}
    sigma_map: dict[str, torch.Tensor] = {}
    next_sigma_map: dict[str, torch.Tensor] = {}

    for comp, x0 in clean_k.components.items():
        is_non_spatial = comp in surface.non_spatial_components
        # Sample fresh i.i.d. noise directly at stage k's shape.
        noise = randn_for_generator(
            tuple(x0.shape),
            device=x0.device,
            dtype=torch.float32,
            generator=noise_generator,
        )
        view_shape = (x0.shape[0],) + (1,) * (x0.ndim - 1)
        if is_non_spatial and use_indep_audio:
            u_ns = (audio_u if audio_u is not None else u).to(device=x0.device, dtype=torch.float32)
            s_ns = (1.0 - u_ns).clamp(1e-4, 1.0 - 1e-4)
            s_view = s_ns.reshape(view_shape)
            x_t = ((1.0 - s_view) * x0.float() + s_view * noise).to(x0.dtype)
            v_target = (velocity_sign * (noise - x0.float())).to(x0.dtype)
            comp_sigma = s_ns
        else:
            x_blur = x0 if is_non_spatial else clean_start_k.components[comp]
            if stage_index == 0 and abs(sigma_start - 1.0) < 1e-6:
                x_start = noise
            else:
                x_start = (1.0 - sigma_start) * x_blur.float() + sigma_start * noise
            x_end = (1.0 - sigma_end) * x0.float() + sigma_end * noise
            frac_view = line_frac.to(device=x0.device, dtype=torch.float32).reshape(view_shape)
            x_t = ((1.0 - frac_view) * x_start + frac_view * x_end).to(x0.dtype)
            v_target = (velocity_sign * (x_start - x_end) / delta_sigma).to(x0.dtype)
            comp_sigma = sigma_spatial.to(device=x0.device, dtype=torch.float32)

        if clean_k.active_masks is not None and comp in clean_k.active_masks:
            mask = clean_k.active_masks[comp].to(device=x0.device, dtype=torch.bool)
            x_t = torch.where(mask, x_t, x0)
        noised_components[comp] = x_t
        target_components[comp] = v_target
        noise_components[comp] = noise.to(x0.dtype)
        timestep_map[comp] = comp_sigma * TIMESTEP_MAX
        next_timestep_map[comp] = torch.zeros_like(comp_sigma)
        sigma_map[comp] = comp_sigma
        next_sigma_map[comp] = torch.zeros_like(comp_sigma)

    noised = NoisedState(
        state=LatentState(noised_components, active_masks=clean_k.active_masks),
        target_velocity=LatentState(target_components, active_masks=clean_k.active_masks),
        noise=LatentState(noise_components, active_masks=clean_k.active_masks),
    )
    times = ComponentTimes(
        timestep=timestep_map,
        next_timestep=next_timestep_map,
        sigma=sigma_map,
        next_sigma=next_sigma_map,
    )
    return noised, times


class PyramidFlowTrainer(BaseTrainer):
    """Train a multi-scale piecewise flow-matching model from a finite demonstration dataset."""

    paradigm: ClassVar[Literal["decoupled"]] = "decoupled"
    execution_contract = OFFLINE_EXECUTION_CONTRACT
    context_parallel_training_capability: ClassVar[ContextParallelTrainingCapability] = (
        ContextParallelTrainingCapability()
    )

    def _build_train_dataloader(self) -> Tuple[DataLoader, Dict[str, DataLoader]]:
        mode = self.config.training_args.condition_dropout
        self.sft_policy = resolve_sft_dropout(
            type(self.adapter), self.config.model_args.model_name_or_path, mode
        )
        dataloader = build_offline_train_dataloader(
            config=self.config,
            accelerator=self.accelerator,
            preprocess_func=self.adapter.preprocess_func,
            supervision_type="demonstration",
            sft_policy=self.sft_policy,
            pipeline_io_contract=self.adapter.effective_pipeline_io_contract,
        )
        return dataloader, {}

    def _resolved_schedule(self) -> ScaleSchedule:
        cached = getattr(self, "_cached_resolved_schedule", None)
        if cached is None:
            cached = resolve_schedule_for_adapter(
                self.adapter, self.training_args.resolved_scale_schedule
            )
            self._cached_resolved_schedule = cached
        return cached

    def _autocast_dtype(self) -> Optional[torch.dtype]:
        mp = getattr(self.accelerator, "mixed_precision", "no")
        if mp == "fp16":
            return torch.float16
        if mp == "bf16":
            return torch.bfloat16
        return None

    def runtime_execution_identity_payload(self) -> dict[str, Any]:
        schedule = self._resolved_schedule()
        identity = super().runtime_execution_identity_payload()
        if identity["training"].get("condition_dropout", 0) == 0:
            identity["training"].pop("condition_dropout", None)
        else:
            identity["sft_condition_policy_revision"] = (
                self.adapter.sft_condition_dropout_policy.revision
            )
        if not self.config.data_args.enable_preprocess:
            identity["sft_condition_input"] = "on_demand"
        return {
            **identity,
            "scale_schedule": schedule.to_identity_dict(),
            "upsample_mode": self.training_args.upsample_mode,
            "upsample_beta": self.training_args.upsample_beta,
            "stage_encoding_mode": self.training_args.stage_encoding_mode,
            "audio_clock": self.training_args.audio_clock,
            "time_shift": self.training_args.time_shift,
        }

    def _sample_stage_index(self, generator: torch.Generator, num_stages: int) -> int:
        weights = self.training_args.stage_sampling_weights
        if weights is None:
            probs = torch.full((num_stages,), 1.0 / num_stages, dtype=torch.float32)
        else:
            probs = torch.tensor(weights, dtype=torch.float32)
            probs = probs / probs.sum()
        return int(torch.multinomial(probs, num_samples=1, generator=generator).item())

    def _record_condition_metrics(self, metrics, batch, masks, loss) -> None:
        counts = getattr(self, "_sft_counts", None)
        if counts is None:
            self._sft_counts = counts = [0, 0]
        for mask in masks:
            counts[0] += int(bool(mask))
            counts[1] += 1
        if self.accelerator.sync_gradients:
            rate = counts[0] / max(counts[1], 1)
            metrics["condition_dropout_rate"].append(loss.new_tensor(rate))
            counts[0] = 0
            counts[1] = 0

    def optimize_batch(self, batch: Any) -> None:
        """Apply one multi-scale flow-matching microstep to a demonstration batch."""
        output = self._require_demonstration_batch(batch)
        condition = dict(batch.condition)
        masks = condition.pop("_sft_mask", None)
        condition = resolve_offline_condition(condition, self)
        if masks is not None and not self.sft_policy.cached_empty_caption:
            condition["sft_condition_masks"] = masks

        self.adapter.train()
        prepared_condition = self.adapter.prepare_condition_state(condition)
        identity = record_noise_ids(batch.record_ids)
        schedule = self._resolved_schedule()
        surface: MultiScaleSurface = self.adapter.multiscale_surface

        time_gen = identity_timestep_generator(self, identity)
        stage_index = self._sample_stage_index(time_gen, schedule.num_stages)
        stage = schedule.stages[stage_index]
        batch_size = len(output.target_media)
        local_u = torch.rand((batch_size,), generator=time_gen, dtype=torch.float32).to(
            self.accelerator.device
        )
        audio_u = torch.rand((batch_size,), generator=time_gen, dtype=torch.float32).to(
            self.accelerator.device
        )

        clean_prev_state: Optional[LatentState] = None
        if self.training_args.stage_encoding_mode == "pixel_encode":
            # Encode stage k directly from pixel-resized DecodedMediaBatch at stage.geometry.
            media_k = (
                output.target_media
                if stage.geometry == schedule.target_geometry
                else resize_decoded_media_batch(output.target_media, stage.geometry)
            )
            cond_k = _stage_prepared_condition(
                prepared_condition,
                stage.geometry,
                adapter=self.adapter,
                batch_size=batch_size,
            )
            with stage_output_geometry(self.adapter, stage.geometry):
                encoded_k = self.adapter.encode_output_state(
                    media_k,
                    cond_k,
                    generator=independent_batch_generator(
                        self, identity, 0, STREAM_OUTPUT_ENCODING
                    ),
                )
            clean_for_stage = encoded_k.clean_state
            model_batch = bind_prepared_condition_output(cond_k, encoded_k.forward_context)
            if stage_index > 0:
                prev_geom = schedule.stages[stage_index - 1].geometry
                media_prev = (
                    output.target_media
                    if prev_geom == schedule.target_geometry
                    else resize_decoded_media_batch(output.target_media, prev_geom)
                )
                cond_prev = _stage_prepared_condition(
                    prepared_condition,
                    prev_geom,
                    adapter=self.adapter,
                    batch_size=batch_size,
                )
                with stage_output_geometry(self.adapter, prev_geom):
                    encoded_prev = self.adapter.encode_output_state(
                        media_prev,
                        cond_prev,
                        generator=independent_batch_generator(
                            self, identity, 1, STREAM_OUTPUT_ENCODING
                        ),
                    )
                clean_prev_state = encoded_prev.clean_state
        else:
            encoded_full = self.adapter.encode_output_state(
                output.target_media,
                prepared_condition,
                generator=independent_batch_generator(self, identity, 0, STREAM_OUTPUT_ENCODING),
            )
            clean_for_stage = encoded_full.clean_state
            model_batch = bind_prepared_condition_output(
                prepared_condition,
                encoded_full.forward_context,
            )

        noise_gen = independent_batch_generator(self, identity, stage_index, STREAM_FORWARD_NOISE)
        noised, times = build_pyramid_stage_training_batch(
            self.adapter,
            clean_for_stage,
            schedule,
            stage_index=stage_index,
            local_u=local_u,
            noise_generator=noise_gen,
            audio_u=audio_u,
            audio_clock=self.training_args.audio_clock,
            clean_prev_state=clean_prev_state,
            clean_is_stage_encoded=(self.training_args.stage_encoding_mode == "pixel_encode"),
            time_shift=self.training_args.time_shift,
        )
        stage_batch = surface.build_scale_forward_context(
            self.adapter,
            _as_stacked_batch(model_batch, batch_size),
            stage.geometry,
        )

        with self.accumulate_gradients():
            with self.autocast():
                predicted_velocity = forward_velocity_state(
                    self,
                    stage_batch,
                    noised.state,
                    times,
                    source="PyramidFlow policy",
                    **self.adapter.offline_training_forward_overrides,
                )
            per_sample_loss = flow_matching_per_sample_loss(
                self.adapter,
                predicted_velocity,
                noised,
            )
            loss = per_sample_loss.mean()
            self._backward_full_output_loss(loss)

            loss_info = self._get_loss_info()
            if masks is not None:
                self._record_condition_metrics(loss_info, batch, masks, loss)
            loss_info["loss"].append(loss.detach())
            if self.accelerator.sync_gradients:
                self._loss_info = self._apply_optimizer_step(loss_info)

    @torch.no_grad()
    def sample_progressive(
        self,
        batch: Mapping[str, Any],
        initial_state: LatentState,
        *,
        initial_geometry: Optional[ScaleGeometry] = None,
        generator: Optional[torch.Generator] = None,
        forward_kwargs: Optional[Dict[str, Any]] = None,
    ) -> LatentState:
        """Run train-consistent progressive sampling using this trainer's resolved schedule."""
        self.adapter.eval()
        first_tensor = next(iter(initial_state.components.values()))
        stacked = _as_stacked_batch(batch, int(first_tensor.shape[0]))
        return progressive_sample_latents(
            self.adapter,
            stacked,
            self._resolved_schedule(),
            initial_state=initial_state,
            initial_geometry=initial_geometry,
            generator=generator,
            forward_kwargs=forward_kwargs,
            audio_clock=self.training_args.audio_clock,
            autocast_dtype=self._autocast_dtype(),
            time_shift=self.training_args.time_shift,
        )

    @torch.no_grad()
    def sample_batch(
        self,
        batch: Dict[str, Any],
        reward_buffer: Optional[Any] = None,
        **extra_inference_kwargs: Any,
    ) -> List[BaseSample]:
        """Route periodic ``evaluate()`` through train-consistent progressive sampling."""
        return run_progressive_sample_batch(
            self,
            batch,
            init_samples_fn=lambda init_kwargs: super(PyramidFlowTrainer, self).sample_batch(
                batch, reward_buffer=None, **init_kwargs
            ),
            reward_buffer=reward_buffer,
            extra_inference_kwargs=extra_inference_kwargs,
        )

    def _get_loss_info(self) -> Dict[str, List[torch.Tensor]]:
        """Return the metric window, including for lightweight test instances."""
        loss_info = getattr(self, "_loss_info", None)
        if loss_info is None:
            loss_info = defaultdict(list)
            self._loss_info = loss_info
        return loss_info

    @staticmethod
    def _require_demonstration_batch(batch: Any) -> DemonstrationOutputBatch:
        if not isinstance(batch, OfflineBatch):
            raise TypeError(
                f"PyramidFlowTrainer expected OfflineBatch, received {type(batch).__name__}"
            )
        if not isinstance(batch.output, DemonstrationOutputBatch):
            raise TypeError(
                "PyramidFlowTrainer requires DemonstrationOutputBatch, "
                f"received {type(batch.output).__name__}"
            )
        return batch.output
