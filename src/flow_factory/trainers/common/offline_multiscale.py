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

"""Shared offline multi-scale target encoding, condition staging, and rank synchronization.

Single owner for the offline multi-scale plumbing shared between ``PyramidFlowTrainer``
and ``SwDTrainer``:
- pixel-space ``DecodedMediaBatch`` resizing for ``stage_encoding_mode='pixel_encode'``,
- adapter-owned stage condition preparation (delegating to ``MultiScaleSurface`` hooks
  rather than sniffing adapter-specific field names),
- unified single-/dual-stage clean latent encoding, and
- distributed stage/timestep synchronization for straggler elimination and Wan2.2-style
  dual-transformer FSDP/ZeRO3 safety.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ...contracts import MediaType
from ...data_utils.offline_dataset import DecodedMedia, DemonstrationOutputBatch
from ...models.condition_state import PreparedConditionState
from ...models.multiscale import (
    MultiScaleSurface,
    ScaleGeometry,
    ScaleSchedule,
    resample_spatial_grid,
)
from ...models.output_state import DecodedMediaBatch
from ...samples import BaseSample, LatentState, StackedSampleBatch
from .group_noise import STREAM_OUTPUT_ENCODING, independent_batch_generator
from .offline_batch import bind_prepared_condition_output


def as_stacked_batch(batch: Mapping[str, Any], batch_size: int) -> StackedSampleBatch:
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


def _resize_video_payload(payload: Any, geometry: ScaleGeometry) -> Any:
    """Resize one decoded video payload (PIL frame list, ndarray, or tensor) to ``geometry``."""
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


def stage_prepared_condition(
    prepared_condition: Any,
    geometry: ScaleGeometry,
    *,
    adapter: Any = None,
    batch_size: Optional[int] = None,
) -> Any:
    """Return a stage-resolution copy of ``prepared_condition`` for VAE output encoding.

    Delegates adapter-specific coupled condition/layout/mask resampling to
    ``adapter.multiscale_surface.prepare_stage_condition`` when declared, and otherwise
    rebuilds any pre-existing forward/output context keys via ``build_scale_forward_context``
    without injecting unowned geometry keys.
    """
    resolved_bs = batch_size if batch_size is not None else 1
    surface = getattr(adapter, "multiscale_surface", None) if adapter is not None else None
    if isinstance(surface, MultiScaleSurface) and surface.prepare_stage_condition is not None:
        return surface.prepare_stage_condition(adapter, prepared_condition, geometry, resolved_bs)

    updates: dict[str, Any] = {"height": geometry.height, "width": geometry.width}
    if geometry.num_frames is not None:
        updates["num_frames"] = geometry.num_frames

    if isinstance(prepared_condition, PreparedConditionState):
        cond = dict(prepared_condition.condition)
        fwd = dict(prepared_condition.forward_context)
        out = dict(prepared_condition.output_context)
        if isinstance(surface, MultiScaleSurface) and (fwd or out):
            merged: dict[str, Any] = {**cond, **fwd, **out}
            rebuilt = surface.build_scale_forward_context(
                adapter, as_stacked_batch(merged, resolved_bs), geometry
            )
            for key, val in rebuilt.items():
                if key in updates:
                    continue
                if key in fwd:
                    fwd[key] = val
                if key in out:
                    out[key] = val
                if key in cond:
                    cond[key] = val
        for key, value in updates.items():
            if key in fwd:
                fwd[key] = value
            if key in out:
                out[key] = value
            if key in cond:
                cond[key] = value
        return PreparedConditionState(condition=cond, forward_context=fwd, output_context=out)

    updated = dict(prepared_condition)
    if isinstance(surface, MultiScaleSurface) and updated:
        rebuilt = surface.build_scale_forward_context(
            adapter, as_stacked_batch(updated, resolved_bs), geometry
        )
        for key, val in rebuilt.items():
            if key in updated:
                updated[key] = val
    for key, value in updates.items():
        if key in updated:
            updated[key] = value
    return updated


def prepare_multiscale_stage_targets(
    trainer: Any,
    prepared_condition: Any,
    output: DemonstrationOutputBatch,
    schedule: ScaleSchedule,
    stage_index: int,
    identity: Tuple[int, ...],
    *,
    need_prev_stage: bool = False,
    nominal_schedule: Optional[ScaleSchedule] = None,
) -> Tuple[LatentState, Optional[LatentState], dict[str, Any]]:
    """Encode offline demonstration targets for ``stage_index`` under ``stage_encoding_mode``.

    Returns:
        ``(clean_stage, clean_prev_state, model_batch)`` where:
        - under ``pixel_encode``: ``clean_stage`` is encoded directly at ``stage.geometry``,
          ``clean_prev_state`` is encoded at ``stages[stage_index - 1].geometry`` when
          ``need_prev_stage and stage_index > 0`` (else ``None``), and ``model_batch`` is
          bound with stage-resolution condition & output forward context.
        - under ``latent_resample``: ``clean_stage`` is encoded once at target resolution,
          ``clean_prev_state`` is ``None``, and ``model_batch`` is bound at target resolution.
    """
    stage = schedule.stages[stage_index]
    nominal_stage = nominal_schedule.stages[stage_index] if nominal_schedule is not None else stage
    if trainer.training_args.stage_encoding_mode == "pixel_encode":
        media_k = (
            output.target_media
            if stage.geometry == schedule.target_geometry
            else resize_decoded_media_batch(output.target_media, stage.geometry)
        )
        cond_k = stage_prepared_condition(
            prepared_condition,
            stage.geometry,
            adapter=trainer.adapter,
            batch_size=len(output.target_media),
        )
        with stage_output_geometry(trainer.adapter, nominal_stage.geometry):
            encoded_k = trainer.adapter.encode_output_state(
                media_k,
                cond_k,
                generator=independent_batch_generator(trainer, identity, 0, STREAM_OUTPUT_ENCODING),
            )
        clean_prev_state: Optional[LatentState] = None
        if need_prev_stage and stage_index > 0:
            prev_geom = schedule.stages[stage_index - 1].geometry
            nominal_prev_geom = (
                nominal_schedule.stages[stage_index - 1].geometry
                if nominal_schedule is not None
                else prev_geom
            )
            media_prev = (
                output.target_media
                if prev_geom == schedule.target_geometry
                else resize_decoded_media_batch(output.target_media, prev_geom)
            )
            cond_prev = stage_prepared_condition(
                prepared_condition,
                prev_geom,
                adapter=trainer.adapter,
                batch_size=len(output.target_media),
            )
            with stage_output_geometry(trainer.adapter, nominal_prev_geom):
                encoded_prev = trainer.adapter.encode_output_state(
                    media_prev,
                    cond_prev,
                    generator=independent_batch_generator(
                        trainer, identity, 1, STREAM_OUTPUT_ENCODING
                    ),
                )
            clean_prev_state = encoded_prev.clean_state
        model_batch = bind_prepared_condition_output(cond_k, encoded_k.forward_context)
        return encoded_k.clean_state, clean_prev_state, model_batch

    encoded_full = trainer.adapter.encode_output_state(
        output.target_media,
        prepared_condition,
        generator=independent_batch_generator(trainer, identity, 0, STREAM_OUTPUT_ENCODING),
    )
    model_batch = bind_prepared_condition_output(
        prepared_condition,
        encoded_full.forward_context,
    )
    return encoded_full.clean_state, None, model_batch


def has_dual_transformer(adapter: Any) -> bool:
    """Return whether ``adapter`` routes timesteps across two transformers (e.g. Wan2.2)."""
    has_comp = getattr(adapter, "has_component", None)
    if not callable(has_comp) or not has_comp("transformer_2"):
        return False
    pipeline = getattr(adapter, "pipeline", None)
    boundary = getattr(getattr(pipeline, "config", None), "boundary_ratio", None)
    return boundary is not None and 0.0 < float(boundary) < 1.0


def synchronize_multiscale_stage(
    trainer: Any,
    stage_index: int,
    shared_u: Optional[float] = None,
) -> Tuple[int, Optional[float]]:
    """Broadcast ``stage_index`` (and optional dual-transformer ``shared_u``) across ranks.

    Synchronizing ``stage_index`` guarantees uniform spatial resolution across data-parallel
    ranks (avoiding resolution stragglers and matching graph depth under FSDP/ZeRO3).
    When ``adapter`` has dual transformers (``boundary_ratio`` + ``transformer_2``), also
    broadcasts ``shared_u`` so every FSDP rank enters the exact same sub-transformer branch.
    """
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return int(stage_index), shared_u
    device = trainer.accelerator.device
    stage_buf = torch.tensor([int(stage_index)], device=device, dtype=torch.int64)
    dist.broadcast(stage_buf, src=0)
    synced_stage = int(stage_buf.item())
    if shared_u is not None and has_dual_transformer(trainer.adapter):
        u_buf = torch.tensor([float(shared_u)], device=device, dtype=torch.float32)
        dist.broadcast(u_buf, src=0)
        return synced_stage, float(u_buf.item())
    return synced_stage, shared_u


__all__ = [
    "as_stacked_batch",
    "has_dual_transformer",
    "prepare_multiscale_stage_targets",
    "resize_decoded_media_batch",
    "stage_output_geometry",
    "stage_prepared_condition",
    "synchronize_multiscale_stage",
]
