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

"""Define the three public MiniMax H3 workflow adapters."""

from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Tuple, Union

import torch
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    PrepareModuleOutput,
    RowwiseParallel,
)

from ...contracts import (
    DECODED_AUDIO_REPRESENTATION,
    BatchCapability,
    GeometrySource,
    InputMediaBinding,
    InputMediaOrder,
    InputMediaRule,
    MediaFormat,
    MediaType,
    NegativePromptPolicy,
    RateRequirement,
)
from ...samples import (
    ComponentTimes,
    LatentState,
    MultiModalStepOutput,
    NoisedState,
    StackedSampleBatch,
)
from ...scheduler import MiniMaxH3SDEScheduler, SchedulerGroup
from ...utils.logger_utils import setup_logger
from ..abc import BaseAdapter
from ..backbone_features import (
    BackboneFeatureSurface,
    BlockStackSpec,
    CapturedTokens,
    StreamSpec,
    TapRuntimeContext,
    select_output_tensor,
    unwrap_component_root,
)
from ..checkpointing import CheckpointUnit
from ..output_state import DecodedMediaBatch, EncodedOutputState, OutputStateCodec
from ..parallelism.context import ContextParallelBoundary, ContextParallelCapability
from ..parallelism.packed import PackedColwiseParallel
from ..parallelism.plan import ComposedParallelStyle, sequence_parallel_enabled
from ..parallelism.sequence import SequenceBroadcastOutput, SequenceBroadcastParameter
from ..parallelism.tensor import ShardedInputReplicatedWeight
from ..pipeline_contracts import (
    IMAGE_FORMAT,
    VIDEO_FORMAT_OPTIONAL_FPS,
    audio_video_output_contract,
)
from ..runtime import ModularPipelineRuntime
from ..sft_dropout import CAPTION_DROPOUT, CaptionDropoutPolicy
from ._chunking import (
    H3_MAX_LORA_PROJECTION_TOKENS,
    H3_MAX_ROTARY_TOKENS,
    install_h3_in_forward_block_checkpointing,
    install_h3_lora_projection_chunking,
    install_h3_rotary_chunking,
)
from ._common import apply_forward_process_noise, draw_forward_process_noise
from ._condition import MiniMaxH3ConditionStatePreparer
from ._context_parallel import (
    H3ContextParallelLayout,
    compose_h3_sequence_boundaries,
    configure_h3_context_parallel,
    install_h3_context_parallel,
    validate_h3_context_parallel_config,
    validate_h3_context_parallel_module,
)
from ._diffusers_cache import H3_DIFFUSERS_CACHE_POLICIES, prepare_h3_diffusers_cache
from ._output import MiniMaxH3AVOutputCodec, validate_h3_encoded_output_geometry
from .workflow import (
    build_h3_component_runtime,
    build_h3_replay_forward_kwargs,
    build_h3_scheduler,
    build_h3_scheduler_group,
    decode_h3_adapter_latents,
    forward_h3_adapter,
    infer_h3_workflow,
    init_h3_target_module_map,
    load_h3_workflow_pipeline,
    map_h3_training_component_times,
    preprocess_h3_workflow,
)

_H3_PREPROCESS_CACHE_FIELDS = frozenset({"height", "width", "num_frames"})
_H3_PREPROCESS_CACHE_VERSION = "minimax-h3-v3"
logger = setup_logger(__name__)
_H3_OPTIONAL_AUDIO_REFERENCE_FORMAT = MediaFormat(
    type=MediaType.AUDIO,
    fps=RateRequirement.NOT_APPLICABLE,
    sample_rate=RateRequirement.OPTIONAL,
    representation=DECODED_AUDIO_REPRESENTATION,
)


def _build_h3_backbone_surface() -> BackboneFeatureSurface:
    """Build the shared packed audio-video-text backbone surface for MiniMax H3."""

    def resolve_blocks(adapter: Any, _sigma: float):
        return unwrap_component_root(adapter, adapter.transformer_component_name).transformer_blocks

    def _layout_entry(ctx: TapRuntimeContext, key: str) -> Any:
        layout = ctx.batch.get("layout")
        if isinstance(layout, list) and layout:
            layout = layout[0]
        if not isinstance(layout, Mapping) or key not in layout:
            raise ValueError(f"MiniMax H3 batch missing layout[{key!r}]")
        val = layout[key]
        if isinstance(val, torch.Tensor) and val.ndim == 2 and val.shape[0] == 1:
            val = val[0]
        return val

    def _cond_prefix_len(ctx: TapRuntimeContext, component: str) -> int:
        prefixes = ctx.batch.get("condition_prefixes")
        if isinstance(prefixes, list) and prefixes:
            prefixes = prefixes[0]
        if isinstance(prefixes, Mapping) and component in prefixes:
            val = prefixes[component]
            if isinstance(val, torch.Tensor):
                return int(val.shape[-2])
        return 0

    def _select_rows(
        tokens: torch.Tensor, indices: Optional[torch.Tensor], label: str
    ) -> torch.Tensor:
        if indices is None or indices.numel() == 0:
            raise ValueError(f"MiniMax H3 {label} stream has no tokens in the current forward")
        return tokens.index_select(1, indices.to(device=tokens.device, dtype=torch.long))

    def build_video(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        video_indices = _layout_entry(ctx, "video_indices")
        cond_count = _cond_prefix_len(ctx, "video")
        selected = _select_rows(tokens, video_indices[cond_count:], "video")
        root = unwrap_component_root(ctx.adapter, ctx.adapter.transformer_component_name)
        patch_size = getattr(getattr(root, "config", None), "patch_size", (1, 2, 2))
        pt, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
        layout = ctx.batch.get("layout")
        if isinstance(layout, list) and layout:
            layout = layout[0]
        spatial = None
        if isinstance(layout, Mapping) and all(
            k in layout for k in ("num_latent_frames", "latent_height", "latent_width")
        ):

            def _as_int(v: Any) -> int:
                if isinstance(v, list):
                    v = v[0]
                if isinstance(v, torch.Tensor):
                    return int(v.reshape(-1)[0].item())
                return int(v)

            shape = (
                _as_int(layout["num_latent_frames"]) // pt,
                _as_int(layout["latent_height"]) // ph,
                _as_int(layout["latent_width"]) // pw,
            )
            if shape[0] * shape[1] * shape[2] == selected.shape[1]:
                spatial = shape
        return CapturedTokens(tokens=selected, valid_mask=None, spatial_shape=spatial)

    def build_audio(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        audio_indices = _layout_entry(ctx, "audio_indices")
        cond_count = _cond_prefix_len(ctx, "audio")
        selected = _select_rows(tokens, audio_indices[cond_count:], "audio")
        return CapturedTokens(tokens=selected, valid_mask=None, spatial_shape=None)

    def build_text(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        selected = _select_rows(tokens, _layout_entry(ctx, "text_indices"), "text")
        return CapturedTokens(tokens=selected, valid_mask=None, spatial_shape=None)

    def build_reference(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        video_indices = _layout_entry(ctx, "video_indices")
        cond_count = _cond_prefix_len(ctx, "video")
        selected = _select_rows(tokens, video_indices[:cond_count], "reference")
        return CapturedTokens(tokens=selected, valid_mask=None, spatial_shape=None)

    return BackboneFeatureSurface(
        stacks={
            "blocks": BlockStackSpec(
                resolve_blocks=resolve_blocks,
                streams={
                    "video": StreamSpec(
                        spatial_rank=3,
                        select_raw=select_output_tensor(None),
                        build=build_video,
                    ),
                    "audio": StreamSpec(
                        spatial_rank=0,
                        select_raw=select_output_tensor(None),
                        build=build_audio,
                    ),
                    "text": StreamSpec(
                        spatial_rank=0,
                        select_raw=select_output_tensor(None),
                        build=build_text,
                    ),
                    "reference": StreamSpec(
                        spatial_rank=0,
                        select_raw=select_output_tensor(None),
                        build=build_reference,
                    ),
                    "joint": StreamSpec(
                        spatial_rank=0,
                        select_raw=select_output_tensor(None),
                        build=lambda tokens, _ctx: CapturedTokens(tokens=tokens),
                    ),
                },
            )
        },
        default_stack="blocks",
        max_forward_batch_size=1,
    )


def _build_h3_multiscale_surface():
    from ..multiscale import (
        MultiScaleSurface,
        ScaleGeometry,
        SpatialTransformFn,
        clone_batch_with_updates,
        make_divisibility_validator,
        resample_spatial_grid,
    )
    from ._common import pack_video_latents, unpack_video_latents
    from .blocks import require_minimax_h3_support

    def resolve_grid(adapter: Any, geometry: ScaleGeometry) -> Tuple[int, int]:
        ratio = int(adapter.pipeline.vae_spatial_compression_ratio)
        if geometry.height % (2 * ratio) != 0 or geometry.width % (2 * ratio) != 0:
            raise ValueError(
                f"{type(adapter).__name__} geometry {(geometry.height, geometry.width)} "
                f"must be divisible by {2 * ratio}"
            )
        return geometry.height // ratio, geometry.width // ratio

    def apply_transform(
        adapter: Any,
        state: LatentState,
        source_geometry: ScaleGeometry,
        target_geometry: ScaleGeometry,
        transform_fn: SpatialTransformFn,
    ) -> LatentState:
        src_h_lat, src_w_lat = resolve_grid(adapter, source_geometry)
        dst_h_lat, dst_w_lat = resolve_grid(adapter, target_geometry)
        video = state.components["video"]
        rows_per_frame = (src_h_lat // 2) * (src_w_lat // 2)
        if rows_per_frame < 1 or video.shape[1] % rows_per_frame != 0:
            raise ValueError(
                f"MiniMax H3 video seq_len={video.shape[1]} not divisible by "
                f"rows_per_frame={rows_per_frame} for latent_hw={(src_h_lat, src_w_lat)}"
            )
        frames = int(video.shape[1]) // rows_per_frame
        grid = unpack_video_latents(video, frames=frames, height=src_h_lat, width=src_w_lat)
        resized = transform_fn(grid, (dst_h_lat, dst_w_lat))
        repacked = pack_video_latents(resized)
        new_components = dict(state.components)
        new_components["video"] = repacked
        new_masks = None
        if state.active_masks is not None:
            from ..multiscale import resample_binary_mask

            new_masks = dict(state.active_masks)
            if "video" in new_masks:
                vm = new_masks["video"]
                bsz = int(vm.shape[0])
                has_trailing = vm.ndim == 3
                h_tok_src, w_tok_src = src_h_lat // 2, src_w_lat // 2
                h_tok_dst, w_tok_dst = dst_h_lat // 2, dst_w_lat // 2
                mask_grid = vm.reshape(bsz, 1, frames, h_tok_src, w_tok_src)
                resized_mask = resample_binary_mask(mask_grid, (h_tok_dst, w_tok_dst)).reshape(
                    bsz, frames * h_tok_dst * w_tok_dst
                )
                new_masks["video"] = resized_mask.unsqueeze(-1) if has_trailing else resized_mask
        return LatentState(new_components, active_masks=new_masks)

    def _extract_scalar_int(val: Any) -> int:
        if isinstance(val, torch.Tensor):
            return int(val.item())
        if isinstance(val, (list, tuple)):
            return int(val[0])
        return int(val)

    def _probe_official_target_grids(
        adapter: Any,
        dst_h_lat: int,
        dst_w_lat: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, float, float]:
        """Query ``PrepareLayoutStep.build_packed_sequence`` for exact frame & width RoPE."""
        sym = require_minimax_h3_support()
        patch_size = tuple(int(v) for v in adapter.pipeline.patch_size)
        audio_channels = int(getattr(adapter.pipeline, "audio_channels", 2))
        audio_tag = int(getattr(adapter.pipeline, "audio_tag", 2))
        video_tag = int(adapter.pipeline.video_tag)
        probe_pos, _, probe_vid, probe_aud, _, _, _ = sym.PrepareLayoutStep.build_packed_sequence(
            text_token_tags=torch.ones((1,), dtype=torch.long),
            num_latent_frames=1,
            latent_height=dst_h_lat,
            latent_width=dst_w_lat,
            num_audio_latents=1,
            patch_size=patch_size,
            audio_channels=audio_channels,
            audio_tag=audio_tag,
            video_tag=video_tag,
            keyframe_anchors=(),
        )
        frame_grid = probe_pos[probe_vid, 1:].to(device=device, dtype=dtype)
        width_first = float(probe_pos[probe_aud[0], 2].item())
        width_last = float(probe_pos[probe_aud[-1], 2].item())
        return frame_grid, width_first, width_last

    def _rebuild_layout_dict(
        adapter: Any,
        layout: Mapping[str, Any],
        dst_h_lat: int,
        dst_w_lat: int,
    ) -> Tuple[Dict[str, Any], Optional[Tuple[int, int, int]]]:
        """Rebuild H3 packed layout using official Diffusers rules for t2va, fl2va, and ref2va.

        Returns ``(rebuilt_layout, fl2va_keyframe_resize)`` where ``fl2va_keyframe_resize`` is
        ``(num_anchors, old_h_tok, old_w_tok)`` when FL2VA keyframe prefixes must also be resized.
        """
        sym = require_minimax_h3_support()
        patch_size = tuple(int(v) for v in adapter.pipeline.patch_size)
        _, patch_h, patch_w = patch_size
        audio_channels = int(getattr(adapter.pipeline, "audio_channels", 2))
        audio_tag = int(getattr(adapter.pipeline, "audio_tag", 2))
        video_tag = int(adapter.pipeline.video_tag)

        pos_ids = layout["position_ids"]
        if pos_ids.ndim == 3:
            pos_ids = pos_ids[0]
        token_tags = layout["token_tags"]
        if token_tags.ndim == 2:
            token_tags = token_tags[0]
        video_indices = layout["video_indices"]
        if video_indices.ndim == 2:
            video_indices = video_indices[0]
        audio_indices = layout.get("audio_indices")
        if isinstance(audio_indices, torch.Tensor) and audio_indices.ndim == 2:
            audio_indices = audio_indices[0]
        text_indices = layout.get("text_indices")
        if isinstance(text_indices, torch.Tensor) and text_indices.ndim == 2:
            text_indices = text_indices[0]

        cond_video = _extract_scalar_int(layout["num_condition_video_rows"])
        cond_audio = (
            _extract_scalar_int(layout["num_condition_audio_rows"])
            if "num_condition_audio_rows" in layout
            else 0
        )
        old_target_indices = video_indices[cond_video:]
        frame_times = torch.unique_consecutive(pos_ids[old_target_indices, 0])
        num_latent_frames = int(frame_times.numel())
        workflow = getattr(adapter, "workflow", None)

        # Official full rebuild for t2va and fl2va (recomputes keyframe rows + audio width RoPE).
        if (
            workflow in ("t2va", "fl2va")
            and isinstance(text_indices, torch.Tensor)
            and isinstance(audio_indices, torch.Tensor)
        ):
            num_text = int(text_indices.numel())
            num_audio_latents = int(audio_indices.numel() - cond_audio) // audio_channels
            old_rpf = int(old_target_indices.numel()) // max(num_latent_frames, 1)
            keyframe_anchors: tuple[str, ...] = ()
            fl2va_resize: Optional[Tuple[int, int, int]] = None
            if workflow == "fl2va" and cond_video > 0:
                if old_rpf < 1 or cond_video % old_rpf != 0:
                    raise ValueError(
                        f"MiniMax H3 FL2VA cond_video={cond_video} not divisible by "
                        f"rows_per_frame={old_rpf}"
                    )
                num_anchors = cond_video // old_rpf
                old_anchor_times = [
                    float(pos_ids[video_indices[k * old_rpf], 0].item()) for k in range(num_anchors)
                ]
                keyframe_anchors = tuple(
                    "first" if abs(t - float(num_text)) < 1e-4 else "last" for t in old_anchor_times
                )
                old_h_tok = int(torch.unique(pos_ids[old_target_indices, 1]).numel())
                old_w_tok = int(torch.unique(pos_ids[old_target_indices, 2]).numel())
                fl2va_resize = (num_anchors, old_h_tok, old_w_tok)

            (
                new_pos_ids,
                new_token_tags,
                new_video_indices,
                new_audio_indices,
                new_text_indices,
                new_cond_video,
                new_cond_audio,
            ) = sym.PrepareLayoutStep.build_packed_sequence(
                text_token_tags=token_tags[text_indices].cpu(),
                num_latent_frames=num_latent_frames,
                latent_height=dst_h_lat,
                latent_width=dst_w_lat,
                num_audio_latents=num_audio_latents,
                patch_size=patch_size,
                audio_channels=audio_channels,
                audio_tag=audio_tag,
                video_tag=video_tag,
                keyframe_anchors=keyframe_anchors,
            )
            rebuilt = dict(layout)
            rebuilt["position_ids"] = new_pos_ids.to(device=pos_ids.device, dtype=pos_ids.dtype)
            rebuilt["token_tags"] = new_token_tags.to(
                device=token_tags.device, dtype=token_tags.dtype
            )
            rebuilt["video_indices"] = new_video_indices.to(
                device=video_indices.device, dtype=video_indices.dtype
            )
            rebuilt["audio_indices"] = new_audio_indices.to(
                device=audio_indices.device, dtype=audio_indices.dtype
            )
            rebuilt["text_indices"] = new_text_indices.to(
                device=text_indices.device, dtype=text_indices.dtype
            )
            rebuilt["num_condition_video_rows"] = new_cond_video
            rebuilt["num_condition_audio_rows"] = new_cond_audio
            if "latent_height" in layout:
                rebuilt["latent_height"] = dst_h_lat
            if "latent_width" in layout:
                rebuilt["latent_width"] = dst_w_lat
            return rebuilt, fl2va_resize

        # Ref2VA (or mock layout without text/audio indices): keep independent reference blocks
        # untouched, update target audio (and target-pinned pure-audio ref) width RoPE extremes,
        # and rebuild target video rows with the official target frame grid.
        target_start = int(old_target_indices[0].item())
        new_rows_per_frame = (dst_h_lat // patch_h) * (dst_w_lat // patch_w)
        new_video_rows = num_latent_frames * new_rows_per_frame
        frame_grid, width_first, width_last = _probe_official_target_grids(
            adapter, dst_h_lat, dst_w_lat, pos_ids.device, pos_ids.dtype
        )

        prefix_pos = pos_ids[:target_start].clone()
        if isinstance(audio_indices, torch.Tensor) and audio_indices.numel() > cond_audio:
            audio_channels = int(getattr(adapter.pipeline, "audio_channels", 2))
            target_audio_idx = audio_indices[cond_audio:]
            old_w_first = float(prefix_pos[int(target_audio_idx[0].item()), 2].item())
            old_w_last = float(prefix_pos[int(target_audio_idx[-1].item()), 2].item())

            # 1. Update reference audio rows (strictly [:cond_audio]): leave video-reference
            #    soundtracks untouched (they immediately precede their video reference block at
            #    the identical rotary_time), and re-pin pure-audio reference rows to target width.
            ref_rows = [
                int(v) for v in audio_indices[:cond_audio].tolist() if int(v) < target_start
            ]
            ref_spans: list[Tuple[int, int]] = []
            for row in ref_rows:
                if ref_spans and row == ref_spans[-1][1]:
                    ref_spans[-1] = (ref_spans[-1][0], row + 1)
                else:
                    ref_spans.append((row, row + 1))
            for span_start, span_stop in ref_spans:
                # If a video reference block immediately follows span_stop, its paired soundtrack
                # rows are precisely the rows in [span_start, span_stop) with rotary_time >=
                # pos_ids[span_stop, 0]; any earlier rows in the same contiguous span belong to
                # preceding pure-audio references (e.g. [audio, video+audio] ordering).
                vid_rotary_cutoff: Optional[float] = None
                if span_stop < target_start and int(token_tags[span_stop].item()) == video_tag:
                    vid_t = float(pos_ids[span_stop, 0].item())
                    # Video-ref soundtrack shares vid_t (whereas an image ref after pure audio has
                    # vid_t strictly greater than every audio row's start time).
                    if any(
                        abs(float(pos_ids[r, 0].item()) - vid_t) < 1e-6
                        for r in range(span_start, span_stop)
                    ):
                        vid_rotary_cutoff = vid_t
                for row in range(span_start, span_stop):
                    if (
                        vid_rotary_cutoff is not None
                        and float(pos_ids[row, 0].item()) >= vid_rotary_cutoff - 1e-6
                    ):
                        continue
                    old_x = float(prefix_pos[row, 2].item())
                    if abs(old_x - old_w_first) < 1e-6:
                        prefix_pos[row, 2] = width_first
                    elif abs(old_x - old_w_last) < 1e-6:
                        prefix_pos[row, 2] = width_last

            # 2. Update target audio rows ([cond_audio:]) directly to target width extremes.
            target_rows = [int(v) for v in target_audio_idx.tolist() if int(v) < target_start]
            per_channel = len(target_rows) // max(audio_channels, 1)
            if per_channel > 0:
                for idx_in_span, row in enumerate(target_rows):
                    prefix_pos[row, 2] = width_first if idx_in_span < per_channel else width_last

        new_video_pos = torch.empty(
            (num_latent_frames, new_rows_per_frame, 3), device=pos_ids.device, dtype=pos_ids.dtype
        )
        new_video_pos[:, :, 0] = frame_times[:, None]
        new_video_pos[:, :, 1:] = frame_grid[None]

        new_pos_ids = torch.cat([prefix_pos, new_video_pos.reshape(-1, 3)], dim=0)
        new_token_tags = torch.cat(
            [
                token_tags[:target_start],
                torch.full(
                    (new_video_rows,),
                    video_tag,
                    device=token_tags.device,
                    dtype=token_tags.dtype,
                ),
            ],
            dim=0,
        )
        new_video_indices = torch.cat(
            [
                video_indices[:cond_video],
                torch.arange(
                    target_start,
                    target_start + new_video_rows,
                    device=video_indices.device,
                    dtype=video_indices.dtype,
                ),
            ],
            dim=0,
        )
        rebuilt = dict(layout)
        rebuilt["position_ids"] = new_pos_ids
        rebuilt["token_tags"] = new_token_tags
        rebuilt["video_indices"] = new_video_indices
        if "latent_height" in layout:
            rebuilt["latent_height"] = dst_h_lat
        if "latent_width" in layout:
            rebuilt["latent_width"] = dst_w_lat
        return rebuilt, None

    def _resize_fl2va_video_prefix(
        adapter: Any,
        prefixes: Any,
        fl2va_resize: Tuple[int, int, int],
        dst_h_lat: int,
        dst_w_lat: int,
    ) -> Any:
        """Resample packed FL2VA keyframe condition_prefixes['video'] to target latent grid."""
        num_anchors, old_h_tok, old_w_tok = fl2va_resize
        _, patch_h, patch_w = (int(v) for v in adapter.pipeline.patch_size)
        old_h_lat, old_w_lat = old_h_tok * patch_h, old_w_tok * patch_w
        if (old_h_lat, old_w_lat) == (dst_h_lat, dst_w_lat):
            return prefixes

        def _resize_one_dict(entry: Mapping[str, Any]) -> dict[str, Any]:
            copied = dict(entry)
            vid = copied.get("video")
            if (
                not isinstance(vid, torch.Tensor)
                or vid.shape[-2] != num_anchors * old_h_tok * old_w_tok
            ):
                return copied
            unbatched = vid.ndim == 2
            packed = vid.unsqueeze(0) if unbatched else vid
            grid = unpack_video_latents(
                packed, frames=num_anchors, height=old_h_lat, width=old_w_lat
            )
            resized = resample_spatial_grid(grid, (dst_h_lat, dst_w_lat), mode="area")
            repacked = pack_video_latents(resized)
            copied["video"] = repacked[0] if unbatched else repacked
            return copied

        if isinstance(prefixes, list):
            return [
                _resize_one_dict(item) if isinstance(item, Mapping) else item for item in prefixes
            ]
        if isinstance(prefixes, Mapping):
            return _resize_one_dict(prefixes)
        return prefixes

    def build_context(
        adapter: Any,
        batch: StackedSampleBatch,
        target_geometry: ScaleGeometry,
    ) -> StackedSampleBatch:
        dst_h_lat, dst_w_lat = resolve_grid(adapter, target_geometry)
        updates: dict[str, Any] = {
            "height": target_geometry.height,
            "width": target_geometry.width,
        }
        # Preserve already-aligned num_frames on the batch instead of overwriting it.
        if target_geometry.num_frames is not None and batch.get("num_frames") is None:
            updates["num_frames"] = target_geometry.num_frames
        raw_layout = batch.get("layout")
        rebuilt_for_flat: Optional[Mapping[str, Any]] = None
        fl2va_resize: Optional[Tuple[int, int, int]] = None
        if isinstance(raw_layout, list) and raw_layout:
            pairs = [
                _rebuild_layout_dict(adapter, entry, dst_h_lat, dst_w_lat) for entry in raw_layout
            ]
            rebuilt_list = [p[0] for p in pairs]
            updates["layout"] = rebuilt_list
            rebuilt_for_flat = rebuilt_list[0]
            fl2va_resize = pairs[0][1]
        elif isinstance(raw_layout, Mapping):
            rebuilt_single, fl2va_resize = _rebuild_layout_dict(
                adapter, raw_layout, dst_h_lat, dst_w_lat
            )
            updates["layout"] = rebuilt_single
            rebuilt_for_flat = rebuilt_single
        elif "position_ids" in batch and "video_indices" in batch:
            rebuilt_single, fl2va_resize = _rebuild_layout_dict(
                adapter, batch, dst_h_lat, dst_w_lat
            )
            updates["layout"] = rebuilt_single
            rebuilt_for_flat = rebuilt_single

        if fl2va_resize is not None and batch.get("condition_prefixes") is not None:
            updates["condition_prefixes"] = _resize_fl2va_video_prefix(
                adapter, batch["condition_prefixes"], fl2va_resize, dst_h_lat, dst_w_lat
            )

        if rebuilt_for_flat is not None:
            for key in (
                "position_ids",
                "token_tags",
                "video_indices",
                "audio_indices",
                "text_indices",
                "num_condition_video_rows",
                "num_condition_audio_rows",
            ):
                if key in batch and key in rebuilt_for_flat:
                    updates[key] = rebuilt_for_flat[key]
        if "latent_height" in batch:
            updates["latent_height"] = dst_h_lat
        if "latent_width" in batch:
            updates["latent_width"] = dst_w_lat

        raw_geom = batch.get("geometry")
        if isinstance(raw_geom, list) and raw_geom:
            updates["geometry"] = [
                {
                    **entry,
                    "height": target_geometry.height,
                    "width": target_geometry.width,
                    "latent_height": dst_h_lat,
                    "latent_width": dst_w_lat,
                }
                for entry in raw_geom
            ]
        elif isinstance(raw_geom, Mapping):
            updates["geometry"] = {
                **raw_geom,
                "height": target_geometry.height,
                "width": target_geometry.width,
                "latent_height": dst_h_lat,
                "latent_width": dst_w_lat,
            }
        return clone_batch_with_updates(batch, updates)

    def _align_rank(orig: Any, rebuilt: Any) -> Any:
        if (
            isinstance(orig, torch.Tensor)
            and isinstance(rebuilt, torch.Tensor)
            and orig.ndim == rebuilt.ndim + 1
            and orig.shape[0] == 1
        ):
            return rebuilt.unsqueeze(0)
        return rebuilt

    def prepare_stage_condition(
        adapter: Any,
        prepared_condition: Any,
        geometry: ScaleGeometry,
        batch_size: int,
    ) -> Any:
        """Rebuild H3 nested & flat layout, geometry, and FL2VA prefixes for stage encoding."""
        from ...samples import BaseSample, StackedSampleBatch
        from ..condition_state import PreparedConditionState

        def _wrap(merged: Mapping[str, Any]) -> StackedSampleBatch:
            wrapped = StackedSampleBatch(
                [
                    BaseSample(height=geometry.height, width=geometry.width)
                    for _ in range(batch_size)
                ]
            )
            for k, v in merged.items():
                wrapped[k] = v
            return wrapped

        if isinstance(prepared_condition, PreparedConditionState):
            cond = dict(prepared_condition.condition)
            fwd = dict(prepared_condition.forward_context)
            out = dict(prepared_condition.output_context)
            rebuilt = build_context(adapter, _wrap({**cond, **fwd, **out}), geometry)
            for key in list(rebuilt.keys()):
                val = rebuilt[key]
                if key in fwd:
                    fwd[key] = _align_rank(fwd[key], val)
                if key in out:
                    out[key] = _align_rank(out[key], val)
                if key in cond:
                    cond[key] = _align_rank(cond[key], val)
            return PreparedConditionState(condition=cond, forward_context=fwd, output_context=out)

        updated = dict(prepared_condition)
        rebuilt = build_context(adapter, _wrap(updated), geometry)
        for key in list(rebuilt.keys()):
            if key in updated:
                updated[key] = _align_rank(updated[key], rebuilt[key])
        return updated

    return MultiScaleSurface(
        spatial_components=("video",),
        non_spatial_components=("audio",),
        supports_independent_non_spatial_clock=True,
        apply_spatial_transform=apply_transform,
        build_scale_forward_context=build_context,
        validate_scale_geometry=make_divisibility_validator(spatial_multiple=32, token_stride=32),
        resolve_latent_grid=resolve_grid,
        prepare_stage_condition=prepare_stage_condition,
        eval_init_at_target_geometry=True,
    )


class _MiniMaxH3WorkflowAdapter:
    """Workflow-invariant behavior shared by the MiniMax H3 adapters.

    Concrete adapters remain direct ``BaseAdapter`` subclasses that declare their workflow
    identity, I/O contract, canonical transformer name, and component lists. Ref2VA also
    opts into ordered references, sets FSDP2 memory options, and overrides ``apply_lora``
    to chunk LoRA projections under FSDP2.
    """

    backbone_feature_surface = _build_h3_backbone_surface()
    multiscale_surface = _build_h3_multiscale_surface()
    sft_condition_dropout_policy = CAPTION_DROPOUT
    trajectory_component_order: ClassVar[Tuple[str, ...]] = ("video", "audio")
    differentiable_decode_fields = ("video", "audio")
    differentiable_decode_modules = ("vae", "audio_vae")
    flow_velocity_direction: ClassVar[Literal["data"]] = "data"
    preprocess_cache_fields: ClassVar[frozenset[str]] = _H3_PREPROCESS_CACHE_FIELDS
    preprocess_cache_version: ClassVar[str] = _H3_PREPROCESS_CACHE_VERSION
    supports_diffusers_cache: ClassVar[bool] = True
    supported_diffusers_cache_policies: ClassVar[frozenset[str]] = H3_DIFFUSERS_CACHE_POLICIES
    supports_fsdp2_cpu_efficient_loading: ClassVar[bool] = True
    supports_sharded_target_materialization: ClassVar[bool] = True
    supports_checkpoint_slice_loading: ClassVar[bool] = True
    requires_pairwise_policy_activation_offload: ClassVar[bool] = True
    # Official Diffusers recipe: load at BF16 and let each ModelMixin preserve
    # its declared FP32 islands (including both H3 autoencoders).
    component_load_dtype_defaults: ClassVar[torch.dtype] = torch.bfloat16

    context_parallel_capability = ContextParallelCapability(
        layout=H3ContextParallelLayout.PACKED_AUDIO_VIDEO_TEXT, tensor_parallel=True
    )

    @classmethod
    def validate_context_parallel_module(cls, module, degree, tp_size=1):
        validate_h3_context_parallel_module(module, degree, tp_size)

    @classmethod
    def configure_context_parallel_module(cls, module):
        configure_h3_context_parallel(module)

    @classmethod
    def install_context_parallel_module(cls, module, config):
        install_h3_context_parallel(module, config)

    @classmethod
    def compose_context_parallel_sequence_boundaries(
        cls, module
    ) -> tuple[ContextParallelBoundary, ...]:
        return compose_h3_sequence_boundaries(module)

    @classmethod
    def tensor_parallel_plan(cls) -> Dict[str, Any]:
        """Shard native attention, SwiGLU and modulation with canonical weights.

        PackedColwiseParallel exchanges activations after an ordinary output-row
        shard, so checkpoints keep the native two-dimensional parameter ordering.
        The text refiner uses the same attention and packed SwiGLU projection recipe.
        """
        refiner = "token_refiner.refiner_blocks.*"
        return {
            f"{refiner}.ff.net.0.proj": PackedColwiseParallel((1, 1)),
            f"{refiner}.ff.net.2": RowwiseParallel(),
            f"{refiner}.attn.to_q": ColwiseParallel(),
            f"{refiner}.attn.to_k": ColwiseParallel(),
            f"{refiner}.attn.to_v": ColwiseParallel(),
            f"{refiner}.attn.to_out.0": RowwiseParallel(),
            f"{refiner}.attn.norm_q": ShardedInputReplicatedWeight(),
            f"{refiner}.attn.norm_k": ShardedInputReplicatedWeight(),
            "transformer_blocks.*.adaln_proj.linear": RowwiseParallel(input_layouts=Replicate()),
            "norm_out.linear": RowwiseParallel(input_layouts=Replicate()),
            "transformer_blocks.*.ff.net.0.proj": PackedColwiseParallel((1, 1)),
            "transformer_blocks.*.ff.net.2": RowwiseParallel(),
            "transformer_blocks.*.attn.to_q": ColwiseParallel(),
            "transformer_blocks.*.attn.to_k": ColwiseParallel(),
            "transformer_blocks.*.attn.to_v": ColwiseParallel(),
            "transformer_blocks.*.attn.to_out.0": RowwiseParallel(),
            # Per-head RMSNorm over attention_head_dim: replicated weight fed a
            # head-sharded input, so its gradient is a partial sum.
            "transformer_blocks.*.attn.norm_q": ShardedInputReplicatedWeight(),
            "transformer_blocks.*.attn.norm_k": ShardedInputReplicatedWeight(),
        }

    @classmethod
    def sequence_parallel_plan(cls) -> Dict[str, Any]:
        """Compose token-sharded modulation with attention and packed FFN TP.

        Each block narrows its own per-token modulation indices. Attention and FFN
        gather inputs and reduce-scatter outputs. Native modulation tables sum
        token-partial gradients before their rowwise projection backward; replicated
        norms retain their own parameter reductions. Both output
        heads gather before the native root selects global video/audio indices.
        The model-owned CP bridge places native cuts before these SP boundaries.
        Text refinement independently pads and masks its own token stream, then
        gathers and removes padding before the root packs text/video/audio rows.
        Without CP, the packed rows are padded to ``tp_size`` and padded keys are
        masked, so any prompt length composes with SP; CP replaces that padding.
        """
        from ._sequence_parallel import H3PackedSequencePadding, H3RefinerSequenceParallel

        # `MiniMaxH3TransformerBlock.forward` is called positionally with
        # `(hidden_states, temb, adaln_indices, rotary_emb)` and
        # `MiniMaxH3Attention` with `(hidden_states, rotary_emb,
        # attention_mask)`. `PrepareModuleInput` wants one layout per positional
        # argument; `None` leaves that argument alone, which is what the
        # replicated conditioning and the rotary tuple need.
        slice_modulation_rows = PrepareModuleInput(
            input_layouts=(Shard(1), None, Replicate(), None),
            desired_input_layouts=(Shard(1), None, Shard(0), None),
            use_local_output=True,
        )
        refiner = "token_refiner.refiner_blocks.*"
        return {
            "": ComposedParallelStyle(H3RefinerSequenceParallel(), H3PackedSequencePadding()),
            f"{refiner}.norm1": SequenceBroadcastParameter(),
            f"{refiner}.norm2": SequenceBroadcastParameter(),
            f"{refiner}.attn": PrepareModuleInput(
                input_layouts=(Shard(1),),
                desired_input_layouts=(Replicate(),),
                use_local_output=True,
            ),
            f"{refiner}.attn.to_out.0": RowwiseParallel(output_layouts=Shard(1)),
            f"{refiner}.ff.net.0": PrepareModuleInput(
                input_layouts=(Shard(1),),
                desired_input_layouts=(Replicate(),),
                use_local_output=True,
            ),
            f"{refiner}.ff.net.2": RowwiseParallel(output_layouts=Shard(1)),
            "token_refiner.final_norm": SequenceBroadcastParameter(),
            "transformer_blocks.*": slice_modulation_rows,
            "transformer_blocks.0": PrepareModuleInput(
                input_layouts=(Replicate(), None, Replicate(), None),
                desired_input_layouts=(Shard(1), None, Shard(0), None),
                use_local_output=True,
            ),
            "transformer_blocks.*.norm1": SequenceBroadcastParameter(),
            "transformer_blocks.*.norm2": SequenceBroadcastParameter(),
            # Rowwise backward restores the full time-embedding gradient after
            # these six native tables sum their disjoint token contributions.
            "transformer_blocks.*.adaln_proj": SequenceBroadcastOutput(
                output_indices=tuple(range(6))
            ),
            "transformer_blocks.*.attn": PrepareModuleInput(
                input_layouts=(Shard(1), None, None),
                desired_input_layouts=(Replicate(), None, None),
                use_local_output=True,
            ),
            "transformer_blocks.*.attn.to_out.0": RowwiseParallel(output_layouts=Shard(1)),
            # Gather within each native chunk, then restore its local token count
            # at net.2 so _ChunkedFeedForward preserves assembly order.
            "transformer_blocks.*.ff.net.0": PrepareModuleInput(
                input_layouts=(Shard(1),),
                desired_input_layouts=(Replicate(),),
                use_local_output=True,
            ),
            "transformer_blocks.*.ff.net.2": RowwiseParallel(output_layouts=Shard(1)),
            "norm_out": PrepareModuleInput(
                input_layouts=(Shard(1), None, Replicate()),
                desired_input_layouts=(Shard(1), None, Shard(0)),
                use_local_output=True,
            ),
            "norm_out.norm": SequenceBroadcastParameter(),
            "norm_out.linear": ComposedParallelStyle(
                RowwiseParallel(input_layouts=Replicate()), SequenceBroadcastOutput()
            ),
            "proj_out": ComposedParallelStyle(
                SequenceBroadcastParameter(),
                PrepareModuleOutput(
                    output_layouts=Shard(1),
                    desired_output_layouts=Replicate(),
                    use_local_output=True,
                ),
            ),
            "audio_proj_out": ComposedParallelStyle(
                SequenceBroadcastParameter(),
                PrepareModuleOutput(
                    output_layouts=Shard(1),
                    desired_output_layouts=Replicate(),
                    use_local_output=True,
                ),
            ),
        }

    def prepare_diffusers_cache(
        self,
        policy: str,
        component_name: str,
        transformer: torch.nn.Module,
    ) -> None:
        """Register H3 block metadata required by FirstBlockCache.

        Args:
            policy: User-facing diffusers cache policy identifier.
            component_name: Canonical transformer component name.
            transformer: Prepared transformer route that will receive the policy.

        Raises:
            ValueError: If the accelerator targets another workflow component.
        """
        if component_name != self.transformer_component_name:
            raise ValueError(
                f"MiniMax H3 workflow={self.workflow!r} diffusers cache expected component "
                f"{self.transformer_component_name!r}, received {component_name!r}"
            )
        prepare_h3_diffusers_cache(policy, transformer)

    def _gradient_checkpointing_units(
        self,
        component_name: str,
        component: torch.nn.Module,
    ) -> List[CheckpointUnit]:
        """Return H3's token-refiner then joint-transformer execution order."""
        expected_name = self.transformer_component_name
        if component_name != expected_name:
            raise ValueError(
                f"expected H3 checkpoint component {expected_name!r}, "
                f"received {component_name!r}"
            )
        token_refiner = getattr(component, "token_refiner", None)
        refiner_blocks = getattr(token_refiner, "refiner_blocks", None)
        transformer_blocks = getattr(component, "transformer_blocks", None)
        if not isinstance(refiner_blocks, torch.nn.ModuleList) or not isinstance(
            transformer_blocks,
            torch.nn.ModuleList,
        ):
            raise TypeError(
                "expected MiniMax H3 checkpoint stacks as ModuleList, received "
                f"token_refiner.refiner_blocks={type(refiner_blocks).__name__}, "
                f"transformer_blocks={type(transformer_blocks).__name__}"
            )
        return [
            *[
                (f"token_refiner.refiner_blocks.{index}", block)
                for index, block in enumerate(refiner_blocks)
            ],
            *[
                (f"transformer_blocks.{index}", block)
                for index, block in enumerate(transformer_blocks)
            ],
        ]

    def load_pipeline(self) -> Any:
        """Load this modular workflow from a local directory or Hugging Face repo."""
        if self.config.parallelism_args.effective_context_parallel_size > 1:
            from diffusers import MiniMaxH3Transformer3DModel

            metadata = MiniMaxH3Transformer3DModel.load_config(
                self.model_args.model_name_or_path, subfolder=self.transformer_component_name
            )
            validate_h3_context_parallel_config(
                metadata,
                self.config.parallelism_args.effective_context_parallel_size,
                self.config.parallelism_args.effective_tensor_parallel_size,
            )
        return load_h3_workflow_pipeline(
            self.model_args.model_name_or_path,
            workflow=self.workflow,
        )

    def build_component_runtime(self) -> ModularPipelineRuntime:
        """Build the workflow-pruned modular runtime."""
        runtime = build_h3_component_runtime(self)
        if self.workflow != "ref2va" or not self._is_fsdp2():
            return runtime
        configured = install_h3_rotary_chunking(
            runtime.get_component(self.transformer_component_name)
        )
        logger.info(
            "Enabled token-chunked rotary embedding for MiniMax H3 Ref2VA FSDP2: "
            "configured=%d, max_tokens=%d",
            configured,
            H3_MAX_ROTARY_TOKENS,
        )
        return runtime

    def configure_fsdp2_in_forward_activation_checkpointing(
        self,
        model_root: torch.nn.Module,
    ) -> int:
        """Install one inner checkpoint on every materialized H3 block variant."""
        members = getattr(model_root, "members", None)
        if not isinstance(members, torch.nn.ModuleDict):
            raise TypeError(
                "MiniMax H3 FSDP2 checkpointing expected a ModelBundle ModuleDict, "
                f"received {type(members).__name__}"
            )
        if callable(getattr(model_root, "primary_members", None)):
            primary_components = model_root.primary_members().values()
        else:
            from ..model_bundle import AUXILIARY_MEMBER_PREFIX

            primary_components = (
                component
                for member_name, component in members.items()
                if not member_name.startswith(AUXILIARY_MEMBER_PREFIX)
            )
        configured = 0
        seen = set()
        for component in primary_components:
            if id(component) in seen:
                continue
            seen.add(id(component))
            configured += install_h3_in_forward_block_checkpointing(component)
        return configured

    def load_scheduler(self) -> MiniMaxH3SDEScheduler:
        """Build the canonical shift-12 video scheduler."""
        return build_h3_scheduler(self.config.scheduler_args, shift=12.0)

    def build_scheduler_group(self) -> SchedulerGroup:
        """Build ordered fresh video/audio schedulers."""
        return build_h3_scheduler_group(self)

    def _init_target_module_map(self) -> Dict[str, Union[List[str], None]]:
        return init_h3_target_module_map(self)

    def preprocess_func(self, **kwargs: Any) -> Dict[str, Any]:
        return preprocess_h3_workflow(self, **kwargs)

    def build_condition_state_preparer(
        self,
    ) -> Optional[MiniMaxH3ConditionStatePreparer]:
        """Declare runtime prefix preparation only for conditioned workflows."""
        if self.workflow == "t2va":
            return None
        return MiniMaxH3ConditionStatePreparer(self)

    def build_output_state_codec(self) -> OutputStateCodec:
        """Declare the shared audiovisual target codec without loading components."""
        return MiniMaxH3AVOutputCodec(self)

    def _validate_encoded_output_geometry(
        self,
        media_batch: DecodedMediaBatch,
        condition: Mapping[str, Any],
        encoded: EncodedOutputState,
    ) -> None:
        """Require encoded AV rows to match this workflow's cached layout."""
        validate_h3_encoded_output_geometry(self, media_batch, condition, encoded)

    def _decode_output_state(
        self,
        encoded: EncodedOutputState,
        *,
        output_type: Literal["pil", "pt", "np"],
    ) -> Any:
        """Decode both H3 target components through the existing decoder."""
        geometry = encoded.decode_context.get("geometry")
        if not isinstance(geometry, Mapping):
            raise TypeError(
                "MiniMax H3 decode_context requires a geometry mapping, "
                f"received {type(geometry).__name__}: {geometry!r}"
            )
        return self.decode_latents(
            encoded.clean_state,
            geometry=geometry,
            output_type=output_type,
        )

    def build_training_component_times(
        self,
        primary_timesteps: torch.Tensor,
        *,
        batch: Optional[StackedSampleBatch] = None,
    ) -> ComponentTimes:
        return map_h3_training_component_times(self, primary_timesteps)

    def add_forward_process_noise(
        self,
        clean_state: LatentState,
        times: ComponentTimes,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> NoisedState:
        return draw_forward_process_noise(clean_state, times, generator=generator)

    def apply_forward_process_noise(
        self,
        clean_state: LatentState,
        times: ComponentTimes,
        noise: LatentState,
    ) -> NoisedState:
        return apply_forward_process_noise(clean_state, times, noise)

    def _reduce_flow_matching_objective_values(
        self,
        values: Mapping[str, torch.Tensor],
        *,
        state: Optional[LatentState] = None,
    ) -> torch.Tensor:
        """Sum the official video and audio means for offline flow matching.

        H3's audiovisual objective gives each modality its own mean-squared-error
        term.  This objective-specific hook intentionally leaves the globally
        element-weighted reducer used by online likelihood objectives unchanged.
        """
        component_means = self.reduce_component_latent_values(values, state=state)
        return component_means["video"] + component_means["audio"]

    def decode_latents(self, latents: Any, **kwargs: Any) -> Any:
        return decode_h3_adapter_latents(self, latents, **kwargs)

    def _decode_differentiable_state(self, state, *, batch):
        """Keep native target-only geometry and remove decoder no-grad wrappers."""
        from .workflow import _normalize_geometry

        video, audio, _ = self.decode_latents(
            state, geometry=_normalize_geometry(batch), output_type="pt", input_gradients=True
        )
        return {"video": video, "audio": audio}

    def empty_decoded_media(self, batch_size: int) -> Any:
        """Preserve H3's video/audio/sample-rate decode structure without decoding."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(
                f"MiniMax H3 expected positive int batch_size, received {batch_size!r}"
            )
        return ([None] * batch_size, [None] * batch_size, None)

    def inference(self, **kwargs: Any) -> List[Any]:
        return infer_h3_workflow(self, **kwargs)

    def _forward_state(
        self,
        *,
        batch: StackedSampleBatch,
        state: LatentState,
        times: ComponentTimes,
        next_state: Optional[LatentState],
        compute_log_prob: bool,
        return_fields: Tuple[str, ...],
        noise_level: Optional[float],
        forward_kwargs: Mapping[str, Any],
    ) -> MultiModalStepOutput:
        """Replay one stored transition through the public rollout entry point."""
        return self.forward(
            state=state,
            times=times,
            next_state=next_state,
            compute_log_prob=compute_log_prob,
            return_fields=return_fields,
            noise_level=noise_level,
            **build_h3_replay_forward_kwargs(
                forward_kwargs,
                state=state,
                workflow=self.workflow,
            ),
        )

    def forward(self, **kwargs: Any) -> MultiModalStepOutput:
        return forward_h3_adapter(self, **kwargs)


class MiniMaxH3T2VAAdapter(_MiniMaxH3WorkflowAdapter, BaseAdapter):
    """Load the workflow-pruned MiniMax H3 text-to-video-audio partition."""

    # T2VA has no reference prefix or implicit tokenizer special tokens. The
    # checkpoint's EOS gives a caption-free Qwen presentation one valid row.
    sft_condition_dropout_policy = CaptionDropoutPolicy(
        empty_prompt="<|im_end|>", revision="h3-t2va-eos-v1"
    )
    pipeline_io_contract = audio_video_output_contract(
        negative_prompt=NegativePromptPolicy.UNSUPPORTED,
        geometry_source=GeometrySource.CONFIGURED,
        batch_capability=BatchCapability.SINGLE_SAMPLE,
    )

    preprocess_cache_version: ClassVar[str] = "minimax-h3-t2va-eos-v4"
    workflow: ClassVar[str] = "t2va"
    context_parallel_component_names = ("transformer",)
    transformer_component_name: ClassVar[str] = "transformer"
    preprocessing_modules: ClassVar[List[str]] = ["text_encoder", "tokenizer", "processor"]
    inference_modules: ClassVar[List[str]] = [
        "transformer",
        "vae",
        "video_processor",
        "audio_vae",
    ]


class MiniMaxH3FL2VAAdapter(_MiniMaxH3WorkflowAdapter, BaseAdapter):
    """Load the workflow-pruned MiniMax H3 first/last-frame partition."""

    pipeline_io_contract = audio_video_output_contract(
        negative_prompt=NegativePromptPolicy.UNSUPPORTED,
        input_rules=(
            InputMediaRule(
                format=IMAGE_FORMAT,
                min_count=1,
                max_count=2,
                slots=("first_frame", "last_frame"),
            ),
        ),
        input_binding=InputMediaBinding.GROUPED_BY_TYPE,
        input_order=InputMediaOrder.WITHIN_TYPE,
        geometry_source=GeometrySource.CONFIGURED,
        batch_capability=BatchCapability.SINGLE_SAMPLE,
    )

    workflow: ClassVar[str] = "fl2va"
    context_parallel_component_names = ("transformer",)
    transformer_component_name: ClassVar[str] = "transformer"
    preprocessing_modules: ClassVar[List[str]] = [
        "image_processor",
        "text_encoder",
        "tokenizer",
        "processor",
        "vae",
    ]
    inference_modules: ClassVar[List[str]] = [
        "transformer",
        "vae",
        "video_processor",
        "audio_vae",
    ]


class MiniMaxH3Ref2VAAdapter(_MiniMaxH3WorkflowAdapter, BaseAdapter):
    """Load the workflow-pruned MiniMax H3 omni-reference partition."""

    pipeline_io_contract = audio_video_output_contract(
        negative_prompt=NegativePromptPolicy.UNSUPPORTED,
        input_rules=(
            InputMediaRule(format=IMAGE_FORMAT, min_count=0, max_count=9),
            InputMediaRule(format=VIDEO_FORMAT_OPTIONAL_FPS, min_count=0, max_count=3),
            InputMediaRule(
                format=_H3_OPTIONAL_AUDIO_REFERENCE_FORMAT,
                min_count=0,
                max_count=3,
            ),
        ),
        input_binding=InputMediaBinding.ORDERED_REFERENCES,
        input_order=InputMediaOrder.GLOBAL,
        min_input_media_count=1,
        max_input_media_count=12,
        required_any_input_types=(MediaType.IMAGE, MediaType.VIDEO),
        geometry_source=GeometrySource.CONFIGURED,
        batch_capability=BatchCapability.SINGLE_SAMPLE,
    )

    workflow: ClassVar[str] = "ref2va"
    context_parallel_component_names = ("transformer_ref",)
    transformer_component_name: ClassVar[str] = "transformer_ref"
    fsdp2_use_default_stream_unshard: ClassVar[bool] = True
    fsdp2_use_in_forward_activation_checkpointing: ClassVar[bool] = True
    fsdp2_disable_backward_prefetch: ClassVar[bool] = True
    fsdp2_additional_wrap_module_names: ClassVar[Tuple[str, ...]] = (
        "_ChunkedFeedForward",
        "MiniMaxH3AdaLayerNormModulation",
        "MiniMaxH3Attention",
    )
    supports_ordered_references: ClassVar[bool] = True
    preprocessing_modules: ClassVar[List[str]] = [
        "image_processor",
        "text_encoder",
        "tokenizer",
        "processor",
        "vae",
        "audio_vae",
    ]
    inference_modules: ClassVar[List[str]] = [
        "transformer_ref",
        "vae",
        "video_processor",
        "audio_vae",
    ]

    def apply_lora(
        self,
        target_modules: Union[str, List[str]],
        components: Union[str, List[str]] = "transformer",
        overwrite: bool = False,
    ) -> Any:
        """Apply PEFT and bound Ref2VA projection memory under FSDP2.

        Args:
            target_modules: PEFT target-module patterns forwarded to ``BaseAdapter.apply_lora``.
            components: Canonical components that receive LoRA.
            overwrite: Whether to replace an existing default adapter.

        Returns:
            The PEFT model, per-component PEFT mapping, or empty mapping returned by the base
            method.

        Raises:
            TypeError: If Ref2VA FSDP2 projection chunking receives a nonstandard PEFT component,
                a non-``nn.Module`` base model, or incompatible projection structure.
            ValueError: If projection chunking conflicts with an earlier installation.
        """
        component_names = (components,) if isinstance(components, str) else tuple(components)
        result = super().apply_lora(
            target_modules=target_modules,
            components=components,
            overwrite=overwrite,
        )
        if (
            not result
            or not self._is_fsdp2()
            or self.transformer_component_name not in component_names
        ):
            return result

        component = self.get_component(self.transformer_component_name)
        get_base_model = getattr(component, "get_base_model", None)
        if not callable(get_base_model):
            raise TypeError(
                "MiniMax H3 Ref2VA FSDP2 LoRA chunking expected a PEFT component "
                f"with get_base_model(), received {type(component).__name__}"
            )
        transformer = get_base_model()
        if not isinstance(transformer, torch.nn.Module):
            raise TypeError(
                "MiniMax H3 Ref2VA FSDP2 LoRA chunking expected an nn.Module base, "
                f"received {type(transformer).__name__}"
            )
        parallelism = self.config.parallelism_args
        token_scattered_output = parallelism.effective_tensor_parallel_size > 1 and (
            sequence_parallel_enabled(type(self), parallelism.sequence_parallel)
        )
        configured = install_h3_lora_projection_chunking(
            transformer, chunk_output_projection=not token_scattered_output
        )
        logger.info(
            "Enabled token-chunked PEFT projections for MiniMax H3 Ref2VA FSDP2: "
            "configured=%d, max_tokens=%d, output projection chunked=%s",
            configured,
            H3_MAX_LORA_PROJECTION_TOKENS,
            not token_scattered_output,
        )
        return result
