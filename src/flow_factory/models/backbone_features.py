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

"""Adapter-owned backbone feature surface and pure-function token projections."""

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..hparams.training_args._backbone_taps import (
    VALID_STREAM_KINDS,
    BackboneTapConfig,
)
from ..samples import BaseSample, LatentState, StackedSampleBatch

MeshAxis = Literal["tp", "cp"]
SpatialRank = Literal[0, 2, 3]

_taps_suspended: ContextVar[bool] = ContextVar("_backbone_taps_suspended", default=False)
_tap_call_meta: ContextVar[Mapping[str, Any]] = ContextVar(
    "_backbone_tap_call_meta", default=MappingProxyType({})
)


def is_backbone_taps_suspended() -> bool:
    """Return whether backbone tap capture is currently suspended (e.g. KV prefill)."""
    return _taps_suspended.get()


def current_backbone_tap_meta() -> Mapping[str, Any]:
    """Return forward-scoped dynamic metadata attached by the active adapter."""
    return _tap_call_meta.get()


@contextmanager
def suspend_backbone_taps() -> Iterator[None]:
    """Suspend backbone feature hooks during non-denoising auxiliary passes."""
    token = _taps_suspended.set(True)
    try:
        yield
    finally:
        _taps_suspended.reset(token)


@contextmanager
def resume_backbone_taps() -> Iterator[None]:
    """Explicitly re-enable backbone feature hooks inside a scoped entry call."""
    token = _taps_suspended.set(False)
    try:
        yield
    finally:
        _taps_suspended.reset(token)


@contextmanager
def backbone_tap_context(**meta: Any) -> Iterator[None]:
    """Attach dynamic forward-scoped layout metadata for active backbone hooks."""
    merged = dict(_tap_call_meta.get())
    merged.update(meta)
    token = _tap_call_meta.set(MappingProxyType(merged))
    try:
        yield
    finally:
        _tap_call_meta.reset(token)


@dataclass(frozen=True)
class CapturedTokens:
    """Canonical semantic token stream extracted from one backbone block.

    Every adapter normalizes its block output to this three-field structure so
    feature projection, masking, bandwidth calibration, and VJP stay model-agnostic.
    """

    tokens: torch.Tensor
    valid_mask: Optional[torch.Tensor] = None
    spatial_shape: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.tokens, torch.Tensor) or self.tokens.ndim != 3:
            raise ValueError(
                "CapturedTokens.tokens must be a 3D tensor (B, L, D), received "
                f"{type(self.tokens).__name__} with shape {getattr(self.tokens, 'shape', None)}"
            )
        if self.valid_mask is not None:
            if not isinstance(self.valid_mask, torch.Tensor) or self.valid_mask.dtype != torch.bool:
                raise TypeError(
                    "CapturedTokens.valid_mask must be a bool torch.Tensor, received "
                    f"{type(self.valid_mask).__name__}/{getattr(self.valid_mask, 'dtype', None)}"
                )
            expected_shape = tuple(self.tokens.shape[:2])
            if tuple(self.valid_mask.shape) != expected_shape:
                raise ValueError(
                    f"CapturedTokens.valid_mask shape {tuple(self.valid_mask.shape)} "
                    f"must match tokens (B, L) = {expected_shape}"
                )
        if self.spatial_shape is not None:
            if (
                not isinstance(self.spatial_shape, tuple)
                or len(self.spatial_shape) not in (2, 3)
                or any(type(dim) is not int or dim < 1 for dim in self.spatial_shape)
            ):
                raise ValueError(
                    "CapturedTokens.spatial_shape must be a 2-tuple or 3-tuple of positive ints, "
                    f"received {self.spatial_shape!r}"
                )
            expected_len = math.prod(self.spatial_shape)
            if expected_len != self.tokens.shape[1]:
                raise ValueError(
                    f"CapturedTokens.spatial_shape {self.spatial_shape} has product {expected_len}, "
                    f"which does not match token count {self.tokens.shape[1]}"
                )


@dataclass(frozen=True)
class TapRuntimeContext:
    """Read-only per-invocation context passed to stream extractors."""

    adapter: Any
    batch: StackedSampleBatch
    samples: Sequence[BaseSample]
    state: LatentState
    sigma: float
    call_meta: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class StreamSpec:
    """Architecture declaration for one semantic stream emitted by a block stack."""

    spatial_rank: SpatialRank
    select_raw: Callable[[Any], torch.Tensor]
    build: Callable[[torch.Tensor, TapRuntimeContext], CapturedTokens]
    sharded_meshes: Tuple[MeshAxis, ...] = ("tp", "cp")
    gather_dim: int = 1
    channel_dim_resolver: Optional[Callable[[Any, nn.Module], int]] = None

    def __post_init__(self) -> None:
        if self.spatial_rank not in (0, 2, 3):
            raise ValueError(
                f"StreamSpec.spatial_rank must be 0, 2, or 3, received {self.spatial_rank!r}"
            )
        if any(axis not in ("tp", "cp") for axis in self.sharded_meshes):
            raise ValueError(
                f"StreamSpec.sharded_meshes must contain only 'tp' or 'cp', "
                f"received {self.sharded_meshes!r}"
            )
        if type(self.gather_dim) is not int or self.gather_dim < 0:
            raise ValueError(
                f"StreamSpec.gather_dim must be a non-negative int, received {self.gather_dim!r}"
            )


@dataclass(frozen=True)
class BlockStackSpec:
    """One hookable sequence of transformer blocks and the streams it emits."""

    resolve_blocks: Callable[[Any, float], Sequence[nn.Module]]
    streams: Mapping[str, StreamSpec]

    def __post_init__(self) -> None:
        if not self.streams:
            raise ValueError("BlockStackSpec.streams must be non-empty")
        unknown = sorted(set(self.streams) - VALID_STREAM_KINDS)
        if unknown:
            raise ValueError(
                f"BlockStackSpec.streams contains invalid stream kinds {unknown}; "
                f"allowed kinds are {sorted(VALID_STREAM_KINDS)}"
            )


@dataclass(frozen=True)
class TapEntryPolicy:
    """Optional entry-module scope policy installed only during active FlowRDM taps.

    Allows multi-phase adapters (KV-cache prefill, packed sequences) to skip auxiliary
    passes and capture dynamic call metadata without modifying their production
    ``forward()`` methods.
    """

    resolve_entry_module: Callable[[Any, float], nn.Module]
    inspect_call: Callable[[Tuple[Any, ...], Mapping[str, Any]], Optional[Mapping[str, Any]]]
    require_entry_scope: bool = False


@dataclass(frozen=True)
class BackboneFeatureSurface:
    """Adapter-owned declaration of hookable backbone stacks and semantic streams."""

    stacks: Mapping[str, BlockStackSpec]
    default_stack: str = "blocks"
    max_forward_batch_size: Optional[int] = None
    entry_policy: Optional[TapEntryPolicy] = None
    vjp_requires_autocast: bool = False

    def __post_init__(self) -> None:
        if not self.stacks:
            raise ValueError("BackboneFeatureSurface.stacks must be non-empty")
        if self.default_stack not in self.stacks:
            raise ValueError(
                f"BackboneFeatureSurface.default_stack {self.default_stack!r} must be one of "
                f"{sorted(self.stacks)}"
            )
        if self.max_forward_batch_size is not None and (
            type(self.max_forward_batch_size) is not int or self.max_forward_batch_size < 1
        ):
            raise ValueError(
                "BackboneFeatureSurface.max_forward_batch_size must be a positive int or None, "
                f"received {self.max_forward_batch_size!r}"
            )


@dataclass(frozen=True)
class ResolvedBackboneTap:
    """One tap validated and bound to a concrete block index on a loaded adapter."""

    index: int
    config: BackboneTapConfig
    stack_name: str
    stack_spec: BlockStackSpec
    stream_spec: StreamSpec
    block_index: int
    num_layers: int

    @property
    def name(self) -> str:
        """Collision-free, human-readable feature key for logging and bandwidth state."""
        prefix = (
            f"backbone/{self.index}:{self.stack_name}/{self.config.stream}"
            f"/layer_{self.block_index}"
        )
        if self.config.sigma is None:
            return prefix
        return f"{prefix}/sigma_{self.config.sigma:g}"

    def identity_dict(self) -> dict[str, Any]:
        """Return the canonical exact-resume identity record for this resolved tap."""
        return self.config.to_identity_dict(
            resolved_stack=self.stack_name,
            resolved_layer=self.block_index,
        )

    def resolve_channel_dim(self, adapter: Any) -> int:
        """Resolve the emitted token hidden dimension for this tap without guessing internals.

        Uses ``stream_spec.channel_dim_resolver(adapter, block)`` when declared by the adapter;
        otherwise reads canonical transformer config dimensions or block LayerNorm width.
        """
        probe_sigma = 1.0 if self.config.sigma is None else self.config.sigma
        blocks = self.stack_spec.resolve_blocks(adapter, probe_sigma)
        block = blocks[self.block_index]
        if self.stream_spec.channel_dim_resolver is not None:
            dim = int(self.stream_spec.channel_dim_resolver(adapter, block))
            if dim < 1:
                raise ValueError(
                    f"channel_dim_resolver for tap {self.name!r} returned non-positive dim={dim}"
                )
            return dim
        for attr in ("norm1", "norm", "input_layernorm"):
            sub = getattr(block, attr, None)
            if isinstance(sub, nn.LayerNorm) and sub.normalized_shape:
                return int(sub.normalized_shape[-1])
        for comp_name in ("transformer", "transformer_2", "transformer_ref"):
            comp = getattr(getattr(adapter, "pipeline", None), comp_name, None)
            cfg = getattr(comp, "config", None)
            if cfg is None:
                continue
            if self.config.stream == "audio":
                audio_heads = getattr(cfg, "audio_num_attention_heads", None)
                audio_head_dim = getattr(cfg, "audio_attention_head_dim", None)
                if isinstance(audio_heads, int) and isinstance(audio_head_dim, int):
                    return audio_heads * audio_head_dim
            if isinstance(getattr(cfg, "hidden_size", None), int):
                return int(cfg.hidden_size)
            heads = getattr(cfg, "num_attention_heads", None)
            head_dim = getattr(cfg, "attention_head_dim", None)
            if isinstance(heads, int) and isinstance(head_dim, int):
                return heads * head_dim
            if isinstance(getattr(cfg, "inner_dim", None), int):
                return int(cfg.inner_dim)
            if isinstance(getattr(cfg, "dim", None), int):
                return int(cfg.dim)
        raise ValueError(
            f"Unable to determine token channel dimension for tap {self.name!r} on "
            f"{type(adapter).__name__} ({type(block).__name__}); declare "
            "StreamSpec.channel_dim_resolver on the adapter's BackboneFeatureSurface."
        )


def validate_backbone_taps_for_adapter_class(
    adapter_cls: type,
    taps: Sequence[BackboneTapConfig],
) -> None:
    """Validate user tap specs against an adapter class's static surface before loading weights.

    Args:
        adapter_cls: Concrete ``BaseAdapter`` subclass resolved from the model registry.
        taps: Parsed user tap configurations.

    Raises:
        ValueError: If the adapter declares no surface, or any tap names an unsupported
            stack, stream, pooling mode, or grid rank.
    """
    if not taps:
        return
    surface = getattr(adapter_cls, "backbone_feature_surface", None)
    if not isinstance(surface, BackboneFeatureSurface):
        raise ValueError(
            f"{adapter_cls.__name__} does not declare a backbone_feature_surface; "
            "leave train.backbone_taps empty to use latent representation"
        )
    for index, tap in enumerate(taps):
        stack_name = tap.stack or surface.default_stack
        if stack_name not in surface.stacks:
            raise ValueError(
                f"backbone_taps[{index}] requested unknown stack {stack_name!r} for "
                f"{adapter_cls.__name__}; available stacks are {sorted(surface.stacks)}"
            )
        stack_spec = surface.stacks[stack_name]
        if tap.stream not in stack_spec.streams:
            raise ValueError(
                f"backbone_taps[{index}] requested unknown stream {tap.stream!r} on "
                f"{adapter_cls.__name__} stack {stack_name!r}; available streams are "
                f"{sorted(stack_spec.streams)}"
            )
        stream_spec = stack_spec.streams[tap.stream]
        if tap.pool == "adaptive_grid":
            if stream_spec.spatial_rank == 0:
                raise ValueError(
                    f"backbone_taps[{index}] requested pool='adaptive_grid' on "
                    f"non-spatial stream {tap.stream!r} (spatial_rank=0) of "
                    f"{adapter_cls.__name__}.{stack_name}; use pool='none' or pool='mean'"
                )
            if isinstance(tap.grid, tuple) and len(tap.grid) != stream_spec.spatial_rank:
                raise ValueError(
                    f"backbone_taps[{index}] grid {tap.grid!r} has length "
                    f"{len(tap.grid)}, expected {stream_spec.spatial_rank} for stream "
                    f"{tap.stream!r} of {adapter_cls.__name__}.{stack_name}"
                )


def resolve_backbone_taps(
    adapter: Any,
    taps: Sequence[BackboneTapConfig],
) -> Tuple[ResolvedBackboneTap, ...]:
    """Validate and bind tap configs to concrete block indices on a loaded adapter.

    Args:
        adapter: Materialized model adapter instance.
        taps: Parsed user tap configurations.

    Returns:
        Tuple of resolved taps in config order.

    Raises:
        ValueError: If any stack resolves no blocks or an explicit layer index is out of range.
    """
    validate_backbone_taps_for_adapter_class(type(adapter), taps)
    if not taps:
        return ()
    surface: BackboneFeatureSurface = adapter.backbone_feature_surface
    resolved: list[ResolvedBackboneTap] = []
    for index, tap in enumerate(taps):
        stack_name = tap.stack or surface.default_stack
        stack_spec = surface.stacks[stack_name]
        stream_spec = stack_spec.streams[tap.stream]
        nominal_sigma = 1.0 if tap.sigma is None else tap.sigma
        blocks = stack_spec.resolve_blocks(adapter, nominal_sigma)
        num_layers = len(blocks)
        if num_layers < 1:
            raise ValueError(
                f"{type(adapter).__name__} stack {stack_name!r} resolved zero blocks at "
                f"sigma={nominal_sigma!r}"
            )
        if tap.layer is not None:
            block_index = tap.layer if tap.layer >= 0 else num_layers + tap.layer
            if not (0 <= block_index < num_layers):
                raise ValueError(
                    f"backbone_taps[{index}] layer {tap.layer} is out of range for "
                    f"{type(adapter).__name__} stack {stack_name!r} with {num_layers} blocks "
                    f"(valid indices: [{-num_layers}, {num_layers - 1}])"
                )
        else:
            assert tap.depth is not None
            block_index = round(tap.depth * (num_layers - 1))
        resolved.append(
            ResolvedBackboneTap(
                index=index,
                config=tap,
                stack_name=stack_name,
                stack_spec=stack_spec,
                stream_spec=stream_spec,
                block_index=block_index,
                num_layers=num_layers,
            )
        )
    return tuple(resolved)


def project_captured_tokens(captured: CapturedTokens, tap: BackboneTapConfig) -> torch.Tensor:
    """Project canonical captured tokens into a 2D feature matrix ``(B, D_proj)``.

    Pure function over ``CapturedTokens`` and ``BackboneTapConfig``. Masked
    positions (``valid_mask == False``) contribute exact zero distance and zero
    gradient under every pooling mode.
    """
    values = captured.tokens.float()
    mask = captured.valid_mask
    if mask is not None and mask.device != values.device:
        mask = mask.to(device=values.device)

    if tap.token_limit is not None:
        values = values[:, : tap.token_limit]
        if mask is not None:
            mask = mask[:, : tap.token_limit]

    if tap.layer_norm:
        values = F.layer_norm(values, (values.shape[-1],))

    if tap.pool == "none":
        if mask is not None:
            values = torch.where(mask.unsqueeze(-1), values, 0.0)
        return values.flatten(1)

    if tap.pool == "mean":
        if mask is None:
            return values.mean(dim=1)
        weights = mask.to(values.dtype).unsqueeze(-1)
        return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    if tap.pool == "adaptive_grid":
        if captured.spatial_shape is None:
            raise ValueError(
                f"pool='adaptive_grid' on stream {tap.stream!r} requires CapturedTokens.spatial_shape"
            )
        spatial = captured.spatial_shape
        rank = len(spatial)
        if isinstance(tap.grid, int):
            target = tuple(min(dim, tap.grid) for dim in spatial)
        else:
            assert isinstance(tap.grid, tuple)
            if len(tap.grid) != rank:
                raise ValueError(
                    f"grid {tap.grid!r} rank {len(tap.grid)} does not match spatial_shape {spatial!r}"
                )
            target = tuple(min(dim, g) for dim, g in zip(spatial, tap.grid))

        pool_fn = F.adaptive_avg_pool2d if rank == 2 else F.adaptive_avg_pool3d
        if mask is not None:
            values = torch.where(mask.unsqueeze(-1), values, 0.0)
        # (B, L, D) -> (B, D, *spatial)
        grid_values = values.transpose(1, 2).unflatten(2, spatial)
        pooled = pool_fn(grid_values, target)
        if mask is not None:
            mask_grid = mask.to(values.dtype).unsqueeze(1).unflatten(2, spatial)
            pooled_mask = pool_fn(mask_grid, target)
            pooled = torch.where(pooled_mask > 0, pooled / pooled_mask.clamp_min(1e-6), 0.0)
        return pooled.flatten(1)

    raise ValueError(f"Unsupported BackboneTapConfig.pool {tap.pool!r}")


def unwrap_component_root(adapter: Any, component_name: str) -> nn.Module:
    """Return the underlying unwrapped base module for a named adapter component."""
    component = adapter.get_component(component_name)
    root = adapter._unwrap(component) if hasattr(adapter, "_unwrap") else component
    if hasattr(root, "get_base_model"):
        root = root.get_base_model()
    return root


def attr_blocks_resolver(
    component_name: str, attr_path: str
) -> Callable[[Any, float], Sequence[nn.Module]]:
    """Build a resolver that follows a dotted attribute path on an unwrapped component."""
    parts = tuple(attr_path.split("."))

    def resolve(adapter: Any, _sigma: float) -> Sequence[nn.Module]:
        current: Any = unwrap_component_root(adapter, component_name)
        for part in parts:
            if isinstance(current, nn.ModuleDict):
                current = current[part]
            else:
                current = getattr(current, part)
        return current

    return resolve


def select_output_tensor(index: Optional[int] = None) -> Callable[[Any], torch.Tensor]:
    """Select either a direct tensor block output or one indexed tuple element."""

    def select(output: Any) -> torch.Tensor:
        if index is None:
            if isinstance(output, tuple):
                tensor = output[0]
            else:
                tensor = output
        else:
            if not isinstance(output, (tuple, list)) or index >= len(output):
                raise ValueError(
                    f"expected tuple block output with index {index}, received "
                    f"{type(output).__name__} (len={len(output) if isinstance(output, (tuple, list)) else 'n/a'})"
                )
            tensor = output[index]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"expected torch.Tensor from block output (index={index}), "
                f"received {type(tensor).__name__}"
            )
        return tensor

    return select


def build_text_stream(
    tokens: torch.Tensor,
    ctx: TapRuntimeContext,
    *,
    mask_key: str = "prompt_embeds_mask",
    embeds_key: str = "prompt_embeds",
) -> CapturedTokens:
    """Trim SP/CP right-padding on a text stream and attach ``prompt_embeds_mask`` if present."""
    mask = ctx.batch.get(mask_key)
    embeds = ctx.batch.get(embeds_key)
    orig_len: Optional[int] = None
    mask_tensor: Optional[torch.Tensor] = None
    if isinstance(mask, list) and mask and all(isinstance(m, torch.Tensor) for m in mask):
        max_len = max(int(m.shape[-1]) for m in mask)
        padded = torch.zeros((len(mask), max_len), dtype=torch.bool, device=tokens.device)
        for row, item in enumerate(mask):
            flat = item.reshape(-1)
            padded[row, : flat.numel()] = flat.to(device=tokens.device, dtype=torch.bool)
        mask = padded
    if isinstance(mask, torch.Tensor) and mask.ndim == 3 and mask.shape[1] == 1:
        mask = mask.squeeze(1)
    if isinstance(mask, torch.Tensor) and mask.ndim == 2:
        orig_len = mask.shape[1]
        mask_tensor = mask.to(device=tokens.device, dtype=torch.bool)
    elif isinstance(embeds, torch.Tensor) and embeds.ndim == 3:
        orig_len = embeds.shape[1]
    if orig_len is not None and tokens.shape[1] > orig_len:
        tokens = tokens[:, :orig_len]
    if mask_tensor is not None and mask_tensor.shape[1] > tokens.shape[1]:
        mask_tensor = mask_tensor[:, : tokens.shape[1]]
    return CapturedTokens(tokens=tokens, valid_mask=mask_tensor, spatial_shape=None)


def build_target_image_stream(
    tokens: torch.Tensor,
    *,
    target_len: int,
    spatial_shape: Tuple[int, int],
) -> CapturedTokens:
    """Extract target image tokens ``[:, :target_len]`` with validated 2D spatial grid."""
    if tokens.shape[1] < target_len:
        raise ValueError(
            f"image stream has {tokens.shape[1]} tokens, fewer than target_len={target_len}"
        )
    return CapturedTokens(
        tokens=tokens[:, :target_len],
        valid_mask=None,
        spatial_shape=spatial_shape,
    )


def build_reference_image_stream(
    tokens: torch.Tensor,
    *,
    target_len: int,
    total_len: Optional[int] = None,
) -> CapturedTokens:
    """Extract reference image tokens ``[:, target_len:total_len]`` when present."""
    stop = tokens.shape[1] if total_len is None else min(tokens.shape[1], total_len)
    if stop <= target_len:
        raise ValueError(
            f"reference stream requested, but block image stream has no reference tokens "
            f"(available={stop}, target_len={target_len})"
        )
    return CapturedTokens(
        tokens=tokens[:, target_len:stop],
        valid_mask=None,
        spatial_shape=None,
    )


def mmdit_double_block_stack(
    *,
    image_grid: Callable[[TapRuntimeContext], Tuple[int, int]],
    component_name: str = "transformer",
    attr_path: str = "transformer_blocks",
    has_reference: bool = False,
    text_mask_key: str = "prompt_embeds_mask",
    text_embeds_key: str = "prompt_embeds",
    text_sharded_meshes: Tuple[MeshAxis, ...] = ("tp", "cp"),
    image_sharded_meshes: Tuple[MeshAxis, ...] = ("tp", "cp"),
) -> BlockStackSpec:
    """Build a ``BlockStackSpec`` for standard ``(text, image)`` MMDiT blocks."""

    def build_text(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        return build_text_stream(tokens, ctx, mask_key=text_mask_key, embeds_key=text_embeds_key)

    def build_image(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        grid = image_grid(ctx)
        return build_target_image_stream(tokens, target_len=grid[0] * grid[1], spatial_shape=grid)

    streams: dict[str, StreamSpec] = {
        "text": StreamSpec(
            spatial_rank=0,
            select_raw=select_output_tensor(0),
            build=build_text,
            sharded_meshes=text_sharded_meshes,
        ),
        "image": StreamSpec(
            spatial_rank=2,
            select_raw=select_output_tensor(1),
            build=build_image,
            sharded_meshes=image_sharded_meshes,
        ),
    }
    if has_reference:

        def build_reference(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
            grid = image_grid(ctx)
            return build_reference_image_stream(tokens, target_len=grid[0] * grid[1])

        streams["reference"] = StreamSpec(
            spatial_rank=0,
            select_raw=select_output_tensor(1),
            build=build_reference,
            sharded_meshes=image_sharded_meshes,
        )

    return BlockStackSpec(
        resolve_blocks=attr_blocks_resolver(component_name, attr_path),
        streams=streams,
    )


def packed_image_grid_from_context(
    ctx: TapRuntimeContext,
    *,
    ids_keys: Tuple[str, ...] = ("latent_ids", "img_ids"),
) -> Tuple[int, int]:
    """Resolve 2D ``(H_tok, W_tok)`` grid for packed-token image models (FLUX / Qwen)."""
    sample = ctx.samples[0]
    height = getattr(sample, "height", None)
    width = getattr(sample, "width", None)
    vae_scale = getattr(getattr(ctx.adapter, "pipeline", None), "vae_scale_factor", None)
    if height is not None and width is not None and vae_scale is not None:
        token_stride = 2 * int(vae_scale)
        return int(height) // token_stride, int(width) // token_stride
    for key in ids_keys:
        ids = ctx.batch.get(key)
        if isinstance(ids, list) and ids:
            ids = ids[0]
        if isinstance(ids, torch.Tensor) and ids.ndim >= 2:
            coords = ids[0] if ids.ndim == 3 else ids
            if coords.shape[-1] == 3:
                return int(coords[:, 1].max().item()) + 1, int(coords[:, 2].max().item()) + 1
            if coords.shape[-1] >= 4:
                return int(coords[:, 1].max().item()) + 1, int(coords[:, 2].max().item()) + 1
    raise ValueError(
        f"{type(ctx.adapter).__name__} could not infer 2D packed image grid from sample geometry or {ids_keys}"
    )


def flux2_backbone_surface() -> BackboneFeatureSurface:
    """Build the shared ``BackboneFeatureSurface`` for ``Flux2Transformer2DModel`` adapters."""

    def _text_len(ctx: TapRuntimeContext) -> int:
        prompt = ctx.batch.get("prompt_embeds")
        if isinstance(prompt, torch.Tensor) and prompt.ndim == 3:
            return int(prompt.shape[1])
        raise ValueError("Flux2 single-block stream extraction requires 3D prompt_embeds in batch")

    def _single_text(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        t_len = _text_len(ctx)
        return CapturedTokens(tokens=tokens[:, :t_len], valid_mask=None, spatial_shape=None)

    def _single_image(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        t_len = _text_len(ctx)
        grid = packed_image_grid_from_context(ctx)
        target_len = grid[0] * grid[1]
        return build_target_image_stream(
            tokens[:, t_len:], target_len=target_len, spatial_shape=grid
        )

    def _single_reference(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        t_len = _text_len(ctx)
        grid = packed_image_grid_from_context(ctx)
        target_len = grid[0] * grid[1]
        return build_reference_image_stream(tokens[:, t_len:], target_len=target_len)

    def _single_joint(tokens: torch.Tensor, _ctx: TapRuntimeContext) -> CapturedTokens:
        return CapturedTokens(tokens=tokens, valid_mask=None, spatial_shape=None)

    return BackboneFeatureSurface(
        stacks={
            "double": mmdit_double_block_stack(
                image_grid=packed_image_grid_from_context,
                has_reference=True,
            ),
            "single": BlockStackSpec(
                resolve_blocks=attr_blocks_resolver("transformer", "single_transformer_blocks"),
                streams={
                    "joint": StreamSpec(
                        spatial_rank=0,
                        select_raw=select_output_tensor(None),
                        build=_single_joint,
                    ),
                    "text": StreamSpec(
                        spatial_rank=0,
                        select_raw=select_output_tensor(None),
                        build=_single_text,
                    ),
                    "image": StreamSpec(
                        spatial_rank=2,
                        select_raw=select_output_tensor(None),
                        build=_single_image,
                    ),
                    "reference": StreamSpec(
                        spatial_rank=0,
                        select_raw=select_output_tensor(None),
                        build=_single_reference,
                    ),
                },
            ),
        },
        default_stack="double",
    )
