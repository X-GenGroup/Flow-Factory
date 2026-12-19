# Copyright 2026 Jayce-Ping
# Copyright 2026 Qwen-Image Team, The HuggingFace Team.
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

"""Flow-Factory adapter for Qwen-Image 2.1.

The adapter intentionally owns an independent copy of the Qwen-Image 2.1
conditioning and latent-layout logic. It does not import or inherit from the
Qwen-Image 1.x adapters because the two generations use incompatible prompt,
packing, CFG, and transformer contracts.
"""

from __future__ import annotations

import math
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import torch
from accelerate import Accelerator
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor.parallel import RowwiseParallel
from torch.nn.utils.rnn import pad_sequence

import diffusers

try:
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    from diffusers import QwenImage21Pipeline

    _QWEN_IMAGE_21_IMPORT_ERROR: Optional[Exception] = None
except (ImportError, RuntimeError) as exc:  # pragma: no cover - exercised with released diffusers
    QwenImage21Pipeline = Any  # type: ignore[misc,assignment]
    QwenImage21KVCache = Any  # type: ignore[misc,assignment]
    _QWEN_IMAGE_21_IMPORT_ERROR = exc

from ...contracts import (
    BatchCapability,
    GeometrySource,
    InputMediaOrder,
    NegativePromptPolicy,
)
from ...hparams import Arguments
from ...samples import I2ISample, LatentState, StackedSampleBatch
from ...scheduler import (
    FlowMatchEulerDiscreteSDEScheduler,
    FlowMatchEulerDiscreteSDESchedulerOutput,
    set_scheduler_timesteps,
)
from ...utils.image import (
    ImageBatch,
    ImageSingle,
    MultiImageBatch,
    is_multi_image_batch,
    standardize_image_batch,
)
from ...utils.logger_utils import setup_logger
from ...utils.trajectory_collector import (
    TrajectoryIndicesType,
    create_callback_collector,
    create_trajectory_collector,
)
from ..abc import BaseAdapter
from ..backbone_features import (
    BackboneFeatureSurface,
    BlockStackSpec,
    CapturedTokens,
    StreamSpec,
    TapEntryPolicy,
    TapRuntimeContext,
    attr_blocks_resolver,
    select_output_tensor,
    unwrap_component_root,
)
from ..configured_image_output import ConfiguredImageOutputAdapterMixin, EncodedImageTensor
from ..parallelism.context import ContextParallelCapability, ContextParallelLayout
from ..parallelism.sequence import ColumnParallelRegion
from ..parallelism.tensor import ShardedInputReplicatedWeight, SharedInputColwiseParallel
from ..pipeline_contracts import image_output_contract
from ..sft_dropout import CAPTION_DROPOUT
from .output_codec import (
    QWEN_IMAGE_21_DIFFUSERS_COMMIT,
    encode_qwen_image_21_output,
    encode_qwen_image_21_vae,
)

logger = setup_logger(__name__)

QWEN_IMAGE_21_INSTALL = "git submodule update --init && pip install -e ./diffusers"
DEFAULT_CONDITION_IMAGE_SIZE = (1024, 1024)


@dataclass
class QwenImage21Sample(I2ISample):
    """Per-sample Qwen-Image 2.1 rollout state."""

    condition_images_as_pil: ClassVar[bool] = True
    _shared_fields: ClassVar[frozenset[str]] = frozenset({"height", "width", "use_kv_cache"})

    prompt_embeds_mask: Optional[torch.Tensor] = None
    image_pad_mask: Optional[torch.Tensor] = None
    negative_prompt_embeds_mask: Optional[torch.Tensor] = None
    negative_image_pad_mask: Optional[torch.Tensor] = None
    condition_image_latents: Optional[torch.Tensor] = None
    condition_img_shapes: Optional[List[Tuple[int, int, int]]] = None
    img_shapes: Optional[List[Tuple[int, int, int]]] = None
    # The rollout graph (prefix cache vs joint forward). Replay reads it back as a batch key,
    # which outranks configured forward kwargs, so replay always rebuilds the rollout graph.
    use_kv_cache: Optional[bool] = None


# Modified from diffusers.pipelines.qwenimage21.pipeline_qwenimage21.calculate_dimensions
# at QWEN_IMAGE_21_DIFFUSERS_COMMIT. The third, unused return value is removed.
def calculate_dimensions(target_area: int, ratio: float) -> Tuple[int, int]:
    """Return 32-aligned width/height preserving ``width / height``."""
    if target_area <= 0 or ratio <= 0:
        raise ValueError(
            f"target_area and ratio must be positive, received {target_area=} and {ratio=}"
        )
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


def _register_fsdp2_prefix_cache_pre_backward(
    transformer: torch.nn.Module,
    cache: QwenImage21KVCache,
) -> int:
    """Give differentiable prefix K/V the backward lifecycle of FSDP2 block outputs.

    FSDP2 gathers a unit for backward only when a gradient reaches one of that unit's
    forward outputs. The replay prefill stores each block's post-RoPE K/V from inside
    attention, and the cached target pass differentiates through those tensors, so their
    gradient enters the block without touching a block output. Registering every owning
    unit's own pre-backward hook on the cached tensors gathers the unit before checkpoint
    replay and keeps it pending until FSDP2's post-backward reduce-scatter, including for
    the first block, whose prefill inputs do not require gradients.

    Args:
        transformer: The prepared Qwen-Image 2.1 transformer root.
        cache: The grad-enabled prefix cache produced by ``kv_cache_mode="extract"``.

    Returns:
        The number of FSDP2 unit/layer registrations. Zero when no FSDP2 unit owns a block.

    Raises:
        ValueError: If the cache does not have one layer per transformer block.
        RuntimeError: If a layer cache is empty or the installed FSDP2 build lacks the
            unit-state hook this lifecycle bridge relies on.
    """
    if not any(isinstance(module, FSDPModule) for module in transformer.modules()):
        return 0

    blocks = transformer.transformer_blocks
    layer_caches = cache.layer_caches
    if len(blocks) != len(layer_caches):
        raise ValueError(
            "expected one Qwen-Image 2.1 KV layer cache per transformer block, received "
            f"{len(layer_caches)} caches for {len(blocks)} blocks"
        )
    parents: Dict[int, torch.nn.Module] = {}
    for parent in transformer.modules():
        for child in parent.children():
            parents[id(child)] = parent

    registered = 0
    for index, (block, layer_cache) in enumerate(zip(blocks, layer_caches)):
        if layer_cache.k is None or layer_cache.v is None:
            raise RuntimeError(
                f"Qwen-Image 2.1 KV prefill left layer {index} empty: "
                f"k={type(layer_cache.k).__name__}, v={type(layer_cache.v).__name__}"
            )
        tensors = tuple(value for value in (layer_cache.k, layer_cache.v) if value.requires_grad)
        if not tensors:
            continue
        owners = [module for module in block.modules() if isinstance(module, FSDPModule)]
        if not isinstance(block, FSDPModule):
            ancestor = parents.get(id(block))
            while ancestor is not None and not isinstance(ancestor, FSDPModule):
                ancestor = parents.get(id(ancestor))
            if ancestor is not None:
                owners.append(ancestor)
        for owner in owners:
            get_state = getattr(owner, "_get_fsdp_state", None)
            register = getattr(
                get_state() if callable(get_state) else None, "_register_pre_backward_hook", None
            )
            if not callable(register):
                raise RuntimeError(
                    f"FSDP2 unit {type(owner).__name__} owning Qwen-Image 2.1 block {index} "
                    "does not expose _get_fsdp_state()._register_pre_backward_hook() under "
                    f"PyTorch {torch.__version__}; the native prefix KV cache cannot route its "
                    "gradients through FSDP2. Use DeepSpeed ZeRO-2 with this PyTorch build."
                )
            register(tensors)
            registered += 1
    return registered


class QwenImage21ContextParallelLayout(ContextParallelLayout):
    PREFIX_BLOCK_CAUSAL = "qwen21_prefix_block_causal"


def _build_qwen21_image_stream(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
    target_tokens = int(ctx.call_meta.get("target_tokens", ctx.state.components["latent"].shape[1]))
    if tokens.shape[1] < target_tokens:
        raise ValueError(
            f"Qwen-Image 2.1 stream has {tokens.shape[1]} tokens, fewer than target_tokens={target_tokens}"
        )
    target = tokens[:, -target_tokens:]
    target_shape = ctx.call_meta.get("target_shape")
    spatial_shape: Optional[Tuple[int, int]] = None
    if target_shape is not None and len(target_shape) == 3:
        h, w = int(target_shape[1]), int(target_shape[2])
        if h * w == target_tokens:
            spatial_shape = (h, w)
        elif (h // 2) * (w // 2) == target_tokens:
            spatial_shape = (h // 2, w // 2)
    return CapturedTokens(tokens=target, valid_mask=None, spatial_shape=spatial_shape)


def _inspect_qwen21_entry(_args: Tuple[Any, ...], kwargs: Mapping[str, Any]):
    if kwargs.get("kv_cache_mode") == "extract":
        return None
    img_shapes = kwargs.get("img_shapes")
    target_shape = img_shapes[0][-1] if img_shapes and img_shapes[0] else None
    return {"target_shape": target_shape}


def _build_qwen21_multiscale_surface():
    from ..multiscale import (
        MultiScaleSurface,
        ScaleGeometry,
        SpatialTransformFn,
        clone_batch_with_updates,
        make_divisibility_validator,
    )

    def resolve_grid(adapter: Any, geometry: ScaleGeometry) -> Tuple[int, int]:
        scale = int(adapter.pipeline.vae_scale_factor)
        if geometry.height % (2 * scale) != 0 or geometry.width % (2 * scale) != 0:
            raise ValueError(
                f"QwenImage21 geometry {(geometry.height, geometry.width)} must be divisible by {2 * scale}"
            )
        return geometry.height // scale, geometry.width // scale

    def apply_transform(
        adapter: Any,
        state: LatentState,
        source_geometry: ScaleGeometry,
        target_geometry: ScaleGeometry,
        transform_fn: SpatialTransformFn,
    ) -> LatentState:
        vae_scale = int(adapter.pipeline.vae_scale_factor)
        grid = adapter._unpack_latents(
            state.components["latent"], source_geometry.height, source_geometry.width, vae_scale
        )
        resized = transform_fn(grid, resolve_grid(adapter, target_geometry))
        b, c = int(resized.shape[0]), int(resized.shape[1])
        h_lat, w_lat = int(resized.shape[-2]), int(resized.shape[-1])
        repacked = adapter._pack_latents(resized, b, c, h_lat, w_lat)
        if (
            state.active_masks is not None
            and "latent" in state.active_masks
            and state.active_masks["latent"].shape
            != repacked.shape[: state.active_masks["latent"].ndim]
        ):
            raise ValueError(
                "QwenImage21Adapter packed multi-scale transform does not support resizing "
                f"spatial active_masks from {tuple(state.active_masks['latent'].shape)} to "
                f"seq_len={repacked.shape[1]}"
            )
        return LatentState({"latent": repacked}, active_masks=state.active_masks)

    def build_context(
        adapter: Any,
        batch: StackedSampleBatch,
        target_geometry: ScaleGeometry,
    ) -> StackedSampleBatch:
        dst_h_lat, dst_w_lat = resolve_grid(adapter, target_geometry)
        target_shape = (1, dst_h_lat, dst_w_lat)
        existing = batch.get("img_shapes")
        has_refs = (
            batch.get("condition_latents") is not None or batch.get("image_latents") is not None
        )
        new_shapes = []
        for idx in range(len(batch.samples)):
            if isinstance(existing, list) and idx < len(existing) and existing[idx]:
                # Qwen-Image 2.1 places reference shapes first and target shape last.
                cond_prefix = list(existing[idx][:-1])
                new_shapes.append([*cond_prefix, target_shape])
            elif has_refs:
                raise ValueError(
                    f"QwenImage21Adapter requires per-sample img_shapes when reference latents "
                    f"are present (missing entry at index {idx})"
                )
            else:
                new_shapes.append([target_shape])
        return clone_batch_with_updates(
            batch,
            {
                "img_shapes": new_shapes,
                "height": target_geometry.height,
                "width": target_geometry.width,
            },
        )

    return MultiScaleSurface(
        spatial_components=("latent",),
        apply_spatial_transform=apply_transform,
        build_scale_forward_context=build_context,
        validate_scale_geometry=make_divisibility_validator(spatial_multiple=32, token_stride=16),
        resolve_latent_grid=resolve_grid,
        eval_init_at_target_geometry=True,
    )


class QwenImage21Adapter(ConfiguredImageOutputAdapterMixin, BaseAdapter):
    """Adapter for unified Qwen-Image 2.1 text-to-image and image editing."""

    backbone_feature_surface = BackboneFeatureSurface(
        stacks={
            "blocks": BlockStackSpec(
                resolve_blocks=attr_blocks_resolver("transformer", "transformer_blocks"),
                streams={
                    "image": StreamSpec(
                        spatial_rank=2,
                        select_raw=select_output_tensor(None),
                        build=_build_qwen21_image_stream,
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
        entry_policy=TapEntryPolicy(
            resolve_entry_module=lambda adapter, _s: unwrap_component_root(adapter, "transformer"),
            inspect_call=_inspect_qwen21_entry,
        ),
    )
    multiscale_surface = _build_qwen21_multiscale_surface()

    sft_condition_dropout_policy = CAPTION_DROPOUT
    differentiable_decode_fields = ("image",)

    supports_diffusers_cache = False
    supports_sharded_target_materialization = True
    supports_checkpoint_slice_loading = True
    context_parallel_capability = ContextParallelCapability(
        layout=QwenImage21ContextParallelLayout.PREFIX_BLOCK_CAUSAL, tensor_parallel=True
    )
    python_format_columns: ClassVar[frozenset[str]] = frozenset({"condition_images"})
    offline_training_forward_overrides = MappingProxyType({"guidance_scale": 1.0})
    # The Qwen-Image 2.1 VAE encodes RGBA images (see _preprocess_output_images).
    output_pixel_channels: ClassVar[int] = 4
    pipeline_io_contract = image_output_contract(
        negative_prompt=NegativePromptPolicy.OPTIONAL,
        input_image_min_count=0,
        input_image_max_count=None,
        input_order=InputMediaOrder.WITHIN_TYPE,
        geometry_source=GeometrySource.CONFIGURED,
        batch_capability=BatchCapability.SINGLE_SAMPLE,
    )

    def __init__(self, config: Arguments, accelerator: Accelerator):
        if _QWEN_IMAGE_21_IMPORT_ERROR is not None:
            raise ImportError(
                "QwenImage21Adapter requires the bundled Diffusers submodule at "
                f"{QWEN_IMAGE_21_DIFFUSERS_COMMIT}. Install it with `{QWEN_IMAGE_21_INSTALL}`. "
                f"The active diffusers version is {getattr(diffusers, '__version__', 'unknown')}."
            ) from _QWEN_IMAGE_21_IMPORT_ERROR
        super().__init__(config, accelerator)
        self.pipeline: QwenImage21Pipeline
        self.scheduler: FlowMatchEulerDiscreteSDEScheduler
        self._warned_cfg_without_negative = False
        self._warned_negative_without_cfg = False

    def load_pipeline(self) -> QwenImage21Pipeline:
        """Load the official eager pipeline for the classic component runtime."""
        if self.config.parallelism_args.effective_context_parallel_size > 1:
            from diffusers import QwenImage21Transformer2DModel

            config = QwenImage21Transformer2DModel.load_config(
                self.model_args.model_name_or_path, subfolder="transformer"
            )
            self._validate_context_parallel_config(
                config,
                self.config.parallelism_args.effective_context_parallel_size,
                self.config.parallelism_args.effective_tensor_parallel_size,
            )
        return self._load_diffusers_pipeline(
            QwenImage21Pipeline,
            self.model_args.model_name_or_path,
            low_cpu_mem_usage=False,
        )

    @staticmethod
    def _validate_context_parallel_config(config, degree: int, tp_size: int = 1) -> None:
        heads = config["num_attention_heads"]
        if heads % (degree * tp_size):
            raise ValueError(
                f"Qwen-2.1 requires num_attention_heads={heads} divisible by "
                f"cp_size={degree} * tp_size={tp_size}"
            )
        if not config.get("causal_condition", True):
            raise ValueError("Qwen-2.1 CP requires causal_condition=True")
        if config.get("num_layers", 0) < 1 or config.get("patch_size", 1) != 1:
            raise ValueError("Qwen-2.1 CP requires native blocks and patch_size=1")

    @classmethod
    def validate_context_parallel_module(cls, module, degree: int, tp_size: int = 1) -> None:
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

        from diffusers import QwenImage21Transformer2DModel

        from ._parallel import _ParallelProcessor

        if not isinstance(module, QwenImage21Transformer2DModel):
            raise ValueError("Qwen-2.1 CP requires QwenImage21Transformer2DModel")
        cls._validate_context_parallel_config(module.config, degree, tp_size)
        if not module.transformer_blocks:
            raise ValueError("Qwen-2.1 CP requires native transformer blocks")
        for block in module.transformer_blocks:
            if type(block.attn.processor) not in (QwenImage21AttnProcessor, _ParallelProcessor):
                raise ValueError("Qwen-2.1 CP requires native segmented attention")

    @classmethod
    def configure_context_parallel_module(cls, module) -> None:
        from ._parallel import configure_processors

        configure_processors(module)

    @classmethod
    def install_context_parallel_module(cls, module, config) -> None:
        from ._parallel import install_context_parallel

        install_context_parallel(module, config)

    @classmethod
    def compose_context_parallel_sequence_boundaries(cls, module):
        return module._ff_qwen21_cp_boundaries

    @property
    def tokenizer(self) -> Any:
        """Expose the tokenizer owned by the Qwen-Image 2.1 processor."""
        return self.pipeline.processor.tokenizer

    @property
    def preprocessing_modules(self) -> List[str]:
        return ["text_encoders", "vae"]

    @property
    def inference_modules(self) -> List[str]:
        return ["transformer", "vae"]

    @property
    def default_target_modules(self) -> List[str]:
        """Target all projections inside each repeated single-stream block."""
        return [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "img_mlp.proj",
            "img_mlp.gate_layer",
            "img_mlp.out",
        ]

    @classmethod
    def tensor_parallel_plan(cls) -> Dict[str, Any]:
        """Shard every repeated block; leave the model-level boundaries replicated.

        Mirrors the ``_tp_plan`` upstream diffusers declares for this class. The
        shared ``modulation`` projection, the ``img_in``/``txt_in`` entry
        projections and ``norm_out``/``proj_out`` keep replicated parameters.
        The SP overlay keeps active joint/target tokens sharded through
        ``proj_out`` and gathers its output; prefix extraction remains whole.

        ``norm_q``/``norm_k`` are per-head RMSNorm over ``attention_head_dim``.
        Their weight is replicated but their input is head-sharded by the
        column-parallel q/k above, so they need the sharded-input style -- the
        plainly replicated one leaves each rank with a partial-sum gradient.

        The attention and the SwiGLU are ``ColumnParallelRegion`` entries, so
        q, k and v share one input-gradient all-reduce, and the SwiGLU's
        ``proj`` and ``gate_layer`` another.
        """
        return {
            "transformer_blocks.*.attn": ColumnParallelRegion(inputs=("hidden_states",)),
            "transformer_blocks.*.attn.to_q": SharedInputColwiseParallel(),
            "transformer_blocks.*.attn.to_k": SharedInputColwiseParallel(),
            "transformer_blocks.*.attn.to_v": SharedInputColwiseParallel(),
            "transformer_blocks.*.attn.to_out.0": RowwiseParallel(),
            "transformer_blocks.*.img_mlp": ColumnParallelRegion(inputs=("hidden_states",)),
            "transformer_blocks.*.img_mlp.proj": SharedInputColwiseParallel(),
            "transformer_blocks.*.img_mlp.gate_layer": SharedInputColwiseParallel(),
            "transformer_blocks.*.img_mlp.out": RowwiseParallel(),
            "transformer_blocks.*.attn.norm_q": ShardedInputReplicatedWeight(),
            "transformer_blocks.*.attn.norm_k": ShardedInputReplicatedWeight(),
        }

    @classmethod
    def sequence_parallel_plan(cls) -> Dict[str, Any]:
        """Shard joint/target residual tokens while keeping native prefix extraction whole.

        The model-owned boundary supports both eager and checkpointed block calls.
        Internal padding is excluded from native attention and removed before the
        adapter selects target tokens. Prefix extraction keeps its original sequence
        and cache; differentiable target replay still trains those prefix projections.
        """
        from ._parallel import sequence_parallel_plan

        return sequence_parallel_plan()

    # ============================== Prompt encoding ==============================

    @staticmethod
    def _extract_masked_hidden(
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
    ) -> List[torch.Tensor]:
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        return list(torch.split(selected, valid_lengths.tolist(), dim=0))

    @staticmethod
    def _pad_token_sequences(
        values: Sequence[torch.Tensor],
        *,
        padding_value: int,
    ) -> torch.Tensor:
        return pad_sequence(list(values), batch_first=True, padding_value=padding_value)

    def _encode_qwen_image_21_condition(
        self,
        prompt: Union[str, List[str]],
        images: Optional[List[Image.Image]] = None,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        """Jointly encode prompt/images and return IDs without a second tokenize pass.

        Modified from
        ``QwenImage21Pipeline._get_qwen_prompt_embeds`` at
        :data:`QWEN_IMAGE_21_DIFFUSERS_COMMIT`. Changes are limited to routing
        the text encoder through the adapter and returning the already-tokenized
        post-system ``prompt_ids`` required by Flow-Factory.
        """
        device = device or self.pipeline.text_encoder.device
        dtype = dtype or self.pipeline.transformer.dtype
        prompt = [prompt] if isinstance(prompt, str) else list(prompt)
        prompt = [" " if not value else value for value in prompt]
        is_t2i = not images

        if is_t2i:
            formatted_prompts = [self.pipeline.prompt_template_t2i.format(text) for text in prompt]
            processor_images = None
        else:
            formatted_prompts = []
            image_marker = "<image1><|vision_start|><|image_pad|><|vision_end|>"
            replacement = image_marker
            for index in range(2, len(images) + 1):
                replacement += f" <image{index}><|vision_start|><|image_pad|><|vision_end|>"
            template = self.pipeline.prompt_template_ti2i.replace(image_marker, replacement)
            formatted_prompts = [template.format(text) for text in prompt]

            processor_images = []
            for _ in prompt:
                for image in images:
                    vlm_image = image
                    if vlm_image.mode == "RGBA":
                        white = Image.new("RGB", vlm_image.size, (255, 255, 255))
                        white.paste(vlm_image, mask=vlm_image.getchannel("A"))
                        vlm_image = white
                    processor_images.append(vlm_image)

        processor_kwargs: Dict[str, Any] = {
            "text": formatted_prompts,
            "padding": True,
            "padding_side": "left",
            "return_tensors": "pt",
        }
        if processor_images is not None:
            processor_kwargs["images"] = processor_images
        model_inputs = self.pipeline.processor(**processor_kwargs).to(device)

        forward_kwargs: Dict[str, Any] = {
            "input_ids": model_inputs.input_ids,
            "attention_mask": model_inputs.attention_mask,
            "output_hidden_states": True,
        }
        if not is_t2i and hasattr(model_inputs, "pixel_values"):
            forward_kwargs.update(
                pixel_values=model_inputs.pixel_values,
                image_grid_thw=model_inputs.image_grid_thw,
            )
        if hasattr(model_inputs, "mm_token_type_ids"):
            forward_kwargs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

        # Qwen-Image 2.1 was trained on the last decoder block output before
        # final RMSNorm. Transformers 5 aliases hidden_states[-1] to the
        # normalized output, so neutralize that norm for this call exactly as
        # the pinned Diffusers pipeline does.
        text_encoder = self.text_encoder
        text_model = getattr(text_encoder.model, "language_model", text_encoder.model)
        handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
        try:
            outputs = text_encoder(**forward_kwargs)
        finally:
            handle.remove()

        split_hidden = self._extract_masked_hidden(
            outputs.hidden_states[-1],
            model_inputs.attention_mask,
        )
        valid_ids = [
            ids[mask.bool()]
            for ids, mask in zip(model_inputs.input_ids, model_inputs.attention_mask)
        ]
        drop_idx = self.pipeline._drop_idx
        split_hidden = [value[drop_idx:] for value in split_hidden]
        valid_ids = [value[drop_idx:] for value in valid_ids]
        image_pad_masks = [value.eq(self.pipeline._img_token_id) for value in valid_ids]

        prompt_embeds = pad_sequence(split_hidden, batch_first=True, padding_value=0.0).to(
            device=device,
            dtype=dtype,
        )
        prompt_embeds_mask = pad_sequence(
            [torch.ones(value.shape[0], dtype=torch.long, device=device) for value in split_hidden],
            batch_first=True,
            padding_value=0,
        )
        image_pad_mask = pad_sequence(
            image_pad_masks,
            batch_first=True,
            padding_value=False,
        )
        tokenizer = self.pipeline.processor.tokenizer
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id
        prompt_ids = self._pad_token_sequences(valid_ids, padding_value=pad_token_id)

        return {
            "prompt_ids": prompt_ids,
            "prompt_embeds": prompt_embeds,
            "prompt_embeds_mask": prompt_embeds_mask,
            "image_pad_mask": image_pad_mask,
        }

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        guidance_scale: float = 1.0,
        images: Optional[List[Image.Image]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode positive and optional true-CFG conditions independently."""
        prompt_batch = [prompt] if isinstance(prompt, str) else list(prompt)
        encoded = self._encode_qwen_image_21_condition(
            prompt_batch,
            images,
            device=device,
            dtype=dtype,
        )
        if guidance_scale <= 1.0:
            return encoded

        negative_prompt = "" if negative_prompt is None else negative_prompt
        if isinstance(negative_prompt, str):
            negative_batch = [negative_prompt] * len(prompt_batch)
        else:
            negative_batch = list(negative_prompt)
        if len(negative_batch) != len(prompt_batch):
            raise ValueError(
                "negative_prompt batch size must match prompt batch size: "
                f"{len(negative_batch)} != {len(prompt_batch)}"
            )
        negative = self._encode_qwen_image_21_condition(
            negative_batch,
            images,
            device=device,
            dtype=dtype,
        )
        encoded.update(
            {
                "negative_prompt_ids": negative["prompt_ids"],
                "negative_prompt_embeds": negative["prompt_embeds"],
                "negative_prompt_embeds_mask": negative["prompt_embeds_mask"],
                "negative_image_pad_mask": negative["image_pad_mask"],
            }
        )
        return encoded

    # ============================== Image and latent encoding ==============================

    # Copied from diffusers.pipelines.qwenimage21.pipeline_qwenimage21.
    # QwenImage21Pipeline._pack_latents at QWEN_IMAGE_21_DIFFUSERS_COMMIT.
    @staticmethod
    def _pack_latents(
        latents: torch.Tensor,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Plain spatial flatten used by Qwen-Image 2.1."""
        return latents.view(batch_size, num_channels_latents, height * width).transpose(1, 2)

    # Copied from diffusers.pipelines.qwenimage21.pipeline_qwenimage21.
    # QwenImage21Pipeline._unpack_latents at QWEN_IMAGE_21_DIFFUSERS_COMMIT.
    @staticmethod
    def _unpack_latents(
        latents: torch.Tensor,
        height: int,
        width: int,
        vae_scale_factor: int,
    ) -> torch.Tensor:
        """Invert :meth:`_pack_latents` using the official target geometry."""
        batch_size, _, channels = latents.shape
        latent_height = 2 * (int(height) // (vae_scale_factor * 2))
        latent_width = 2 * (int(width) // (vae_scale_factor * 2))
        return latents.transpose(1, 2).reshape(
            batch_size,
            channels,
            1,
            latent_height,
            latent_width,
        )

    @staticmethod
    def _standardize_condition_images(images: Union[ImageSingle, ImageBatch]) -> List[Image.Image]:
        if isinstance(images, Image.Image):
            images = [images]
        standardized = standardize_image_batch(images, output_type="pil")
        return [image.convert("RGBA") if image.mode != "RGBA" else image for image in standardized]

    def _prepare_condition_images(
        self,
        images: Optional[Union[ImageSingle, ImageBatch]],
        *,
        condition_image_size: Union[int, Tuple[int, int]] = DEFAULT_CONDITION_IMAGE_SIZE,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Resize one ordered condition set for both Qwen3-VL and the VAE.

        Modified from the condition-image preprocessing and ``prepare_latents``
        branches in ``QwenImage21Pipeline.__call__`` at the pinned Diffusers
        commit. The packed posterior-mode latents are exposed for replay.
        """
        if images is None or (isinstance(images, list) and not images):
            return {
                "condition_images": [],
                "condition_image_sizes": [],
                "condition_img_shapes": [],
                "condition_image_latents": None,
            }
        device = device or self.pipeline.vae.device
        dtype = dtype or self.pipeline.vae.dtype
        condition_image_max_area = (
            condition_image_size * condition_image_size
            if isinstance(condition_image_size, int)
            else condition_image_size[0] * condition_image_size[1]
        )
        rgba_images = self._standardize_condition_images(images)
        resized_images: List[Image.Image] = []
        image_sizes: List[Tuple[int, int]] = []
        packed_latents: List[torch.Tensor] = []
        img_shapes: List[Tuple[int, int, int]] = []

        for image in rgba_images:
            input_width, input_height = calculate_dimensions(
                condition_image_max_area,
                image.size[0] / image.size[1],
            )
            resized = self.pipeline.image_processor.resize(
                image,
                width=input_width,
                height=input_height,
            )
            vae_values = self.pipeline.image_processor.preprocess(
                image,
                width=input_width,
                height=input_height,
            ).unsqueeze(2)
            vae_values = vae_values.to(device=device, dtype=dtype)
            encoded = encode_qwen_image_21_vae(
                self,
                vae_values,
                sample_mode="argmax",
            )
            latent_height, latent_width = encoded.shape[-2:]
            packed_latents.append(
                self._pack_latents(
                    encoded,
                    batch_size=1,
                    num_channels_latents=encoded.shape[1],
                    height=latent_height,
                    width=latent_width,
                )
            )
            resized_images.append(resized)
            image_sizes.append((input_width, input_height))
            img_shapes.append((1, latent_height, latent_width))

        return {
            "condition_images": resized_images,
            "condition_image_sizes": image_sizes,
            "condition_img_shapes": img_shapes,
            "condition_image_latents": torch.cat(packed_latents, dim=1),
        }

    def encode_image(
        self,
        images: Optional[MultiImageBatch],
        condition_image_size: Union[int, Tuple[int, int]] = DEFAULT_CONDITION_IMAGE_SIZE,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        **_: Any,
    ) -> Dict[str, List[Any]]:
        """Encode each sample's ordered condition images independently."""
        if images is None:
            image_batches: List[Any] = [[]]
        elif is_multi_image_batch(images):
            image_batches = list(images)
        else:
            image_batches = [images]
        results: Dict[str, List[Any]] = defaultdict(list)
        for image_batch in image_batches:
            encoded = self._prepare_condition_images(
                image_batch,
                condition_image_size=condition_image_size,
                device=device,
                dtype=dtype,
            )
            for key, value in encoded.items():
                results[key].append(value)
        return dict(results)

    def encode_video(self, video: Any) -> None:
        return None

    def prepare_latents(
        self,
        *,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Create target noise with the official 2.1 unpatched layout."""
        multiple = self.pipeline.vae_scale_factor * 2
        if height % multiple or width % multiple:
            raise ValueError(
                f"Qwen-Image 2.1 height/width must be divisible by {multiple}, "
                f"received {(height, width)}"
            )
        latent_height = height // self.pipeline.vae_scale_factor
        latent_width = width // self.pipeline.vae_scale_factor
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"generator list length {len(generator)} does not match batch size {batch_size}"
            )
        if latents is None:
            latents = randn_tensor(
                (batch_size, 1, num_channels_latents, latent_height, latent_width),
                generator=generator,
                device=device,
                dtype=dtype,
            )
            return self._pack_latents(
                latents,
                batch_size=batch_size,
                num_channels_latents=num_channels_latents,
                height=latent_height,
                width=latent_width,
            )
        return latents.to(device=device, dtype=dtype)

    # ============================== Offline output state ==============================

    def _output_geometry_multiple(self) -> int:
        return self.pipeline.vae_scale_factor * 2

    def _preprocess_output_images(
        self,
        images: List[Image.Image],
        height: int,
        width: int,
    ) -> torch.Tensor:
        rgba_images = [image.convert("RGBA") if image.mode != "RGBA" else image for image in images]
        return self.pipeline.image_processor.preprocess(
            rgba_images,
            height=height,
            width=width,
        )

    def _encode_output_images(
        self,
        pixel_values: torch.Tensor,
        condition: Mapping[str, Any],
        generator: Optional[torch.Generator],
    ) -> EncodedImageTensor:
        return encode_qwen_image_21_output(self, pixel_values, condition, generator)

    # ============================== Decode and preprocess ==============================

    def decode_latents(
        self,
        latents: torch.Tensor,
        height: int,
        width: int,
        output_type: Literal["pil", "pt", "np"] = "pil",
    ) -> Any:
        """Decode packed 64-channel latents through the RGBA VAE."""
        latents = self._unpack_latents(
            latents,
            height,
            width,
            self.pipeline.vae_scale_factor,
        ).to(self.vae.dtype)
        channels = latents.shape[1]
        means = torch.as_tensor(
            self.vae.config.latents_mean,
            device=latents.device,
            dtype=latents.dtype,
        ).reshape(1, channels, 1, 1, 1)
        stds = torch.as_tensor(
            self.vae.config.latents_std,
            device=latents.device,
            dtype=latents.dtype,
        ).reshape(1, channels, 1, 1, 1)
        decoded = self.vae.decode(latents * stds + means, return_dict=False)[0][:, :, 0]
        return self.pipeline.image_processor.postprocess(decoded, output_type=output_type)

    def preprocess_func(
        self,
        prompt: List[str],
        images: Optional[MultiImageBatch] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        guidance_scale: float = 1.0,
        condition_image_size: Union[int, Tuple[int, int]] = DEFAULT_CONDITION_IMAGE_SIZE,
        device: Optional[torch.device] = None,
        **_: Any,
    ) -> Dict[str, List[Any]]:
        """Cache exact per-sample multimodal conditions for rollout and replay."""
        prompt_batch = [prompt] if isinstance(prompt, str) else list(prompt)
        batch_size = len(prompt_batch)
        if images is None:
            image_batches: List[Any] = [[] for _ in range(batch_size)]
        elif is_multi_image_batch(images):
            image_batches = list(images)
        elif batch_size == 1:
            image_batches = [images]
        elif isinstance(images, list) and len(images) == batch_size:
            image_batches = [[image] for image in images]
        else:
            raise ValueError("Qwen-Image 2.1 images must preserve one ordered list per prompt")
        if len(image_batches) != batch_size:
            raise ValueError(
                f"prompt/image batch mismatch: {batch_size} prompts and {len(image_batches)} image sets"
            )

        results: Dict[str, List[Any]] = defaultdict(list)
        for index, text in enumerate(prompt_batch):
            image_state = self._prepare_condition_images(
                image_batches[index],
                condition_image_size=condition_image_size,
                device=device,
            )
            negative_text = (
                negative_prompt[index] if isinstance(negative_prompt, list) else negative_prompt
            )
            prompt_state = self.encode_prompt(
                text,
                negative_prompt=negative_text,
                guidance_scale=guidance_scale,
                images=image_state["condition_images"] or None,
                device=device,
            )

            results["condition_images"].append(image_state["condition_images"])
            results["condition_image_sizes"].append(image_state["condition_image_sizes"])
            results["condition_img_shapes"].append(image_state["condition_img_shapes"])
            condition_latents = image_state["condition_image_latents"]
            results["condition_image_latents"].append(
                condition_latents[0] if condition_latents is not None else None
            )
            for key, value in prompt_state.items():
                results[key].append(value[0])
        return dict(results)

    # ============================== Model prediction ==============================

    @staticmethod
    def _single_tensor(
        value: Any,
        *,
        index: int,
        batch_size: int,
        unbatched_ndim: int,
        name: str,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if value is None:
            return None
        came_from_list = isinstance(value, list)
        if isinstance(value, list):
            if len(value) != batch_size:
                raise ValueError(
                    f"{name} list length {len(value)} does not match batch size {batch_size}"
                )
            value = value[index]
            if value is None:
                return None
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must contain tensors, received {type(value).__name__}")
        value = value.to(device)
        if value.ndim == unbatched_ndim:
            if batch_size != 1 and not came_from_list:
                raise ValueError(
                    f"unbatched {name} is only valid for batch size 1, received {batch_size}"
                )
            return value.unsqueeze(0)
        if value.ndim != unbatched_ndim + 1:
            raise ValueError(
                f"{name} expected rank {unbatched_ndim} or {unbatched_ndim + 1}, "
                f"received shape {tuple(value.shape)}"
            )
        if value.shape[0] != batch_size:
            raise ValueError(f"{name} batch dimension {value.shape[0]} does not match {batch_size}")
        return value[index : index + 1]

    @staticmethod
    def _single_img_shapes(
        img_shapes: Any,
        *,
        index: int,
        batch_size: int,
    ) -> List[Tuple[int, int, int]]:
        if isinstance(img_shapes, torch.Tensor):
            img_shapes = img_shapes.detach().cpu().tolist()
        if (
            batch_size == 1
            and img_shapes
            and len(img_shapes[0]) == 3
            and isinstance(img_shapes[0][0], (int, float))
        ):
            img_shapes = [img_shapes]
        if not isinstance(img_shapes, Sequence) or len(img_shapes) != batch_size:
            raise ValueError(
                f"img_shapes must contain one layout per sample, received {img_shapes!r}"
            )
        shapes = img_shapes[index]
        normalized = []
        for shape in shapes:
            if isinstance(shape, torch.Tensor):
                shape = shape.detach().cpu().tolist()
            if not isinstance(shape, Sequence) or len(shape) != 3:
                raise ValueError(f"invalid Qwen-Image 2.1 image shape {shape!r}")
            normalized.append(tuple(int(value) for value in shape))
        if not normalized:
            raise ValueError("img_shapes must include the target image as the final block")
        return normalized

    def _predict_velocity_one(
        self,
        *,
        t: torch.Tensor,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        image_pad_mask: torch.Tensor,
        img_shapes: List[Tuple[int, int, int]],
        condition_image_latents: Optional[torch.Tensor],
        negative_prompt_embeds: Optional[torch.Tensor],
        negative_prompt_embeds_mask: Optional[torch.Tensor],
        negative_image_pad_mask: Optional[torch.Tensor],
        guidance_scale: float,
        attention_kwargs: Optional[Dict[str, Any]],
        use_kv_cache: bool,
        kv_cache: Optional[QwenImage21KVCache] = None,
        negative_kv_cache: Optional[QwenImage21KVCache] = None,
    ) -> torch.Tensor:
        """Run one sample, using the lossless native block-causal KV path when ``use_kv_cache``."""
        valid_length = int(prompt_embeds_mask.sum().item())
        if valid_length < 1:
            raise ValueError("Qwen-Image 2.1 prompt mask must contain at least one valid token")
        prompt_embeds = prompt_embeds[:, :valid_length]
        prompt_embeds_mask = prompt_embeds_mask[:, :valid_length]
        image_pad_mask = image_pad_mask[:, :valid_length]
        model_prompt_mask = None if prompt_embeds_mask.bool().all() else prompt_embeds_mask

        target_tokens = latents.shape[1]
        if target_tokens % 4:
            raise ValueError(
                "Qwen-Image 2.1 target token count must be divisible by 4, "
                f"received {target_tokens}"
            )
        target_slots = image_pad_mask.new_ones((1, target_tokens // 4))
        model_img_mask = torch.cat([image_pad_mask.bool(), target_slots], dim=1)
        model_input = latents
        if condition_image_latents is not None:
            model_input = torch.cat([condition_image_latents, latents], dim=1)

        timestep = t.reshape(-1)[:1].to(device=latents.device, dtype=latents.dtype)
        if use_kv_cache and kv_cache is None:
            kv_cache = self._prefill_kv_cache_one(
                latents=latents,
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=model_prompt_mask,
                image_pad_mask=image_pad_mask,
                img_shapes=img_shapes,
                condition_image_latents=condition_image_latents,
                attention_kwargs=attention_kwargs,
                context_name="cond",
            )
        cache_context = self.transformer.cache_context("cond") if use_kv_cache else nullcontext()
        grad_context = (
            torch.enable_grad() if use_kv_cache and not torch.is_grad_enabled() else nullcontext()
        )
        with grad_context, cache_context:
            velocity = self.transformer(
                hidden_states=model_input,
                timestep=timestep / 1000,
                encoder_hidden_states=prompt_embeds,
                encoder_hidden_states_mask=model_prompt_mask,
                img_shapes=[img_shapes],
                img_mask=model_img_mask,
                attention_kwargs=attention_kwargs,
                kv_cache=kv_cache,
                kv_cache_mode="cached" if use_kv_cache else None,
                return_dict=False,
            )[0][:, -target_tokens:]
        if not torch.is_grad_enabled():
            velocity = velocity.detach()

        has_negative = (
            negative_prompt_embeds is not None
            and negative_prompt_embeds_mask is not None
            and negative_image_pad_mask is not None
        )
        if guidance_scale > 1.0 and not has_negative:
            if not self._warned_cfg_without_negative:
                self._warned_cfg_without_negative = True
                logger.warning(
                    "Qwen-Image 2.1 guidance_scale > 1 requires a negative prompt; "
                    "classifier-free guidance is disabled."
                )
            return velocity
        if guidance_scale <= 1.0 or not has_negative:
            if has_negative and not self._warned_negative_without_cfg:
                self._warned_negative_without_cfg = True
                logger.warning(
                    "Qwen-Image 2.1 negative prompt is ignored because guidance_scale <= 1."
                )
            return velocity

        negative_valid_length = int(negative_prompt_embeds_mask.sum().item())
        if negative_valid_length < 1:
            raise ValueError(
                "Qwen-Image 2.1 negative prompt mask must contain at least one valid token"
            )
        negative_prompt_embeds = negative_prompt_embeds[:, :negative_valid_length]
        negative_prompt_embeds_mask = negative_prompt_embeds_mask[:, :negative_valid_length]
        negative_image_pad_mask = negative_image_pad_mask[:, :negative_valid_length]
        negative_model_prompt_mask = (
            None if negative_prompt_embeds_mask.bool().all() else negative_prompt_embeds_mask
        )
        negative_model_img_mask = torch.cat(
            [negative_image_pad_mask.bool(), target_slots],
            dim=1,
        )
        if use_kv_cache and negative_kv_cache is None:
            negative_kv_cache = self._prefill_kv_cache_one(
                latents=latents,
                prompt_embeds=negative_prompt_embeds,
                prompt_embeds_mask=negative_model_prompt_mask,
                image_pad_mask=negative_image_pad_mask,
                img_shapes=img_shapes,
                condition_image_latents=condition_image_latents,
                attention_kwargs=attention_kwargs,
                context_name="uncond",
            )
        cache_context = self.transformer.cache_context("uncond") if use_kv_cache else nullcontext()
        grad_context = (
            torch.enable_grad() if use_kv_cache and not torch.is_grad_enabled() else nullcontext()
        )
        with grad_context, cache_context:
            negative_velocity = self.transformer(
                hidden_states=model_input,
                timestep=timestep / 1000,
                encoder_hidden_states=negative_prompt_embeds,
                encoder_hidden_states_mask=negative_model_prompt_mask,
                img_shapes=[img_shapes],
                img_mask=negative_model_img_mask,
                attention_kwargs=attention_kwargs,
                kv_cache=negative_kv_cache,
                kv_cache_mode="cached" if use_kv_cache else None,
                return_dict=False,
            )[0][:, -target_tokens:]
        if not torch.is_grad_enabled():
            negative_velocity = negative_velocity.detach()
        return negative_velocity + guidance_scale * (velocity - negative_velocity)

    def _prefill_kv_cache_one(
        self,
        *,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: Optional[torch.Tensor],
        image_pad_mask: torch.Tensor,
        img_shapes: List[Tuple[int, int, int]],
        condition_image_latents: Optional[torch.Tensor],
        attention_kwargs: Optional[Dict[str, Any]],
        context_name: str,
    ) -> QwenImage21KVCache:
        """Build prefix K/V with a minimal target block.

        Qwen-Image 2.1 uses single-stream block-causal attention: text and
        condition-image tokens cannot attend to the final target-image block.
        Their post-RoPE K/V are therefore independent of target contents,
        target geometry, and denoising timestep. A 2x2 dummy target is enough
        to exercise the official ``extract`` path without retaining a full
        target activation graph.
        """
        if not self.transformer.config.causal_condition:
            raise ValueError(
                "Qwen-Image 2.1 native KV cache requires transformer.config.causal_condition=True"
            )
        if not img_shapes:
            raise ValueError("img_shapes must include the target image as the final block")

        grad_enabled_at_entry = torch.is_grad_enabled()
        cache = QwenImage21KVCache(len(self.transformer.transformer_blocks))
        dummy_target = latents.new_zeros((latents.shape[0], 4, latents.shape[-1]))
        prefill_input = dummy_target
        if condition_image_latents is not None:
            prefill_input = torch.cat([condition_image_latents, dummy_target], dim=1)
        prefill_shapes = [*img_shapes[:-1], (1, 2, 2)]
        prefill_img_mask = torch.cat(
            [
                image_pad_mask.bool(),
                image_pad_mask.new_ones((latents.shape[0], 1), dtype=torch.bool),
            ],
            dim=1,
        )
        prefill_timestep = latents.new_zeros((latents.shape[0],))
        grad_context = torch.enable_grad() if not grad_enabled_at_entry else nullcontext()
        with grad_context, self.transformer.cache_context(context_name):
            self.transformer(
                hidden_states=prefill_input,
                timestep=prefill_timestep,
                encoder_hidden_states=prompt_embeds,
                encoder_hidden_states_mask=prompt_embeds_mask,
                img_shapes=[prefill_shapes],
                img_mask=prefill_img_mask,
                attention_kwargs=attention_kwargs,
                kv_cache=cache,
                kv_cache_mode="extract",
                return_dict=False,
            )

        if grad_enabled_at_entry:
            _register_fsdp2_prefix_cache_pre_backward(self.transformer, cache)

        # No-grad callers (rollout, no-grad replay, frozen score queries) use the same
        # grad-enabled/checkpointed kernels as replay for bit-exact bf16 output, but must
        # drop that graph: checkpointing saves ``layer_cache`` with the block inputs, so
        # K/V that keep their grad_fn form a cycle through autograd nodes that only a
        # backward pass breaks. Training rebuilds this cache from current parameters so
        # prefix projections remain trainable.
        if not grad_enabled_at_entry:
            for layer_cache in cache.layer_caches:
                if layer_cache.k is None or layer_cache.v is None:
                    raise RuntimeError("Qwen-Image 2.1 KV prefill left an empty layer cache")
                # Keep requires_grad=True on the detached leaves so cached
                # attention selects the same kernels as differentiable replay.
                # No backward is run during rollout, so these leaves never
                # accumulate gradients or retain the prefill graph.
                layer_cache.k = layer_cache.k.detach().requires_grad_(True)
                layer_cache.v = layer_cache.v.detach().requires_grad_(True)
        return cache

    def _predict_velocity(
        self,
        *,
        t: torch.Tensor,
        latents: torch.Tensor,
        prompt_embeds: Union[torch.Tensor, List[torch.Tensor]],
        prompt_embeds_mask: Union[torch.Tensor, List[torch.Tensor]],
        image_pad_mask: Union[torch.Tensor, List[torch.Tensor]],
        img_shapes: Any,
        condition_image_latents: Optional[Union[torch.Tensor, List[Optional[torch.Tensor]]]],
        negative_prompt_embeds: Optional[Union[torch.Tensor, List[torch.Tensor]]],
        negative_prompt_embeds_mask: Optional[Union[torch.Tensor, List[torch.Tensor]]],
        negative_image_pad_mask: Optional[Union[torch.Tensor, List[torch.Tensor]]],
        guidance_scale: float,
        attention_kwargs: Optional[Dict[str, Any]],
        use_kv_cache: bool,
        kv_cache: Optional[QwenImage21KVCache],
        negative_kv_cache: Optional[QwenImage21KVCache],
    ) -> torch.Tensor:
        """Predict samples independently so ragged multimodal layouts never mix."""
        batch_size = latents.shape[0]
        device = latents.device
        predictions = []
        for index in range(batch_size):
            single_t = t
            if t.ndim > 0 and t.numel() == batch_size:
                single_t = t[index : index + 1]
            predictions.append(
                self._predict_velocity_one(
                    t=single_t,
                    latents=latents[index : index + 1],
                    prompt_embeds=self._single_tensor(
                        prompt_embeds,
                        index=index,
                        batch_size=batch_size,
                        unbatched_ndim=2,
                        name="prompt_embeds",
                        device=device,
                    ),
                    prompt_embeds_mask=self._single_tensor(
                        prompt_embeds_mask,
                        index=index,
                        batch_size=batch_size,
                        unbatched_ndim=1,
                        name="prompt_embeds_mask",
                        device=device,
                    ),
                    image_pad_mask=self._single_tensor(
                        image_pad_mask,
                        index=index,
                        batch_size=batch_size,
                        unbatched_ndim=1,
                        name="image_pad_mask",
                        device=device,
                    ),
                    img_shapes=self._single_img_shapes(
                        img_shapes,
                        index=index,
                        batch_size=batch_size,
                    ),
                    condition_image_latents=self._single_tensor(
                        condition_image_latents,
                        index=index,
                        batch_size=batch_size,
                        unbatched_ndim=2,
                        name="condition_image_latents",
                        device=device,
                    ),
                    negative_prompt_embeds=self._single_tensor(
                        negative_prompt_embeds,
                        index=index,
                        batch_size=batch_size,
                        unbatched_ndim=2,
                        name="negative_prompt_embeds",
                        device=device,
                    ),
                    negative_prompt_embeds_mask=self._single_tensor(
                        negative_prompt_embeds_mask,
                        index=index,
                        batch_size=batch_size,
                        unbatched_ndim=1,
                        name="negative_prompt_embeds_mask",
                        device=device,
                    ),
                    negative_image_pad_mask=self._single_tensor(
                        negative_image_pad_mask,
                        index=index,
                        batch_size=batch_size,
                        unbatched_ndim=1,
                        name="negative_image_pad_mask",
                        device=device,
                    ),
                    guidance_scale=guidance_scale,
                    attention_kwargs=attention_kwargs,
                    use_kv_cache=use_kv_cache,
                    kv_cache=kv_cache,
                    negative_kv_cache=negative_kv_cache,
                )
            )
        return torch.cat(predictions, dim=0)

    def forward(
        self,
        t: torch.Tensor,
        latents: torch.Tensor,
        prompt_embeds: Union[torch.Tensor, List[torch.Tensor]],
        prompt_embeds_mask: Union[torch.Tensor, List[torch.Tensor]],
        image_pad_mask: Union[torch.Tensor, List[torch.Tensor]],
        img_shapes: Any,
        condition_image_latents: Optional[Union[torch.Tensor, List[Optional[torch.Tensor]]]] = None,
        negative_prompt_embeds: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        negative_prompt_embeds_mask: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        negative_image_pad_mask: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        guidance_scale: float = 1.0,
        t_next: Optional[torch.Tensor] = None,
        next_latents: Optional[torch.Tensor] = None,
        noise_level: Optional[float] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        compute_log_prob: bool = True,
        return_kwargs: Sequence[str] = (
            "velocity",
            "next_latents",
            "next_latents_mean",
            "std_dev_t",
            "dt",
            "log_prob",
        ),
        use_kv_cache: bool = True,
        kv_cache: Optional[QwenImage21KVCache] = None,
        negative_kv_cache: Optional[QwenImage21KVCache] = None,
    ) -> FlowMatchEulerDiscreteSDESchedulerOutput:
        """Run a rollout/replay step (lossless native KV if ``use_kv_cache``) and a scheduler step.

        Grad stays in the caller's mode here: with ``use_kv_cache``, ``_predict_velocity_one``
        scopes the grad-enabled kernels to each transformer call, and the prefix prefill reads
        the entry mode to decide whether its graph may outlive the call.
        """
        if not isinstance(use_kv_cache, bool):
            raise TypeError(
                f"expected bool use_kv_cache, received {type(use_kv_cache).__name__}: "
                f"{use_kv_cache!r}"
            )
        if latents.shape[0] != 1 and (kv_cache is not None or negative_kv_cache is not None):
            raise ValueError("external Qwen-Image 2.1 KV caches require batch size 1")
        velocity = self._predict_velocity(
            t=t,
            latents=latents,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            image_pad_mask=image_pad_mask,
            img_shapes=img_shapes,
            condition_image_latents=condition_image_latents,
            negative_prompt_embeds=negative_prompt_embeds,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            negative_image_pad_mask=negative_image_pad_mask,
            guidance_scale=guidance_scale,
            attention_kwargs=attention_kwargs,
            use_kv_cache=use_kv_cache,
            kv_cache=kv_cache,
            negative_kv_cache=negative_kv_cache,
        )
        return self.scheduler.step(
            velocity=velocity,
            timestep=t,
            latents=latents,
            timestep_next=t_next,
            next_latents=next_latents,
            compute_log_prob=compute_log_prob,
            return_dict=True,
            return_kwargs=list(return_kwargs),
            noise_level=noise_level,
        )

    # ============================== Inference ==============================

    @staticmethod
    def _batch_one(value: Any, *, unbatched_ndim: int, name: str) -> Optional[torch.Tensor]:
        if value is None:
            return None
        if isinstance(value, list):
            if len(value) != 1:
                raise ValueError(f"{name} must contain exactly one sample")
            value = value[0]
            if value is None:
                return None
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a tensor, received {type(value).__name__}")
        if value.ndim == unbatched_ndim:
            return value.unsqueeze(0)
        if value.ndim == unbatched_ndim + 1 and value.shape[0] == 1:
            return value
        raise ValueError(f"{name} has invalid shape {tuple(value.shape)}")

    @staticmethod
    def _one_layout(value: Any, *, name: str) -> List[Tuple[int, int, int]]:
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().tolist()
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise TypeError(f"{name} must be a sequence, received {type(value).__name__}")
        if (
            len(value) == 1
            and isinstance(value[0], Sequence)
            and not isinstance(value[0], (str, bytes))
            and (not value[0] or isinstance(value[0][0], Sequence))
        ):
            value = value[0]
        result = []
        for shape in value:
            if isinstance(shape, torch.Tensor):
                shape = shape.detach().cpu().tolist()
            if (
                not isinstance(shape, Sequence)
                or isinstance(shape, (str, bytes))
                or len(shape) != 3
            ):
                raise ValueError(f"{name} contains invalid shape {shape!r}")
            result.append(tuple(int(item) for item in shape))
        return result

    @torch.no_grad()
    def inference(
        self,
        images: Optional[MultiImageBatch] = None,
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        num_inference_steps: int = 40,
        guidance_scale: float = 1.0,
        height: int = 1024,
        width: int = 1024,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        prompt_ids: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        prompt_embeds: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        prompt_embeds_mask: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        image_pad_mask: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        negative_prompt_ids: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        negative_prompt_embeds: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        negative_prompt_embeds_mask: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        negative_image_pad_mask: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        condition_images: Optional[Any] = None,
        condition_image_sizes: Optional[Any] = None,
        condition_img_shapes: Optional[Any] = None,
        condition_image_latents: Optional[Union[torch.Tensor, List[Optional[torch.Tensor]]]] = None,
        condition_image_size: Union[int, Tuple[int, int]] = DEFAULT_CONDITION_IMAGE_SIZE,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        latents: Optional[torch.Tensor] = None,
        compute_log_prob: bool = False,
        use_kv_cache: bool = True,
        extra_call_back_kwargs: Sequence[str] = (),
        trajectory_indices: TrajectoryIndicesType = "all",
        **_: Any,
    ) -> List[QwenImage21Sample]:
        """Generate one exactly replayable sample, via native KV when ``use_kv_cache``."""
        prompt_batch = [prompt] if isinstance(prompt, str) else prompt
        if prompt_batch is not None and len(prompt_batch) != 1:
            raise ValueError(
                "Qwen-Image 2.1 currently supports per_device_batch_size=1 to preserve "
                "ragged multimodal layout and RoPE parity."
            )
        if isinstance(generator, list):
            if len(generator) != 1:
                raise ValueError("Qwen-Image 2.1 expects exactly one generator")
            generator = generator[0]

        missing_condition = any(
            value is None for value in (prompt_embeds, prompt_embeds_mask, image_pad_mask)
        )
        if missing_condition:
            if prompt_batch is None:
                raise ValueError("prompt is required when encoded prompt state is incomplete")
            encoded = self.preprocess_func(
                prompt=list(prompt_batch),
                images=images,
                negative_prompt=(
                    [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
                ),
                guidance_scale=guidance_scale,
                condition_image_size=condition_image_size,
                device=self.device,
            )
            prompt_ids = encoded["prompt_ids"]
            prompt_embeds = encoded["prompt_embeds"]
            prompt_embeds_mask = encoded["prompt_embeds_mask"]
            image_pad_mask = encoded["image_pad_mask"]
            negative_prompt_ids = encoded.get("negative_prompt_ids")
            negative_prompt_embeds = encoded.get("negative_prompt_embeds")
            negative_prompt_embeds_mask = encoded.get("negative_prompt_embeds_mask")
            negative_image_pad_mask = encoded.get("negative_image_pad_mask")
            condition_images = encoded["condition_images"]
            condition_image_sizes = encoded["condition_image_sizes"]
            condition_img_shapes = encoded["condition_img_shapes"]
            condition_image_latents = encoded["condition_image_latents"]

        device = self.device
        dtype = self.transformer.dtype
        prompt_ids_b = self._batch_one(prompt_ids, unbatched_ndim=1, name="prompt_ids")
        prompt_embeds_b = self._batch_one(
            prompt_embeds,
            unbatched_ndim=2,
            name="prompt_embeds",
        ).to(device=device, dtype=dtype)
        prompt_mask_b = self._batch_one(
            prompt_embeds_mask,
            unbatched_ndim=1,
            name="prompt_embeds_mask",
        ).to(device)
        image_mask_b = self._batch_one(
            image_pad_mask,
            unbatched_ndim=1,
            name="image_pad_mask",
        ).to(device)
        negative_prompt_ids_b = self._batch_one(
            negative_prompt_ids,
            unbatched_ndim=1,
            name="negative_prompt_ids",
        )
        negative_prompt_embeds_b = self._batch_one(
            negative_prompt_embeds,
            unbatched_ndim=2,
            name="negative_prompt_embeds",
        )
        if negative_prompt_embeds_b is not None:
            negative_prompt_embeds_b = negative_prompt_embeds_b.to(device=device, dtype=dtype)
        negative_prompt_mask_b = self._batch_one(
            negative_prompt_embeds_mask,
            unbatched_ndim=1,
            name="negative_prompt_embeds_mask",
        )
        if negative_prompt_mask_b is not None:
            negative_prompt_mask_b = negative_prompt_mask_b.to(device)
        negative_image_mask_b = self._batch_one(
            negative_image_pad_mask,
            unbatched_ndim=1,
            name="negative_image_pad_mask",
        )
        if negative_image_mask_b is not None:
            negative_image_mask_b = negative_image_mask_b.to(device)
        condition_latents_b = self._batch_one(
            condition_image_latents,
            unbatched_ndim=2,
            name="condition_image_latents",
        )
        if condition_latents_b is not None:
            condition_latents_b = condition_latents_b.to(device=device, dtype=dtype)

        target_latents = self.prepare_latents(
            batch_size=1,
            num_channels_latents=self.transformer.config.in_channels,
            height=height,
            width=width,
            dtype=dtype,
            device=device,
            generator=generator,
            latents=latents,
        )
        condition_shapes = self._one_layout(
            condition_img_shapes,
            name="condition_img_shapes",
        )
        target_shape = (
            1,
            height // self.pipeline.vae_scale_factor,
            width // self.pipeline.vae_scale_factor,
        )
        img_shapes = [condition_shapes + [target_shape]]

        timesteps = set_scheduler_timesteps(
            scheduler=self.scheduler,
            num_inference_steps=num_inference_steps,
            seq_len=target_latents.shape[1],
            device=device,
        )
        latent_collector = create_trajectory_collector(
            trajectory_indices,
            num_inference_steps,
        )
        target_latents = self.cast_latents(target_latents, default_dtype=dtype)
        latent_collector.collect(target_latents, step_idx=0)
        log_prob_collector = (
            create_trajectory_collector(trajectory_indices, num_inference_steps)
            if compute_log_prob
            else None
        )
        callback_collector = create_callback_collector(
            trajectory_indices,
            num_inference_steps,
        )

        cond_cache = None
        negative_cache = None
        if use_kv_cache:
            cond_valid_length = int(prompt_mask_b.sum().item())
            cond_cache = self._prefill_kv_cache_one(
                latents=target_latents,
                prompt_embeds=prompt_embeds_b[:, :cond_valid_length],
                prompt_embeds_mask=(
                    None
                    if prompt_mask_b[:, :cond_valid_length].bool().all()
                    else prompt_mask_b[:, :cond_valid_length]
                ),
                image_pad_mask=image_mask_b[:, :cond_valid_length],
                img_shapes=img_shapes[0],
                condition_image_latents=condition_latents_b,
                attention_kwargs=attention_kwargs,
                context_name="cond",
            )
            has_negative = (
                guidance_scale > 1.0
                and negative_prompt_embeds_b is not None
                and negative_prompt_mask_b is not None
                and negative_image_mask_b is not None
            )
            if has_negative:
                negative_valid_length = int(negative_prompt_mask_b.sum().item())
                negative_cache = self._prefill_kv_cache_one(
                    latents=target_latents,
                    prompt_embeds=negative_prompt_embeds_b[:, :negative_valid_length],
                    prompt_embeds_mask=(
                        None
                        if negative_prompt_mask_b[:, :negative_valid_length].bool().all()
                        else negative_prompt_mask_b[:, :negative_valid_length]
                    ),
                    image_pad_mask=negative_image_mask_b[:, :negative_valid_length],
                    img_shapes=img_shapes[0],
                    condition_image_latents=condition_latents_b,
                    attention_kwargs=attention_kwargs,
                    context_name="uncond",
                )

        for index, timestep in enumerate(timesteps):
            current_noise_level = self.scheduler.get_noise_level_for_timestep(timestep)
            timestep_next = (
                timesteps[index + 1]
                if index + 1 < len(timesteps)
                else torch.tensor(0, device=device)
            )
            current_compute_log_prob = compute_log_prob and current_noise_level > 0
            return_fields = tuple(
                set(("next_latents", "log_prob", "velocity", *extra_call_back_kwargs))
            )
            output = self.forward(
                t=timestep,
                t_next=timestep_next,
                latents=target_latents,
                prompt_embeds=prompt_embeds_b,
                prompt_embeds_mask=prompt_mask_b,
                image_pad_mask=image_mask_b,
                img_shapes=img_shapes,
                condition_image_latents=condition_latents_b,
                negative_prompt_embeds=negative_prompt_embeds_b,
                negative_prompt_embeds_mask=negative_prompt_mask_b,
                negative_image_pad_mask=negative_image_mask_b,
                guidance_scale=guidance_scale,
                attention_kwargs=attention_kwargs,
                use_kv_cache=use_kv_cache,
                kv_cache=cond_cache,
                negative_kv_cache=negative_cache,
                compute_log_prob=current_compute_log_prob,
                return_kwargs=return_fields,
                noise_level=current_noise_level,
            )
            target_latents = self.cast_latents(output.next_latents, default_dtype=dtype)
            latent_collector.collect(target_latents, index + 1)
            if current_compute_log_prob and log_prob_collector is not None:
                log_prob_collector.collect(output.log_prob, index)
            callback_collector.collect_step(
                step_idx=index,
                output=output,
                keys=list(extra_call_back_kwargs),
                capturable={"noise_level": current_noise_level},
            )

        generated_images = self.decode_latents(
            target_latents,
            height,
            width,
            output_type="pt",
        )
        all_latents = latent_collector.get_result()
        all_log_probs = log_prob_collector.get_result() if log_prob_collector else None
        callback_values = callback_collector.get_result()
        callback_index_map = callback_collector.get_index_map()

        stored_condition_images = condition_images
        if (
            isinstance(stored_condition_images, list)
            and len(stored_condition_images) == 1
            and isinstance(stored_condition_images[0], list)
        ):
            stored_condition_images = stored_condition_images[0]
        sample = QwenImage21Sample(
            timesteps=timesteps,
            all_latents=(
                torch.stack([value[0] for value in all_latents], dim=0)
                if all_latents is not None
                else None
            ),
            latent_index_map=latent_collector.get_index_map(),
            log_probs=(
                torch.stack([value[0] for value in all_log_probs], dim=0)
                if all_log_probs is not None
                else None
            ),
            log_prob_index_map=(log_prob_collector.get_index_map() if log_prob_collector else None),
            height=height,
            width=width,
            image=generated_images[0],
            condition_images=stored_condition_images or None,
            condition_image_latents=(
                condition_latents_b[0] if condition_latents_b is not None else None
            ),
            condition_img_shapes=condition_shapes,
            img_shapes=img_shapes[0],
            use_kv_cache=use_kv_cache,
            prompt=prompt_batch[0] if prompt_batch is not None else None,
            prompt_ids=prompt_ids_b[0] if prompt_ids_b is not None else None,
            prompt_embeds=prompt_embeds_b[0],
            prompt_embeds_mask=prompt_mask_b[0],
            image_pad_mask=image_mask_b[0],
            negative_prompt=(
                negative_prompt[0] if isinstance(negative_prompt, list) else negative_prompt
            ),
            negative_prompt_ids=(
                negative_prompt_ids_b[0] if negative_prompt_ids_b is not None else None
            ),
            negative_prompt_embeds=(
                negative_prompt_embeds_b[0] if negative_prompt_embeds_b is not None else None
            ),
            negative_prompt_embeds_mask=(
                negative_prompt_mask_b[0] if negative_prompt_mask_b is not None else None
            ),
            negative_image_pad_mask=(
                negative_image_mask_b[0] if negative_image_mask_b is not None else None
            ),
            extra_kwargs={
                **{key: value[0] for key, value in callback_values.items()},
                "callback_index_map": callback_index_map,
                "condition_image_sizes": (
                    condition_image_sizes[0]
                    if isinstance(condition_image_sizes, list)
                    and len(condition_image_sizes) == 1
                    and isinstance(condition_image_sizes[0], list)
                    else condition_image_sizes
                ),
            },
        )
        self.pipeline.maybe_free_model_hooks()
        return [sample]


__all__ = ["QwenImage21Adapter", "QwenImage21Sample", "calculate_dimensions"]
