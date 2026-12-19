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

# src/flow_factory/models/flux/flux1_kontext.py
from __future__ import annotations

import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Tuple, Union

import numpy as np
import torch
from accelerate import Accelerator
from diffusers.pipelines.flux.pipeline_flux_kontext import FluxKontextPipeline
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from ...contracts import NegativePromptPolicy
from ...hparams import *
from ...samples import I2ISample, LatentState, StackedSampleBatch
from ...scheduler import (
    FlowMatchEulerDiscreteSDEScheduler,
    FlowMatchEulerDiscreteSDESchedulerOutput,
    SDESchedulerOutput,
    set_scheduler_timesteps,
)
from ...utils.base import filter_kwargs
from ...utils.dist import context_parallel_geometry
from ...utils.image import (
    ImageBatch,
    ImageSingle,
    MultiImageBatch,
    is_image,
    is_image_batch,
    is_multi_image_batch,
    standardize_image_batch,
)
from ...utils.logger_utils import setup_logger
from ...utils.trajectory_collector import (
    CallbackCollector,
    TrajectoryCollector,
    TrajectoryIndicesType,
    create_callback_collector,
    create_trajectory_collector,
)
from ..abc import BaseAdapter
from ..backbone_features import (
    BackboneFeatureSurface,
    mmdit_double_block_stack,
    packed_image_grid_from_context,
)
from ..configured_image_output import (
    ConfiguredImageOutputAdapterMixin,
    EncodedImageTensor,
)
from ..parallelism.context import (
    ContextParallelBoundary,
    ContextParallelCapability,
    ContextParallelLayout,
)
from ..pipeline_contracts import image_output_contract
from ..sft_dropout import SEPARABLE_CAPTION_DROPOUT
from ._output import encode_flux1_vae_image, prepare_flux1_output_latents
from .flux1 import Flux1Adapter

logger = setup_logger(__name__)

PREFERRED_KONTEXT_RESOLUTIONS = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
]

CONDITION_IMAGE_SIZE = (1024, 1024)


@dataclass
class Flux1KontextSample(I2ISample):
    """Output class for Flux Adapter models."""

    # Class variables
    _shared_fields: ClassVar[frozenset[str]] = frozenset({"latent_ids"})
    # Object variables
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None
    image_latents: Optional[torch.FloatTensor] = None
    latent_ids: Optional[torch.Tensor] = None


def adjust_image_dimension(
    height: int,
    width: int,
    max_area: int,
    vae_scale_factor: int,
) -> Tuple[int, int]:
    """Fit dimensions within ``max_area``, floored to multiples of ``vae_scale_factor * 2``."""
    original_height, original_width = height, width
    original_area = height * width

    if original_area > max_area:
        # Resize if area is larger than max
        aspect_ratio = width / height
        width = round((max_area * aspect_ratio) ** 0.5)
        height = round((max_area / aspect_ratio) ** 0.5)

    multiple_of = vae_scale_factor * 2
    width = width // multiple_of * multiple_of
    height = height // multiple_of * multiple_of

    if height != original_height or width != original_width:
        logger.warning(
            f"Generation `height` and `width` have been adjusted from ({original_height, original_width}) to ({height}, {width}) to fit the model requirements."
        )

    return height, width


class FluxKontextContextParallelLayout(ContextParallelLayout):
    """Identity for target/reference image tokens with a separate text stream."""

    REFERENCE_IMAGE_TEXT = "flux_reference_image_text"


def _build_flux1_kontext_multiscale_surface():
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
                f"Flux1Kontext geometry {(geometry.height, geometry.width)} must be divisible by {2 * scale}"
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
        grid = adapter.pipeline._unpack_latents(
            state.components["latent"], source_geometry.height, source_geometry.width, vae_scale
        )
        resized = transform_fn(grid, resolve_grid(adapter, target_geometry))
        b, c, h_lat, w_lat = resized.shape
        repacked = adapter.pipeline._pack_latents(resized, b, c, h_lat, w_lat)
        if (
            state.active_masks is not None
            and "latent" in state.active_masks
            and state.active_masks["latent"].shape
            != repacked.shape[: state.active_masks["latent"].ndim]
        ):
            raise ValueError(
                "Flux1KontextAdapter packed multi-scale transform does not support resizing "
                f"spatial active_masks from {tuple(state.active_masks['latent'].shape)} to "
                f"seq_len={repacked.shape[1]}"
            )
        return LatentState({"latent": repacked}, active_masks=state.active_masks)

    def build_context(
        adapter: Any,
        batch: StackedSampleBatch,
        target_geometry: ScaleGeometry,
    ) -> StackedSampleBatch:
        target_h_lat, target_w_lat = resolve_grid(adapter, target_geometry)
        existing_ids = batch.get("latent_ids")
        ref_ids = None
        device = adapter.device
        dtype = torch.float32
        if isinstance(existing_ids, torch.Tensor):
            device = existing_ids.device
            dtype = existing_ids.dtype if existing_ids.is_floating_point() else torch.float32
            if existing_ids.ndim == 3:
                for sample_idx in range(1, existing_ids.shape[0]):
                    if not torch.equal(existing_ids[sample_idx], existing_ids[0]):
                        raise ValueError(
                            "Flux1KontextAdapter multi-scale batch requires identical reference "
                            f"latent_ids across batch samples (sample {sample_idx} differs from 0)"
                        )
                coords = existing_ids[0]
            else:
                coords = existing_ids
            # Preserve all non-zero reference image IDs unchanged; rebuild only target IDs (tag 0).
            ref_mask = coords[:, 0] != 0
            if bool(ref_mask.any()):
                ref_ids = coords[ref_mask]
        target_ids = adapter.pipeline._prepare_latent_image_ids(
            len(batch.samples), target_h_lat // 2, target_w_lat // 2, device, dtype
        )
        combined_ids = (
            torch.cat([target_ids, ref_ids], dim=0) if ref_ids is not None else target_ids
        )
        return clone_batch_with_updates(
            batch,
            {
                "latent_ids": combined_ids,
                "height": target_geometry.height,
                "width": target_geometry.width,
            },
        )

    return MultiScaleSurface(
        spatial_components=("latent",),
        apply_spatial_transform=apply_transform,
        build_scale_forward_context=build_context,
        validate_scale_geometry=make_divisibility_validator(spatial_multiple=16, token_stride=16),
        resolve_latent_grid=resolve_grid,
        eval_init_at_target_geometry=True,
    )


class Flux1KontextAdapter(ConfiguredImageOutputAdapterMixin, BaseAdapter):
    """Concrete implementation for Flow Matching models (FLUX.1 Kontext)."""

    backbone_feature_surface = BackboneFeatureSurface(
        stacks={
            "double": mmdit_double_block_stack(
                image_grid=packed_image_grid_from_context,
                has_reference=True,
            ),
            "single": mmdit_double_block_stack(
                attr_path="single_transformer_blocks",
                image_grid=packed_image_grid_from_context,
                has_reference=True,
            ),
        },
        default_stack="double",
    )
    multiscale_surface = _build_flux1_kontext_multiscale_surface()

    sft_condition_dropout_policy = SEPARABLE_CAPTION_DROPOUT
    differentiable_decode_fields = ("image",)

    supports_sharded_target_materialization = True
    supports_checkpoint_slice_loading = True
    tensor_parallel_head_config = ("transformer", ("num_attention_heads",))
    context_parallel_capability = ContextParallelCapability(
        layout=FluxKontextContextParallelLayout.REFERENCE_IMAGE_TEXT, tensor_parallel=True
    )

    offline_training_forward_overrides = MappingProxyType({"guidance_scale": 3.5})
    pipeline_io_contract = image_output_contract(
        negative_prompt=NegativePromptPolicy.UNSUPPORTED,
        input_image_min_count=1,
        input_image_max_count=1,
    )

    def __init__(self, config: Arguments, accelerator: Accelerator):
        super().__init__(config, accelerator)
        self.pipeline: FluxKontextPipeline
        self.scheduler: FlowMatchEulerDiscreteSDEScheduler

        self._has_warned_multi_image = False

    def load_pipeline(self) -> FluxKontextPipeline:
        if self.config.parallelism_args.effective_context_parallel_size > 1:
            from diffusers import FluxTransformer2DModel

            Flux1Adapter._validate_context_parallel_config(
                FluxTransformer2DModel.load_config(
                    self.model_args.model_name_or_path, subfolder="transformer"
                ),
                self.config.parallelism_args.effective_context_parallel_size,
                self.config.parallelism_args.effective_tensor_parallel_size,
            )
        return self._load_diffusers_pipeline(
            FluxKontextPipeline, self.model_args.model_name_or_path, low_cpu_mem_usage=False
        )

    @classmethod
    def validate_context_parallel_module(
        cls, module: torch.nn.Module, degree: int, tp_size: int = 1
    ) -> None:
        """Reuse the native Flux denoiser contract; input/reference ownership stays local."""
        Flux1Adapter.validate_context_parallel_module(module, degree, tp_size)

    def _validate_context_parallel_inputs(
        self,
        latents: torch.Tensor,
        image_latents: torch.Tensor,
        latent_ids: torch.Tensor,
        prompt_embeds: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
        joint_attention_kwargs: Optional[Dict[str, Any]],
    ) -> None:
        """Validate the combined native sequence before its split and target-only crop."""
        degree, _ = context_parallel_geometry(self.accelerator)
        if degree == 1:
            return
        width = self.pipeline.transformer.config.in_channels
        for name, value in (("latents", latents), ("image_latents", image_latents)):
            if (
                not isinstance(value, torch.Tensor)
                or value.ndim != 3
                or value.shape[0] != 1
                or value.shape[1] == 0
                or value.shape[2] != width
            ):
                raise ValueError(
                    f"Flux1-Kontext CP requires {name} with shape=(1, positive tokens, {width}); "
                    f"received {getattr(value, 'shape', None)}"
                )
        if latents.device != image_latents.device:
            raise ValueError("Flux1-Kontext CP target and reference latents must share a device")
        if not isinstance(latent_ids, torch.Tensor):
            raise ValueError(
                f"Flux1-Kontext CP requires tensor latent_ids; received {type(latent_ids).__name__}"
            )
        combined = torch.cat([latents, image_latents], dim=1)
        # Native Flux splits the combined image stream, independently of text.
        # Neither the target/reference boundary nor each segment needs CP alignment.
        Flux1Adapter._validate_context_parallel_inputs(
            self, combined, prompt_embeds, pooled_prompt_embeds, latent_ids, joint_attention_kwargs
        )
        target_ids, reference_ids = latent_ids.split(
            [latents.shape[1], image_latents.shape[1]], dim=0
        )
        if (
            not torch.isfinite(latent_ids).all()
            or not torch.all(target_ids[:, 0] == 0)
            or not torch.all(reference_ids[:, 0] == 1)
        ):
            raise ValueError(
                "Flux1-Kontext CP requires finite latent_ids with target tag 0 followed by "
                "single-reference tag 1"
            )

    @property
    def default_target_modules(self) -> List[str]:
        """Default Trainable target modules for FLUX.1-Kontext-dev model."""
        return [
            "attn.to_k",
            "attn.to_q",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "ff.net.0.proj",
            "ff_context.net.0.proj",
            "ff.net.2",
            "ff_context.net.2",
        ]

    @classmethod
    def tensor_parallel_plan(cls) -> Dict[str, Any]:
        """Reuse the FLUX.1 plan: Kontext is the same ``FluxTransformer2DModel``.

        ``FluxKontextPipeline`` differs from ``FluxPipeline`` in how the
        reference image is packed into the latent sequence, not in the denoiser:
        both load ``FluxTransformer2DModel``, so the module paths, the fused
        ``proj_out`` of the single-stream stack and the per-head qk-norms are
        identical. Delegating keeps one derivation instead of two copies that
        can drift; see :meth:`Flux1Adapter.tensor_parallel_plan` for canonical
        packed single-stream projections and input-column AdaLN sharding.
        """
        return Flux1Adapter.tensor_parallel_plan()

    @classmethod
    def sequence_parallel_plan(cls) -> Dict[str, Any]:
        """Shard both native stacks while preserving concatenated target/reference order."""
        return Flux1Adapter.sequence_parallel_plan()

    @classmethod
    def compose_context_parallel_sequence_boundaries(
        cls, module: torch.nn.Module
    ) -> tuple[ContextParallelBoundary, ...]:
        """Compose native CP boundaries around the shared continuous SP region."""
        return Flux1Adapter.compose_context_parallel_sequence_boundaries(module)

    # ========================== Tokenizer & Text Encoder ==========================
    @property
    def tokenizer(self) -> Any:
        """Use T5 for longer context length."""
        return self.pipeline.tokenizer_2

    @property
    def text_encoder(self) -> Any:
        """Use T5 text encoder."""
        return self.pipeline.text_encoder_2

    # ======================== Encoding & Decoding ========================

    def encode_prompt(
        self, prompt: Union[str, List[str]], max_sequence_length: int = 512, **kwargs
    ) -> Dict[str, Any]:
        """Encode text prompts using the pipeline's text encoder."""

        execution_device = self.pipeline.text_encoder.device

        prompt_embeds, pooled_prompt_embeds, text_ids = self.pipeline.encode_prompt(
            prompt=prompt,
            device=execution_device,
            max_sequence_length=max_sequence_length,
        )

        prompt_ids = self.pipeline.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(execution_device)

        return {
            "prompt_ids": prompt_ids,
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_prompt_embeds,
        }

    def _standardize_image_input(
        self,
        images: Union[ImageSingle, ImageBatch, MultiImageBatch],
        output_type: Literal["pil", "np", "pt"] = "pil",
    ):
        """Standardize image input to ``output_type``, keeping the first image of each sample."""
        if isinstance(images, Image.Image):
            images = [images]
        elif is_multi_image_batch(images):
            if context_parallel_geometry(self.accelerator)[0] > 1 and any(
                len(batch) != 1 for batch in images
            ):
                raise ValueError("Flux1-Kontext CP requires exactly one reference image per sample")
            if not self._has_warned_multi_image and any(len(batch) > 1 for batch in images):
                self._has_warned_multi_image = True
                logger.warning(
                    "Multiple condition images are not supported for Flux1-Kontext-dev. Only the first image of each batch will be used."
                )
            images = [batch[0] for batch in images]

        images = standardize_image_batch(
            images,
            output_type=output_type,
        )

        return images

    def preprocess_func(self, prompt=None, images=None, **kwargs):
        """Choose automatic edit geometry per record, independent of its cache map batch."""
        if images is None or len(images) < 2 or kwargs.get("condition_image_size") is not None:
            return super().preprocess_func(prompt=prompt, images=images, **kwargs)
        references = self._standardize_image_input(images, output_type="pil")
        if len({image.size for image in references}) == 1:
            return super().preprocess_func(prompt=prompt, images=images, **kwargs)

        result = super().preprocess_func(prompt=prompt, **kwargs)
        rows = [self.encode_image([image]) for image in references]
        for key in rows[0]:
            result[key] = [row[key][0] for row in rows]
        return result

    def encode_image(
        self,
        images: Union[ImageSingle, ImageBatch],
        condition_image_size: Optional[Union[int, Tuple[int, int]]] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode input images into latent representations using the VAE encoder.

        Args:
            images: Single condition image or a batch of condition images.
            condition_image_size: Condition size as an int or ``(height, width)``. ``None``
                selects the preferred Kontext resolution closest to the first image's aspect
                ratio.
            generator: Unused; condition latents take the VAE posterior mode.

        Returns:
            Dictionary containing resized 'condition_images', 'image_latents' and 'image_ids'.
        """
        device = self.pipeline.vae.device
        dtype = self.pipeline.vae.dtype
        images = self._standardize_image_input(
            images,
            output_type="pil",
        )

        if not is_image_batch(images):
            raise ValueError(
                f"Invalid image input type: {type(images)}. Must be a PIL Image, numpy array, torch tensor, or a list of these types."
            )

        batch_size = len(images)
        num_channels_latents = self.pipeline.transformer.config.in_channels // 4

        if condition_image_size is None:
            first_image = images[0]  # Use the first image to determine size
            image_height, image_width = self.pipeline.image_processor.get_default_height_width(
                first_image
            )
            aspect_ratio = image_width / image_height
            # Auto resize to preferred kontext resolution
            _, image_width, image_height = min(
                (abs(aspect_ratio - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS
            )
        elif isinstance(condition_image_size, int):
            image_height, image_width = condition_image_size, condition_image_size
        else:
            image_height, image_width = condition_image_size

        condition_max_area = image_height * image_width

        # resize to integer multiple of vae_scale_factor
        image_height, image_width = adjust_image_dimension(
            image_height,
            image_width,
            condition_max_area,
            self.pipeline.vae_scale_factor,
        )
        images = self.pipeline.image_processor.resize(images, image_height, image_width)
        image_tensors = self.pipeline.image_processor.preprocess(images, image_height, image_width)
        # Prepare `image_latents` and `image_ids`
        image_tensors = image_tensors.to(device=device, dtype=dtype)
        image_latents = encode_flux1_vae_image(
            self,
            image_tensors,
            sample_mode="argmax",
        )
        image_latent_height, image_latent_width = image_latents.shape[2:]
        image_latents = self.pipeline._pack_latents(
            image_latents, batch_size, num_channels_latents, image_latent_height, image_latent_width
        )
        image_ids = self.pipeline._prepare_latent_image_ids(
            batch_size, image_latent_height // 2, image_latent_width // 2, device, dtype
        )
        # image ids are the same as latent ids with the first dimension set to 1 instead of 0
        image_ids[..., 0] = 1

        return {
            "condition_images": [
                img.to(device)
                for img in self.pipeline.image_processor.postprocess(
                    image_tensors, output_type="pt"
                )
            ],  # convert numerical range to [0, 1]
            "image_latents": image_latents,
            "image_ids": image_ids.unsqueeze(0).expand(
                batch_size, *[-1] * (image_ids.ndim)
            ),  # Expand to batch size
        }

    def encode_video(self, videos: Any) -> None:
        """FLUX.1 Kontext does not support video encoding."""
        pass

    def _output_geometry_multiple(self) -> int:
        """Require the VAE grid and 2x2 latent packing used by Diffusers."""
        return self.pipeline.vae_scale_factor * 2

    def _encode_output_images(
        self,
        pixel_values: torch.Tensor,
        condition: Mapping[str, Any],
        generator: Optional[torch.Generator],
    ) -> EncodedImageTensor:
        """Sample target latents and prepend their IDs to cached condition IDs."""
        packed, target_ids = prepare_flux1_output_latents(self, pixel_values, generator)
        condition_ids = self._shared_condition_image_ids(
            condition,
            batch_size=packed.shape[0],
            dtype=packed.dtype,
        )
        return EncodedImageTensor(
            latents=packed,
            forward_context={"latent_ids": torch.cat([target_ids, condition_ids], dim=0)},
            decode_context={},
        )

    def _shared_condition_image_ids(
        self,
        condition: Mapping[str, Any],
        *,
        batch_size: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Resolve cached uniform condition IDs to the shared Diffusers layout."""
        image_ids = condition.get("image_ids")
        if isinstance(image_ids, list):
            if len(image_ids) != batch_size or not all(
                isinstance(item, torch.Tensor) for item in image_ids
            ):
                raise TypeError(
                    "FLUX.1 Kontext output codec expected one tensor image_ids item per "
                    f"sample, received {type(image_ids).__name__} of length {len(image_ids)}"
                )
            image_ids = torch.stack(image_ids, dim=0)
        if not isinstance(image_ids, torch.Tensor):
            raise TypeError(
                "FLUX.1 Kontext output codec requires cached condition['image_ids'] as "
                f"torch.Tensor, received {type(image_ids).__name__}"
            )
        if image_ids.ndim == 2:
            shared = image_ids
        elif image_ids.ndim == 3 and image_ids.shape[0] == batch_size:
            shared = image_ids[0]
            if not torch.equal(image_ids, shared.unsqueeze(0).expand_as(image_ids)):
                raise ValueError(
                    "FLUX.1 Kontext batched condition image_ids must be identical because "
                    "the adapter forward consumes one shared position-id sequence"
                )
        else:
            raise ValueError(
                "FLUX.1 Kontext condition image_ids expected shape (S, 3) or (B, S, 3), "
                f"received {tuple(image_ids.shape)}"
            )
        if shared.shape[-1] != 3:
            raise ValueError(
                "FLUX.1 Kontext condition image_ids expected final dimension 3, "
                f"received {tuple(shared.shape)}"
            )
        return shared.to(device=self.device, dtype=dtype)

    def decode_latents(
        self, latents: torch.Tensor, height, width, output_type="pil"
    ) -> List[Union[Image.Image, torch.Tensor, np.ndarray]]:
        latents = latents.to(dtype=self.pipeline.vae.dtype)
        latents = self.pipeline._unpack_latents(
            latents, height, width, self.pipeline.vae_scale_factor
        )
        latents = (
            latents / self.pipeline.vae.config.scaling_factor
        ) + self.pipeline.vae.config.shift_factor
        image = self.pipeline.vae.decode(latents, return_dict=False)[0]
        image = self.pipeline.image_processor.postprocess(image, output_type=output_type)
        return image

    # ======================== Prepare Latents =============================
    def prepare_latents(
        self,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
    ):
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (self.pipeline.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.pipeline.vae_scale_factor * 2))
        shape = (batch_size, num_channels_latents, height, width)

        latent_ids = self.pipeline._prepare_latent_image_ids(
            batch_size, height // 2, width // 2, device, dtype
        )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            latents = self.pipeline._pack_latents(
                latents, batch_size, num_channels_latents, height, width
            )
        else:
            latents = latents.to(device=device, dtype=dtype)

        return latents, latent_ids

    # ======================== Inference =============================
    @torch.no_grad()
    def inference(
        self,
        # Ordinary inputs
        images: Optional[ImageBatch] = None,
        prompt: Optional[Union[str, List[str]]] = None,
        condition_image_size: Optional[Union[int, Tuple[int, int]]] = None,
        num_inference_steps: int = 50,
        height: int = 1024,
        width: int = 1024,
        guidance_scale: float = 3.5,
        generator: Optional[torch.Generator] = None,
        max_sequence_length: int = 512,
        # Encoded prompt
        prompt_ids: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        pooled_prompt_embeds: Optional[torch.Tensor] = None,
        # Encoded images
        condition_images: Optional[ImageBatch] = None,
        image_latents: Optional[torch.Tensor] = None,
        image_ids: Optional[torch.Tensor] = None,
        # Extra kwargs
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        compute_log_prob: bool = True,
        extra_call_back_kwargs: List[str] = [],
        trajectory_indices: TrajectoryIndicesType = "all",
    ):
        # 1. Setup
        device = self.device
        # 2. Encode prompt if not encoded
        if prompt_embeds is None or pooled_prompt_embeds is None:
            encoded = self.encode_prompt(prompt=prompt, max_sequence_length=max_sequence_length)
            prompt_embeds = encoded["prompt_embeds"]
            pooled_prompt_embeds = encoded["pooled_prompt_embeds"]
            prompt_ids = encoded["prompt_ids"]
        else:
            prompt_embeds = prompt_embeds.to(device)
            pooled_prompt_embeds = pooled_prompt_embeds.to(device)

        # 3. Encode images if not encoded
        if condition_images is None or image_latents is None or image_ids is None:
            encoded_image = self.encode_image(
                images=images,
                condition_image_size=condition_image_size,
                generator=generator,
            )
            condition_images = encoded_image["condition_images"]
            image_latents = encoded_image["image_latents"]
            image_ids = encoded_image["image_ids"]
        else:
            # Convert to pt if needed
            condition_images = self._standardize_image_input(
                condition_images,
                output_type="pt",
            )
            image_latents = image_latents.to(device)
            image_ids = image_ids.to(device)

        if image_ids.dim() == 3:
            # Remove batch dimension if exists
            image_ids = image_ids[0]

        batch_size = len(prompt_embeds)
        dtype = prompt_embeds.dtype

        # 4. Prepare initial latents
        num_channels_latents = self.pipeline.transformer.config.in_channels // 4
        latents, latent_ids = self.prepare_latents(
            batch_size=batch_size,
            num_channels_latents=num_channels_latents,
            height=height,
            width=width,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        latent_ids = torch.cat([latent_ids, image_ids], dim=0)  # Catenate at the sequence dimension

        # 5. Set scheduler timesteps
        timesteps = set_scheduler_timesteps(
            scheduler=self.pipeline.scheduler,
            num_inference_steps=num_inference_steps,
            seq_len=latents.shape[1],
            device=device,
        )

        # 6. Denoising loop
        latent_collector = create_trajectory_collector(trajectory_indices, num_inference_steps)
        latents = self.cast_latents(latents, default_dtype=dtype)
        latent_collector.collect(latents, step_idx=0)
        if compute_log_prob:
            log_prob_collector = create_trajectory_collector(
                trajectory_indices, num_inference_steps
            )
        callback_collector = create_callback_collector(trajectory_indices, num_inference_steps)

        for i, t in enumerate(timesteps):
            current_noise_level = self.scheduler.get_noise_level_for_timestep(t)
            t_next = timesteps[i + 1] if i + 1 < len(timesteps) else torch.tensor(0, device=device)
            return_kwargs = list(
                set(["next_latents", "log_prob", "velocity"] + extra_call_back_kwargs)
            )
            current_compute_log_prob = compute_log_prob and current_noise_level > 0

            output = self.forward(
                t=t,
                t_next=t_next,
                latents=latents,
                image_latents=image_latents,
                latent_ids=latent_ids,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                guidance_scale=guidance_scale,
                compute_log_prob=current_compute_log_prob,
                joint_attention_kwargs=joint_attention_kwargs,
                return_kwargs=return_kwargs,
                noise_level=current_noise_level,
            )

            latents = self.cast_latents(output.next_latents, default_dtype=dtype)
            latent_collector.collect(latents, i + 1)
            if current_compute_log_prob:
                log_prob_collector.collect(output.log_prob, i)

            callback_collector.collect_step(
                step_idx=i,
                output=output,
                keys=extra_call_back_kwargs,
                capturable={"noise_level": current_noise_level},
            )

        # 7. Prepare output images
        generated_images = self.decode_latents(latents, height, width, output_type="pt")

        # 8. Create samples
        extra_call_back_res = callback_collector.get_result()  # (B, len(trajectory_indices), ...)
        callback_index_map = callback_collector.get_index_map()  # (T,) LongTensor
        all_latents = latent_collector.get_result()  # List[torch.Tensor(B, ...)]
        latent_index_map = latent_collector.get_index_map()  # (T+1,) LongTensor
        all_log_probs = log_prob_collector.get_result() if compute_log_prob else None
        log_prob_index_map = log_prob_collector.get_index_map() if compute_log_prob else None
        samples = [
            Flux1KontextSample(
                # Denoising trajectory
                timesteps=timesteps,
                all_latents=(
                    torch.stack([lat[b] for lat in all_latents], dim=0)
                    if all_latents is not None
                    else None
                ),
                log_probs=(
                    torch.stack([lp[b] for lp in all_log_probs], dim=0)
                    if all_log_probs is not None
                    else None
                ),
                latent_index_map=latent_index_map,
                log_prob_index_map=log_prob_index_map,
                # Generated image & metadata
                image=generated_images[b],
                height=height,
                width=width,
                latent_ids=latent_ids,  # Store latent ids (after catenation, no batch dimension)
                # Prompt
                prompt=prompt[b] if isinstance(prompt, list) else prompt,
                prompt_ids=prompt_ids[b],
                prompt_embeds=prompt_embeds[b],
                pooled_prompt_embeds=pooled_prompt_embeds[b],
                # Condition image
                image_latents=image_latents[b] if image_latents is not None else None,
                condition_images=condition_images[b] if condition_images is not None else None,
                # Extra callback results
                extra_kwargs={
                    **{k: v[b] for k, v in extra_call_back_res.items()},
                    "callback_index_map": callback_index_map,
                },
            )
            for b in range(batch_size)
        ]

        self.pipeline.maybe_free_model_hooks()

        return samples

    # =====================================  Forward =====================================

    def forward(
        self,
        t: torch.Tensor,
        latents: torch.Tensor,
        # Condition image
        image_latents: torch.Tensor,
        latent_ids: torch.Tensor,
        # Prompt Info
        prompt_embeds: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
        # Next timestep info
        t_next: Optional[torch.Tensor] = None,
        next_latents: Optional[torch.Tensor] = None,
        # Other
        guidance_scale: float = 3.5,
        noise_level: Optional[float] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        compute_log_prob: bool = True,
        return_kwargs: List[str] = [
            "velocity",
            "next_latents",
            "next_latents_mean",
            "std_dev_t",
            "dt",
            "log_prob",
        ],
    ) -> FlowMatchEulerDiscreteSDESchedulerOutput:
        """Forward pass with given timestep, next timestep, and latents.

        Args:
            t: Current timestep tensor.
            t_next: Next timestep tensor.
            latents: Current latent representations.
            image_latents: Encoded condition image latents.
            prompt_embeds: Text prompt embeddings.
            pooled_prompt_embeds: Pooled text embeddings.
            guidance_scale: Guidance value expanded to the batch and passed to the transformer.
            latent_ids: Combined latent + image position IDs.
            next_latents: Optional target latents for log-prob computation.
            joint_attention_kwargs: Optional kwargs for joint attention.
            compute_log_prob: Whether to compute log probabilities.
            return_kwargs: List of outputs to return.
            noise_level: Current noise level for SDE sampling.

        Returns:
            SDESchedulerOutput containing requested outputs.
        """
        self._validate_context_parallel_inputs(
            latents,
            image_latents,
            latent_ids,
            prompt_embeds,
            pooled_prompt_embeds,
            joint_attention_kwargs,
        )
        # 1. Prepare variables
        device = latents.device
        dtype = latents.dtype
        batch_size = latents.shape[0]
        guidance = torch.as_tensor(guidance_scale, device=device, dtype=dtype)
        guidance = guidance.expand(batch_size)  # Assume List[float] has len `batch_size`
        # Concatenate latents with condition image latents
        latent_model_input = torch.cat([latents, image_latents], dim=1)

        # 2. Transformer forward pass
        velocity = self.transformer(
            hidden_states=latent_model_input,
            timestep=t.expand(batch_size) / 1000,  # Scale timestep to [0, 1]
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=torch.zeros(prompt_embeds.shape[1], 3).to(device=device, dtype=dtype),
            img_ids=latent_ids,
            joint_attention_kwargs=joint_attention_kwargs,
            return_dict=False,
        )[0]

        # Extract only the target latent predictions (exclude condition image part)
        velocity = velocity[:, : latents.shape[1]]

        # 3. Scheduler step
        output = self.scheduler.step(
            velocity=velocity,
            timestep=t,
            latents=latents,
            timestep_next=t_next,
            next_latents=next_latents,
            compute_log_prob=compute_log_prob,
            return_dict=True,
            return_kwargs=return_kwargs,
            noise_level=noise_level,
        )
        return output
