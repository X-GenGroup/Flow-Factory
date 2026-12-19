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

# src/flow_factory/models/wan/wan2_t2v.py
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Tuple, Union

import numpy as np
import torch
from accelerate import Accelerator
from diffusers.pipelines.wan.pipeline_wan import WanPipeline, prompt_clean
from peft import PeftModel
from PIL import Image
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    PrepareModuleInput,
    PrepareModuleOutput,
    RowwiseParallel,
)

from ...contracts import BatchCapability, GeometrySource, NegativePromptPolicy, RateRequirement
from ...hparams import *
from ...samples import T2VSample
from ...scheduler import UniPCMultistepSDEScheduler, UniPCMultistepSDESchedulerOutput
from ...utils.dist import context_parallel_geometry, tensor_parallel_geometry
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
    TapRuntimeContext,
    select_output_tensor,
    unwrap_component_root,
)
from ..compute_precision import ComputePrecisionPolicy, ComputePrecisionRule
from ..multiscale import make_grid_multiscale_surface
from ..output_state import DecodedMediaBatch, EncodedOutputState, OutputStateCodec
from ..parallelism.context import ContextParallelBoundary, ContextParallelCapability
from ..parallelism.plan import ComposedParallelStyle, sequence_parallel_enabled
from ..parallelism.sequence import (
    ColumnParallelRegion,
    SequenceAlignedOutput,
    SequenceBroadcastParameter,
    SequenceParallelRegion,
)
from ..parallelism.tensor import ShardedAcrossHeadRMSNorm, SharedInputColwiseParallel
from ..pipeline_contracts import video_output_contract
from ..sft_dropout import CAPTION_DROPOUT
from ._context_parallel import WanContextParallelLayout, compose_wan_sequence_boundaries
from ._cp_contract import (
    validate_wan_context_parallel_configs,
    wan_context_parallel_components,
    wan_context_parallel_layout,
)
from ._output import (
    WanVideoOutputCodec,
    configured_wan_video_output_geometry,
    normalize_wan_video_latents,
    resample_wan_output_video,
    validate_wan_encoded_output_geometry,
)

logger = setup_logger(__name__)


@dataclass
class WanT2VSample(T2VSample):
    #  Class var
    _shared_fields: ClassVar[frozenset[str]] = frozenset({})


def _resolve_wan_blocks(adapter: Any, sigma: float):
    boundary_ratio = getattr(getattr(adapter.pipeline, "config", None), "boundary_ratio", None)
    if boundary_ratio is None or sigma >= float(boundary_ratio):
        return unwrap_component_root(adapter, "transformer").blocks
    return unwrap_component_root(adapter, "transformer_2").blocks


def _build_wan_video_stream(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
    latent = ctx.state.components["latent"]
    boundary_ratio = getattr(getattr(ctx.adapter.pipeline, "config", None), "boundary_ratio", None)
    comp = (
        "transformer"
        if (boundary_ratio is None or ctx.sigma >= float(boundary_ratio))
        else "transformer_2"
    )
    pt, ph, pw = unwrap_component_root(ctx.adapter, comp).config.patch_size
    spatial_shape = (
        int(latent.shape[2]) // int(pt),
        int(latent.shape[3]) // int(ph),
        int(latent.shape[4]) // int(pw),
    )
    target_len = spatial_shape[0] * spatial_shape[1] * spatial_shape[2]
    if tokens.shape[1] > target_len:
        tokens = tokens[:, :target_len]
    return CapturedTokens(tokens=tokens, valid_mask=None, spatial_shape=spatial_shape)


class Wan2_T2V_Adapter(BaseAdapter):

    backbone_feature_surface = BackboneFeatureSurface(
        stacks={
            "blocks": BlockStackSpec(
                resolve_blocks=_resolve_wan_blocks,
                streams={
                    "video": StreamSpec(
                        spatial_rank=3,
                        select_raw=select_output_tensor(None),
                        build=_build_wan_video_stream,
                    )
                },
            )
        },
        default_stack="blocks",
    )
    multiscale_surface = make_grid_multiscale_surface(
        vae_scale_attr="vae_scale_factor_spatial",
        spatial_multiple=16,
        token_stride=16,
        temporal_stride=4,
        check_transformer_patch_size=True,
    )

    differentiable_decode_fields = ("video",)
    supports_sharded_target_materialization = True
    supports_checkpoint_slice_loading = True
    compute_precision_policies = (
        ComputePrecisionPolicy(
            name="cross_attention_fp32_v1",
            rules=(ComputePrecisionRule(module_pattern="blocks.*.attn2"),),
        ),
    )
    context_parallel_capability = ContextParallelCapability(
        layout=WanContextParallelLayout.DENSE_VIDEO,
        tensor_parallel=True,
        required_precision_policy="cross_attention_fp32_v1",
    )
    sequence_parallel_by_default = True
    context_parallel_component_names = ("transformer", "transformer_2")
    tensor_parallel_head_config = ("transformer", ("num_attention_heads",))
    offline_training_forward_overrides = MappingProxyType(
        {"guidance_scale": 1.0, "guidance_scale_2": 1.0}
    )

    def reference_guidance_kwargs(self, guidance_scale: float) -> Dict[str, object]:
        """Propagate CFG symmetrically across single- and dual-transformer Wan checkpoints."""
        return {"guidance_scale": guidance_scale, "guidance_scale_2": guidance_scale}

    # Wan2.2 trains both transformer and transformer_2 but uses only one per
    # timestep (boundary_ratio), so under DDP the other's trainable params get no
    # gradient in a given step. Ignored under DeepSpeed/FSDP.
    ddp_find_unused_parameters = True
    supports_diffusers_cache = True
    component_load_dtype_defaults = {
        "transformers": torch.bfloat16,
        "text_encoders": torch.bfloat16,
        "vae": torch.float32,
    }
    sft_condition_dropout_policy = CAPTION_DROPOUT
    pipeline_io_contract = video_output_contract(
        negative_prompt=NegativePromptPolicy.OPTIONAL,
        output_fps=RateRequirement.REQUIRED,
        geometry_source=GeometrySource.CONFIGURED,
        batch_capability=BatchCapability.SINGLE_SAMPLE,
    )

    def __init__(self, config: Arguments, accelerator: Accelerator):
        super().__init__(config, accelerator)
        self.pipeline: WanPipeline
        self.scheduler: UniPCMultistepSDEScheduler

    def load_pipeline(self) -> WanPipeline:
        if self.config.parallelism_args.effective_context_parallel_size > 1:
            from diffusers import WanTransformer3DModel

            manifest = WanPipeline.load_config(self.model_args.model_name_or_path)
            configs = {
                name: WanTransformer3DModel.load_config(
                    self.model_args.model_name_or_path, subfolder=name
                )
                for name in wan_context_parallel_components(manifest)
            }
            validate_wan_context_parallel_configs(
                configs,
                manifest,
                self.config.parallelism_args.effective_context_parallel_size,
                self.config.parallelism_args.effective_tensor_parallel_size,
                image_conditioned=False,
            )
        return self._load_diffusers_pipeline(
            WanPipeline,
            self.model_args.model_name_or_path,
        )

    @classmethod
    def validate_context_parallel_module(
        cls, module: torch.nn.Module, degree: int, tp_size: int = 1
    ) -> None:
        """Require the dense, text-only Wan layout verified for ordinary Ulysses."""
        from diffusers import WanTransformer3DModel

        if not isinstance(module, WanTransformer3DModel):
            raise ValueError(
                f"Wan CP requires WanTransformer3DModel, received {type(module).__name__}"
            )
        cls._validate_context_parallel_config(module.config, degree, tp_size)

    @classmethod
    def compose_context_parallel_sequence_boundaries(
        cls, module: torch.nn.Module
    ) -> tuple[ContextParallelBoundary, ...]:
        """Keep native Wan CP split/gather outside the TP/SP sequence region."""
        return compose_wan_sequence_boundaries(module)

    @staticmethod
    def _validate_context_parallel_config(
        config: Dict[str, Any], degree: int, tp_size: int = 1
    ) -> None:
        """Check native metadata before weights, and the realized module before hooks."""
        wan_context_parallel_layout(config, degree, tp_size, image_conditioned=False)

    def _validate_context_parallel_inputs(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        attention_kwargs: Optional[Dict[str, Any]],
    ) -> None:
        """Reject unsupported layouts before entering a prepared denoiser collective."""
        degree, _ = context_parallel_geometry(self.accelerator)
        if degree == 1:
            return
        if attention_kwargs:
            raise ValueError(
                "Wan CP does not support attention_kwargs, special masks or cached prefixes"
            )
        wan_context_parallel_components(
            {
                "expand_timesteps": self.pipeline.config.expand_timesteps,
                "boundary_ratio": self.pipeline.config.boundary_ratio,
                "transformer_2": self.pipeline.transformer_2,
            }
        )
        if (
            latents.ndim != 5
            or latents.shape[0] != 1
            or prompt_embeds.ndim != 3
            or prompt_embeds.shape[0] != 1
        ):
            raise ValueError(
                f"Wan CP requires one dense video and text condition, received {latents.shape}, {prompt_embeds.shape}"
            )
        patches = self.pipeline.transformer.config.patch_size
        shape = latents.shape[2:]
        if any(size % patch for size, patch in zip(shape, patches)):
            raise ValueError(
                f"Wan CP latent dimensions {tuple(shape)} must be divisible by patch_size={patches}"
            )
        tokens = math.prod(size // patch for size, patch in zip(shape, patches))
        tp_size, _ = tensor_parallel_geometry(self.accelerator)
        token_degree = degree
        if tp_size > 1 and sequence_parallel_enabled(
            self, self.config.parallelism_args.sequence_parallel
        ):
            token_degree *= tp_size
        if tokens % token_degree:
            raise ValueError(
                f"Wan CP token count {tokens} must be divisible by the combined CP/SP degree={token_degree}"
            )

    def apply_lora(
        self,
        target_modules: Union[str, List[str]],
        components: Union[str, List[str]] = ["transformer", "transformer_2"],
        **kwargs,
    ) -> Union[PeftModel, Dict[str, PeftModel]]:
        return super().apply_lora(target_modules=target_modules, components=components, **kwargs)

    # ============================ Module Management ============================
    @property
    def default_target_modules(self) -> List[str]:
        """Default LoRA target modules for Wan transformer."""
        return [
            # Self Attention
            "attn1.to_q",
            "attn1.to_k",
            "attn1.to_v",
            "attn1.to_out.0",
            # Cross Attention
            "attn2.to_q",
            "attn2.to_k",
            "attn2.to_v",
            "attn2.to_out.0",
            # Feed Forward Network
            "ffn.net.0.proj",
            "ffn.net.2",
        ]

    @classmethod
    def tensor_parallel_plan(cls) -> Dict[str, Any]:
        """Shard each Wan block's attention and plain GELU feed-forward projections.

        Wan Q/K RMSNorms span ``num_heads * attention_head_dim``. Their weights
        shard with the Q/K projections, and ``ShardedAcrossHeadRMSNorm`` sums the
        global square statistic before normalization. Compatible Q/K pairs share
        that statistic collective through the common applier.

        Each attention and feed-forward is a ``ColumnParallelRegion``. Projections
        reading one stream share its input-gradient reduction. Self-attention reads
        keys from ``hidden_states`` when ``encoder_hidden_states`` is ``None``;
        cross-attention consumes the complete text stream and shards its heads.
        The GELU up/down projections need no packed activation exchange.

        Patch embedding, timestep/text conditioning, bare modulation tables and
        the output projection remain replicated. The SP overlay separately shards
        the residual stream and per-token modulation work and sums their partial
        gradients.

        The mapping applies to each bundled ``WanTransformer3DModel``, including
        both scheduled components of a dual-transformer checkpoint even when a
        component is frozen. ``Wan2_I2V_Adapter`` adds conditional image K/V and
        image-key norm entries for checkpoints that expose the CLIP input stream.
        """
        attention = ColumnParallelRegion(inputs=("hidden_states", "encoder_hidden_states"))
        return {
            "blocks.*.attn1": attention,
            "blocks.*.attn1.to_q": SharedInputColwiseParallel(),
            "blocks.*.attn1.to_k": SharedInputColwiseParallel(),
            "blocks.*.attn1.to_v": SharedInputColwiseParallel(),
            "blocks.*.attn1.to_out.0": RowwiseParallel(),
            "blocks.*.attn1.norm_q": ShardedAcrossHeadRMSNorm(),
            "blocks.*.attn1.norm_k": ShardedAcrossHeadRMSNorm(),
            "blocks.*.attn2": attention,
            "blocks.*.attn2.to_q": SharedInputColwiseParallel(),
            "blocks.*.attn2.to_k": SharedInputColwiseParallel(),
            "blocks.*.attn2.to_v": SharedInputColwiseParallel(),
            "blocks.*.attn2.to_out.0": RowwiseParallel(),
            "blocks.*.attn2.norm_q": ShardedAcrossHeadRMSNorm(),
            "blocks.*.attn2.norm_k": ShardedAcrossHeadRMSNorm(),
            "blocks.*.ffn": ColumnParallelRegion(inputs=("hidden_states",)),
            "blocks.*.ffn.net.0.proj": SharedInputColwiseParallel(),
            "blocks.*.ffn.net.2": RowwiseParallel(),
        }

    @classmethod
    def sequence_parallel_plan(cls) -> Dict[str, Any]:
        """Shard video tokens from the first block through the output projection.

        ``blocks.0`` scatters and ``proj_out`` gathers after narrowing the feature
        dimension. This keeps block and root modulation on token shards. The exact
        first-block entry overrides the wildcard parameter style regardless of
        mapping order.

        Attention and feed-forward regions gather the video stream and
        reduce-scatter its input gradients. Their row-parallel outputs also
        reduce-scatter. Text stays complete across TP, while the attention regions
        retain the CP-local video sequence and rotary tables.

        ``norm2``, ``proj_out`` and the bare block/root ``scale_shift_table``
        parameters sum token-partial gradients. Affine-free ``norm1``, ``norm3``
        and ``norm_out`` require no parameter entry.

        ``SequenceAlignedOutput`` handles both timestep layouts: per-sample
        conditioning sums token-partial output gradients, while per-token
        conditioning is narrowed with the residual stream. This includes the
        expanded timesteps used by Wan2.2-TI2V-5B. Text conditioning receives its
        complete derivative through the cross-attention input region.

        The token count entering SP must divide evenly across ``tp_size``; standard
        scatter guards enforce that condition. Native CP cuts and final gathers
        remain outside the composed TP/SP region.
        """
        # Only video tokens are sharded across TP; text and CP-local rotary
        # tables remain complete across TP peers.
        gather_attention = SequenceParallelRegion(
            gather=("hidden_states",), replicated=("encoder_hidden_states",)
        )
        return {
            "condition_embedder": SequenceAlignedOutput(output_indices=(0, 1), broadcast_ndim=2),
            "": SequenceBroadcastParameter(),
            "blocks.*": SequenceBroadcastParameter(),
            "blocks.0": ComposedParallelStyle(
                SequenceBroadcastParameter(),
                PrepareModuleInput(
                    input_layouts=(Replicate(), None, None, None),
                    desired_input_layouts=(Shard(1), None, None, None),
                    use_local_output=True,
                ),
            ),
            "blocks.*.norm2": SequenceBroadcastParameter(),
            "blocks.*.attn1": gather_attention,
            "blocks.*.attn2": gather_attention,
            "blocks.*.ffn": SequenceParallelRegion(gather=("hidden_states",)),
            "blocks.*.attn1.to_out.0": RowwiseParallel(output_layouts=Shard(1)),
            "blocks.*.attn2.to_out.0": RowwiseParallel(output_layouts=Shard(1)),
            "blocks.*.ffn.net.2": RowwiseParallel(output_layouts=Shard(1)),
            "proj_out": ComposedParallelStyle(
                SequenceBroadcastParameter(),
                PrepareModuleOutput(
                    output_layouts=Shard(1),
                    desired_output_layouts=Replicate(),
                    use_local_output=True,
                ),
            ),
        }

    @property
    def inference_modules(self) -> List[str]:
        """Modules that are required for inference and forward."""
        if self.pipeline.config.boundary_ratio is None or self.pipeline.config.boundary_ratio <= 0:
            return ["transformer", "vae"]

        if self.pipeline.config.boundary_ratio >= 1:
            return ["transformer_2", "vae"]

        return ["transformer", "transformer_2", "vae"]

    # ======================== Component Getters & Setters ========================
    @property
    def transformer_2(self) -> torch.nn.Module:
        return self.get_component("transformer_2")

    @transformer_2.setter
    def transformer_2(self, module: torch.nn.Module):
        self.set_component("transformer_2", module)

    # ======================== Encoding & Decoding ========================
    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]],
        max_sequence_length: int = 226,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self.pipeline.text_encoder.device
        dtype = dtype or self.pipeline.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [prompt_clean(u) for u in prompt]
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.pipeline.text_encoder(
            text_input_ids.to(device), mask.to(device)
        ).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [
                torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
                for u in prompt_embeds
            ],
            dim=0,
        )

        return text_input_ids, prompt_embeds

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        guidance_scale: float = 3.5,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        """Encode prompts, and negative prompts when CFG is enabled, with the T5 encoder.

        Args:
            prompt: Prompt or prompts to encode.
            negative_prompt: Negative prompt or prompts, repeated to the prompt batch size.
                Defaults to ``""``; encoded only when CFG is enabled.
            guidance_scale: Classifier-free guidance scale; CFG is enabled when it exceeds 1.0.
            max_sequence_length: Token budget; prompts are truncated and embeddings
                zero-padded to it.
            device: Target device; defaults to the text encoder's device.
            dtype: Target dtype; defaults to the text encoder's dtype.

        Returns:
            Dict with ``prompt_ids`` and ``prompt_embeds``, plus ``negative_prompt_ids`` and
            ``negative_prompt_embeds`` when CFG is enabled.
        """
        device = device or self.pipeline.text_encoder.device
        dtype = dtype or self.pipeline.text_encoder.dtype
        do_classifier_free_guidance = guidance_scale > 1.0

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        prompt_ids, prompt_embeds = self._get_t5_prompt_embeds(
            prompt=prompt,
            max_sequence_length=max_sequence_length,
            device=device,
            dtype=dtype,
        )

        results = {
            "prompt_ids": prompt_ids,
            "prompt_embeds": prompt_embeds,
        }

        if do_classifier_free_guidance:
            negative_prompt = negative_prompt or ""
            negative_prompt = (
                [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
            )
            negative_prompt = negative_prompt * (
                len(prompt) // len(negative_prompt)
            )  # Expand to match batch size
            assert len(negative_prompt) == len(
                prompt
            ), "The number of negative prompts must match the number of prompts."

            negative_prompt_ids, negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )
            results.update(
                {
                    "negative_prompt_ids": negative_prompt_ids,
                    "negative_prompt_embeds": negative_prompt_embeds,
                }
            )

        return results

    def encode_image(self, images: Union[Image.Image, torch.Tensor, List[torch.Tensor]]):
        """Not needed for Wan text-to-video models."""
        return None

    def encode_video(self, videos: Union[torch.Tensor, List[torch.Tensor]]):
        """Not needed for Wan text-to-video models."""
        return None

    def build_output_state_codec(self) -> OutputStateCodec:
        """Declare the on-the-fly target-video codec without loading components."""
        return WanVideoOutputCodec(self)

    def _configured_video_output_geometry(self) -> Tuple[int, int, int, float]:
        """Return configured Wan geometry after exact latent-grid validation."""
        return configured_wan_video_output_geometry(self)

    @staticmethod
    def _resample_output_video(
        video: np.ndarray,
        *,
        source_fps: Optional[float],
        target_frames: int,
        target_fps: float,
    ) -> np.ndarray:
        """Select deterministic nearest-time frames for configured target cadence."""
        return resample_wan_output_video(
            video,
            source_fps=source_fps,
            target_frames=target_frames,
            target_fps=target_fps,
        )

    def _normalize_output_video_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Apply the exact inverse of the latent de-normalization in ``decode_latents``."""
        return normalize_wan_video_latents(self, latents)

    def _validate_encoded_output_geometry(
        self,
        media_batch: DecodedMediaBatch,
        condition: Mapping[str, Any],
        encoded: EncodedOutputState,
    ) -> None:
        """Require encoded signatures and decode metadata to match train geometry."""
        validate_wan_encoded_output_geometry(self, media_batch, condition, encoded)

    def decode_latents(
        self, latents: torch.Tensor, output_type: Literal["pt", "pil", "np"] = "pil"
    ) -> torch.Tensor:
        """Decode the latents using the VAE decoder."""
        latents = latents.float()
        latents_mean = (
            torch.tensor(self.pipeline.vae.config.latents_mean)
            .view(1, self.pipeline.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.pipeline.vae.config.latents_std).view(
            1, self.pipeline.vae.config.z_dim, 1, 1, 1
        ).to(latents.device, latents.dtype)
        latents = latents / latents_std + latents_mean
        video = self.pipeline.vae.decode(latents, return_dict=False)[0]

        video = self.pipeline.video_processor.postprocess_video(video, output_type=output_type)
        return video

    # ======================== Inference ========================

    @torch.no_grad()
    def inference(
        self,
        # Ordinary args
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        guidance_scale_2: Optional[float] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        # Prompt encoding args
        prompt_ids: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_ids: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        # Other args
        compute_log_prob: bool = False,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        max_sequence_length: int = 512,
        # Extra callback arguments
        extra_call_back_kwargs: List[str] = [],
        trajectory_indices: TrajectoryIndicesType = "all",
    ) -> List[WanT2VSample]:
        # 1. Setup args
        device = self.device
        do_classifier_free_guidance = guidance_scale > 1.0

        if self.pipeline.config.boundary_ratio is not None and guidance_scale_2 is None:
            guidance_scale_2 = guidance_scale
        # Check `num_frames`
        if (num_frames - 1) % self.pipeline.vae_scale_factor_temporal != 0:
            logger.warning(
                f"`num_frames - 1` has to be divisible by {self.pipeline.vae_scale_factor_temporal}. Rounding to the nearest number."
            )
            num_frames = (
                num_frames
                // self.pipeline.vae_scale_factor_temporal
                * self.pipeline.vae_scale_factor_temporal
                + 1
            )
        num_frames = max(num_frames, 1)
        # Check `height` and `width`
        patch_size = (
            self.pipeline.transformer.config.patch_size
            if self.pipeline.transformer is not None
            else self.pipeline.transformer_2.config.patch_size
        )
        h_multiple_of = self.pipeline.vae_scale_factor_spatial * patch_size[1]
        w_multiple_of = self.pipeline.vae_scale_factor_spatial * patch_size[2]
        calc_height = height // h_multiple_of * h_multiple_of
        calc_width = width // w_multiple_of * w_multiple_of
        if height != calc_height or width != calc_width:
            logger.warning(
                f"`height` and `width` must be multiples of ({h_multiple_of}, {w_multiple_of}) for proper patchification. "
                f"Adjusting ({height}, {width}) -> ({calc_height}, {calc_width})."
            )
            height, width = calc_height, calc_width

        # 2. Encode prompt
        if prompt_embeds is None:
            encoded = self.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                guidance_scale=guidance_scale,
                max_sequence_length=max_sequence_length,
                device=device,
            )
            prompt_ids = encoded["prompt_ids"]
            prompt_embeds = encoded["prompt_embeds"]
            negative_prompt_ids = encoded.get("negative_prompt_ids", None)
            negative_prompt_embeds = encoded.get("negative_prompt_embeds", None)
        else:
            prompt_embeds = prompt_embeds.to(device)
            if negative_prompt_embeds is not None:
                negative_prompt_embeds = negative_prompt_embeds.to(device)

        batch_size = prompt_embeds.shape[0]
        transformer_dtype = (
            self.pipeline.transformer.dtype
            if self.pipeline.transformer is not None
            else self.pipeline.transformer_2.dtype
        )
        prompt_embeds = prompt_embeds.to(transformer_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

        # 3. Set scheduler
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 4. Prepare latent variables
        num_channels_latents = (
            self.pipeline.transformer.config.in_channels
            if self.pipeline.transformer is not None
            else self.pipeline.transformer_2.config.in_channels
        )
        latents = self.pipeline.prepare_latents(
            batch_size=batch_size,
            num_channels_latents=num_channels_latents,
            height=height,
            width=width,
            num_frames=num_frames,
            dtype=torch.float32,
            device=device,
            generator=generator,
        )

        # 5. Denoising loop
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self.pipeline._num_timesteps = len(timesteps)

        latent_collector = create_trajectory_collector(trajectory_indices, num_inference_steps)
        latents = self.cast_latents(latents)
        latent_collector.collect(latents, step_idx=0)
        if compute_log_prob:
            log_prob_collector = create_trajectory_collector(
                trajectory_indices, num_inference_steps
            )
        callback_collector = create_callback_collector(trajectory_indices, num_inference_steps)

        for i, t in enumerate(timesteps):
            self.pipeline._current_timestep = t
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
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                guidance_scale=guidance_scale,
                guidance_scale_2=guidance_scale_2,
                attention_kwargs=attention_kwargs,
                compute_log_prob=current_compute_log_prob,
                return_kwargs=return_kwargs,
                noise_level=current_noise_level,
            )

            latents = self.cast_latents(output.next_latents)
            latent_collector.collect(latents, i + 1)
            if current_compute_log_prob:
                log_prob_collector.collect(output.log_prob, i)

            callback_collector.collect_step(
                step_idx=i,
                output=output,
                keys=extra_call_back_kwargs,
                capturable={"noise_level": current_noise_level},
            )

        self.pipeline._current_timestep = None

        # 6. Decode latents to videos
        decoded_videos = self.decode_latents(latents, output_type="pt")

        # 7. Prepare output samples
        extra_call_back_res = callback_collector.get_result()  # (B, len(trajectory_indices), ...)
        callback_index_map = callback_collector.get_index_map()  # (T,) LongTensor
        all_latents = latent_collector.get_result()  # List[torch.Tensor(B, ...)]
        latent_index_map = latent_collector.get_index_map()  # (T+1,) LongTensor
        all_log_probs = log_prob_collector.get_result() if compute_log_prob else None
        log_prob_index_map = log_prob_collector.get_index_map() if compute_log_prob else None
        samples = [
            WanT2VSample(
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
                # Generated video & metadata
                video=decoded_videos[b],
                height=height,
                width=width,
                # Prompt info
                prompt=prompt[b] if isinstance(prompt, list) else prompt,
                prompt_ids=prompt_ids[b],
                prompt_embeds=prompt_embeds[b],
                # Negative prompt info
                negative_prompt=(
                    negative_prompt[b] if isinstance(negative_prompt, list) else negative_prompt
                ),
                negative_prompt_ids=(
                    negative_prompt_ids[b] if negative_prompt_ids is not None else None
                ),
                negative_prompt_embeds=(
                    negative_prompt_embeds[b] if negative_prompt_embeds is not None else None
                ),
                # Extra kwargs
                extra_kwargs={
                    **{k: v[b] for k, v in extra_call_back_res.items()},
                    "callback_index_map": callback_index_map,
                },
            )
            for b in range(batch_size)
        ]

        self.pipeline.maybe_free_model_hooks()

        return samples

    # ======================== Forward (Training) ========================

    def forward(
        self,
        t: torch.Tensor,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        # Optional for CFG
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        guidance_scale: float = 5.0,
        guidance_scale_2: Optional[float] = None,
        # Next timestep info
        t_next: Optional[torch.Tensor] = None,
        next_latents: Optional[torch.Tensor] = None,
        # Other
        noise_level: Optional[float] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        compute_log_prob: bool = True,
        return_kwargs: List[str] = [
            "velocity",
            "next_latents",
            "next_latents_mean",
            "std_dev_t",
            "dt",
            "log_prob",
        ],
        boundary_timestep: Optional[float] = None,
    ) -> UniPCMultistepSDESchedulerOutput:
        """Run one T2V denoising step: transformer forward, optional CFG, and scheduler step.

        Args:
            t: Current timestep; a 1-D tensor uses ``t[0]``, so the batch shares one timestep.
            latents: Current latent representations (B, C, T, H, W).
            prompt_embeds: Text prompt embeddings.
            negative_prompt_embeds: Optional negative prompt embeddings (for CFG).
            guidance_scale: CFG scale for transformer (wan2.1 / wan2.2 high-noise).
            guidance_scale_2: CFG scale for transformer_2 (wan2.2 low-noise); defaults to
                ``guidance_scale``.
            t_next: Next timestep for the scheduler step; reduced like ``t``.
            next_latents: Optional target latents for log-prob computation.
            noise_level: Current noise level for SDE sampling.
            attention_kwargs: Optional kwargs for attention layers.
            compute_log_prob: Whether to compute log probabilities.
            return_kwargs: List of outputs to return.
            boundary_timestep: Timestep threshold for switching transformers (wan2.2);
                defaults to ``boundary_ratio * num_train_timesteps`` when the pipeline sets
                ``boundary_ratio``.

        Returns:
            UniPCMultistepSDESchedulerOutput with the requested fields. The scheduler step is
            skipped when only ``velocity`` is requested, ``compute_log_prob`` is False, and
            ``next_latents`` is None.
        """
        self._validate_context_parallel_inputs(latents, prompt_embeds, attention_kwargs)
        # 1. Prepare variables
        t = t[0] if t.ndim == 1 else t  # A scalar
        if t_next is not None:
            t_next = t_next[0] if t_next.ndim == 1 else t_next

        batch_size = latents.shape[0]
        device = latents.device
        dtype = (
            self.pipeline.transformer.dtype
            if self.pipeline.transformer is not None
            else self.pipeline.transformer_2.dtype
        )

        # Determine boundary timestep
        if boundary_timestep is None and self.pipeline.config.boundary_ratio is not None:
            boundary_timestep = (
                self.pipeline.config.boundary_ratio * self.scheduler.config.num_train_timesteps
            )
        # Determine which transformer to use
        if boundary_timestep is None or t >= boundary_timestep:
            pipeline_transformer = self.pipeline.transformer
            transformer = self.transformer
            current_guidance_scale = guidance_scale
        else:
            pipeline_transformer = self.pipeline.transformer_2
            transformer = self.transformer_2
            current_guidance_scale = (
                guidance_scale_2 if guidance_scale_2 is not None else guidance_scale
            )

        # Auto-detect CFG
        if current_guidance_scale > 1.0 and negative_prompt_embeds is None:
            logger.warning(
                "Passed `guidance_scale` > 1.0, but no `negative_prompt_embeds` provided. "
                "Classifier-free guidance will be disabled."
            )
        do_classifier_free_guidance = (
            negative_prompt_embeds is not None and current_guidance_scale > 1.0
        )

        # 2. Prepare timestep
        mask = torch.ones(latents.shape, dtype=torch.float32, device=device)
        latent_model_input = latents.to(dtype)

        if self.pipeline.config.expand_timesteps:
            temp_ts = (mask[0][0][:, ::2, ::2] * t).flatten()
            timestep = temp_ts.unsqueeze(0).expand(batch_size, -1)
        else:
            timestep = t.expand(batch_size)

        # 3. Transformer forward pass
        with pipeline_transformer.cache_context("cond"):
            velocity = transformer(
                hidden_states=latent_model_input,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                attention_kwargs=attention_kwargs,
                return_dict=False,
            )[0]

        # 4. Apply CFG
        if do_classifier_free_guidance:
            with pipeline_transformer.cache_context("uncond"):
                velocity_uncond = transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states=negative_prompt_embeds,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                )[0]
            velocity = velocity_uncond + current_guidance_scale * (velocity - velocity_uncond)

        if not compute_log_prob and next_latents is None and tuple(return_kwargs) == ("velocity",):
            return UniPCMultistepSDESchedulerOutput(velocity=velocity)

        # 5. Scheduler step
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
