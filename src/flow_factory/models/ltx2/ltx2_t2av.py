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

# src/flow_factory/models/ltx2/ltx2_t2av.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Tuple, Union

import torch
from accelerate import Accelerator
from diffusers.pipelines.ltx2.pipeline_ltx2 import LTX2Pipeline, rescale_noise_cfg
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import ParallelStyle, PrepareModuleOutput, RowwiseParallel

from ...contracts import BatchCapability, GeometrySource, NegativePromptPolicy
from ...hparams import *
from ...samples import (
    ComponentTimes,
    LatentState,
    MultiModalStepOutput,
    NoisedState,
    StackedSampleBatch,
    T2AVSample,
)
from ...scheduler import (
    FlowMatchEulerDiscreteSDEScheduler,
    FlowMatchEulerDiscreteSDESchedulerOutput,
    SchedulerGroup,
    set_scheduler_timesteps,
)
from ...scheduler.flow_match_euler_discrete import calculate_shift
from ...utils.base import filter_kwargs
from ...utils.logger_utils import setup_logger
from ...utils.trajectory_collector import (
    TrajectoryIndicesType,
    create_callback_collector,
    create_trajectory_collector,
)
from ..abc import BaseAdapter
from ..output_state import DecodedMediaBatch, EncodedOutputState
from ..parallelism.context import ContextParallelBoundary, ContextParallelCapability
from ..parallelism.plan import ComposedParallelStyle, ConditionalEntry
from ..parallelism.sequence import (
    ColumnParallelRegion,
    SequenceAlignedOutput,
    SequenceBroadcastParameter,
    SequenceParallelRegion,
)
from ..parallelism.tensor import ShardedAcrossHeadRMSNorm, SharedInputColwiseParallel
from ..pipeline_contracts import audio_video_output_contract
from ..sft_dropout import CAPTION_DROPOUT
from ._common import (
    LTX2_COMPONENT_ORDER,
    attach_ltx2_state_masks,
    build_ltx2_backbone_surface,
    build_ltx2_component_step_output,
    build_ltx2_full_component_schedule,
    build_ltx2_joint_forward_kwargs,
    build_ltx2_legacy_callback_view,
    build_ltx2_multiscale_surface,
    build_ltx2_rollout_log_probs,
    build_ltx2_structured_trajectories,
    build_ltx2_training_component_times,
    combine_modality_log_prob,
    draw_ltx2_forward_process_noise,
    split_ltx2_callback_results,
    validate_ltx2_forward_state_inputs,
)
from ._context_parallel import (
    LTX2ContextParallelLayout,
    compose_ltx_sequence_boundaries,
    configure_ltx_context_parallel,
    install_ltx_context_parallel,
    validate_ltx_context_parallel_config,
    validate_ltx_context_parallel_inputs,
    validate_ltx_context_parallel_module,
)
from ._output import (
    LTX2_OFFLINE_FORWARD_OVERRIDES,
    LTX2AVOutputCodec,
    decode_ltx2_differentiable_state,
    decode_ltx2_output_state,
    reduce_ltx2_flow_matching_objective_values,
    validate_ltx2_encoded_output_geometry,
)

logger = setup_logger(__name__)

# Every attention stack a `LTX2VideoTransformerBlock` owns, in the order its
# forward runs them: video and audio self-attention, video/text and audio/text
# cross-attention, and the audio-to-video / video-to-audio cross-modal pair.
# All six are the same `LTX2Attention` and shard identically.
_ATTENTION_STACKS: Tuple[str, ...] = (
    "attn1",
    "audio_attn1",
    "attn2",
    "audio_attn2",
    "audio_to_video_attn",
    "video_to_audio_attn",
)

#: LTX-2.3's per-head attention gates, by the config flag that adds each one.
_GATED_ATTENTION_GROUPS: Dict[str, str] = {
    "attn1": "ltx2_video_gated_attention",
    "attn2": "ltx2_video_gated_attention",
    "audio_to_video_attn": "ltx2_video_gated_attention",
    "audio_attn1": "ltx2_audio_gated_attention",
    "audio_attn2": "ltx2_audio_gated_attention",
    "video_to_audio_attn": "ltx2_audio_gated_attention",
}

# The block's pre-norms. `norm_elementwise_affine` is False in the LTX-2.0
# config, so these own no parameters; they are named in the sequence-parallel
# plan so a configuration that turns the affine weight on stays correct.
_BLOCK_NORMS: Tuple[str, ...] = (
    "norm1",
    "norm2",
    "norm3",
    "audio_norm1",
    "audio_norm2",
    "audio_norm3",
    "audio_to_video_norm",
    "video_to_audio_norm",
)


class RotaryTableSlice(ParallelStyle):
    """Narrow a rotary module's ``(cos, sin)`` to this rank's attention heads.

    ``LTX2AudioVideoRotaryPosEmbed`` emits one of two layouts. Interleaved
    tables are ``[B, S, inner_dim]`` and multiply the flat projection, so rank
    *r* takes the channel range column parallelism gave it in ``to_q``/``to_k``:
    ``Shard(-1)``. Split tables are ``[B, heads, S, head_dim / 2]``, and
    ``apply_split_rotary_emb`` reshapes the query to whatever head count
    ``cos.shape[1]`` says, so the slice has to be on the head axis,
    ``Shard(-3)``. ``Shard(-1)`` there halves ``head_dim`` instead, and the
    rotation then pairs the wrong channels without raising. Both are local
    narrows with no collective; the negative axes also keep the divisibility
    guard from reading either as a token-axis scatter.

    The layout is read off the module when the plan is applied, because the plan
    is chosen before any config is loaded, and the class default
    (``interleaved``) is not what the published LTX-2 and LTX-2.3 checkpoints
    use (``split``).
    """

    _AXIS_BY_ROPE_TYPE = {"interleaved": -1, "split": -3}

    def _apply(self, module: torch.nn.Module, device_mesh: DeviceMesh) -> torch.nn.Module:
        rope_type = getattr(module, "rope_type", None)
        axis = self._AXIS_BY_ROPE_TYPE.get(rope_type)
        if axis is None:
            raise ValueError(
                f"expected rope_type in {sorted(self._AXIS_BY_ROPE_TYPE)} on "
                f"{type(module).__name__} to place its rotary tables, received {rope_type!r}"
            )
        placement = Shard(axis)
        return PrepareModuleOutput(
            output_layouts=(Replicate(), Replicate()),
            desired_output_layouts=(placement, placement),
            use_local_output=True,
        )._apply(module, device_mesh)


# ================================== Sample Dataclass ==================================


@dataclass
class LTX2Sample(T2AVSample):
    """Output class for LTX2 text-to-audio-video adapter."""

    _shared_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "height",
            "width",
            "num_frames",
            "frame_rate",
            "video_seq_len",
            "latent_index_map",
            "log_prob_index_map",
        }
    )

    # Generation shape (explicit fields, consistent with height/width on BaseSample)
    num_frames: Optional[int] = None
    frame_rate: Optional[float] = None

    # Split point for unified latents: latents[:, :video_seq_len] = video, rest = audio
    video_seq_len: Optional[int] = None

    # Connector outputs (video/audio text embeddings, cached from preprocessing)
    connector_prompt_embeds: Optional[torch.Tensor] = None  # (seq, D_video)
    connector_audio_prompt_embeds: Optional[torch.Tensor] = None  # (seq, D_audio)
    connector_attention_mask: Optional[torch.Tensor] = None  # (seq,)

    # Negative prompt connector outputs (for CFG during training forward)
    negative_connector_prompt_embeds: Optional[torch.Tensor] = None
    negative_connector_audio_prompt_embeds: Optional[torch.Tensor] = None
    negative_connector_attention_mask: Optional[torch.Tensor] = None


# ================================== Adapter ==================================


class LTX2_T2AV_Adapter(BaseAdapter):
    """Adapter for LTX2 text-to-audio-video generation with a joint video+audio policy.

    Video and audio are generated jointly through the transformer's cross-modal
    attention and stepped by two twin SDE schedulers, so each denoising transition
    produces a per-modality log_prob. The element-weighted combination of both
    log_probs is the joint policy log_prob that drives policy gradient training.
    """

    backbone_feature_surface = build_ltx2_backbone_surface()
    multiscale_surface = build_ltx2_multiscale_surface(has_conditioning_mask=False)
    differentiable_decode_fields = ("video", "audio")
    differentiable_decode_modules = ("vae", "audio_vae", "vocoder")

    supports_sharded_target_materialization = True
    supports_checkpoint_slice_loading = True

    context_parallel_capability = ContextParallelCapability(
        layout=LTX2ContextParallelLayout.JOINT_AUDIO_VIDEO, tensor_parallel=True
    )

    @classmethod
    def validate_context_parallel_module(
        cls, module: torch.nn.Module, degree: int, tp_size: int = 1
    ) -> None:
        validate_ltx_context_parallel_module(module, degree, tp_size)

    @classmethod
    def configure_context_parallel_module(cls, module: torch.nn.Module) -> None:
        configure_ltx_context_parallel(module)

    @classmethod
    def install_context_parallel_module(cls, module: torch.nn.Module, config: Any) -> None:
        install_ltx_context_parallel(module, config)

    @classmethod
    def compose_context_parallel_sequence_boundaries(
        cls, module: torch.nn.Module
    ) -> tuple[ContextParallelBoundary, ...]:
        return compose_ltx_sequence_boundaries(module)

    tensor_parallel_head_config = (
        "transformer",
        ("num_attention_heads", "audio_num_attention_heads"),
    )
    component_load_dtype_defaults = {"audio_vae": torch.float32}
    sft_condition_dropout_policy = CAPTION_DROPOUT
    pipeline_io_contract = audio_video_output_contract(
        negative_prompt=NegativePromptPolicy.OPTIONAL,
        geometry_source=GeometrySource.CONFIGURED,
        batch_capability=BatchCapability.UNIFORM,
    )
    offline_training_forward_overrides = LTX2_OFFLINE_FORWARD_OVERRIDES

    supports_diffusers_cache = True
    trajectory_component_order: ClassVar[Tuple[str, ...]] = LTX2_COMPONENT_ORDER

    def __init__(self, config: Arguments, accelerator: Accelerator):
        super().__init__(config, accelerator)
        self.pipeline: LTX2Pipeline
        self.scheduler: FlowMatchEulerDiscreteSDEScheduler
        self.audio_scheduler: FlowMatchEulerDiscreteSDEScheduler

    # ============================== Pipeline Loading ==============================

    def load_pipeline(self) -> LTX2Pipeline:
        if self.config.parallelism_args.effective_context_parallel_size > 1:
            from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformer3DModel

            metadata = LTX2VideoTransformer3DModel.load_config(
                self.model_args.model_name_or_path, subfolder="transformer"
            )
            validate_ltx_context_parallel_config(
                metadata,
                self.config.parallelism_args.effective_context_parallel_size,
                self.config.parallelism_args.effective_tensor_parallel_size,
            )
        return self._load_diffusers_pipeline(
            LTX2Pipeline,
            self.model_args.model_name_or_path,
            low_cpu_mem_usage=False,  # Required for FSDP compatibility
        )

    def build_scheduler_group(self) -> SchedulerGroup:
        """Build the ordered video/audio scheduler group and its audio twin.

        Audio is sampled with the same SDE dynamics as video so that both
        modalities form a single joint policy with one per-step log_prob over
        both. A dedicated instance is still required because
        scheduler.step() mutates internal state (step_index), which would
        conflict if shared with the video scheduler. ``load_scheduler`` rebuilds
        an independent scheduler from the same pipeline scheduler + scheduler
        args used for ``self.scheduler`` (which ``BaseAdapter.__init__`` has
        already installed when it calls this hook).

        Returns:
            Scheduler group whose primary ``"video"`` component is the canonical
            pipeline scheduler.
        """
        self.audio_scheduler = self.load_scheduler()
        return SchedulerGroup(
            {"video": self.scheduler, "audio": self.audio_scheduler},
            primary_name="video",
        )

    # ============================== Module Properties ==============================

    @property
    def default_target_modules(self) -> List[str]:
        """Default LoRA target modules for LTX2 transformer.

        Verified against LTX2VideoTransformerBlock.named_modules():
        28 Linear layers per block (6 attention groups x 4 projections + 2 FFN groups x 2 layers).
        """
        return [
            # Video self-attention
            "attn1.to_q",
            "attn1.to_k",
            "attn1.to_v",
            "attn1.to_out.0",
            # Video cross-attention (text)
            "attn2.to_q",
            "attn2.to_k",
            "attn2.to_v",
            "attn2.to_out.0",
            # Audio self-attention
            "audio_attn1.to_q",
            "audio_attn1.to_k",
            "audio_attn1.to_v",
            "audio_attn1.to_out.0",
            # Audio cross-attention (text)
            "audio_attn2.to_q",
            "audio_attn2.to_k",
            "audio_attn2.to_v",
            "audio_attn2.to_out.0",
            # Cross-modal attention (audio->video, video->audio)
            "audio_to_video_attn.to_q",
            "audio_to_video_attn.to_k",
            "audio_to_video_attn.to_v",
            "audio_to_video_attn.to_out.0",
            "video_to_audio_attn.to_q",
            "video_to_audio_attn.to_k",
            "video_to_audio_attn.to_v",
            "video_to_audio_attn.to_out.0",
            # Video FFN
            "ff.net.0.proj",
            "ff.net.2",
            # Audio FFN
            "audio_ff.net.0.proj",
            "audio_ff.net.2",
        ]

    @classmethod
    def tensor_parallel_plan(cls) -> Dict[str, Any]:
        """Shard all six attention stacks and both feed-forwards with native parameter layouts.

        Q/K/V and optional per-head gate projections column-shard together; attention
        outputs and the two plain GELU feed-forwards use row-parallel reductions.
        Each attention or feed-forward is a ``ColumnParallelRegion`` so projections
        reading the same input share one input-gradient reduction. Self-attention
        reads keys from ``hidden_states`` when ``encoder_hidden_states`` is ``None``.

        The Q/K RMSNorms span ``heads * head_dim``. ``ShardedAcrossHeadRMSNorm``
        shards their weights with the projections and sums the global square statistic.
        Low-precision inputs accumulate in FP32; FP32 and FP64 retain their dtype.
        The shared applier pairs compatible Q/K norms to combine their statistic
        collectives without changing their individual normalization.

        ``RotaryTableSlice`` reads each rotary module's ``rope_type`` at application
        time. Interleaved ``[B, S, inner_dim]`` tables narrow on ``Shard(-1)``;
        split ``[B, heads, S, head_dim / 2]`` tables narrow on ``Shard(-3)``. Both
        are local slices aligned with the projection's heads. Slicing split tables
        on the last axis would change rotation pairs while leaving plausible shapes.

        LTX-2.3's optional ``to_gate_logits`` entries form separate conditional
        groups for video and audio. Every member of a present group must resolve;
        LTX-2.0 checkpoints without those gates omit the entire group.

        The six timestep/cross-modal conditioning heads, bare modulation tables,
        and model entry/exit projections remain replicated. Sequence parallelism
        adds token partitioning and the corresponding partial-gradient reductions.
        ``LTX2_I2AV_Adapter`` delegates to this same mapping because image
        conditioning changes the latent inputs, not the transformer module paths.
        """
        # One style object per path would work too; these are stateless after
        # construction and each `_apply` hooks a different module.
        slice_rotary_tables = RotaryTableSlice()
        attention = ColumnParallelRegion(inputs=("hidden_states", "encoder_hidden_states"))
        feed_forward = ColumnParallelRegion(inputs=("hidden_states",))
        plan: Dict[str, Any] = {
            f"transformer_blocks.*.{stack}{leaf}": style
            for stack in _ATTENTION_STACKS
            for leaf, style in (
                ("", attention),
                (".to_q", SharedInputColwiseParallel()),
                (".to_k", SharedInputColwiseParallel()),
                (".to_v", SharedInputColwiseParallel()),
                (".to_out.0", RowwiseParallel()),
                (".norm_q", ShardedAcrossHeadRMSNorm()),
                (".norm_k", ShardedAcrossHeadRMSNorm()),
            )
        }
        plan.update(
            {
                "transformer_blocks.*.ff": feed_forward,
                "transformer_blocks.*.ff.net.0.proj": SharedInputColwiseParallel(),
                "transformer_blocks.*.ff.net.2": RowwiseParallel(),
                "transformer_blocks.*.audio_ff": feed_forward,
                "transformer_blocks.*.audio_ff.net.0.proj": SharedInputColwiseParallel(),
                "transformer_blocks.*.audio_ff.net.2": RowwiseParallel(),
                "rope": slice_rotary_tables,
                "audio_rope": slice_rotary_tables,
                "cross_attn_rope": slice_rotary_tables,
                "cross_attn_audio_rope": slice_rotary_tables,
            }
        )
        plan.update(
            {
                f"transformer_blocks.*.{stack}.to_gate_logits": ConditionalEntry(
                    SharedInputColwiseParallel(), group
                )
                for stack, group in _GATED_ATTENTION_GROUPS.items()
            }
        )
        return plan

    @classmethod
    def sequence_parallel_plan(cls) -> Dict[str, Any]:
        """Shard both token streams from their input projections through their output projections.

        ``proj_in`` and ``audio_proj_in`` scatter video and audio tokens. Their
        corresponding output projections gather after reducing the feature width,
        before the caller unpacks either stream. Output hooks handle eager and
        checkpointed block calls without depending on their argument convention.

        Every attention and feed-forward gathers its sharded inputs and
        reduce-scatters their gradients; row-parallel outputs return token shards.
        Text cross-attention keeps its text keys replicated across TP. Cross-modal
        attention gathers both video and audio inputs, then reduce-scatters onto
        the query stream's token axis. Rotary tables need no additional SP slice.

        ``SequenceBroadcastParameter`` sums token-partial gradients for both root
        modulation tables, the four generated-stream tables per block, affine block
        norms when present, and output projections. Both token streams must be
        sharded because this block style covers their tables together. The optional
        LTX-2.3 prompt tables modulate replicated text and are explicitly excluded
        from that sum. Parameter-free output norms need no entry.

        ``SequenceAlignedOutput`` handles both timestep layouts. Per-sample
        conditioning broadcasts over tokens and its gradient is summed; flattened
        per-token conditioning is narrowed using the supplied ``batch_size``.
        Both outputs of ``time_embed`` and ``audio_time_embed`` are aligned; each
        cross-modal conditioning head uses only its first output. This includes
        I2AV's per-token first-frame timesteps.

        Each token stream reaching an SP scatter must be divisible by ``tp_size``;
        the shared divisibility guard rejects uneven lengths before gathering.
        With CP, the family bridge retains native CP cuts outside these SP
        boundaries and gathers SP before CP at each output.

        ``use_keyframes_abs_pos_embedding`` is outside this overlay: its full-length
        keyframe mask would meet the sharded video activation. ``LTX2_I2AV_Adapter``
        delegates to this mapping for its supported first-frame conditioning path.
        """

        def timestep_rows(*indices: int) -> SequenceAlignedOutput:
            return SequenceAlignedOutput(
                output_indices=indices, broadcast_ndim=2, batch_size_kwarg="batch_size"
            )

        # A self-attention's `encoder_hidden_states` is None and passes through;
        # a text cross-attention's is the replicated prompt stream.
        gather_queries = SequenceParallelRegion(
            gather=("hidden_states",), replicated=("encoder_hidden_states",)
        )
        gather_feed_forward = SequenceParallelRegion(gather=("hidden_states",))
        gather_both_streams = SequenceParallelRegion(
            gather=("hidden_states", "encoder_hidden_states")
        )
        scatter_tokens = PrepareModuleOutput(
            output_layouts=Replicate(),
            desired_output_layouts=Shard(1),
            use_local_output=True,
        )
        gather_tokens = ComposedParallelStyle(
            SequenceBroadcastParameter(),
            PrepareModuleOutput(
                output_layouts=Shard(1),
                desired_output_layouts=Replicate(),
                use_local_output=True,
            ),
        )
        plan: Dict[str, Any] = {
            # Boundaries.
            "proj_in": scatter_tokens,
            "audio_proj_in": scatter_tokens,
            "proj_out": gather_tokens,
            "audio_proj_out": gather_tokens,
            # Bare modulation tables: two on the root, four on every block.
            "": SequenceBroadcastParameter(),
            "transformer_blocks.*": SequenceBroadcastParameter(
                exclude=("prompt_scale_shift_table", "audio_prompt_scale_shift_table")
            ),
            # Align per-sample or per-token conditioning values.
            "time_embed": timestep_rows(0, 1),
            "audio_time_embed": timestep_rows(0, 1),
            "av_cross_attn_video_scale_shift": timestep_rows(0),
            "av_cross_attn_audio_scale_shift": timestep_rows(0),
            "av_cross_attn_video_a2v_gate": timestep_rows(0),
            "av_cross_attn_audio_v2a_gate": timestep_rows(0),
            # Gathers at each attention and feed-forward entry.
            "transformer_blocks.*.attn1": gather_queries,
            "transformer_blocks.*.audio_attn1": gather_queries,
            "transformer_blocks.*.attn2": gather_queries,
            "transformer_blocks.*.audio_attn2": gather_queries,
            "transformer_blocks.*.audio_to_video_attn": gather_both_streams,
            "transformer_blocks.*.video_to_audio_attn": gather_both_streams,
            "transformer_blocks.*.ff": gather_feed_forward,
            "transformer_blocks.*.audio_ff": gather_feed_forward,
            # Out-projections reduce-scatter onto the axis of the stream they emit.
            "transformer_blocks.*.attn1.to_out.0": RowwiseParallel(output_layouts=Shard(1)),
            "transformer_blocks.*.attn2.to_out.0": RowwiseParallel(output_layouts=Shard(1)),
            "transformer_blocks.*.audio_attn1.to_out.0": RowwiseParallel(output_layouts=Shard(1)),
            "transformer_blocks.*.audio_attn2.to_out.0": RowwiseParallel(output_layouts=Shard(1)),
            "transformer_blocks.*.audio_to_video_attn.to_out.0": RowwiseParallel(
                output_layouts=Shard(1)
            ),
            "transformer_blocks.*.video_to_audio_attn.to_out.0": RowwiseParallel(
                output_layouts=Shard(1)
            ),
            "transformer_blocks.*.ff.net.2": RowwiseParallel(output_layouts=Shard(1)),
            "transformer_blocks.*.audio_ff.net.2": RowwiseParallel(output_layouts=Shard(1)),
        }
        plan.update(
            {f"transformer_blocks.*.{norm}": SequenceBroadcastParameter() for norm in _BLOCK_NORMS}
        )
        return plan

    @property
    def preprocessing_modules(self) -> List[str]:
        """Components needed for offline preprocessing (text encoding + connectors)."""
        return ["text_encoders", "connectors"]

    @property
    def inference_modules(self) -> List[str]:
        """Components needed during inference and training forward."""
        return ["transformer", "vae", "audio_vae", "connectors", "vocoder"]

    # ============================== Output-State Encoding ==============================

    def build_output_state_codec(self) -> LTX2AVOutputCodec:
        """Declare deterministic on-the-fly encoding for paired AV targets."""
        return LTX2AVOutputCodec(self)

    def _validate_encoded_output_geometry(
        self,
        media_batch: DecodedMediaBatch,
        condition: Mapping[str, Any],
        encoded: EncodedOutputState,
    ) -> None:
        """Validate target state geometry against the configured LTX2 clocks."""
        validate_ltx2_encoded_output_geometry(
            self,
            media_batch,
            condition,
            encoded,
            conditioned=False,
        )

    def _decode_output_state(
        self,
        encoded: EncodedOutputState,
        *,
        output_type: Literal["pil", "pt", "np"],
    ) -> Any:
        """Decode both components through the joint AV ``decode_latents``."""
        return decode_ltx2_output_state(self, encoded, output_type=output_type)

    def _reduce_flow_matching_objective_values(
        self,
        values: Mapping[str, torch.Tensor],
        *,
        state: Optional[LatentState] = None,
    ) -> torch.Tensor:
        """Sum official video/audio means without changing online reducers."""
        return reduce_ltx2_flow_matching_objective_values(
            self,
            values,
            state=state,
        )

    # ============================== Input Validation ==============================

    def _check_inputs(
        self,
        height: int,
        width: int,
        num_frames: int,
        prompt: Optional[Union[str, List[str]]] = None,
        connector_prompt_embeds: Optional[torch.Tensor] = None,
        negative_connector_prompt_embeds: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        audio_guidance_scale: Optional[float] = None,
        stg_scale: float = 0.0,
        audio_stg_scale: Optional[float] = None,
        spatio_temporal_guidance_blocks: Optional[List[int]] = None,
    ) -> int:
        """Validate generation parameters and return VAE-compatible num_frames.

        Matches official pipeline check_inputs() validation logic.

        Returns:
            num_frames rounded down to the nearest VAE-temporal-compatible value.
        """
        vae_spatial = self.pipeline.vae_spatial_compression_ratio
        vae_temporal = self.pipeline.vae_temporal_compression_ratio

        if prompt is None and connector_prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `connector_prompt_embeds`. "
                "Cannot leave both undefined."
            )

        do_cfg = guidance_scale > 1.0 or (audio_guidance_scale or guidance_scale) > 1.0
        if (
            do_cfg
            and connector_prompt_embeds is not None
            and negative_connector_prompt_embeds is None
        ):
            raise ValueError(
                "guidance_scale > 1.0 requires negative_connector_prompt_embeds "
                "when using pre-encoded embeddings. Either provide negative "
                "embeddings or set guidance_scale <= 1.0."
            )

        if height % vae_spatial != 0 or width % vae_spatial != 0:
            raise ValueError(
                f"height ({height}) and width ({width}) must be divisible by "
                f"vae_spatial_compression_ratio ({vae_spatial})."
            )
        if (
            (stg_scale > 0.0) or ((audio_stg_scale or 0.0) > 0.0)
        ) and not spatio_temporal_guidance_blocks:
            raise ValueError(
                "Spatio-Temporal Guidance (STG) is enabled (stg_scale > 0) but no "
                "spatio_temporal_guidance_blocks specified. Recommended: [29] for LTX-2."
            )

        if (num_frames - 1) % vae_temporal != 0:
            num_frames = (num_frames - 1) // vae_temporal * vae_temporal + 1
            logger.warning(
                f"num_frames rounded to {num_frames} (must satisfy (num_frames - 1) % {vae_temporal} == 0)."
            )
        return max(num_frames, 1)

    # ============================== Text Encoding ==============================

    def _encode_text(
        self,
        text: List[str],
        max_sequence_length: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> tuple:
        """Tokenize and encode text via Gemma3, returning (input_ids, embeds, mask).

        Inlines the logic from ``LTX2Pipeline._get_gemma_prompt_embeds`` so that
        ``input_ids`` (used as ``prompt_ids`` / ``negative_prompt_ids`` for reward
        grouping) are obtained from the same tokenization pass as the embeddings.
        """
        device = device or self.pipeline.text_encoder.device
        dtype = dtype or self.pipeline.text_encoder.dtype

        tokenizer = self.pipeline.tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        text = [t.strip() for t in text]
        tok_out = tokenizer(
            text,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        input_ids = tok_out.input_ids.to(device)
        attention_mask = tok_out.attention_mask.to(device)

        enc_out = self.pipeline.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = torch.stack(enc_out.hidden_states, dim=-1)
        embeds = hidden.flatten(2, 3).to(dtype=dtype)

        return input_ids, embeds, attention_mask

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        guidance_scale: float = 4.0,
        audio_guidance_scale: Optional[float] = None,
        max_sequence_length: int = 1024,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        """Encode text prompts into connector embeddings for video and audio streams.

        Tokenizes and encodes via Gemma3, then passes through LTX2 connectors to
        produce video/audio text embeddings.  Returns ``prompt_ids`` (and
        ``negative_prompt_ids`` when CFG is enabled) from the same tokenization
        pass -- no redundant tokenizer call.

        Returns:
            Dict with keys: prompt_ids, connector_prompt_embeds,
            connector_audio_prompt_embeds, connector_attention_mask, and their
            negative_* counterparts (including negative_prompt_ids) when CFG is
            enabled.
        """
        prompt = [prompt] if isinstance(prompt, str) else prompt
        device = device or self.pipeline.text_encoder.device
        dtype = dtype or self.pipeline.text_encoder.dtype

        batch_size = len(prompt)
        do_classifier_free_guidance = (
            guidance_scale > 1.0 or (audio_guidance_scale or guidance_scale) > 1.0
        )

        # 1. Encode positive prompt
        prompt_ids, prompt_embeds, prompt_attention_mask = self._encode_text(
            prompt,
            max_sequence_length,
            device,
            dtype,
        )

        # 2. Encode negative prompt if CFG
        if do_classifier_free_guidance:
            negative_prompt = negative_prompt or ""
            negative_prompt = (
                batch_size * [negative_prompt]
                if isinstance(negative_prompt, str)
                else negative_prompt
            )
            if len(negative_prompt) != batch_size:
                raise ValueError(
                    f"negative_prompt batch size {len(negative_prompt)} != "
                    f"prompt batch size {batch_size}"
                )
            negative_prompt_ids, negative_prompt_embeds, negative_prompt_attention_mask = (
                self._encode_text(negative_prompt, max_sequence_length, device, dtype)
            )
            combined_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            combined_mask = torch.cat(
                [negative_prompt_attention_mask, prompt_attention_mask], dim=0
            )
        else:
            negative_prompt_ids = None
            combined_embeds = prompt_embeds
            combined_mask = prompt_attention_mask

        # 3. Connectors: binary mask -> internal additive conversion
        connector_out, connector_audio_out, connector_mask = self.pipeline.connectors(
            combined_embeds,
            combined_mask,
        )

        # 4. Build results, splitting neg/pos if CFG
        if do_classifier_free_guidance:
            neg_conn, pos_conn = connector_out.chunk(2)
            neg_audio_conn, pos_audio_conn = connector_audio_out.chunk(2)
            neg_conn_mask, pos_conn_mask = connector_mask.chunk(2)
            results: Dict[str, Optional[torch.Tensor]] = {
                "prompt_ids": prompt_ids,
                "negative_prompt_ids": negative_prompt_ids,
                "connector_prompt_embeds": pos_conn,
                "connector_audio_prompt_embeds": pos_audio_conn,
                "connector_attention_mask": pos_conn_mask,
                "negative_connector_prompt_embeds": neg_conn,
                "negative_connector_audio_prompt_embeds": neg_audio_conn,
                "negative_connector_attention_mask": neg_conn_mask,
            }
        else:
            results = {
                "prompt_ids": prompt_ids,
                "connector_prompt_embeds": connector_out,
                "connector_audio_prompt_embeds": connector_audio_out,
                "connector_attention_mask": connector_mask,
            }

        return results

    # ============================== Image / Video Encoding ==============================

    def encode_image(self, images, **kwargs):
        """LTX2 T2AV does not use image conditioning."""
        return None

    def encode_video(self, videos, **kwargs):
        """LTX2 T2AV does not use video conditioning."""
        return None

    # ============================== Decoding ==============================

    def _decode_differentiable_state(self, state, *, batch):
        return decode_ltx2_differentiable_state(self, state, batch=batch)

    def reference_guidance_kwargs(self, guidance_scale: float) -> Dict[str, object]:
        """Propagate CFG symmetrically to both video and audio streams."""
        return {"guidance_scale": guidance_scale, "audio_guidance_scale": guidance_scale}

    def decode_latents(
        self,
        video_latents: torch.Tensor,
        audio_latents: Optional[torch.Tensor] = None,
        height: int = 512,
        width: int = 768,
        num_frames: int = 121,
        frame_rate: float = 24.0,
        decode_timestep: float = 0.0,
        decode_noise_scale: Optional[float] = None,
        output_type: str = "pt",
        generator: Optional[torch.Generator] = None,
        **kwargs,
    ):
        """Decode packed latents to video frames and audio waveform.

        Video: unpack -> denormalize -> VAE decode.
        Audio: denormalize -> unpack -> audio_vae decode -> vocoder.
        Note the different operation order for video vs audio.
        """
        device = video_latents.device
        batch_size = video_latents.shape[0]
        vae = self.pipeline.vae
        patch_size = self.pipeline.transformer_spatial_patch_size  # 1
        patch_size_t = self.pipeline.transformer_temporal_patch_size  # 1
        vae_spatial = self.pipeline.vae_spatial_compression_ratio  # 32
        vae_temporal = self.pipeline.vae_temporal_compression_ratio  # 8

        # Video decode
        latent_h = height // vae_spatial
        latent_w = width // vae_spatial
        latent_f = (num_frames - 1) // vae_temporal + 1

        # 1. Unpack: (B, seq, C) -> (B, C, F, H, W)
        vid = self.pipeline._unpack_latents(
            video_latents, latent_f, latent_h, latent_w, patch_size, patch_size_t
        )
        # 2. Denormalize: latents * std / scaling_factor + mean
        vid = self.pipeline._denormalize_latents(
            vid, vae.latents_mean, vae.latents_std, vae.config.scaling_factor
        )
        # 3. Timestep conditioning + decode noise injection
        if not vae.config.timestep_conditioning:
            vae_timestep = None
        else:
            noise = torch.randn_like(vid)
            _dt = (
                [decode_timestep] * batch_size
                if not isinstance(decode_timestep, list)
                else decode_timestep
            )
            _dns = (
                _dt
                if decode_noise_scale is None
                else (
                    [decode_noise_scale] * batch_size
                    if not isinstance(decode_noise_scale, list)
                    else decode_noise_scale
                )
            )
            vae_timestep = torch.tensor(_dt, device=device, dtype=vid.dtype)
            _dns_t = torch.tensor(_dns, device=device, dtype=vid.dtype)[:, None, None, None, None]
            vid = (1 - _dns_t) * vid + _dns_t * noise
        # 4. VAE decode
        vid = vid.to(vae.dtype)
        video = vae.decode(vid, vae_timestep, return_dict=False)[0]
        video = self.pipeline.video_processor.postprocess_video(video, output_type=output_type)

        # Audio decode
        audio = None
        if audio_latents is not None:
            audio_vae = self.pipeline.audio_vae
            mel_compression = self.pipeline.audio_vae_mel_compression_ratio
            temporal_compression = self.pipeline.audio_vae_temporal_compression_ratio
            num_mel_bins = (
                audio_vae.config.mel_bins
                if getattr(self.pipeline, "audio_vae", None) is not None
                else 64
            )
            latent_mel_bins = num_mel_bins // mel_compression

            duration_s = num_frames / frame_rate
            sr = self.pipeline.audio_sampling_rate
            hop = self.pipeline.audio_hop_length
            audio_num_frames = round(duration_s * sr / hop / temporal_compression)

            # 1. Denormalize FIRST, then unpack (order differs from video!)
            aud = self.pipeline._denormalize_audio_latents(
                audio_latents, audio_vae.latents_mean, audio_vae.latents_std
            )
            # 2. Unpack: (B, seq, C) -> (B, C, T, mel_bins)
            aud = self.pipeline._unpack_audio_latents(
                aud, audio_num_frames, num_mel_bins=latent_mel_bins
            )
            # 3. Audio VAE decode -> mel spectrogram
            aud = aud.to(audio_vae.dtype)
            mel = audio_vae.decode(aud, return_dict=False)[0]
            # 4. Vocoder -> waveform
            audio = self.pipeline.vocoder(mel)

        return video, audio

    # ============================== x0 / Velocity Conversion ==============================

    def convert_velocity_to_x0(
        self,
        sample: torch.Tensor,
        velocity: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Convert velocity-space prediction to x0 (clean sample) prediction.

        In flow matching: x_t = (1 - sigma) * x_0 + sigma * noise, velocity v = noise - x_0.
        Therefore: x_0 = x_t - sigma * v.

        Args:
            sample: Current noisy sample x_t.
            velocity: Model velocity prediction v.
            sigma: Current noise level sigma = timestep / 1000, in [0, 1].
        """
        return sample - velocity * sigma

    def convert_x0_to_velocity(
        self,
        sample: torch.Tensor,
        x0: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Convert x0 prediction back to velocity space.

        v = (x_t - x_0) / sigma.

        Args:
            sample: Current noisy sample x_t.
            x0: Clean sample prediction.
            sigma: Current noise level sigma = timestep / 1000, in [0, 1].
        """
        return (sample - x0) / sigma

    # ============================== Forward ==============================

    def forward(
        self,
        t: torch.Tensor,
        t_next: Optional[torch.Tensor] = None,
        latents: Optional[torch.Tensor] = None,
        next_latents: Optional[torch.Tensor] = None,
        # Split point: latents[:, :video_seq_len] = video, latents[:, video_seq_len:] = audio
        video_seq_len: Optional[int] = None,
        # Text embeddings (from connectors)
        connector_prompt_embeds: Optional[torch.Tensor] = None,
        connector_audio_prompt_embeds: Optional[torch.Tensor] = None,
        connector_attention_mask: Optional[torch.Tensor] = None,
        negative_connector_prompt_embeds: Optional[torch.Tensor] = None,
        negative_connector_audio_prompt_embeds: Optional[torch.Tensor] = None,
        negative_connector_attention_mask: Optional[torch.Tensor] = None,
        # Guidance scales (separate video/audio, matching official pipeline)
        guidance_scale: float = 4.0,
        audio_guidance_scale: Optional[float] = None,
        guidance_rescale: float = 0.0,
        audio_guidance_rescale: Optional[float] = None,
        # STG (Spatio-Temporal Guidance)
        stg_scale: float = 0.0,
        audio_stg_scale: Optional[float] = None,
        spatio_temporal_guidance_blocks: Optional[List[int]] = None,
        # Modality Isolation Guidance
        modality_scale: float = 1.0,
        audio_modality_scale: Optional[float] = None,
        # Generation shape (pixel-space, for computing latent dims + RoPE)
        height: int = 512,
        width: int = 768,
        num_frames: int = 121,
        frame_rate: float = 24.0,
        audio_num_frames: Optional[int] = None,
        # Positional coords (cached from inference loop)
        video_coords: Optional[torch.Tensor] = None,
        audio_coords: Optional[torch.Tensor] = None,
        # SDE control
        noise_level: Optional[float] = None,
        compute_log_prob: bool = True,
        return_kwargs: List[str] = ["next_latents", "log_prob", "velocity"],
        # LTX-2.3 compatibility
        use_cross_timestep: bool = False,
        # Offline forward: keep the raw velocity when no x0-space guidance runs
        preserve_raw_model_velocity: bool = False,
        # Component-return mode, owned by ``_forward_state``
        _return_components: bool = False,
        **kwargs,
    ) -> Union[FlowMatchEulerDiscreteSDESchedulerOutput, MultiModalStepOutput]:
        """Single denoising step with unified video+audio latents and x0-space multi-guidance.

        Accepts concatenated latents (B, video_seq + audio_seq, C) on the sequence dim.
        Internally splits into video/audio, runs the joint transformer, applies multi-level
        guidance (CFG + STG + Modality Isolation) in x0-space, then steps the video and audio
        SDE schedulers separately (the audio scheduler is a twin of the video one, so both
        modalities form a single joint policy). The outputs are concatenated back so the
        caller sees a single unified SDESchedulerOutput.

        Guidance pipeline (matching official diffusers pipeline_ltx2.py):
            1. Main transformer forward (CFG: [uncond, cond] batch)
            2. Convert velocity predictions to x0-space
            3. CFG delta in x0-space: (scale - 1) * (x0_cond - x0_uncond)
            4. Optional STG: extra forward with perturbed blocks -> stg_delta
            5. Optional Modality Isolation: extra forward with isolate_modalities=True
               -> modality_delta
            6. Combine: x0_guided = x0_cond + cfg_delta + stg_delta + modality_delta
            7. Guidance rescale in x0-space
            8. Convert back to velocity for scheduler step; with
               ``preserve_raw_model_velocity``, keep the raw prediction when no x0-space
               guidance transform ran

        The default return concatenates both modalities into one legacy
        ``SDESchedulerOutput``. ``_return_components`` is reserved for
        :meth:`_forward_state`, which needs the per-modality latents, statistics
        and log-probs captured before that concatenation.

        Note:
            The unified concatenation relies on video and audio packed latents sharing
            the same channel dimension C. For LTX2 this holds because:
              - Video: vae.latent_channels (128) * patch_t (1) * patch_h (1) * patch_w (1) = 128
              - Audio: audio_vae.latent_channels (8) * latent_mel_bins (16) = 128, with
                latent_mel_bins = mel_bins / mel_compression = 64/4
            This is an implicit model constraint (transformer.in_channels ==
            transformer.audio_in_channels == 128). If a future model variant changes the
            audio VAE config, verify that this equality still holds.
        """
        batch_size = latents.shape[0]
        device = latents.device

        # Normalize timestep to a 1-D (B,) tensor.
        # Inference passes a 0-D scalar; training passes (B,) with potentially
        # distinct values per sample (after K-repeat sampling). A singleton (1,)
        # tensor is also accepted and broadcast to (B,).
        if t.ndim == 0 or (t.ndim == 1 and t.shape[0] == 1):
            t = t.expand(batch_size)
        elif t.ndim != 1 or t.shape[0] != batch_size:
            raise ValueError(
                f"expected `t` to be a scalar, a (1,) tensor, or a 1-D tensor of shape ({batch_size},), "
                f"got shape {tuple(t.shape)}"
            )

        # Compute sigma from timestep: sigma = t / 1000, broadcastable to latent dims
        sigma = (t / 1000).view(-1, 1, 1)  # (B, 1, 1)

        # Default audio guidance to video guidance
        audio_guidance_scale = audio_guidance_scale or guidance_scale
        audio_stg_scale = audio_stg_scale or stg_scale
        audio_modality_scale = audio_modality_scale or modality_scale
        audio_guidance_rescale = audio_guidance_rescale or guidance_rescale

        if (
            guidance_scale > 1.0 or audio_guidance_scale > 1.0
        ) and negative_connector_prompt_embeds is None:
            logger.warning(
                "Passed `guidance_scale` > 1.0, but no `negative_connector_prompt_embeds` provided. "
                "Classifier-free guidance will be disabled."
            )
        do_cfg = (
            guidance_scale > 1.0 or audio_guidance_scale > 1.0
        ) and negative_connector_prompt_embeds is not None
        do_stg = (
            stg_scale > 0.0 or audio_stg_scale > 0.0
        ) and spatio_temporal_guidance_blocks is not None
        do_modality_isolation = modality_scale > 1.0 or audio_modality_scale > 1.0

        # Compute latent dims
        vae_spatial = self.pipeline.vae_spatial_compression_ratio
        vae_temporal = self.pipeline.vae_temporal_compression_ratio
        latent_h = height // vae_spatial
        latent_w = width // vae_spatial
        latent_f = (num_frames - 1) // vae_temporal + 1
        if video_seq_len is None:
            video_seq_len = latent_f * latent_h * latent_w
        if audio_num_frames is None:
            duration_s = num_frames / frame_rate
            sr = self.pipeline.audio_sampling_rate
            hop = self.pipeline.audio_hop_length
            tc = self.pipeline.audio_vae_temporal_compression_ratio
            audio_num_frames = round(duration_s * sr / hop / tc)

        # Split unified latents into video / audio
        validate_ltx_context_parallel_inputs(
            self,
            latents,
            video_seq_len,
            audio_num_frames,
            (latent_f, latent_h, latent_w),
            video_coords=video_coords,
            audio_coords=audio_coords,
        )
        video_latents = latents[:, :video_seq_len]
        audio_latents = latents[:, video_seq_len:]
        if next_latents is not None:
            video_next = next_latents[:, :video_seq_len]
            audio_next = next_latents[:, video_seq_len:]
        else:
            video_next = audio_next = None

        # Prepare RoPE coords if not cached
        if video_coords is None:
            video_coords = self.pipeline.transformer.rope.prepare_video_coords(
                batch_size, latent_f, latent_h, latent_w, device, fps=frame_rate
            )
        if audio_coords is None:
            audio_coords = self.pipeline.transformer.audio_rope.prepare_audio_coords(
                batch_size, audio_num_frames, device
            )

        dtype = self.pipeline.transformer.dtype

        # Common transformer kwargs
        transformer_kwargs = dict(
            # Diffusers CP resolves every declared input before native defaults.
            # None retains the native shared video/audio timestep semantics.
            audio_timestep=None,
            num_frames=latent_f,
            height=latent_h,
            width=latent_w,
            fps=frame_rate,
            audio_num_frames=audio_num_frames,
            use_cross_timestep=use_cross_timestep,
            attention_kwargs=None,
            return_dict=False,
        )

        # 1. Prepare CFG inputs and run main transformer forward
        if do_cfg:
            lat_in = torch.cat([video_latents, video_latents])
            aud_in = torch.cat([audio_latents, audio_latents])
            text_in = torch.cat([negative_connector_prompt_embeds, connector_prompt_embeds])
            audio_text_in = torch.cat(
                [negative_connector_audio_prompt_embeds, connector_audio_prompt_embeds]
            )
            mask_in = torch.cat([negative_connector_attention_mask, connector_attention_mask])
            vid_coords = video_coords.repeat((2,) + (1,) * (video_coords.ndim - 1))
            aud_coords = audio_coords.repeat((2,) + (1,) * (audio_coords.ndim - 1))
            # Duplicate timesteps to match torch.cat([lat, lat]) ordering: [t0..tB-1, t0..tB-1]
            ts = torch.cat([t, t])
        else:
            lat_in = video_latents
            aud_in = audio_latents
            text_in = connector_prompt_embeds
            audio_text_in = connector_audio_prompt_embeds
            mask_in = connector_attention_mask
            vid_coords, aud_coords = video_coords, audio_coords
            ts = t

        with self.pipeline.transformer.cache_context("cond_uncond"):
            video_pred, audio_pred = self.transformer(
                hidden_states=lat_in.to(dtype),
                audio_hidden_states=aud_in.to(dtype),
                encoder_hidden_states=text_in,
                audio_encoder_hidden_states=audio_text_in,
                timestep=ts,
                sigma=ts,  # LTX-2.3 compatibility
                encoder_attention_mask=mask_in,
                audio_encoder_attention_mask=mask_in,
                video_coords=vid_coords,
                audio_coords=aud_coords,
                **transformer_kwargs,
            )
        video_pred = video_pred.float()
        audio_pred = audio_pred.float()
        raw_video_pred = video_pred
        raw_audio_pred = audio_pred
        uses_x0_guidance = (
            do_cfg
            or do_stg
            or do_modality_isolation
            or guidance_rescale > 0
            or audio_guidance_rescale > 0
        )

        # 2. Convert to x0-space and compute guidance deltas
        if do_cfg:
            video_uncond, video_cond = video_pred.chunk(2)
            video_x0 = self.convert_velocity_to_x0(video_latents, video_cond, sigma)
            video_x0_uncond = self.convert_velocity_to_x0(video_latents, video_uncond, sigma)
            video_cfg_delta = (guidance_scale - 1) * (video_x0 - video_x0_uncond)

            audio_uncond, audio_cond = audio_pred.chunk(2)
            audio_x0 = self.convert_velocity_to_x0(audio_latents, audio_cond, sigma)
            audio_x0_uncond = self.convert_velocity_to_x0(audio_latents, audio_uncond, sigma)
            audio_cfg_delta = (audio_guidance_scale - 1) * (audio_x0 - audio_x0_uncond)
        else:
            video_x0 = self.convert_velocity_to_x0(video_latents, video_pred, sigma)
            audio_x0 = self.convert_velocity_to_x0(audio_latents, audio_pred, sigma)
            video_cfg_delta = audio_cfg_delta = 0

        pos_text = connector_prompt_embeds
        pos_audio_text = connector_audio_prompt_embeds
        pos_mask = connector_attention_mask
        pos_ts = t

        # 3. STG: extra transformer forward with perturbed blocks
        video_stg_delta = audio_stg_delta = 0
        if do_stg:
            with self.pipeline.transformer.cache_context("uncond_stg"):
                stg_video, stg_audio = self.transformer(
                    hidden_states=video_latents.to(dtype),
                    audio_hidden_states=audio_latents.to(dtype),
                    encoder_hidden_states=pos_text,
                    audio_encoder_hidden_states=pos_audio_text,
                    timestep=pos_ts,
                    sigma=pos_ts,
                    encoder_attention_mask=pos_mask,
                    audio_encoder_attention_mask=pos_mask,
                    video_coords=video_coords,
                    audio_coords=audio_coords,
                    isolate_modalities=False,
                    spatio_temporal_guidance_blocks=spatio_temporal_guidance_blocks,
                    perturbation_mask=None,
                    **transformer_kwargs,
                )
            stg_video_x0 = self.convert_velocity_to_x0(video_latents, stg_video.float(), sigma)
            stg_audio_x0 = self.convert_velocity_to_x0(audio_latents, stg_audio.float(), sigma)
            video_stg_delta = stg_scale * (video_x0 - stg_video_x0)
            audio_stg_delta = audio_stg_scale * (audio_x0 - stg_audio_x0)

        # 4. Modality Isolation: extra forward with cross-modal attn disabled
        video_modality_delta = audio_modality_delta = 0
        if do_modality_isolation:
            with self.pipeline.transformer.cache_context("uncond_modality"):
                iso_video, iso_audio = self.transformer(
                    hidden_states=video_latents.to(dtype),
                    audio_hidden_states=audio_latents.to(dtype),
                    encoder_hidden_states=pos_text,
                    audio_encoder_hidden_states=pos_audio_text,
                    timestep=pos_ts,
                    sigma=pos_ts,
                    encoder_attention_mask=pos_mask,
                    audio_encoder_attention_mask=pos_mask,
                    video_coords=video_coords,
                    audio_coords=audio_coords,
                    isolate_modalities=True,
                    spatio_temporal_guidance_blocks=None,
                    perturbation_mask=None,
                    **transformer_kwargs,
                )
            iso_video_x0 = self.convert_velocity_to_x0(video_latents, iso_video.float(), sigma)
            iso_audio_x0 = self.convert_velocity_to_x0(audio_latents, iso_audio.float(), sigma)
            video_modality_delta = (modality_scale - 1) * (video_x0 - iso_video_x0)
            audio_modality_delta = (audio_modality_scale - 1) * (audio_x0 - iso_audio_x0)

        # 5. Combine all guidance deltas in x0-space
        video_x0_guided = video_x0 + video_cfg_delta + video_stg_delta + video_modality_delta
        audio_x0_guided = audio_x0 + audio_cfg_delta + audio_stg_delta + audio_modality_delta

        # 6. Guidance rescale in x0-space
        if guidance_rescale > 0:
            video_x0_guided = rescale_noise_cfg(
                video_x0_guided, video_x0, guidance_rescale=guidance_rescale
            )
        if audio_guidance_rescale > 0:
            audio_x0_guided = rescale_noise_cfg(
                audio_x0_guided, audio_x0, guidance_rescale=audio_guidance_rescale
            )

        # 7. Convert back to velocity; with `preserve_raw_model_velocity`, keep the raw
        # prediction when no x0-space guidance transform ran.
        # The algebraic round trip is numerically unstable near sigma=0 and is
        # unnecessary for SFT/offline-DPO's neutral-guidance forward.
        if uses_x0_guidance or not preserve_raw_model_velocity:
            video_pred = self.convert_x0_to_velocity(
                video_latents,
                video_x0_guided,
                sigma,
            )
            audio_pred = self.convert_x0_to_velocity(
                audio_latents,
                audio_x0_guided,
                sigma,
            )
        else:
            video_pred = raw_video_pred
            audio_pred = raw_audio_pred

        velocity_only = (
            not compute_log_prob and next_latents is None and tuple(return_kwargs) == ("velocity",)
        )
        if velocity_only:
            if _return_components:
                return MultiModalStepOutput(
                    velocity=LatentState({"video": video_pred, "audio": audio_pred})
                )
            return FlowMatchEulerDiscreteSDESchedulerOutput(
                velocity=torch.cat([video_pred, audio_pred], dim=1)
            )

        # 8. Video: SDE scheduler step (with log_prob)
        video_output = self.scheduler.step(
            velocity=video_pred,
            timestep=t,
            latents=video_latents,
            timestep_next=t_next,
            next_latents=video_next,
            compute_log_prob=compute_log_prob,
            return_dict=True,
            return_kwargs=return_kwargs,
            noise_level=noise_level,
        )

        # 9. Audio: SDE scheduler step (twin of video, with log_prob)
        audio_output = self.audio_scheduler.step(
            velocity=audio_pred,
            timestep=t,
            latents=audio_latents,
            timestep_next=t_next,
            next_latents=audio_next,
            compute_log_prob=compute_log_prob,
            return_dict=True,
            return_kwargs=return_kwargs,
            noise_level=noise_level,
        )

        # 10. Component view, captured before the legacy concatenation mutates it
        if _return_components:
            return build_ltx2_component_step_output(
                self,
                video_output=video_output,
                audio_output=audio_output,
                video_velocity=video_pred,
                audio_velocity=audio_pred,
                n_video=video_latents[0].numel(),
                n_audio=audio_latents[0].numel(),
                compute_log_prob=compute_log_prob,
            )

        # 11. Concatenate back into unified latents
        if video_output.next_latents is not None and audio_output.next_latents is not None:
            video_output.next_latents = torch.cat(
                [video_output.next_latents, audio_output.next_latents],
                dim=1,
            )
        if (
            video_output.next_latents_mean is not None
            and getattr(audio_output, "next_latents_mean", None) is not None
        ):
            video_output.next_latents_mean = torch.cat(
                [video_output.next_latents_mean, audio_output.next_latents_mean],
                dim=1,
            )
        if video_output.velocity is not None:
            video_output.velocity = torch.cat(
                [video_output.velocity, audio_pred],
                dim=1,
            )

        # 12. Combine per-step log_prob across modalities
        # Joint transition p(v,a|z_t) = p(v|z_t) p(a|z_t); the element-weighted mean
        # reproduces what a single scheduler over the concatenated [video|audio] latent
        # would return, keeping the log_prob scale consistent with a video-only policy.
        if (
            compute_log_prob
            and video_output.log_prob is not None
            and audio_output.log_prob is not None
        ):
            video_output.log_prob = combine_modality_log_prob(
                video_output.log_prob,
                audio_output.log_prob,
                n_video=video_latents[0].numel(),
                n_audio=audio_latents[0].numel(),
            )

        return video_output

    # ============================== Trajectory Hooks ==============================

    def build_training_component_times(
        self,
        primary_timesteps: torch.Tensor,
        *,
        batch: Optional[StackedSampleBatch] = None,
    ) -> ComponentTimes:
        """Mirror one sampled coordinate onto the twin video/audio schedules.

        Args:
            primary_timesteps: Primary scheduler coordinates of shape ``(B,)``.
            batch: Unused; both components share the primary coordinate.

        Returns:
            Video/audio timesteps and sigmas in authoritative component order.
        """
        return build_ltx2_training_component_times(self, primary_timesteps)

    def add_forward_process_noise(
        self,
        clean_state: LatentState,
        times: ComponentTimes,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> NoisedState:
        """Draw video noise then audio noise, then apply both deterministically.

        Args:
            clean_state: Clean latent state in authoritative component order.
            times: Component times including each component's current sigma.
            generator: Optional generator shared by both ordered draws.

        Returns:
            Noised state, target velocity, and the sampled noise.
        """
        return draw_ltx2_forward_process_noise(self, clean_state, times, generator=generator)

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
        """Pack the ordered video/audio state for ``forward`` and unpack components.

        Args:
            batch: Collated batch supplying conditioning and ``video_seq_len``.
            state: Current state in authoritative component order.
            times: Current and next times in authoritative component order.
            next_state: Optional stored next state in authoritative component order.
            compute_log_prob: Whether to compute transition log probabilities.
            return_fields: Scheduler output fields requested from ``forward``.
            noise_level: Scheduler noise-level override.
            forward_kwargs: Model-conditioning arguments resolved by the wrapper.

        Returns:
            Ordered component step output carrying the input active masks.
        """
        validate_ltx2_forward_state_inputs(self, state=state, times=times, next_state=next_state)
        output = self.forward(
            **build_ltx2_joint_forward_kwargs(
                self,
                batch=batch,
                state=state,
                times=times,
                next_state=next_state,
                compute_log_prob=compute_log_prob,
                return_fields=return_fields,
                noise_level=noise_level,
                forward_kwargs=forward_kwargs,
            )
        )
        return attach_ltx2_state_masks(state, output)

    # ============================== Inference ==============================

    @torch.no_grad()
    def inference(
        self,
        # Raw inputs
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        # Generation shape
        height: int = 512,
        width: int = 768,
        num_frames: int = 121,
        frame_rate: float = 24.0,
        # Scheduling
        num_inference_steps: int = 40,
        sigmas: Optional[List[float]] = None,
        # Guidance (separate video/audio)
        guidance_scale: float = 4.0,
        audio_guidance_scale: Optional[float] = None,
        guidance_rescale: float = 0.0,
        audio_guidance_rescale: Optional[float] = None,
        noise_scale: float = 0.0,
        # STG
        stg_scale: float = 0.0,
        audio_stg_scale: Optional[float] = None,
        spatio_temporal_guidance_blocks: Optional[List[int]] = None,
        # Modality Isolation
        modality_scale: float = 1.0,
        audio_modality_scale: Optional[float] = None,
        # LTX-2.3 compat
        use_cross_timestep: bool = False,
        # Generator
        generator: Optional[torch.Generator] = None,
        # Pre-encoded inputs
        prompt_ids: Optional[torch.Tensor] = None,
        connector_prompt_embeds: Optional[torch.Tensor] = None,
        connector_audio_prompt_embeds: Optional[torch.Tensor] = None,
        connector_attention_mask: Optional[torch.Tensor] = None,
        negative_connector_prompt_embeds: Optional[torch.Tensor] = None,
        negative_connector_audio_prompt_embeds: Optional[torch.Tensor] = None,
        negative_connector_attention_mask: Optional[torch.Tensor] = None,
        # Decode options
        decode_timestep: float = 0.0,
        decode_noise_scale: Optional[float] = None,
        max_sequence_length: int = 1024,
        # RL-specific
        compute_log_prob: bool = True,
        trajectory_indices: TrajectoryIndicesType = "all",
        extra_call_back_kwargs: List[str] = [],
        **kwargs,
    ) -> List[LTX2Sample]:
        """Full denoising inference loop for LTX2 text-to-audio-video generation.

        Follows official pipeline __call__ with x0-space multi-guidance:
        CFG + STG (Spatio-Temporal Guidance) + Modality Isolation Guidance.
        """
        device = self.device

        # 0. Validate inputs
        num_frames = self._check_inputs(
            height,
            width,
            num_frames,
            prompt=prompt,
            connector_prompt_embeds=connector_prompt_embeds,
            negative_connector_prompt_embeds=negative_connector_prompt_embeds,
            guidance_scale=guidance_scale,
            audio_guidance_scale=audio_guidance_scale,
            stg_scale=stg_scale,
            audio_stg_scale=audio_stg_scale,
            spatio_temporal_guidance_blocks=spatio_temporal_guidance_blocks,
        )
        if isinstance(prompt, str):
            prompt = [prompt]

        # 1. Encode prompts
        if connector_prompt_embeds is None:
            encoded = self.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                guidance_scale=guidance_scale,
                audio_guidance_scale=audio_guidance_scale,
                max_sequence_length=max_sequence_length,
                device=device,
            )
            prompt_ids = encoded["prompt_ids"]
            connector_prompt_embeds = encoded["connector_prompt_embeds"]
            connector_audio_prompt_embeds = encoded["connector_audio_prompt_embeds"]
            connector_attention_mask = encoded["connector_attention_mask"]
            negative_connector_prompt_embeds = encoded.get("negative_connector_prompt_embeds")
            negative_connector_audio_prompt_embeds = encoded.get(
                "negative_connector_audio_prompt_embeds"
            )
            negative_connector_attention_mask = encoded.get("negative_connector_attention_mask")
        else:
            connector_prompt_embeds = connector_prompt_embeds.to(device)
            connector_audio_prompt_embeds = connector_audio_prompt_embeds.to(device)
            connector_attention_mask = connector_attention_mask.to(device)
            if negative_connector_prompt_embeds is not None:
                negative_connector_prompt_embeds = negative_connector_prompt_embeds.to(device)
                negative_connector_audio_prompt_embeds = negative_connector_audio_prompt_embeds.to(
                    device
                )
                negative_connector_attention_mask = negative_connector_attention_mask.to(device)

        batch_size = connector_prompt_embeds.shape[0]

        # 2. Compute dimensions
        vae_spatial = self.pipeline.vae_spatial_compression_ratio
        vae_temporal = self.pipeline.vae_temporal_compression_ratio
        latent_h = height // vae_spatial
        latent_w = width // vae_spatial
        latent_f = (num_frames - 1) // vae_temporal + 1

        duration_s = num_frames / frame_rate
        sr = self.pipeline.audio_sampling_rate
        hop = self.pipeline.audio_hop_length
        audio_temporal_compression = self.pipeline.audio_vae_temporal_compression_ratio
        audio_num_frames = round(duration_s * sr / hop / audio_temporal_compression)
        num_mel_bins = (
            self.pipeline.audio_vae.config.mel_bins
            if getattr(self.pipeline, "audio_vae", None) is not None
            else 64
        )

        # 3. Prepare latents
        video_latents = self.pipeline.prepare_latents(
            batch_size=batch_size,
            num_channels_latents=self.transformer_config.in_channels,
            height=height,
            width=width,
            num_frames=num_frames,
            noise_scale=noise_scale,
            dtype=torch.float32,
            device=device,
            generator=generator,
        )
        audio_latents = self.pipeline.prepare_audio_latents(
            batch_size=batch_size,
            num_channels_latents=(
                self.pipeline.audio_vae.config.latent_channels
                if getattr(self.pipeline, "audio_vae", None) is not None
                else 8
            ),
            audio_latent_length=audio_num_frames,
            num_mel_bins=num_mel_bins,
            noise_scale=noise_scale,
            dtype=torch.float32,
            device=device,
            generator=generator,
        )

        # 4. Set timesteps
        video_seq_len = latent_f * latent_h * latent_w
        mu = calculate_shift(
            video_seq_len,
            self.scheduler.config.get("base_image_seq_len", 1024),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.95),
            self.scheduler.config.get("max_shift", 2.05),
        )
        timesteps = set_scheduler_timesteps(
            self.scheduler,
            num_inference_steps,
            device=device,
            sigmas=sigmas,
            mu=mu,
        )
        set_scheduler_timesteps(
            self.audio_scheduler,
            num_inference_steps,
            device=device,
            sigmas=sigmas,
            mu=mu,
        )

        # 5. Prepare positional coords
        video_coords = self.pipeline.transformer.rope.prepare_video_coords(
            batch_size,
            latent_f,
            latent_h,
            latent_w,
            device,
            fps=frame_rate,
        )
        audio_coords = self.pipeline.transformer.audio_rope.prepare_audio_coords(
            batch_size,
            audio_num_frames,
            device,
        )

        # 6. Setup trajectory collectors
        video_seq_len = video_latents.shape[1]
        latent_collector = create_trajectory_collector(trajectory_indices, num_inference_steps)
        # Concatenate video + audio into unified latents (B, video_seq + audio_seq, C)
        latents = self.cast_latents(torch.cat([video_latents, audio_latents], dim=1))
        latent_collector.collect(latents, step_idx=0)
        if compute_log_prob:
            log_prob_collector = create_trajectory_collector(
                trajectory_indices, num_inference_steps
            )
            component_log_prob_collectors = {
                name: create_trajectory_collector(trajectory_indices, num_inference_steps)
                for name in LTX2_COMPONENT_ORDER
            }
        callback_collector = create_callback_collector(trajectory_indices, num_inference_steps)

        # 7. Denoising loop
        for i, t in enumerate(timesteps):
            noise_level = self.scheduler.get_noise_level_for_timestep(t)
            t_next = timesteps[i + 1] if i + 1 < len(timesteps) else torch.tensor(0, device=device)
            return_kw = list(set(["next_latents", "log_prob", "velocity"] + extra_call_back_kwargs))
            current_compute_log_prob: bool = compute_log_prob and noise_level > 0

            output = self.forward(
                t=t,
                t_next=t_next,
                latents=latents,
                video_seq_len=video_seq_len,
                connector_prompt_embeds=connector_prompt_embeds,
                connector_audio_prompt_embeds=connector_audio_prompt_embeds,
                connector_attention_mask=connector_attention_mask,
                negative_connector_prompt_embeds=negative_connector_prompt_embeds,
                negative_connector_audio_prompt_embeds=negative_connector_audio_prompt_embeds,
                negative_connector_attention_mask=negative_connector_attention_mask,
                guidance_scale=guidance_scale,
                audio_guidance_scale=audio_guidance_scale,
                guidance_rescale=guidance_rescale,
                audio_guidance_rescale=audio_guidance_rescale,
                stg_scale=stg_scale,
                audio_stg_scale=audio_stg_scale,
                spatio_temporal_guidance_blocks=spatio_temporal_guidance_blocks,
                modality_scale=modality_scale,
                audio_modality_scale=audio_modality_scale,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=frame_rate,
                audio_num_frames=audio_num_frames,
                video_coords=video_coords,
                audio_coords=audio_coords,
                noise_level=noise_level,
                compute_log_prob=current_compute_log_prob,
                return_kwargs=return_kw,
                use_cross_timestep=use_cross_timestep,
                _return_components=True,
            )

            # The component output is authoritative; the concatenated view only
            # advances the loop state and feeds the legacy callback collector.
            legacy_view = build_ltx2_legacy_callback_view(self, output)
            latents = self.cast_latents(legacy_view.next_latents)
            latent_collector.collect(latents, i + 1)
            if current_compute_log_prob:
                log_prob_collector.collect(output.log_prob, i)
                for name in LTX2_COMPONENT_ORDER:
                    component_log_prob_collectors[name].collect(output.component_log_probs[name], i)
            callback_collector.collect_step(
                step_idx=i,
                output=legacy_view,
                keys=extra_call_back_kwargs,
                capturable={"noise_level": noise_level},
            )

        # 8. Split and Decode
        video_latents = latents[:, :video_seq_len]
        audio_latents = latents[:, video_seq_len:]
        video, audio_waveform = self.decode_latents(
            video_latents,
            audio_latents,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            decode_timestep=decode_timestep,
            decode_noise_scale=decode_noise_scale,
            output_type="pt",
            generator=generator,
        )

        # 9. Split the concatenated rollout into authoritative component trajectories
        collected_states = latent_collector.get_result()
        structured_callbacks, legacy_callbacks = split_ltx2_callback_results(
            self, callback_collector.get_result()
        )
        callback_index_map = callback_collector.get_index_map()
        trajectories = (
            build_ltx2_structured_trajectories(
                self,
                states=torch.stack(collected_states, dim=1),
                state_index_map=latent_collector.get_index_map(),
                video_seq_len=video_seq_len,
                schedule=build_ltx2_full_component_schedule(self, timesteps),
                callbacks=structured_callbacks,
                callback_index_map=callback_index_map if structured_callbacks else None,
                **build_ltx2_rollout_log_probs(
                    self,
                    log_prob_collector=log_prob_collector if compute_log_prob else None,
                    component_log_prob_collectors=(
                        component_log_prob_collectors if compute_log_prob else None
                    ),
                    num_transitions=num_inference_steps,
                ),
            )
            if collected_states
            else None
        )

        # 10. Construct samples (per-batch, NO batch dimension)
        prompt_list = prompt if isinstance(prompt, list) else [prompt] * batch_size

        samples = [
            LTX2Sample(
                # Authoritative video/audio trajectory; legacy fields stay unset.
                trajectory=None if trajectories is None else trajectories[b],
                # Generated media
                video=video[b],
                audio=audio_waveform[b] if audio_waveform is not None else None,
                audio_sample_rate=(
                    int(self.pipeline.vocoder.config.output_sampling_rate)
                    if audio_waveform is not None
                    else None
                ),
                # Metadata
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=frame_rate,
                video_seq_len=video_seq_len,
                # Prompt
                prompt=prompt_list[b],
                prompt_ids=prompt_ids[b] if prompt_ids is not None else None,
                # Connector embeddings (for training forward)
                connector_prompt_embeds=connector_prompt_embeds[b],
                connector_audio_prompt_embeds=connector_audio_prompt_embeds[b],
                connector_attention_mask=connector_attention_mask[b],
                negative_connector_prompt_embeds=(
                    negative_connector_prompt_embeds[b]
                    if negative_connector_prompt_embeds is not None
                    else None
                ),
                negative_connector_audio_prompt_embeds=(
                    negative_connector_audio_prompt_embeds[b]
                    if negative_connector_audio_prompt_embeds is not None
                    else None
                ),
                negative_connector_attention_mask=(
                    negative_connector_attention_mask[b]
                    if negative_connector_attention_mask is not None
                    else None
                ),
                extra_kwargs={
                    **{k: v[b] for k, v in legacy_callbacks.items()},
                    **({"callback_index_map": callback_index_map} if legacy_callbacks else {}),
                    "duration_s": duration_s,
                },
            )
            for b in range(batch_size)
        ]

        self.pipeline.maybe_free_model_hooks()
        return samples
