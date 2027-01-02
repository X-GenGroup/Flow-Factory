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

"""Text-conditioned MAGI-2 audio-video training and rollout."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import RowwiseParallel

from ...contracts import BatchCapability, GeometrySource, NegativePromptPolicy
from ...loading.expert_shards import ExpertShard
from ...samples import ComponentTimes, LatentState, MultiModalStepOutput, NoisedState, T2AVSample
from ...scheduler import MiniMaxH3SDEScheduler, SchedulerGroup, load_scheduler
from ...utils.media import signed_unit_to_unit_pixels
from ..abc import BaseAdapter
from ..backbone_features import (
    BackboneFeatureSurface,
    BlockStackSpec,
    CapturedTokens,
    StreamSpec,
    TapRuntimeContext,
    attr_blocks_resolver,
)
from ..multiscale import make_grid_multiscale_surface
from ..parallelism.context import ContextParallelCapability
from ..parallelism.expert import ExpertParallel
from ..parallelism.sequence import SequenceBroadcastParameter
from ..pipeline_contracts import audio_video_output_contract
from ..runtime import PseudoPipelineRuntime
from ..sft_dropout import CAPTION_DROPOUT
from .checkpoint import load_transformer
from .media import SAMPLE_RATE, Geometry, MagiOutputCodec, load_media
from .moe import MultiHeadExperts
from .parallel import MagiLayout, RoutedSequenceParallel
from .trajectory import AUDIO_SHIFT, ORDER, VIDEO_SHIFT, denoise, step, training_times


@dataclass
class MagiSample(T2AVSample):
    """Retain the time axis used for rotary encoding even if evaluation uses a different FPS."""

    _shared_fields: ClassVar[frozenset[str]] = frozenset({"frame_rate", "num_frames"})
    frame_rate: float | None = None
    num_frames: int | None = None


def _check_guidance(guidance_scale: float, negative_prompt: Any = None) -> None:
    negative = negative_prompt if isinstance(negative_prompt, (list, tuple)) else [negative_prompt]
    if guidance_scale != 1.0 or any(text not in (None, "") for text in negative):
        raise ValueError("MAGI-2 requires guidance_scale=1.0 and no negative prompt")


def _initial_state(geometry: Geometry, generator, device: torch.device) -> LatentState:
    """Derive independent native host noise streams from one request seed."""
    if isinstance(generator, list):
        if len(generator) != 1:
            raise ValueError("MAGI-2 expects one generator per replica")
        generator = generator[0]
    seed = (
        generator.initial_seed()
        if generator is not None
        else int(torch.empty((), dtype=torch.int64).random_())
    )
    components = {}
    for name, shape in geometry.latent_shapes.items():
        digest = hashlib.sha256(f"{seed}:base_{name}".encode()).digest()
        stream = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (1 << 63))
        components[name] = torch.randn(shape, generator=stream, dtype=torch.float32).to(device)
    return LatentState(components)


def _stream(name: str) -> StreamSpec:
    """Recover semantic streams from [video + audio + text, mHC streams, hidden]."""

    def build(tokens: torch.Tensor, ctx: TapRuntimeContext) -> CapturedTokens:
        grid = tuple(ctx.state.components["video"].shape[2:])
        video = math.prod(grid)
        end = video + ctx.state.components["audio"].size(1)
        if name == "video":
            return CapturedTokens(tokens[:, :video], spatial_shape=grid)
        if name == "audio":
            return CapturedTokens(tokens[:, video:end])
        text = ctx.batch["prompt_embeds"]
        length = text[0].shape[0]
        return CapturedTokens(tokens[:, end : end + length])

    return StreamSpec(
        spatial_rank=3 if name == "video" else 0,
        select_raw=lambda output: output.flatten(1).unsqueeze(0),
        build=build,
        sharded_meshes=("cp",),
        channel_dim_resolver=lambda adapter, block: block.mhc_attn.proj.in_features,
    )


class Magi2Adapter(BaseAdapter):
    """One text-conditioned AV sample per data replica, with optional expert parallelism."""

    supports_expert_parallel = True
    supports_sharded_target_materialization = True
    supports_checkpoint_slice_loading = True
    backbone_feature_surface = BackboneFeatureSurface(
        stacks={
            "blocks": BlockStackSpec(
                resolve_blocks=attr_blocks_resolver("transformer", "block.layers"),
                streams={name: _stream(name) for name in ("video", "audio", "text")},
            )
        },
        max_forward_batch_size=1,
    )
    trajectory_component_order = ORDER
    multiscale_surface = replace(
        make_grid_multiscale_surface(component_name="video"),
        non_spatial_components=("audio",),
        supports_independent_non_spatial_clock=True,
    )
    pipeline_io_contract = audio_video_output_contract(
        negative_prompt=NegativePromptPolicy.UNSUPPORTED,
        geometry_source=GeometrySource.CONFIGURED,
        batch_capability=BatchCapability.SINGLE_SAMPLE,
    )
    sft_condition_dropout_policy = CAPTION_DROPOUT
    preprocess_cache_version = "magi2-qwen35-5.17.0-v1"
    preprocessing_modules = ["text_encoder"]
    inference_modules = ["transformer", "vae", "audio_vae"]
    differentiable_decode_fields = ("video", "audio")
    differentiable_decode_modules = ("vae", "audio_vae")
    default_target_modules = ["linear_qkv", "linear_proj", "split_linear", "merge_linear"]

    context_parallel_capability = ContextParallelCapability(
        layout=MagiLayout.PACKED, tensor_parallel=True
    )

    @classmethod
    def tensor_parallel_plan(cls):
        # Row shards leave the checkpoint's packed modality, GQA and expert order intact.
        return {
            f"block.layers.*.{name}": RowwiseParallel(input_layouts=Replicate())
            for name in (
                "attention.linear_qkv",
                "attention.linear_proj",
                "mlp.split_linear",
                "mlp.merge_linear",
            )
        }

    @classmethod
    def sequence_parallel_plan(cls):
        return {
            "block.layers.*.mlp.split_linear": RowwiseParallel(
                input_layouts=Replicate(), output_layouts=Shard(0)
            ),
            "block.layers.*.mlp.moe_mlp": RoutedSequenceParallel(),
            "block.layers.*.mlp.moe_mlp.router": SequenceBroadcastParameter(),
        }

    @classmethod
    def validate_context_parallel_module(cls, module, degree, tp_size=1):
        from .transformer import MagiTransformer

        if not isinstance(module, MagiTransformer) or module.arch.num_heads_kv % degree:
            raise ValueError(f"MAGI-2 requires key/value heads divisible by cp_size={degree}")

    @classmethod
    def install_context_parallel_module(cls, module, config):
        module._resolve_parallel_config(config)
        module.context_mesh = config.mesh["ulysses"]

    @classmethod
    def compose_context_parallel_sequence_boundaries(cls, module):
        # CP is split explicitly at the transformer input. The SP hooks live strictly
        # inside each MLP, so no input/output callback needs reordering.
        if module.context_mesh is None:
            raise ValueError("MAGI-2 requires a configured CP mesh before SP composition")
        return ()

    def _trained_component_uniform_dtype(self) -> torch.dtype | None:
        # FSDP1 flattens frozen projections and LoRA parameters together.
        # Local expert buffers retain the native dtype outside that flat parameter.
        if self._is_fsdp() and not self._is_fsdp2():
            return torch.float32
        return super()._trained_component_uniform_dtype()

    def _validate_plan(self) -> None:
        args, plan = self.model_args, self.config.parallelism_args
        if args.target_components != ["transformer"]:
            raise ValueError("MAGI-2 requires model.target_components=[transformer]")
        if plan.ep_size > 1 and plan.materializes_targets_sharded:
            raise ValueError(
                "MAGI-2 native expert slicing requires replicated target materialization"
            )
        backend = getattr(self.accelerator, "distributed_type", None)
        state = getattr(self.accelerator, "state", None)
        plugin = getattr(state, "fsdp_plugin", None)
        fsdp2 = backend == "FSDP" and getattr(plugin, "fsdp_version", 1) == 2
        if (
            plan.effective_tensor_parallel_size > 1 or plan.effective_context_parallel_size > 1
        ) and not fsdp2:
            raise ValueError("MAGI-2 TP and CP require FSDP2")
        if plan.ep_size > 1:
            if backend == "FSDP" and not fsdp2:
                if plugin is None:
                    raise ValueError("MAGI-2 EP requires an active FSDP plugin")
                if plugin.cpu_ram_efficient_loading or not plugin.use_orig_params:
                    raise ValueError(
                        "MAGI-2 EP under FSDP1 requires cpu_ram_efficient_loading=false and use_orig_params=true"
                    )
            if backend == "DEEPSPEED":
                zero = getattr(getattr(state, "deepspeed_plugin", None), "zero_stage", None)
                if zero not in (1, 2):
                    raise ValueError(
                        f"MAGI-2 EP requires DeepSpeed ZeRO stage 1 or 2, got {zero!r}"
                    )
            if args.resume_type == "full":
                raise ValueError("MAGI-2 EP requires a native base or a training-state checkpoint")
            if args.finetune_type == "full":
                if backend not in ("MULTI_GPU", "FSDP", "DEEPSPEED"):
                    raise ValueError("Trainable experts require DDP, FSDP or ZeRO-1/2")
                if backend == "DEEPSPEED":
                    config = getattr(state.deepspeed_plugin, "deepspeed_config", {})
                    settings = config.get("zero_optimization", {})
                    if any(
                        settings.get(k) is False for k in ("reduce_scatter", "contiguous_gradients")
                    ):
                        raise ValueError(
                            "ZeRO experts require reduce_scatter and contiguous_gradients"
                        )
                logging = self.config.log_args
                if not fsdp2 and (logging.save_freq or args.resume_type == "state"):
                    raise ValueError(
                        "Training-state checkpoints with trainable experts require FSDP2"
                    )
                if backend == "FSDP" and not fsdp2:
                    strategy = getattr(plugin.sharding_strategy, "name", None)
                    if strategy not in ("FULL_SHARD", "SHARD_GRAD_OP") or plugin.ignored_modules:
                        raise ValueError(
                            "FSDP1 expert training requires FULL_SHARD or SHARD_GRAD_OP without other ignored modules"
                        )
                if (
                    plan.ep_size != self.accelerator.num_processes
                    or (plan.dp_replicate_size or 1) != 1
                ):
                    raise ValueError(
                        "Trainable experts require a single world-wide EP group without DP replication"
                    )
                if fsdp2 and plugin.cpu_ram_efficient_loading:
                    raise ValueError("Trainable experts require cpu_ram_efficient_loading=false")
                if args.trainable_parameters_dtype != torch.float32:
                    raise ValueError("Trainable MAGI-2 experts require FP32 master parameters")
                if args.target_modules != "all":
                    raise ValueError("Trainable experts require target_modules=all")
                if isinstance(getattr(plugin, "ignored_modules", None), str):
                    raise ValueError("Trainable experts cannot combine with ignored_modules regex")
                if logging.save_freq and logging.save_model_only:
                    raise ValueError("Trainable experts require save_model_only=false")
                if (logging.save_freq or args.resume_type == "state") and getattr(
                    plugin.state_dict_type, "name", None
                ) != "SHARDED_STATE_DICT":
                    raise ValueError(
                        "Trainable experts require SHARDED_STATE_DICT for training state"
                    )
        if args.component_load_dtypes is not None or args.frozen_parameters_dtype is not None:
            raise ValueError(
                "MAGI-2 uses mixed FP32/BF16 checkpoint tensors. Leave component_load_dtypes and frozen_parameters_dtype unset."
            )
        if args.finetune_type == "lora":
            targets = args.target_modules
            if targets == "all" or (
                isinstance(targets, list) and any(t.endswith("router") for t in targets)
            ):
                raise ValueError(
                    "MAGI-2 uses packed router weights directly. Select default LoRA targets or explicit projections."
                )
        for split in (self.training_args, self.eval_args):
            if split is self.eval_args and not split.eval_freq:
                continue
            if split.per_device_batch_size != 1:
                raise ValueError(
                    "MAGI-2 requires per_device_batch_size=1 for variable-length prompt features"
                )
            Geometry.from_args(split)
            _check_guidance(split.guidance_scale)

    def load_pipeline(self) -> SimpleNamespace:
        self._validate_plan()
        plan = self.config.parallelism_args
        ep = ExpertParallel(plan.ep_size, plan.ep_backend)
        root = Path(self.model_args.model_name_or_path).expanduser()
        if not (root / "base/config.json").is_file():
            raise FileNotFoundError(
                f"MAGI-2 needs a local component root containing base/config.json, received {root}"
            )
        if plan.materializes_targets_sharded:
            # A single unpartitioned layer holds 24 GiB of routed weights in
            # BF16. Share the default stream's allocator pool and avoid keeping
            # the next layer's all-gather live during backward.
            self.fsdp2_use_default_stream_unshard = True
            self.fsdp2_disable_backward_prefetch = True
        transformer = load_transformer(
            root / "base", ep, checkpoint_backed=bool(self._checkpoint_backed_request())
        )
        if ep.size > 1 and self.model_args.finetune_type == "full":
            mesh = None
            if self._is_fsdp2():
                # Align the expert axis with the dense optimizer mesh.
                parallel = self.accelerator.parallelism_config
                names = tuple(parallel.fsdp_dim_names) + (("tp",) if parallel.tp_enabled else ())
                mesh = self.accelerator.torch_device_mesh[names]
                if mesh.mesh.flatten().tolist() != list(range(ep.size)):
                    raise ValueError("Trainable experts require contiguous EP rank order")
            sequence_degree = plan.effective_tensor_parallel_size if plan.sequence_parallel else 1
            plugin = getattr(self.accelerator.state, "fsdp_plugin", None)
            checkpoint_experts = bool(getattr(plugin, "activation_checkpointing", False))
            for module in transformer.modules():
                if isinstance(module, ExpertShard):
                    if mesh is None:
                        module.make_local_trainable(ep.size)
                    else:
                        module.make_trainable(mesh, sequence_degree=sequence_degree)
                elif isinstance(module, MultiHeadExperts):
                    module.checkpoint_experts = checkpoint_experts
            if self._is_deepspeed():
                from ...loading.deepspeed_experts import DeepSpeedExpertBanks

                for bank in [m for m in transformer.modules() if isinstance(m, MultiHeadExperts)]:
                    bank.shards = DeepSpeedExpertBanks(bank.shards, ep.size)
        media = load_media(root)
        if self.model_args.resume_type == "full" and self.model_args.finetune_type == "full":
            # BaseAdapter restores into the live model before applying trainable dtypes.
            self._cast_module_mixed_precision(
                "transformer", transformer, self.model_args.trainable_parameters_dtype, None
            )
        return SimpleNamespace(transformer=transformer, **media)

    def _save_full_model(self, model, save_directory, **kwargs):
        """Prevent a dense export containing the per-head optimizer layout."""
        if self.config.parallelism_args.ep_size > 1:
            raise ValueError("Save MAGI-2 EP training state with save_model_only=false")
        return super()._save_full_model(model, save_directory, **kwargs)

    def build_component_runtime(self) -> PseudoPipelineRuntime:
        pipeline = self.load_pipeline()
        runtime = PseudoPipelineRuntime(pipeline, components=vars(pipeline))
        pipeline.vae_scale_factor = 16
        return runtime

    def _scheduler(self, shift: float):
        # This existing solver implements the same shifted uniform N+1 grid
        # and accepts exact sigma boundaries for stochastic replay.
        return load_scheduler(MiniMaxH3SDEScheduler(shift=shift), self.config.scheduler_args)

    def load_scheduler(self):
        return self._scheduler(VIDEO_SHIFT)

    def build_scheduler_group(self) -> SchedulerGroup:
        group = SchedulerGroup(
            {"video": self.scheduler, "audio": self._scheduler(AUDIO_SHIFT)}, primary_name="video"
        )
        for scheduler in group.values():
            scheduler.set_timesteps(self.training_args.num_inference_steps, device="cpu")
        return group

    def build_output_state_codec(self) -> MagiOutputCodec:
        return MagiOutputCodec(self)

    def _validate_encoded_output_geometry(self, media_batch, condition, encoded) -> None:
        grid = Geometry.from_args(self.training_args)
        shapes = {n: tuple(v.shape) for n, v in encoded.clean_state.components.items()}
        if encoded.geometry_signatures != (grid.signature,) or shapes != grid.latent_shapes:
            raise ValueError(
                f"Expected MAGI-2 grid {grid.latent_shapes} and {grid.signature}, received {shapes} and {encoded.geometry_signatures}"
            )

    def _decode_output_state(self, encoded, *, output_type):
        return self.decode_latents(
            encoded.clean_state, output_type=output_type, **encoded.decode_context
        )

    @torch.no_grad()
    def encode_prompt(self, prompt, negative_prompt=None, guidance_scale=1.0, **kwargs):
        _check_guidance(guidance_scale, negative_prompt)
        prompts = [prompt] if isinstance(prompt, str) else prompt
        return {"prompt_embeds": [self.text_encoder(text) for text in prompts]}

    def preprocess_func(self, prompt, negative_prompt=None, guidance_scale=1.0, **kwargs):
        for key in ("images", "videos", "audios", "references"):
            if kwargs.get(key) is not None and any(
                row is not None and len(row) for row in kwargs[key]
            ):
                raise ValueError(f"MAGI-2 text-to-AV does not accept {key}")
        return self.encode_prompt(prompt, negative_prompt, guidance_scale)

    def build_training_component_times(
        self, primary_timesteps: torch.Tensor, *, batch=None
    ) -> ComponentTimes:
        return training_times(primary_timesteps)

    def add_forward_process_noise(
        self, clean_state: LatentState, times: ComponentTimes, *, generator=None
    ) -> NoisedState:
        noise = {}
        for name in ORDER:
            clean = clean_state.components[name]
            noise[name] = randn_tensor(
                clean.shape, generator=generator, device=clean.device, dtype=clean.dtype
            )
        return self.apply_forward_process_noise(clean_state, times, LatentState(noise))

    def _forward_state(
        self,
        *,
        batch,
        state,
        times,
        next_state,
        compute_log_prob,
        return_fields,
        noise_level,
        forward_kwargs,
    ):
        return self.forward(
            state=state,
            times=times,
            next_state=next_state,
            compute_log_prob=compute_log_prob,
            return_fields=return_fields,
            noise_level=noise_level,
            prompt_embeds=forward_kwargs["prompt_embeds"],
            frame_rate=forward_kwargs.get("frame_rate", self.training_args.frame_rate),
            guidance_scale=forward_kwargs.get("guidance_scale", 1.0),
        )

    def forward(
        self,
        *,
        state: LatentState,
        times: ComponentTimes,
        prompt_embeds: torch.Tensor,
        frame_rate: float,
        next_state: LatentState | None = None,
        compute_log_prob: bool = False,
        return_fields: tuple[str, ...] = (),
        noise_level: float | None = None,
        guidance_scale: float = 1.0,
    ) -> MultiModalStepOutput:
        """One prepared-root prediction drives both sampling and gradient-bearing replay."""
        _check_guidance(guidance_scale)
        if (
            state.component_names != ORDER
            or state.batch_size != 1
            or times.sigma is None
            or times.next_sigma is None
        ):
            raise ValueError(
                "MAGI-2 requires B=1 video/audio components and explicit sigma coordinates"
            )
        if isinstance(prompt_embeds, list):
            prompt_embeds = torch.stack(prompt_embeds)
        if prompt_embeds.ndim != 3 or len(prompt_embeds) != 1:
            raise ValueError(
                f"MAGI-2 requires [1, length, channels] text, received {prompt_embeds.shape}"
            )
        video, audio = (state.components[name] for name in ORDER)
        predictions = self.transformer(
            video=video[0],
            audio=audio[0],
            text=prompt_embeds[0].to(video.device),
            video_sigma=times.sigma["video"].to(video.device),
            audio_sigma=times.sigma["audio"].to(video.device),
            fps=float(frame_rate),
        )
        velocity = LatentState({n: v.unsqueeze(0) for n, v in zip(ORDER, predictions)})
        return step(
            self.scheduler_group,
            state,
            times,
            velocity,
            next_state,
            compute_log_prob,
            return_fields,
            noise_level,
        )

    def decode_latents(self, latents: LatentState, *, frame_rate: float, output_type="pt"):
        with torch.autocast(device_type=self.device.type, enabled=False):
            video = self.vae.decode(latents.components["video"].bfloat16())
            audio = self._require_component("audio_vae").decode(latents.components["audio"])
        video = signed_unit_to_unit_pixels(video.float()).transpose(1, 2)
        if frame_rate == 25:
            video = torch.cat((video, video[:, -1:]), dim=1)
        if output_type in ("np", "pil"):
            video = video.detach().permute(0, 1, 3, 4, 2).cpu().numpy()
            if output_type == "pil":
                video = [
                    [Image.fromarray((f * 255).round().astype("uint8")) for f in clip]
                    for clip in video
                ]
        elif output_type != "pt":
            raise ValueError(f"Unknown MAGI-2 output_type={output_type!r}")
        return video, audio.float()

    def _decode_differentiable_state(self, state, *, batch):
        video, audio = self.decode_latents(
            state, frame_rate=batch.get("frame_rate", self.training_args.frame_rate)
        )
        return {"video": video, "audio": audio}

    @torch.no_grad()
    def inference(
        self,
        prompt=None,
        prompt_embeds=None,
        negative_prompt=None,
        guidance_scale=1.0,
        height=None,
        width=None,
        num_frames=None,
        frame_rate=None,
        num_inference_steps=16,
        generator=None,
        trajectory_indices="all",
        compute_log_prob=False,
        extra_call_back_kwargs=(),
        output_type="pt",
        initial_state_only=False,
        **kwargs,
    ) -> list[MagiSample]:
        _check_guidance(guidance_scale, negative_prompt)
        grid = Geometry(height, width, num_frames, frame_rate)
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise ValueError("MAGI-2 requires one prompt per replica")
            prompt = prompt[0]
        if prompt_embeds is None:
            if not isinstance(prompt, str):
                raise ValueError("Provide a prompt or MAGI-2 prompt_embeds")
            prompt_embeds = self.preprocess_func([prompt], **kwargs)["prompt_embeds"]
        if isinstance(prompt_embeds, list):
            prompt_embeds = torch.stack(prompt_embeds)
        prompt_embeds = prompt_embeds.to(self.device)
        state = self.cast_latent_state(_initial_state(grid, generator, self.device))
        state, trajectory = denoise(
            self,
            state,
            prompt_embeds,
            frame_rate,
            num_inference_steps,
            trajectory_indices,
            compute_log_prob,
            extra_call_back_kwargs,
            initial_state_only,
        )
        if initial_state_only:
            video = audio = [None]
        else:
            video, audio = self.decode_latents(
                state, frame_rate=frame_rate, output_type=output_type
            )
        return [
            MagiSample(
                prompt=prompt,
                prompt_embeds=prompt_embeds[0],
                trajectory=trajectory,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=frame_rate,
                video=video[0],
                audio=audio[0],
                audio_sample_rate=SAMPLE_RATE,
            )
        ]
