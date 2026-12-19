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

"""Offline Scale-wise Distillation trainer (SwD: L_MMD + L_DMD + L_GAN)."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ...contracts import OFFLINE_EXECUTION_CONTRACT
from ...data_utils.offline_dataset import DemonstrationOutputBatch, OfflineBatch
from ...data_utils.offline_train_data import build_offline_train_dataloader
from ...hparams.optimizer_args import resolve_role_optimizer_args
from ...models.backbone_features import ResolvedBackboneTap, resolve_backbone_taps
from ...models.model_bundle import AuxiliaryModuleSpec, composed_forward
from ...models.multiscale import (
    MultiScaleSurface,
    ScaleGeometry,
    ScaleSchedule,
    randn_for_generator,
    resample_spatial_grid,
    resolve_schedule_for_adapter,
)
from ...samples import BaseSample, ComponentTimes, LatentState, StackedSampleBatch
from ...utils.dist import parallel_topology
from ...utils.noise_schedule import TIMESTEP_MAX
from ..abc import BaseTrainer
from ..common.backbone_taps import capture_backbone_features
from ..common.context_parallel import ContextParallelTrainingCapability
from ..common.group_noise import (
    STREAM_FORWARD_NOISE,
    STREAM_OUTPUT_ENCODING,
    identity_timestep_generator,
    independent_batch_generator,
    record_noise_ids,
)
from ..common.offline_batch import bind_prepared_condition_output, resolve_offline_condition
from ..common.progressive_sampling import (
    assign_progressive_decoded_outputs,
    progressive_sample_latents,
)
from ..forward_process import forward_velocity_state
from ..offline.pyramid_flow import (
    _as_stacked_batch,
    _stage_prepared_condition,
    resize_decoded_media_batch,
    stage_output_geometry,
)
from .distillation_runtime import detach_state, record_distillation_metric
from .distribution_matching import dmd_generator_loss, flow_matching_loss
from .feature_matching import multi_tap_patch_mmd_loss
from .gan_head import (
    FeatureDiscriminatorHead,
    adversarial_discriminator_loss,
    adversarial_generator_loss,
    freeze_role_parameters,
)
from .offline_multirole import OfflineMultiRoleScheduler, OfflineMultiRoleState


def _infer_single_tap_channel_dim(adapter: Any, tap: ResolvedBackboneTap) -> int:
    """Infer the hidden token dimension emitted by one ``ResolvedBackboneTap``."""
    probe_sigma = 1.0 if tap.config.sigma is None else tap.config.sigma
    blocks = tap.stack_spec.resolve_blocks(adapter, probe_sigma)
    block = blocks[tap.block_index]
    # Stream-specific projections (e.g. LTX-2 audio stream has a smaller width than video).
    if tap.config.stream == "audio":
        for attr in ("audio_attn1", "audio_ff", "audio_norm1"):
            sub = getattr(block, attr, None)
            if sub is None:
                continue
            for mod in sub.modules():
                if isinstance(mod, nn.LayerNorm) and mod.normalized_shape:
                    return int(mod.normalized_shape[-1])
                if isinstance(mod, nn.Linear):
                    return int(mod.in_features)
    # Inspect the tapped block's own primary norm / linear width first so multi-component
    # models (e.g. Wan transformer_2, H3 transformer_ref) infer from the exact tapped stack.
    for attr in ("norm1", "attn", "attn1"):
        sub = getattr(block, attr, None)
        if sub is None:
            continue
        if isinstance(sub, nn.LayerNorm) and sub.normalized_shape:
            return int(sub.normalized_shape[-1])
        for mod in sub.modules():
            if isinstance(mod, nn.LayerNorm) and mod.normalized_shape:
                return int(mod.normalized_shape[-1])
            if isinstance(mod, nn.Linear):
                return int(mod.in_features)
    for mod in block.modules():
        if isinstance(mod, nn.LayerNorm) and mod.normalized_shape:
            return int(mod.normalized_shape[-1])
    for mod in block.modules():
        if isinstance(mod, nn.Linear):
            return int(mod.out_features)
    # Final fallback: adapter transformer config.
    if adapter.has_component("transformer"):
        component = adapter.get_component("transformer")
        root = adapter._unwrap(component) if hasattr(adapter, "_unwrap") else component
        if hasattr(root, "get_base_model"):
            root = root.get_base_model()
        cfg = getattr(root, "config", None)
        if cfg is not None:
            if hasattr(cfg, "num_attention_heads") and hasattr(cfg, "attention_head_dim"):
                return int(cfg.num_attention_heads) * int(cfg.attention_head_dim)
            for attr in ("inner_dim", "hidden_size", "dim"):
                val = getattr(cfg, attr, None)
                if isinstance(val, int) and val > 0:
                    return val
    raise ValueError(
        f"could not infer hidden channel dimension for {type(adapter).__name__} tap {tap.name!r}"
    )


def infer_tap_channel_dim(adapter: Any, taps: Sequence[ResolvedBackboneTap]) -> int:
    """Infer and verify a consistent hidden token dimension across ``taps``."""
    if not taps:
        raise ValueError("infer_tap_channel_dim requires at least one resolved tap")
    dims = {tap.name: _infer_single_tap_channel_dim(adapter, tap) for tap in taps}
    unique = set(dims.values())
    if len(unique) != 1:
        raise ValueError(
            f"SwD FeatureDiscriminatorHead requires uniform channel dimension across gan_taps, "
            f"received {dims!r}"
        )
    return next(iter(unique))


@dataclass(frozen=True)
class _SwDWorkItem:
    """Pre-encoded, deterministic stage work item shared by fake and generator phases."""

    stage_index: int
    stage_batch: StackedSampleBatch
    clean_real: LatentState
    student_input: LatentState
    student_times: ComponentTimes
    probe_times: ComponentTimes
    probe_noise: LatentState
    noised_real: LatentState


def _align_noise_to_state(noise: LatentState, target: LatentState) -> LatentState:
    """Cast noise components to match ``target``'s exact dtype and device for bridge noising."""
    return LatentState(
        {
            comp: noise.components[comp].to(
                device=target.components[comp].device,
                dtype=target.components[comp].dtype,
            )
            for comp in target.component_names
        },
        active_masks=target.active_masks,
    )


def _build_stage_component_times(
    adapter: Any,
    batch: Mapping[str, Any],
    sigmas: torch.Tensor,
    *,
    non_spatial_components: Tuple[str, ...] = (),
    non_spatial_sigmas: Optional[torch.Tensor] = None,
) -> ComponentTimes:
    primary_t = sigmas.float() * TIMESTEP_MAX
    times = adapter.build_training_component_times(primary_t, batch=batch)
    timestep: dict[str, torch.Tensor] = {}
    next_timestep: dict[str, torch.Tensor] = {}
    sigma_map: dict[str, torch.Tensor] = {}
    next_sigma_map: dict[str, torch.Tensor] = {}
    for comp, ref_t in times.timestep.items():
        if comp in non_spatial_components and non_spatial_sigmas is not None:
            s = non_spatial_sigmas.float().to(ref_t.device)
        else:
            s = sigmas.float().to(ref_t.device)
        timestep[comp] = s * TIMESTEP_MAX
        next_timestep[comp] = torch.zeros_like(s)
        sigma_map[comp] = s
        next_sigma_map[comp] = torch.zeros_like(s)
    return ComponentTimes(
        timestep=timestep,
        next_timestep=next_timestep,
        sigma=sigma_map,
        next_sigma=next_sigma_map,
    )


class SwDTrainer(BaseTrainer):
    """Offline multi-role progressive distillation trainer (L_MMD + L_DMD + L_GAN)."""

    paradigm: ClassVar[Literal["decoupled"]] = "decoupled"
    execution_contract = OFFLINE_EXECUTION_CONTRACT
    context_parallel_training_capability: ClassVar[ContextParallelTrainingCapability] = (
        ContextParallelTrainingCapability()
    )
    runtime_child_names = ("swd_schedule",)

    def _optimizer_args_for_role(self, role_name: str):
        """Resolve role optimizer config, falling back to SwD's published defaults."""
        return resolve_role_optimizer_args(
            role_name,
            self.config.optimizer_args.get_by_name(role_name),
            self.training_args.default_role_optimizers(),
            algorithm_name="SwD",
        )

    def _algorithm_runtime_child_names(self) -> Tuple[str, ...]:
        return type(self).runtime_child_names if self.training_args.uses_fake_role else ()

    def _initialize_snapshots(self) -> None:
        fake_freq = self._role_update_repeats("fake") if self.training_args.uses_fake_role else 1
        self._swd_schedule_state = OfflineMultiRoleState(max_fake_steps=fake_freq)
        if self._algorithm_runtime_child_names():
            self.register_runtime_child("swd_schedule", self._swd_schedule_state)
        self._resolved_mmd_taps: Tuple[ResolvedBackboneTap, ...] = (
            resolve_backbone_taps(self.adapter, self.training_args.mmd_taps)
            if self.training_args.mmd_loss_weight > 0.0
            else ()
        )
        self._resolved_gan_taps: Tuple[ResolvedBackboneTap, ...] = (
            resolve_backbone_taps(self.adapter, self.training_args.gan_taps)
            if self.training_args.uses_gan_head
            else ()
        )
        self._offline_scheduler = OfflineMultiRoleScheduler(
            accumulation_steps=self.training_args.gradient_accumulation_steps,
            fake_update_frequency=fake_freq,
            uses_fake_role=self.training_args.uses_fake_role,
            state=self._swd_schedule_state,
        )

    def _build_trainer_auxiliary_modules(self) -> Mapping[str, AuxiliaryModuleSpec]:
        if not self.training_args.uses_gan_head:
            return {}
        resolved_gan_taps = resolve_backbone_taps(self.adapter, self.training_args.gan_taps)
        in_dim = infer_tap_channel_dim(self.adapter, resolved_gan_taps)
        head = FeatureDiscriminatorHead(
            in_dim=in_dim,
            hidden_dim=self.training_args.gan_head_hidden_dim,
            num_layers=self.training_args.gan_head_num_layers,
            multi_tap_aggregation=self.training_args.gan_multi_tap_aggregation,
        )
        return {"discriminator": AuxiliaryModuleSpec(module=head, role_name="fake")}

    def _build_train_dataloader(self) -> Tuple[DataLoader, Dict[str, DataLoader]]:
        dataloader = build_offline_train_dataloader(
            config=self.config,
            accelerator=self.accelerator,
            preprocess_func=self.adapter.preprocess_func,
            supervision_type="demonstration",
            sft_policy=None,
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

    def _guidance_forward_kwargs(self, scale: float) -> dict[str, Any]:
        """Build adapter-owned guidance kwargs honoring ``reference_guidance_kwargs``."""
        merged = dict(self.adapter.offline_training_forward_overrides)
        ref_fn = getattr(self.adapter, "reference_guidance_kwargs", None)
        if callable(ref_fn):
            merged.pop("guidance_scale", None)
            merged.update(ref_fn(float(scale)))
        else:
            merged["guidance_scale"] = float(scale)
        return merged

    def _cp_size(self) -> int:
        return parallel_topology(self.accelerator).cp_size

    def _uses_independent_audio_clock(self) -> bool:
        surface: MultiScaleSurface = self.adapter.multiscale_surface
        if self.training_args.audio_clock == "auto":
            return surface.supports_independent_non_spatial_clock
        return self.training_args.audio_clock == "independent"

    def runtime_execution_identity_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **super().runtime_execution_identity_payload(),
            "scale_schedule": self._resolved_schedule().to_identity_dict(),
            "upsample_mode": self.training_args.upsample_mode,
            "stage_encoding_mode": self.training_args.stage_encoding_mode,
            "dmd_loss_weight": float(self.training_args.dmd_loss_weight),
            "mmd_loss_weight": float(self.training_args.mmd_loss_weight),
            "gan_loss_weight": float(self.training_args.gan_loss_weight),
            "mmd_feature_role": self.training_args.mmd_feature_role,
            "mmd_kernel": self.training_args.mmd_kernel,
            "audio_clock": self.training_args.audio_clock,
        }
        if self._resolved_mmd_taps:
            payload["mmd_taps"] = [tap.identity_dict() for tap in self._resolved_mmd_taps]
        if self._resolved_gan_taps:
            payload["gan_taps"] = [tap.identity_dict() for tap in self._resolved_gan_taps]
        return payload

    def _prepare_work_item(self, batch: OfflineBatch) -> _SwDWorkItem:
        output = self._require_demonstration_batch(batch)
        condition = resolve_offline_condition(dict(batch.condition), self)
        prepared_condition = self.adapter.prepare_condition_state(condition)
        identity = record_noise_ids(batch.record_ids)
        schedule = self._resolved_schedule()
        surface: MultiScaleSurface = self.adapter.multiscale_surface
        batch_size = len(output.target_media)
        device = self.accelerator.device

        time_gen = identity_timestep_generator(self, identity)
        stage_index = int(torch.randint(0, schedule.num_stages, (1,), generator=time_gen).item())
        stage = schedule.stages[stage_index]
        assert isinstance(stage.sigma_start, float)

        # Encode target clean latent at stage k (and stage k-1 when k > 0).
        if self.training_args.stage_encoding_mode == "pixel_encode":
            media_k = (
                output.target_media
                if stage.geometry == schedule.target_geometry
                else resize_decoded_media_batch(output.target_media, stage.geometry)
            )
            cond_k = _stage_prepared_condition(prepared_condition, stage.geometry)
            with stage_output_geometry(self.adapter, stage.geometry):
                encoded_k = self.adapter.encode_output_state(
                    media_k,
                    cond_k,
                    generator=independent_batch_generator(
                        self, identity, 0, STREAM_OUTPUT_ENCODING
                    ),
                )
            clean_real = encoded_k.clean_state
            model_batch = bind_prepared_condition_output(cond_k, encoded_k.forward_context)
            if stage_index > 0:
                prev_geom = schedule.stages[stage_index - 1].geometry
                media_prev = (
                    output.target_media
                    if prev_geom == schedule.target_geometry
                    else resize_decoded_media_batch(output.target_media, prev_geom)
                )
                cond_prev = _stage_prepared_condition(prepared_condition, prev_geom)
                with stage_output_geometry(self.adapter, prev_geom):
                    encoded_prev = self.adapter.encode_output_state(
                        media_prev,
                        cond_prev,
                        generator=independent_batch_generator(
                            self, identity, 1, STREAM_OUTPUT_ENCODING
                        ),
                    )
                coarse_upscaled = surface.apply_spatial_transform(
                    self.adapter,
                    encoded_prev.clean_state,
                    prev_geom,
                    stage.geometry,
                    lambda grid, hw, m=stage.clean_upsample_mode: resample_spatial_grid(
                        grid, hw, mode=m
                    ),
                )
            else:
                coarse_upscaled = None
        else:
            encoded_full = self.adapter.encode_output_state(
                output.target_media,
                prepared_condition,
                generator=independent_batch_generator(self, identity, 0, STREAM_OUTPUT_ENCODING),
            )
            model_batch = bind_prepared_condition_output(
                prepared_condition, encoded_full.forward_context
            )
            clean_full = encoded_full.clean_state
            clean_real = (
                clean_full
                if stage.geometry == schedule.target_geometry
                else surface.apply_spatial_transform(
                    self.adapter,
                    clean_full,
                    schedule.target_geometry,
                    stage.geometry,
                    lambda grid, hw: resample_spatial_grid(grid, hw, mode="area"),
                )
            )
            if stage_index > 0:
                prev_geom = schedule.stages[stage_index - 1].geometry
                clean_prev = surface.apply_spatial_transform(
                    self.adapter,
                    clean_full,
                    schedule.target_geometry,
                    prev_geom,
                    lambda grid, hw: resample_spatial_grid(grid, hw, mode="area"),
                )
                coarse_upscaled = surface.apply_spatial_transform(
                    self.adapter,
                    clean_prev,
                    prev_geom,
                    stage.geometry,
                    lambda grid, hw, m=stage.clean_upsample_mode: resample_spatial_grid(
                        grid, hw, mode=m
                    ),
                )
            else:
                coarse_upscaled = None

        stage_batch = surface.build_scale_forward_context(
            self.adapter,
            _as_stacked_batch(model_batch, batch_size),
            stage.geometry,
        )

        # Build student input state at stage.sigma_start via adapter.apply_forward_process_noise
        # (preserving active_masks and non-spatial independent audio clock when enabled).
        use_indep_audio = self._uses_independent_audio_clock() and bool(
            surface.non_spatial_components
        )
        noise_gen = independent_batch_generator(self, identity, stage_index, STREAM_FORWARD_NOISE)
        student_sigma = torch.full(
            (batch_size,), stage.sigma_start, device=device, dtype=torch.float32
        )
        audio_student_sigma = (
            torch.full(
                (batch_size,),
                1.0 - stage_index / schedule.num_stages,
                device=device,
                dtype=torch.float32,
            )
            if use_indep_audio
            else None
        )
        student_times = _build_stage_component_times(
            self.adapter,
            stage_batch,
            student_sigma,
            non_spatial_components=surface.non_spatial_components,
            non_spatial_sigmas=audio_student_sigma,
        )
        student_noise = LatentState(
            {
                comp: randn_for_generator(
                    tuple(t.shape), device=t.device, dtype=t.dtype, generator=noise_gen
                )
                for comp, t in clean_real.components.items()
            },
            active_masks=clean_real.active_masks,
        )
        anchor = coarse_upscaled if coarse_upscaled is not None else clean_real
        student_input = self.adapter.apply_forward_process_noise(
            anchor, student_times, _align_noise_to_state(student_noise, anchor)
        ).state

        # Build shared probe timestep & noise for DMD / MMD / GAN matching.
        lo, hi = self.training_args.perturbation_timestep_range
        probe_sigma = (
            lo + (hi - lo) * torch.rand((batch_size,), generator=time_gen, dtype=torch.float32)
        ).to(device)
        audio_probe_sigma = (
            (
                lo + (hi - lo) * torch.rand((batch_size,), generator=time_gen, dtype=torch.float32)
            ).to(device)
            if use_indep_audio
            else None
        )
        probe_times = _build_stage_component_times(
            self.adapter,
            stage_batch,
            probe_sigma,
            non_spatial_components=surface.non_spatial_components,
            non_spatial_sigmas=audio_probe_sigma,
        )
        probe_gen = independent_batch_generator(
            self, identity, stage_index + 1000, STREAM_FORWARD_NOISE
        )
        probe_noise = LatentState(
            {
                comp: randn_for_generator(
                    tuple(t.shape), device=t.device, dtype=t.dtype, generator=probe_gen
                )
                for comp, t in clean_real.components.items()
            },
            active_masks=clean_real.active_masks,
        )
        noised_real = self.adapter.apply_forward_process_noise(
            clean_real, probe_times, _align_noise_to_state(probe_noise, clean_real)
        ).state

        return _SwDWorkItem(
            stage_index=stage_index,
            stage_batch=stage_batch,
            clean_real=clean_real,
            student_input=student_input,
            student_times=student_times,
            probe_times=probe_times,
            probe_noise=probe_noise,
            noised_real=noised_real,
        )

    def _predict_student_x0(self, item: _SwDWorkItem) -> LatentState:
        with self.autocast():
            velocity = forward_velocity_state(
                self,
                item.stage_batch,
                item.student_input,
                item.student_times,
                source="SwD generator",
                **self.adapter.offline_training_forward_overrides,
            )
        return self.adapter.project_velocity_to_clean_state(
            item.student_input, item.student_times, velocity
        )

    def _pause_checkpointing_for_taps(self, taps: Sequence[ResolvedBackboneTap]) -> bool:
        """Return whether backbone tap capture must pause activation checkpointing.

        Non-reentrant activation checkpointing (Diffusers ``enable_gradient_checkpointing``
        on PyTorch >= 1.11 and FSDP2 ``CheckpointImpl.NO_REENTRANT``) keeps autograd active
        inside block forward hooks with bit-exact gradients while reducing video DiT peak
        VRAM by 5-10x. Only reentrant wrappers (``CheckpointImpl.REENTRANT``) or custom
        in-forward checkpointing (``flow_factory_uncheckpointed_forward``) execute hooks
        under ``no_grad`` and require pausing.
        """
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            CheckpointWrapper,
        )

        roots: list[nn.Module] = []
        if getattr(self, "model_bundle", None) is not None:
            roots.append(self.model_bundle)
        for tap in taps:
            probe_sigma = 1.0 if tap.config.sigma is None else tap.config.sigma
            for block in tap.stack_spec.resolve_blocks(self.adapter, probe_sigma):
                roots.append(block)
        seen: set[int] = set()
        for root in roots:
            for mod in root.modules():
                if id(mod) in seen:
                    continue
                seen.add(id(mod))
                if (
                    isinstance(mod, CheckpointWrapper)
                    and getattr(mod, "checkpoint_impl", None) == CheckpointImpl.REENTRANT
                ):
                    return True
                if "flow_factory_uncheckpointed_forward" in mod.__dict__:
                    return True
        return False

    def _fake_loss(self, item: _SwDWorkItem) -> torch.Tensor:
        with torch.no_grad():
            with self.adapter.use_component_variant("generator"):
                x0_gen_detached = detach_state(self._predict_student_x0(item))
        noised_gen_obj = self.adapter.apply_forward_process_noise(
            x0_gen_detached,
            item.probe_times,
            _align_noise_to_state(item.probe_noise, x0_gen_detached),
        )
        noised_gen = noised_gen_obj.state
        v_target = noised_gen_obj.target_velocity

        args = self.training_args
        fake_fwd_kwargs = self._guidance_forward_kwargs(args.fake_guidance_scale)
        cp_size = self._cp_size()

        if args.uses_gan_head:
            disc_proxy = self.get_auxiliary_module("discriminator")
            pause_ckpt = self._pause_checkpointing_for_taps(self._resolved_gan_taps)

            def _composed_fake_step() -> torch.Tensor:
                # Single prepared-root invocation across both captures and the auxiliary head
                # keeps DDP unused-parameter accounting and FSDP2 root hooks exact.
                gen_cap = capture_backbone_features(
                    self,
                    item.stage_batch,
                    noised_gen,
                    item.probe_times,
                    self._resolved_gan_taps,
                    forward_kwargs=fake_fwd_kwargs,
                    pause_gradient_checkpointing=pause_ckpt,
                )
                real_cap = capture_backbone_features(
                    self,
                    item.stage_batch,
                    item.noised_real,
                    item.probe_times,
                    self._resolved_gan_taps,
                    forward_kwargs=fake_fwd_kwargs,
                    pause_gradient_checkpointing=pause_ckpt,
                )
                real_logits = disc_proxy(
                    [real_cap.captured[t.name] for t in self._resolved_gan_taps],
                    cp_size=cp_size,
                )
                fake_logits = disc_proxy(
                    [gen_cap.captured[t.name] for t in self._resolved_gan_taps],
                    cp_size=cp_size,
                )
                d_loss = adversarial_discriminator_loss(real_logits, fake_logits)
                record_distillation_metric(self, "train/gan_disc_loss", d_loss)
                loss = args.gan_discriminator_weight * d_loss
                if args.dmd_loss_weight > 0.0 or (
                    args.mmd_loss_weight > 0.0 and args.mmd_feature_role == "fake"
                ):
                    fm_loss = flow_matching_loss(
                        self.adapter,
                        gen_cap.forward_output.velocity,
                        v_target,
                        state=noised_gen,
                    )
                    record_distillation_metric(self, "train/fake_fm_loss", fm_loss)
                    loss = loss + fm_loss
                return loss

            if self.model_bundle is not None:
                return composed_forward(self.model_bundle, _composed_fake_step)
            return _composed_fake_step()

        with self.autocast():
            v_fake = forward_velocity_state(
                self,
                item.stage_batch,
                noised_gen,
                item.probe_times,
                source="SwD fake score",
                **fake_fwd_kwargs,
            )
        fm_loss = flow_matching_loss(self.adapter, v_fake, v_target, state=noised_gen)
        record_distillation_metric(self, "train/fake_fm_loss", fm_loss)
        return fm_loss

    @staticmethod
    def _attach_input_vjp_surrogate(
        loss_leaf: torch.Tensor,
        live_state: LatentState,
        comp_names: Sequence[str],
        vjps: Sequence[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        """Attach exact input-level VJP back onto ``live_state`` without altering scalar value."""
        surrogate = loss_leaf.detach()
        for comp, grad in zip(comp_names, vjps):
            if grad is None:
                continue
            live = live_state.components[comp].float()
            vjp = grad.detach().to(device=live.device, dtype=torch.float32)
            surrogate = surrogate + ((live - live.detach()) * vjp).sum()
        return surrogate

    @staticmethod
    def _make_detached_leaf_state(
        live_state: LatentState,
    ) -> Tuple[Tuple[str, ...], List[torch.Tensor], LatentState]:
        comp_names = tuple(live_state.component_names)
        leaves = {
            comp: live_state.components[comp].detach().float().requires_grad_(True)
            for comp in comp_names
        }
        leaf_list = [leaves[comp] for comp in comp_names]
        return comp_names, leaf_list, LatentState(leaves, active_masks=live_state.active_masks)

    def _compute_real_role_mmd_vjp_surrogate(
        self,
        item: _SwDWorkItem,
        noised_gen: LatentState,
    ) -> torch.Tensor:
        """Compute exact input-level VJP of ``L_MMD`` through frozen reference weights.

        Under full-weight finetuning, ``use_ref_parameters()`` temporarily swaps reference
        weights into the live generator parameters and restores generator weights on exit.
        Computing ``d(L_MMD)/d(noised_gen)`` via ``torch.autograd.grad`` on detached leaves
        inside ``use_ref_parameters()`` (under ``no_sync``) prevents any gradient leakage
        into teacher weights, keeps activation-checkpoint recomputation under the exact
        reference weights, and guarantees exact dense-vs-frozen-teacher parity for both
        LoRA and full-weight finetuning across DP, TP, SP, and CP.
        """
        args = self.training_args
        # Feature-tap MMD extracts single-pass conditional hidden representations (no CFG doubling);
        # CFG applies exclusively to teacher output velocities inside L_DMD.
        mmd_kwargs = self._guidance_forward_kwargs(1.0)
        no_sync_ctx = (
            self.accelerator.no_sync(self.model_bundle)
            if self.model_bundle is not None
            else nullcontext()
        )
        pause_mmd_ckpt = self._pause_checkpointing_for_taps(self._resolved_mmd_taps)
        with self.adapter.use_ref_parameters(), no_sync_ctx:
            with torch.no_grad():
                real_cap = capture_backbone_features(
                    self,
                    item.stage_batch,
                    item.noised_real,
                    item.probe_times,
                    self._resolved_mmd_taps,
                    forward_kwargs=mmd_kwargs,
                    pause_gradient_checkpointing=False,
                )
            comp_names, leaf_list, leaf_state = self._make_detached_leaf_state(noised_gen)
            gen_cap = capture_backbone_features(
                self,
                item.stage_batch,
                leaf_state,
                item.probe_times,
                self._resolved_mmd_taps,
                forward_kwargs=mmd_kwargs,
                pause_gradient_checkpointing=pause_mmd_ckpt,
            )
            mmd_loss_leaf = multi_tap_patch_mmd_loss(
                real_cap.captured,
                gen_cap.captured,
                self._resolved_mmd_taps,
                kernel=args.mmd_kernel,
                huber_c=args.mmd_huber_c,
                rbf_sigma=args.mmd_rbf_sigma,
                batch_level=args.mmd_batch_level,
            )
            vjps = torch.autograd.grad(
                mmd_loss_leaf, leaf_list, allow_unused=True, only_inputs=True
            )

        return self._attach_input_vjp_surrogate(mmd_loss_leaf, noised_gen, comp_names, vjps)

    def _compute_fake_role_tapped_vjp_surrogate(
        self,
        item: _SwDWorkItem,
        noised_gen: LatentState,
        *,
        include_mmd: bool,
        include_gan: bool,
        fake_kwargs: Mapping[str, Any],
        cp_size: int,
    ) -> torch.Tensor:
        """Compute exact input-level VJP of frozen-``fake`` ``L_MMD`` and/or ``L_GAN``.

        Differentiating inside ``use_component_variant("fake")`` + ``freeze_role_parameters``
        ensures non-reentrant activation checkpointing recomputes under the frozen ``fake``
        weights rather than colliding with the live ``generator`` adapter during outer
        ``loss.backward()``, while immediately releasing the fake backbone graph.
        """
        args = self.training_args
        no_sync_ctx = (
            self.accelerator.no_sync(self.model_bundle)
            if self.model_bundle is not None
            else nullcontext()
        )
        comp_names, leaf_list, leaf_state = self._make_detached_leaf_state(noised_gen)
        with (
            self.adapter.use_component_variant("fake"),
            freeze_role_parameters(self, "fake"),
            no_sync_ctx,
        ):
            weighted_leaf_terms: list[torch.Tensor] = []
            cached_mmd_cap = None

            if include_mmd:
                pause_mmd_ckpt = self._pause_checkpointing_for_taps(self._resolved_mmd_taps)
                with torch.no_grad():
                    real_cap = capture_backbone_features(
                        self,
                        item.stage_batch,
                        item.noised_real,
                        item.probe_times,
                        self._resolved_mmd_taps,
                        forward_kwargs=fake_kwargs,
                        pause_gradient_checkpointing=False,
                    )
                gen_cap = capture_backbone_features(
                    self,
                    item.stage_batch,
                    leaf_state,
                    item.probe_times,
                    self._resolved_mmd_taps,
                    forward_kwargs=fake_kwargs,
                    pause_gradient_checkpointing=pause_mmd_ckpt,
                )
                cached_mmd_cap = gen_cap
                mmd_loss_leaf = multi_tap_patch_mmd_loss(
                    real_cap.captured,
                    gen_cap.captured,
                    self._resolved_mmd_taps,
                    kernel=args.mmd_kernel,
                    huber_c=args.mmd_huber_c,
                    rbf_sigma=args.mmd_rbf_sigma,
                    batch_level=args.mmd_batch_level,
                )
                record_distillation_metric(self, "train/mmd_loss", mmd_loss_leaf)
                weighted_leaf_terms.append(args.mmd_loss_weight * mmd_loss_leaf)

            if include_gan:
                if (
                    cached_mmd_cap is not None
                    and self.training_args.gan_taps == self.training_args.mmd_taps
                ):
                    gan_cap = cached_mmd_cap
                    gan_taps_for_head = self._resolved_mmd_taps
                else:
                    pause_gan_ckpt = self._pause_checkpointing_for_taps(self._resolved_gan_taps)
                    gan_cap = capture_backbone_features(
                        self,
                        item.stage_batch,
                        leaf_state,
                        item.probe_times,
                        self._resolved_gan_taps,
                        forward_kwargs=fake_kwargs,
                        pause_gradient_checkpointing=pause_gan_ckpt,
                    )
                    gan_taps_for_head = self._resolved_gan_taps
                disc_proxy = self.get_auxiliary_module("discriminator")
                fake_logits = disc_proxy(
                    [gan_cap.captured[t.name] for t in gan_taps_for_head],
                    cp_size=cp_size,
                )
                gan_g_loss_leaf = adversarial_generator_loss(fake_logits)
                record_distillation_metric(self, "train/gan_gen_loss", gan_g_loss_leaf)
                weighted_leaf_terms.append(args.gan_loss_weight * gan_g_loss_leaf)

            total_leaf = torch.stack(weighted_leaf_terms).sum()
            vjps = torch.autograd.grad(total_leaf, leaf_list, allow_unused=True, only_inputs=True)

        return self._attach_input_vjp_surrogate(total_leaf, noised_gen, comp_names, vjps)

    def _generator_loss(self, item: _SwDWorkItem) -> torch.Tensor:
        args = self.training_args
        cp_size = self._cp_size()
        x0_gen = self._predict_student_x0(item)
        noised_gen = self.adapter.apply_forward_process_noise(
            x0_gen, item.probe_times, _align_noise_to_state(item.probe_noise, x0_gen)
        ).state
        noised_gen_detached = detach_state(noised_gen)
        fake_kwargs = self._guidance_forward_kwargs(args.fake_guidance_scale)

        losses: list[torch.Tensor] = []

        # 1. L_DMD: stop-grad distribution matching between frozen teacher (real) and fake score.
        if args.dmd_loss_weight > 0.0:
            teacher_kwargs = self._guidance_forward_kwargs(args.get_teacher_guidance_scale())
            with torch.no_grad():
                with self.adapter.use_ref_parameters(), self.autocast():
                    v_real = forward_velocity_state(
                        self,
                        item.stage_batch,
                        noised_gen_detached,
                        item.probe_times,
                        source="SwD real teacher",
                        **teacher_kwargs,
                    )
                x0_real_pred = detach_state(
                    self.adapter.project_velocity_to_clean_state(
                        noised_gen_detached, item.probe_times, v_real
                    )
                )
                with self.adapter.use_component_variant("fake"), self.autocast():
                    v_fake = forward_velocity_state(
                        self,
                        item.stage_batch,
                        noised_gen_detached,
                        item.probe_times,
                        source="SwD fake score",
                        **fake_kwargs,
                    )
                x0_fake_pred = detach_state(
                    self.adapter.project_velocity_to_clean_state(
                        noised_gen_detached, item.probe_times, v_fake
                    )
                )
            dmd_loss = dmd_generator_loss(self.adapter, x0_gen, x0_real_pred, x0_fake_pred)
            record_distillation_metric(self, "train/dmd_loss", dmd_loss)
            losses.append(args.dmd_loss_weight * dmd_loss)

        # 2. L_MMD (real role): exact input-VJP through frozen teacher reference weights.
        use_fake_mmd = args.mmd_loss_weight > 0.0 and args.mmd_feature_role == "fake"
        if args.mmd_loss_weight > 0.0 and not use_fake_mmd:
            mmd_loss = self._compute_real_role_mmd_vjp_surrogate(item, noised_gen)
            record_distillation_metric(self, "train/mmd_loss", mmd_loss)
            losses.append(args.mmd_loss_weight * mmd_loss)

        # 3. Frozen-fake tapped losses (fake-role L_MMD and/or adversarial L_GAN):
        # exact input-VJP computed while the frozen fake variant is active.
        if use_fake_mmd or args.uses_gan_head:
            losses.append(
                self._compute_fake_role_tapped_vjp_surrogate(
                    item,
                    noised_gen,
                    include_mmd=use_fake_mmd,
                    include_gan=args.uses_gan_head,
                    fake_kwargs=fake_kwargs,
                    cp_size=cp_size,
                )
            )

        return torch.stack(losses).sum()

    def _step_generator_ema(self) -> None:
        """Advance primary generator EMA weights after a completed generator optimizer step."""
        with self.adapter.use_component_variant("generator"):
            self.adapter.ema_step(step=self.step)

    def optimize_batch(self, batch: Any) -> None:
        """Buffer one offline demonstration microbatch and dispatch scheduled role phases."""
        self.adapter.train()
        item = self._prepare_work_item(batch)
        self._offline_scheduler.push_microbatch(
            self,
            item,
            generator_loss_fn=self._generator_loss,
            fake_loss_fn=self._fake_loss if self.training_args.uses_fake_role else None,
            on_generator_step=self._step_generator_ema,
        )

    def _after_acquisition_cycle(self) -> None:
        """Drop incomplete trailing GAS microbatches cleanly at finite epoch boundaries."""
        self._offline_scheduler.reset_window()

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
        """Run progressive few-step evaluation with the generator variant installed."""
        self.adapter.eval()
        first_tensor = next(iter(initial_state.components.values()))
        stacked = _as_stacked_batch(batch, int(first_tensor.shape[0]))
        with self.adapter.use_component_variant("generator"):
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
            )

    @torch.no_grad()
    def sample_batch(
        self,
        batch: Dict[str, Any],
        reward_buffer: Optional[Any] = None,
        **extra_inference_kwargs: Any,
    ) -> List[BaseSample]:
        """Route periodic ``evaluate()`` through train-consistent progressive sampling."""
        schedule = self._resolved_schedule()
        stage0 = schedule.stages[0].geometry
        finest = schedule.target_geometry
        guidance_scale = extra_inference_kwargs.get("guidance_scale", self.eval_args.guidance_scale)
        eval_gen = extra_inference_kwargs.get("generator")

        init_kwargs = {
            **extra_inference_kwargs,
            "height": stage0.height,
            "width": stage0.width,
            "num_inference_steps": 1,
            "trajectory_indices": (0,),
            "initial_state_only": True,
            "compute_log_prob": False,
        }
        if stage0.num_frames is not None:
            init_kwargs["num_frames"] = stage0.num_frames

        with self.adapter.use_component_variant("generator"):
            base_samples = super().sample_batch(batch, reward_buffer=None, **init_kwargs)
        stacked = BaseSample.stack(base_samples)
        device = self.accelerator.device
        for key in list(stacked.keys()):
            if isinstance(stacked[key], torch.Tensor):
                stacked[key] = stacked[key].to(device)
        comp = self.adapter.multiscale_surface.spatial_components[0]
        if not all(getattr(s, "all_latents", None) is not None for s in base_samples):
            raise RuntimeError(
                f"{type(self).__name__}.sample_batch requires adapter.inference to return "
                "initial all_latents when initial_state_only=True"
            )
        init_tensor = torch.stack([s.all_latents[0].to(device) for s in base_samples], dim=0)

        jump_seed = int(
            self.eval_args.seed if self.eval_args.seed is not None else self.training_args.seed
        )
        if isinstance(eval_gen, list) and eval_gen:
            jump_seed = int(eval_gen[0].initial_seed()) & 0x7FFFFFFF
        elif isinstance(eval_gen, torch.Generator):
            jump_seed = int(eval_gen.initial_seed()) & 0x7FFFFFFF
        jump_gen = torch.Generator(device="cpu").manual_seed(jump_seed + 10007)

        final_state = self.sample_progressive(
            stacked,
            LatentState({comp: init_tensor}),
            initial_geometry=stage0,
            generator=jump_gen,
            forward_kwargs={"guidance_scale": float(guidance_scale)},
        )
        decoded = self.adapter.decode_latents(final_state.components[comp], output_type="pt")
        assign_progressive_decoded_outputs(
            base_samples,
            decoded,
            geometry=finest,
            final_latent=final_state.components[comp],
        )
        if reward_buffer is not None:
            reward_buffer.add_samples(base_samples)
        return base_samples

    @staticmethod
    def _require_demonstration_batch(batch: Any) -> DemonstrationOutputBatch:
        if not isinstance(batch, OfflineBatch):
            raise TypeError(f"SwDTrainer expected OfflineBatch, received {type(batch).__name__}")
        if not isinstance(batch.output, DemonstrationOutputBatch):
            raise TypeError(
                "SwDTrainer requires DemonstrationOutputBatch, "
                f"received {type(batch.output).__name__}"
            )
        return batch.output
