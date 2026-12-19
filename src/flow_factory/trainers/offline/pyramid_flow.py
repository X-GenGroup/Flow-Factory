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
from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from ...contracts import OFFLINE_EXECUTION_CONTRACT
from ...data_utils.offline_dataset import DemonstrationOutputBatch, OfflineBatch
from ...data_utils.offline_train_data import build_offline_train_dataloader
from ...models.multiscale import (
    GeneratorLike,
    MultiScaleSurface,
    ScaleGeometry,
    ScaleSchedule,
    get_separable_jump,
    randn_for_generator,
    resample_spatial_grid,
    resolve_effective_schedule_for_batch,
    resolve_schedule_for_adapter,
)
from ...models.sft_dropout import resolve_sft_dropout
from ...samples import BaseSample, ComponentTimes, LatentState, NoisedState
from ...utils.noise_schedule import TIMESTEP_MAX
from ..abc import BaseTrainer
from ..common.context_parallel import ContextParallelTrainingCapability
from ..common.flow_matching import flow_matching_per_sample_loss
from ..common.group_noise import (
    STREAM_FORWARD_NOISE,
    identity_timestep_generator,
    independent_batch_generator,
    record_noise_ids,
)
from ..common.offline_batch import resolve_offline_condition
from ..common.offline_multiscale import (
    as_stacked_batch,
    has_dual_transformer,
    prepare_multiscale_stage_targets,
    resize_decoded_media_batch,
    stage_output_geometry,
    stage_prepared_condition,
    synchronize_multiscale_stage,
)
from ..common.progressive_sampling import (
    progressive_sample_latents,
    run_progressive_sample_batch,
    warp_stage_sigma,
)
from ..forward_process import forward_velocity_state

# Public re-exports retained for callers/tests importing these helpers from pyramid_flow.
_stage_prepared_condition = stage_prepared_condition
_as_stacked_batch = as_stacked_batch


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
        nominal_schedule = self.training_args.resolved_scale_schedule
        surface: MultiScaleSurface = self.adapter.multiscale_surface
        if surface.resolve_effective_schedule is not None:
            schedule = resolve_effective_schedule_for_batch(
                self.adapter, nominal_schedule, prepared_condition
            )
        else:
            schedule = self._resolved_schedule()

        time_gen = identity_timestep_generator(self, identity)
        raw_stage_index = self._sample_stage_index(time_gen, schedule.num_stages)
        batch_size = len(output.target_media)
        local_u = torch.rand((batch_size,), generator=time_gen, dtype=torch.float32).to(
            self.accelerator.device
        )
        audio_u = torch.rand((batch_size,), generator=time_gen, dtype=torch.float32).to(
            self.accelerator.device
        )
        stage_index, synced_u = synchronize_multiscale_stage(
            self,
            raw_stage_index,
            shared_u=float(local_u[0].item()) if has_dual_transformer(self.adapter) else None,
        )
        if synced_u is not None:
            local_u = torch.full_like(local_u, synced_u)
        stage = schedule.stages[stage_index]

        clean_for_stage, clean_prev_state, model_batch = prepare_multiscale_stage_targets(
            self,
            prepared_condition,
            output,
            schedule,
            stage_index,
            identity,
            need_prev_stage=True,
            nominal_schedule=nominal_schedule,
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
            as_stacked_batch(model_batch, batch_size),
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
        generator: GeneratorLike = None,
        forward_kwargs: Optional[Dict[str, Any]] = None,
        schedule: Optional[ScaleSchedule] = None,
    ) -> LatentState:
        """Run train-consistent progressive sampling using this trainer's resolved schedule."""
        self.adapter.eval()
        first_tensor = next(iter(initial_state.components.values()))
        stacked = as_stacked_batch(batch, int(first_tensor.shape[0]))
        return progressive_sample_latents(
            self.adapter,
            stacked,
            schedule if schedule is not None else self._resolved_schedule(),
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
