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

"""Model-agnostic reward-driven velocity revision on terminal samples of the current policy."""

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Any, ClassVar

import torch
from torch.nn.parallel import DistributedDataParallel

from ...contracts.execution import ONLINE_EXECUTION_CONTRACT
from ...hparams.optimizer_args import resolve_role_optimizer_args
from ...models.model_bundle import composed_forward
from ...samples import (
    BaseSample,
    ComponentTimes,
    LatentState,
    StackedSampleBatch,
    StructuredTrajectory,
)
from ...utils.base import create_generator
from ...utils.dist import data_parallel_geometry
from ..abc import BaseTrainer
from ..common.context_parallel import ContextParallelTrainingCapability
from ..common.group_noise import training_timestep_generator
from ..common.replay_batching import move_and_stack_samples
from ..distillation.distillation_runtime import (
    log_distillation_metrics,
    query_score_velocity,
    record_distillation_metric,
    replay_forward_kwargs,
    require_velocity,
    run_role_phase,
)


def _policy_parameter_name(
    parameter_name: str,
    role_adapter: str,
    policy_variant: str,
    *,
    storage_mode: str = "lora",
) -> str:
    """Return the policy counterpart of one role-owned parameter name.

    In ``"full"`` mode each variant owns a cloned module with identical parameter
    names. In ``"lora"`` mode PEFT names a tuner weight
    ``<module>.lora_X.<adapter>.<suffix>``, so only the segment that follows a
    ``lora_`` tuner segment names the adapter and the base variant owns PEFT's
    ``default`` adapter.
    """
    if storage_mode == "full":
        return parameter_name
    if storage_mode != "lora":
        raise ValueError(
            f"expected storage_mode 'lora' or 'full' while seeding role {role_adapter!r} "
            f"from policy variant {policy_variant!r}, received {storage_mode!r}"
        )
    parts = parameter_name.split(".")
    for index in range(1, len(parts)):
        if parts[index] == role_adapter and parts[index - 1].startswith("lora_"):
            return ".".join(parts[:index] + ["default"] + parts[index + 1 :])
    raise ValueError(
        f"expected a PEFT tuner segment before adapter {role_adapter!r} in parameter "
        f"{parameter_name!r} while seeding it from policy variant {policy_variant!r}"
    )


def _revised_velocity_squared_error(
    policy: torch.Tensor,
    dsm: torch.Tensor,
    target: torch.Tensor,
    advantage: torch.Tensor,
    clip: float,
) -> torch.Tensor:
    """Return elementwise squared error against the detached iTDM velocity revision."""
    if policy.ndim < 2:
        raise ValueError(
            f"expected batched policy velocity with ndim >= 2, received shape {tuple(policy.shape)}"
        )
    if dsm.shape != policy.shape or target.shape != policy.shape:
        raise ValueError(
            "iTDM velocity tensors must share identical shapes: "
            f"policy={tuple(policy.shape)}, dsm={tuple(dsm.shape)}, target={tuple(target.shape)}"
        )
    batch_size = policy.shape[0]
    adv = advantage.to(device=policy.device, dtype=torch.float32).reshape(-1)
    if adv.shape != (batch_size,):
        raise ValueError(
            f"expected advantage with {batch_size} entries matching batch size, "
            f"received shape {tuple(advantage.shape)}"
        )
    policy_fp32 = policy.float()
    weight = adv.clamp(-clip, clip).reshape(batch_size, *([1] * (policy_fp32.ndim - 1))) / 5
    revised = (policy_fp32 - weight * (dsm.float() - target.float())).detach()
    return (policy_fp32 - revised).square()


def revised_velocity_loss(
    policy: torch.Tensor,
    dsm: torch.Tensor,
    target: torch.Tensor,
    advantage: torch.Tensor,
    clip: float,
) -> torch.Tensor:
    """Match the detached iTDM revision with one signed reward per sample."""
    return _revised_velocity_squared_error(policy, dsm, target, advantage, clip).mean()


def _require_component_order(
    state: LatentState,
    expected_names: tuple[str, ...],
    *,
    identifier: str,
) -> None:
    if state.component_names != expected_names:
        raise ValueError(
            f"iTDM expected {identifier} component order {expected_names}, "
            f"received {state.component_names}"
        )


class ITDMTrainer(BaseTrainer):
    """Fit an online DSM before revising the rollout policy on the same perturbations."""

    paradigm = "decoupled"
    execution_contract = ONLINE_EXECUTION_CONTRACT
    context_parallel_training_capability: ClassVar[ContextParallelTrainingCapability] = (
        ContextParallelTrainingCapability()
    )

    def _declare_model_variants(self) -> None:
        """Seed the DSM role from the policy once the roles hold final weights.

        Upstream iTDM initializes ``fake`` from the policy *after* placing the policy
        weights, so a warm start fits the score to the policy it will revise. Full
        variants clone the base module during materialization, while LoRA adapters
        initialize freshly and must copy the base adapter weights. The base
        declaration restores whichever roles the checkpoint provides first; only a
        role the checkpoint omits still needs seeding.
        """
        super()._declare_model_variants()
        if "fake" in self.restored_training_roles:
            return
        registry = self.adapter.component_variant_registry
        policy = registry.base_variant
        get_spec = getattr(registry, "get_spec", None)
        storage_mode = get_spec("fake").storage_mode if callable(get_spec) else "lora"
        if storage_mode == "full":
            # Full-finetune variants already clone the base module during
            # materialization (including lazy checkpoint-backed FSDP2 slices),
            # so reading or copying parameters here would break sharded loading.
            return
        base = {
            (record.component_name, record.parameter_name): record.parameter
            for record in registry.parameter_records(policy)
        }
        with torch.no_grad():
            for record in registry.parameter_records("fake"):
                key = (
                    record.component_name,
                    _policy_parameter_name(
                        record.parameter_name,
                        "fake",
                        policy,
                        storage_mode=storage_mode,
                    ),
                )
                source = base.get(key)
                if source is None:
                    raise ValueError(
                        f"iTDM expected policy parameter {key[0]}.{key[1]} as the counterpart "
                        f"for fake parameter {record.component_name}.{record.parameter_name}, "
                        f"received none among {len(base)} policy parameters"
                    )
                record.parameter.copy_(source)

    def _optimizer_args_for_role(self, role_name):
        return resolve_role_optimizer_args(
            role_name,
            self.config.optimizer_args.get_by_name(role_name),
            self.training_args.default_role_optimizers(),
            algorithm_name="iTDM",
        )

    def sample(self) -> list[BaseSample]:
        return self.generate_samples(
            reward_buffer=self.reward_buffer, compute_log_prob=False, trajectory_indices=[-1]
        )

    def _rollout_primary_timesteps(self, batch: StackedSampleBatch, index: int) -> torch.Tensor:
        """Read the primary rollout timestep at ``index`` from structured or legacy storage."""
        trajectory = batch.get("trajectory")
        if trajectory is not None:
            if not isinstance(trajectory, StructuredTrajectory):
                raise TypeError(
                    "expected StructuredTrajectory or None for batch['trajectory'], "
                    f"received {type(trajectory).__name__}"
                )
            primary = self.adapter.trajectory_component_order[0]
            if primary not in trajectory.components:
                raise ValueError(
                    f"iTDM expected primary component {primary!r} in StructuredTrajectory, "
                    f"received {tuple(trajectory.components)}"
                )
            schedule = trajectory.components[primary].timesteps
            source = f"trajectory.components[{primary!r}].timesteps"
        else:
            schedule = batch.get("timesteps")
            source = "batch['timesteps']"
            if not isinstance(schedule, torch.Tensor):
                raise TypeError(
                    f"iTDM expected torch.Tensor {source}, received {type(schedule).__name__}"
                )
        if schedule.ndim != 2 or not (0 <= index < schedule.shape[1]):
            raise ValueError(
                f"iTDM expected 2D {source} covering index {index}, "
                f"received shape {tuple(schedule.shape)}"
            )
        return schedule[:, index]

    def _role_forward_kwargs(self, batch: StackedSampleBatch, role: str) -> dict[str, Any]:
        """Build forward kwargs for one iTDM role; ``fake`` stays unconditional/neutral."""
        kwargs: dict[str, Any] = dict(replay_forward_kwargs(self.training_args, batch))
        if role == "fake":
            overrides = getattr(
                self.adapter,
                "offline_training_forward_overrides",
                {"guidance_scale": 1.0},
            )
            kwargs.update(overrides)
        kwargs["noise_level"] = 0.0
        return kwargs

    def _predict_velocity(
        self,
        *,
        batch: StackedSampleBatch,
        state: LatentState,
        times: ComponentTimes,
        role: str,
    ) -> LatentState:
        """Predict velocity inside one DDP reducer iteration for multi-pass guidance models."""
        forward_kwargs = self._role_forward_kwargs(batch, role)

        def call_forward() -> LatentState:
            output = self.adapter.forward_state(
                batch=batch,
                state=state,
                times=times,
                compute_log_prob=False,
                return_fields=("velocity",),
                **forward_kwargs,
            )
            return require_velocity(output, algorithm_name="iTDM", role_name=role)

        bundle = getattr(self, "model_bundle", None)
        if not isinstance(bundle, DistributedDataParallel):
            return call_forward()

        expected_names = self.adapter.trajectory_component_order

        def predict():
            velocity = call_forward()
            _require_component_order(velocity, expected_names, identifier=f"{role} velocity")
            return tuple(velocity.components[name] for name in expected_names)

        values = composed_forward(bundle, predict)
        return LatentState(
            dict(zip(expected_names, values, strict=True)),
            active_masks=state.active_masks,
        )

    def _reduce_squared_errors(
        self,
        squared_errors: Mapping[str, torch.Tensor],
        *,
        state: LatentState,
    ) -> torch.Tensor:
        """Average active-masked squared errors per component, weighting modalities equally.

        Matches DiffusionART's multi-modal reduction: single-component models reduce
        identically to a plain active-element mean, while joint audio-video models
        prevent a much larger video latent from overwhelming audio gradients.
        """
        component_means = self.adapter.reduce_component_latent_values(
            squared_errors,
            state=state,
        )
        return torch.stack(
            [component_means[name] for name in self.adapter.trajectory_component_order]
        ).mean()

    def optimize(self, samples: list[BaseSample]) -> None:
        args = self.training_args
        size = args.per_device_batch_size
        gas = args.gradient_accumulation_steps
        if (
            not samples
            or len(samples) % size
            or (len(samples) // size * args.num_train_timesteps) % gas
        ):
            raise ValueError(
                f"iTDM cannot partition {len(samples)} samples into batch={size}, GAS={gas}"
            )
        self.adapter.train()
        for inner in range(args.num_inner_epochs):
            ordered_samples = self._order_samples_for_optimize(samples, inner)
            # All ranks use the same time draw. Each logical data replica replays
            # its own keyed noise in both roles without caching GPU tensors.
            indices = torch.randperm(
                args.max_timestep_index + 1, generator=training_timestep_generator(self, inner, 0)
            )[: args.num_train_timesteps].tolist()
            work = [(start, index) for start in range(0, len(samples), size) for index in indices]
            roles = self._role_update_plan().phases
            for phase in roles:
                if phase.role_name == "generator" and (self.epoch + 1) % args.ttur:
                    continue
                loss_fn = partial(self._loss, ordered_samples, inner, phase.role_name)
                for offset in range(0, len(work), gas):
                    run_role_phase(self, phase.role_name, work[offset : offset + gas], loss_fn)
                record_distillation_metric(
                    self,
                    f"train/{phase.role_name}_step",
                    self.optimization_roles[phase.role_name].step,
                )
        log_distillation_metrics(self)

    def _loss(self, samples, inner, role, item):
        start, index = item
        args = self.training_args
        device = self.accelerator.device
        # Replay consumes conditioning and the terminal latent. Stripping decoded media
        # avoids staging images, videos, or audio waveforms onto GPU across both phases.
        replay = [
            replace(sample, image=None, video=None, audio=None)
            for sample in samples[start : start + args.per_device_batch_size]
        ]
        batch = move_and_stack_samples(replay, device)
        clean = self.adapter.get_terminal_state(batch)
        times = self.adapter.build_training_component_times(
            self._rollout_primary_timesteps(batch, index),
            batch=batch,
        )
        _, replica_rank = data_parallel_geometry(self.accelerator)
        rng = create_generator(
            args.seed,
            self.epoch,
            inner,
            start,
            index,
            replica_rank,
            device=device,
        )
        noised = self.adapter.add_forward_process_noise(clean, times, generator=rng)
        expected_names = self.adapter.trajectory_component_order
        target = noised.target_velocity
        _require_component_order(target, expected_names, identifier="target velocity")

        dsm: LatentState | None = None
        ref: LatentState | None = None
        if role == "generator":
            query = partial(
                query_score_velocity,
                self.adapter,
                batch,
                noised.state,
                times,
                autocast=self.autocast,
                algorithm_name="iTDM",
            )
            dsm = query(role_name="fake", forward_kwargs=self._role_forward_kwargs(batch, "fake"))
            _require_component_order(dsm, expected_names, identifier="fake velocity")
            if args.kl_beta:
                ref = query(
                    role_name="reference",
                    forward_kwargs=self._role_forward_kwargs(batch, "reference"),
                )
                _require_component_order(ref, expected_names, identifier="reference velocity")

        with self.autocast():
            velocity = self._predict_velocity(
                batch=batch,
                state=noised.state,
                times=times,
                role=role,
            )
        _require_component_order(velocity, expected_names, identifier=f"{role} velocity")

        if role == "fake":
            fake_errors = {
                name: (velocity.components[name].float() - target.components[name].float()).square()
                for name in expected_names
            }
            return self._reduce_squared_errors(fake_errors, state=noised.state)

        assert dsm is not None
        advantage = batch["advantage"]
        revision_errors = {
            name: _revised_velocity_squared_error(
                velocity.components[name],
                dsm.components[name],
                target.components[name],
                advantage,
                args.advantage_clip_range,
            )
            for name in expected_names
        }
        loss = self._reduce_squared_errors(revision_errors, state=noised.state)
        if args.kl_beta:
            assert ref is not None
            reference_errors = {
                name: (velocity.components[name].float() - ref.components[name].float()).square()
                for name in expected_names
            }
            reference_loss = self._reduce_squared_errors(reference_errors, state=noised.state)
            record_distillation_metric(self, "train/reference_velocity_mse", reference_loss)
            loss = loss + args.kl_beta * reference_loss
        return loss
