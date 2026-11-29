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

"""Model-agnostic Euler ODE acquisition, unrolling, and reward-gradient optimization."""

from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.nn.parallel import DistributedDataParallel

from ...models.model_bundle import composed_forward
from ...models.trajectory_bridge import resolve_replay_projection_times
from ...models.trajectory_bridge.masks import _expand_active_mask
from ...samples import (
    BaseSample,
    ComponentTimes,
    LatentState,
    StackedSampleBatch,
    StructuredTrajectory,
)
from ...scheduler.flow_match_euler_discrete import FlowMatchEulerDiscreteSDEScheduler
from ...scheduler.minimax_h3 import MiniMaxH3SDEScheduler
from ...scheduler.unipc_multistep import UniPCMultistepSDEScheduler
from .forward_kwargs import replay_forward_kwargs
from .reward_gradient import reward_source_names

if TYPE_CHECKING:
    from ..abc import BaseTrainer

ADMITTED_EULER_ODE_SCHEDULERS = (
    FlowMatchEulerDiscreteSDEScheduler,
    UniPCMultistepSDEScheduler,
    MiniMaxH3SDEScheduler,
)


def validate_euler_ode_schedulers(adapter: Any, *, algorithm_name: str) -> None:
    """Validate that every component scheduler is an admitted Euler flow ODE scheduler.

    Args:
        adapter: Model adapter owning one or more component schedulers.
        algorithm_name: Human-readable algorithm label for error reporting.

    Raises:
        ValueError: If any component scheduler is unsupported or not configured for ODE dynamics.
    """
    scheduler_group = getattr(adapter, "scheduler_group", None)
    if scheduler_group is not None:
        schedulers = tuple((name, scheduler_group[name]) for name in scheduler_group.names)
    else:
        schedulers = (("latent", adapter.scheduler),)

    for component, scheduler in schedulers:
        dynamics_type = getattr(scheduler, "dynamics_type", None)
        if not isinstance(scheduler, ADMITTED_EULER_ODE_SCHEDULERS) or dynamics_type != "ODE":
            raise ValueError(
                f"{algorithm_name} requires an admitted flow ODE scheduler "
                f"({tuple(cls.__name__ for cls in ADMITTED_EULER_ODE_SCHEDULERS)}) with "
                f"dynamics_type='ODE', received component={component!r} with "
                f"{type(scheduler).__name__} and dynamics_type={dynamics_type!r}"
            )


@dataclass(frozen=True)
class EulerSchedule:
    """Per-component Euler ODE coordinate schedule for one collated batch."""

    component_order: tuple[str, ...]
    timesteps: Mapping[str, torch.Tensor]
    sigmas: Mapping[str, torch.Tensor] | None
    num_steps: int
    has_terminal_boundary: bool

    def times_at(self, index: int, *, terminal: bool = False) -> ComponentTimes:
        """Build transition coordinates for zero-based denoising step ``index``.

        Args:
            index: Zero-based transition index in ``[0, num_steps - 1]``.
            terminal: When ``True``, force the next coordinate to terminal zero.

        Returns:
            Ordered per-component transition coordinates.
        """
        if type(index) is not int or not 0 <= index < self.num_steps:
            raise ValueError(
                f"expected step index in [0, {self.num_steps - 1}], received {index!r}"
            )
        use_zero_next = terminal or (not self.has_terminal_boundary and index + 1 >= self.num_steps)
        current_timestep = {name: self.timesteps[name][:, index] for name in self.component_order}
        next_timestep = {
            name: (
                torch.zeros_like(current_timestep[name])
                if use_zero_next
                else self.timesteps[name][:, index + 1]
            )
            for name in self.component_order
        }
        if self.sigmas is None:
            return ComponentTimes(timestep=current_timestep, next_timestep=next_timestep)
        current_sigma = {name: self.sigmas[name][:, index] for name in self.component_order}
        next_sigma = {
            name: (
                torch.zeros_like(current_sigma[name])
                if use_zero_next
                else self.sigmas[name][:, index + 1]
            )
            for name in self.component_order
        }
        return ComponentTimes(
            timestep=current_timestep,
            next_timestep=next_timestep,
            sigma=current_sigma,
            next_sigma=next_sigma,
        )


def detach_latent_state(state: LatentState) -> LatentState:
    """Return a detached copy of ``state`` while preserving static active masks."""
    if not isinstance(state, LatentState):
        raise TypeError(f"expected LatentState, received {type(state).__name__}")
    return LatentState(
        {name: tensor.detach() for name, tensor in state.components.items()},
        active_masks=state.active_masks,
    )


def extract_euler_initial_state_and_schedule(
    adapter: Any, batch: StackedSampleBatch
) -> tuple[LatentState, EulerSchedule]:
    """Extract the initial ``LatentState`` and per-component schedule from a batch.

    Supports both ``StructuredTrajectory`` multi-component batches (e.g. LTX-2 and
    MiniMax-H3) and legacy single-component ``all_latents``/``timesteps`` batches.

    Args:
        adapter: Model adapter declaring ``trajectory_component_order``.
        batch: Collated sample batch containing initial state 0 and its schedule.

    Returns:
        Tuple ``(initial_state, schedule)``.
    """
    expected_order = tuple(adapter.trajectory_component_order)
    trajectory = batch.get("trajectory")
    if trajectory is not None:
        if not isinstance(trajectory, StructuredTrajectory):
            raise TypeError(
                "expected StructuredTrajectory or None for batch['trajectory'], "
                f"received {type(trajectory).__name__}"
            )
        if trajectory.component_names != expected_order:
            raise ValueError(
                f"expected trajectory_component_order {expected_order}, "
                f"received structured components {trajectory.component_names}"
            )
        initial_components: dict[str, torch.Tensor] = {}
        timesteps: dict[str, torch.Tensor] = {}
        sigmas: dict[str, torch.Tensor] = {}
        sigma_flags: list[bool] = []
        mask_flags: list[bool] = []
        active_masks: dict[str, torch.Tensor] = {}
        num_steps: int | None = None
        for name in expected_order:
            component = trajectory.components[name]
            if component.state_index_map.ndim != 1 or component.state_index_map.shape[0] < 1:
                raise ValueError(
                    f"expected 1-D non-empty state_index_map for component {name!r}, "
                    f"received shape {tuple(component.state_index_map.shape)}"
                )
            pos0 = int(component.state_index_map[0].item())
            if pos0 < 0 or pos0 >= component.states.shape[1]:
                raise ValueError(
                    f"component {name!r} initial rollout position 0 is missing or out of bounds "
                    f"(stored index {pos0}, stored length {component.states.shape[1]})"
                )
            if component.timesteps.ndim != 2 or component.timesteps.shape[1] < 2:
                raise ValueError(
                    f"expected structured component {name!r} timesteps shape (B, T + 1) with T >= 1, "
                    f"received {tuple(component.timesteps.shape)}"
                )
            component_steps = int(component.timesteps.shape[1] - 1)
            if num_steps is None:
                num_steps = component_steps
            elif component_steps != num_steps:
                raise ValueError(
                    f"expected matching transition counts across components, received "
                    f"{component_steps} for {name!r} vs {num_steps}"
                )
            initial_components[name] = component.states[:, pos0]
            timesteps[name] = component.timesteps
            has_sigma = component.sigmas is not None
            sigma_flags.append(has_sigma)
            if has_sigma:
                if component.sigmas.shape != component.timesteps.shape:
                    raise ValueError(
                        f"expected component {name!r} sigmas shape {tuple(component.timesteps.shape)}, "
                        f"received {tuple(component.sigmas.shape)}"
                    )
                sigmas[name] = component.sigmas
            has_mask = component.active_mask is not None
            mask_flags.append(has_mask)
            if has_mask:
                active_masks[name] = component.active_mask
        if len(set(sigma_flags)) != 1:
            raise ValueError(
                f"expected all structured components {expected_order} to provide sigmas or none, "
                f"received {dict(zip(expected_order, sigma_flags, strict=True))}"
            )
        if len(set(mask_flags)) != 1:
            raise ValueError(
                f"expected all structured components {expected_order} to provide active_mask or "
                f"none, received {dict(zip(expected_order, mask_flags, strict=True))}"
            )
        assert num_steps is not None
        return (
            LatentState(
                initial_components,
                active_masks=active_masks if mask_flags[0] else None,
            ),
            EulerSchedule(
                component_order=expected_order,
                timesteps=timesteps,
                sigmas=sigmas if sigma_flags[0] else None,
                num_steps=num_steps,
                has_terminal_boundary=True,
            ),
        )

    if expected_order != ("latent",):
        raise ValueError(
            f"expected StructuredTrajectory for multi-component adapter with "
            f"trajectory_component_order={expected_order}, received batch['trajectory']=None"
        )
    all_latents = batch.get("all_latents")
    raw_timesteps = batch.get("timesteps")
    if not isinstance(all_latents, torch.Tensor) or not isinstance(raw_timesteps, torch.Tensor):
        raise TypeError(
            "expected torch.Tensor 'all_latents' and 'timesteps' in legacy Euler batch, "
            f"received all_latents={type(all_latents).__name__}, "
            f"timesteps={type(raw_timesteps).__name__}"
        )
    if raw_timesteps.ndim != 2 or raw_timesteps.shape[1] < 1:
        raise ValueError(
            f"expected legacy timesteps shape (B, T) with T >= 1, received {tuple(raw_timesteps.shape)}"
        )
    latent_index_map = batch.get("latent_index_map")
    if latent_index_map is not None:
        if not isinstance(latent_index_map, torch.Tensor) or latent_index_map.ndim != 1:
            raise TypeError(
                "expected 1-D torch.Tensor latent_index_map, received "
                f"{type(latent_index_map).__name__}"
            )
        pos0 = int(latent_index_map[0].item())
        if pos0 < 0 or pos0 >= all_latents.shape[1]:
            raise ValueError(
                f"legacy initial rollout position 0 is missing or out of bounds "
                f"(stored index {pos0}, stored length {all_latents.shape[1]})"
            )
    else:
        pos0 = 0
    return (
        LatentState({"latent": all_latents[:, pos0]}),
        EulerSchedule(
            component_order=("latent",),
            timesteps={"latent": raw_timesteps},
            sigmas=None,
            num_steps=int(raw_timesteps.shape[1]),
            has_terminal_boundary=False,
        ),
    )


def euler_schedule_length(adapter: Any, batch: StackedSampleBatch) -> int:
    """Return the number of Euler transitions ``T`` in a collated batch."""
    _, schedule = extract_euler_initial_state_and_schedule(adapter, batch)
    return schedule.num_steps


def project_live_clean_state(
    adapter: Any,
    batch: StackedSampleBatch,
    state: LatentState,
    velocity: LatentState,
    times: ComponentTimes,
) -> LatentState:
    """Project a live state to clean data while preserving inactive masked tokens."""
    projection_times = resolve_replay_projection_times(
        adapter, times.per_sample(state.batch_size), batch=batch
    )
    clean = adapter.project_velocity_to_clean_state(state, projection_times, velocity)
    if clean.active_masks is not None:
        clean = LatentState(
            {
                name: torch.where(
                    _expand_active_mask(
                        clean.active_masks[name],
                        value,
                        component=name,
                        operation="euler clean projection",
                    ),
                    value,
                    state.components[name].to(value.dtype),
                )
                for name, value in clean.components.items()
            },
            active_masks=clean.active_masks,
        )
    return clean


def step_live_euler_state(
    adapter: Any,
    state: LatentState,
    velocity: LatentState,
    times: ComponentTimes,
    *,
    initial_dtypes: Mapping[str, torch.dtype],
) -> LatentState:
    """Advance ``state`` by one ODE step per component while keeping live state gradients.

    When the denoiser ran on a detached state (DRTune ``parameters``/``none`` modes),
    stepping the live ``state`` with the returned ``velocity`` preserves the direct
    state skip-connection derivatives while keeping the denoiser input Jacobian zero.
    """
    scheduler_group = getattr(adapter, "scheduler_group", None)
    next_components: dict[str, torch.Tensor] = {}
    for name in adapter.trajectory_component_order:
        scheduler = scheduler_group[name] if scheduler_group is not None else adapter.scheduler
        live_latent = state.components[name]
        comp_velocity = velocity.components[name]
        step_kwargs: dict[str, Any] = {
            "timestep": times.timestep[name],
            "latents": live_latent,
            "timestep_next": times.next_timestep[name],
            "compute_log_prob": False,
            "return_dict": True,
            "return_kwargs": ["next_latents"],
            "noise_level": 0.0,
        }
        if isinstance(scheduler, MiniMaxH3SDEScheduler):
            # Match step_h3_components: align velocity precision to storage state dtype
            # and pass authoritative component sigmas directly.
            comp_velocity = comp_velocity.to(live_latent.dtype)
            if times.sigma is not None and times.next_sigma is not None:
                step_kwargs["sigma"] = times.sigma[name]
                step_kwargs["sigma_next"] = times.next_sigma[name]
        stepped = scheduler.step(velocity=comp_velocity, **step_kwargs).next_latents
        if state.active_masks is not None:
            mask = _expand_active_mask(
                state.active_masks[name],
                stepped,
                component=name,
                operation="euler reward step",
            )
            stepped = torch.where(mask, stepped, live_latent.to(stepped.dtype))
        next_components[name] = adapter.cast_latents(stepped, default_dtype=initial_dtypes[name])
    return LatentState(next_components, active_masks=state.active_masks)


def acquire_euler_inputs(trainer: BaseTrainer) -> list[BaseSample]:
    """Acquire native initial noise, conditioning, and schedule for Euler unrolling."""
    inference_params = inspect.signature(trainer.adapter.inference).parameters
    extra_kwargs = {"initial_state_only": True} if "initial_state_only" in inference_params else {}
    return trainer.generate_samples(
        reward_buffer=None,
        compute_log_prob=False,
        trajectory_indices=[0],
        **extra_kwargs,
    )


def sample_euler_endpoint(
    trainer: BaseTrainer,
    batch: StackedSampleBatch,
    unroll: Callable[
        [LatentState, EulerSchedule, Callable[..., LatentState]],
        LatentState,
    ],
) -> LatentState:
    """Run the trainer's derivative policy through the adapter's native Euler forward."""
    initial_state, schedule = extract_euler_initial_state_and_schedule(trainer.adapter, batch)
    component_order = schedule.component_order
    initial_dtypes = {name: tensor.dtype for name, tensor in initial_state.components.items()}
    kwargs = replay_forward_kwargs(trainer, batch)

    def advance(
        state: LatentState,
        times: ComponentTimes,
        *,
        prediction_gradients: str = "full",
        project_clean: bool = False,
    ) -> LatentState:
        if prediction_gradients not in ("full", "parameters", "none"):
            raise ValueError(
                "expected prediction_gradients in ('full', 'parameters', 'none'), "
                f"received {prediction_gradients!r}"
            )
        if prediction_gradients == "full":
            result = trainer.adapter.forward_state(
                batch=batch,
                state=state,
                times=times,
                compute_log_prob=False,
                return_fields=("velocity",) if project_clean else ("next_latents",),
                noise_level=0.0,
                **kwargs,
            )
            if project_clean:
                return project_live_clean_state(
                    trainer.adapter, batch, state, result.velocity, times
                )
            return LatentState(
                {
                    name: trainer.adapter.cast_latents(
                        result.next_state.components[name], default_dtype=initial_dtypes[name]
                    )
                    for name in component_order
                },
                active_masks=state.active_masks,
            )

        # Decoupled denoiser gradients (DRTune): the denoiser sees detached inputs
        # (zero input Jacobian) with parameter gradients enabled only on selected steps,
        # while the live state carries direct skip-connection derivatives forward.
        detached_state = detach_latent_state(state)
        with torch.set_grad_enabled(torch.is_grad_enabled() and prediction_gradients != "none"):
            result = trainer.adapter.forward_state(
                batch=batch,
                state=detached_state,
                times=times,
                compute_log_prob=False,
                return_fields=("velocity",),
                noise_level=0.0,
                **kwargs,
            )
        if project_clean:
            return project_live_clean_state(trainer.adapter, batch, state, result.velocity, times)
        return step_live_euler_state(
            trainer.adapter, state, result.velocity, times, initial_dtypes=initial_dtypes
        )

    def sample_state() -> LatentState:
        return unroll(initial_state, schedule, advance)

    if isinstance(trainer.model_bundle, DistributedDataParallel):

        def sample_tensors() -> tuple[torch.Tensor, ...]:
            endpoint_state = sample_state()
            return tuple(endpoint_state.components[name] for name in component_order)

        values = composed_forward(trainer.model_bundle, sample_tensors)
        return LatentState(
            dict(zip(component_order, values, strict=True)),
            active_masks=initial_state.active_masks,
        )
    return sample_state()


def optimize_euler_reward(
    trainer: BaseTrainer,
    samples: list[BaseSample],
    sample_endpoint: Callable[[StackedSampleBatch, int, int], tuple[LatentState, dict[str, int]]],
) -> None:
    """Optimize one terminal reward graph per accumulated microbatch."""
    loss_info = defaultdict(list)
    trainer.adapter.train()
    for inner_epoch in range(trainer.training_args.num_inner_epochs):
        ordered = trainer._order_samples_for_optimize(samples, inner_epoch)
        for batch_index, batch in enumerate(
            trainer._iter_prefetched_batches(ordered, trainer.training_args.per_device_batch_size)
        ):
            with trainer.accumulate_gradients():
                with trainer.autocast():
                    endpoint, sampling_metrics = sample_endpoint(batch, inner_epoch, batch_index)
                    media = trainer.adapter.decode_differentiable_state(endpoint, batch=batch)
                feedback = trainer.differentiable_feedback(
                    prompt=list(batch["prompt"]),
                    source_names=reward_source_names(trainer.config.data_args, batch.samples),
                    **media,
                )
                terms = []
                for name, scores in feedback.scores.items():
                    terms.append(-(scores * feedback.weights[name]).mean())
                    loss_info[f"reward/{name}"].append(scores.detach().mean())
                loss = torch.stack(terms).sum()
                loss_info["loss"].append(loss.detach())
                for name, value in sampling_metrics.items():
                    loss_info[name].append(loss.new_tensor(value, dtype=torch.float32))
                trainer._backward_full_output_loss(loss)
                trainer.log_train_samples(batch.samples, media=media, rewards=feedback.scores)
                if trainer.accelerator.sync_gradients:
                    loss_info = trainer._apply_optimizer_step(loss_info)
