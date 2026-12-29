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

import functools

# src/flow_factory/scheduler/unipc_multistep.py
import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils.outputs import BaseOutput
from diffusers.utils.torch_utils import randn_tensor

from ..contracts.replay import ReplaySteps
from ..utils.base import to_broadcast_tensor
from ..utils.logger_utils import setup_logger
from ..utils.noise_schedule import flow_match_sigma
from .abc import SDESchedulerMixin, SDESchedulerOutput, stable_mean_except_batch

logger = setup_logger(__name__)


@dataclass
class UniPCMultistepSDESchedulerOutput(SDESchedulerOutput):
    pass


class UniPCMultistepSDEScheduler(UniPCMultistepScheduler, SDESchedulerMixin):
    """UniPC scheduler with SDE sampling support for RL fine-tuning.

    Extends UniPCMultistepScheduler with:
    - Stochastic sampling via configurable noise injection
    - Log probability computation for policy gradient methods
    - Train/eval mode switching

    Args:
        noise_level: Noise scaling factor for SDE sampling. Default 0.7.
        sde_steps: Indices of steps to apply SDE noise. Default all steps except the last.
        num_sde_steps: Number of SDE steps to sample per rollout. Default all ``sde_steps``.
        seed: Random seed for selecting SDE steps.
        dynamics_type: "Flow-SDE", "Dance-SDE", "CPS", or "ODE". Default "Flow-SDE".
        **kwargs: Forwarded to ``UniPCMultistepScheduler``.
    """

    def __init__(
        self,
        noise_level: float = 0.7,
        sde_steps: Optional[Union[int, list, torch.Tensor]] = None,
        num_sde_steps: Optional[int] = None,
        seed: int = 42,
        dynamics_type: Literal["Flow-SDE", "Dance-SDE", "CPS", "ODE"] = "Flow-SDE",
        replay_steps: ReplaySteps = "auto",
        num_replay_steps: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.noise_level = noise_level

        assert self.noise_level >= 0, "Noise level must be non-negative."

        self._sde_steps = (
            torch.tensor(sde_steps, dtype=torch.int64) if sde_steps is not None else None
        )
        self._num_sde_steps = num_sde_steps
        self.seed = seed
        self.dynamics_type = dynamics_type
        self._is_eval = False
        self.set_replay_steps(replay_steps, num_replay_steps)

    @property
    def is_eval(self):
        return self._is_eval

    def eval(self):
        """Apply ODE sampling with noise_level = 0."""
        self._is_eval = True

    def train(self, mode: bool = True):
        """Apply SDE sampling."""
        self._is_eval = not mode

    def rollout(self, mode: bool = True):
        """Apply SDE rollout sampling."""
        self.train(mode=mode)

    @property
    def sde_steps(self) -> torch.Tensor:
        """Return the step indices eligible for SDE noise injection."""
        if self._sde_steps is not None:
            if not isinstance(self._sde_steps, torch.Tensor):
                self._sde_steps = torch.tensor(self._sde_steps, dtype=torch.int64)
            return self._sde_steps

        # Default: all steps except the last one
        return torch.arange(0, len(self.timesteps) - 1, dtype=torch.int64)

    @property
    def num_sde_steps(self) -> int:
        """Return the number of training steps with SDE noise."""
        if self._num_sde_steps is not None:
            return self._num_sde_steps

        # Default: all train steps
        return len(self.sde_steps)

    @property
    def current_sde_steps(self) -> torch.Tensor:
        """Return the current SDE step indices under ``self.seed``.

        Randomly selects ``num_sde_steps`` indices from ``sde_steps``, or returns all of
        ``sde_steps`` when ``num_sde_steps`` covers them.
        """
        if self.num_sde_steps >= len(self.sde_steps):
            return self.sde_steps
        return self.select_random_step_indices(self.sde_steps, self.num_sde_steps)

    def get_train_timesteps(self) -> torch.Tensor:
        """Return the timesteps at ``replay_step_indices``."""
        return self.timesteps[self.replay_step_indices]

    def get_train_sigmas(self) -> torch.Tensor:
        """Return the sigmas at ``replay_step_indices``."""
        return self.sigmas[self.replay_step_indices]

    def get_noise_levels(self) -> torch.Tensor:
        """Return noise levels on all timesteps, non-zero only at ``current_sde_steps``."""
        noise_levels = torch.zeros_like(self.timesteps, dtype=torch.float32)
        noise_levels[self.current_sde_steps] = self.noise_level
        return noise_levels

    def get_noise_level_for_timestep(
        self, timestep: Union[float, torch.Tensor]
    ) -> Union[float, torch.Tensor]:
        """Return the noise level for a specific timestep or a batch of timesteps."""
        if not isinstance(timestep, torch.Tensor) or timestep.ndim == 0:
            t = timestep.item() if isinstance(timestep, torch.Tensor) else timestep
            timestep_index = self.index_for_timestep(t)
            return self.noise_level if timestep_index in self.current_sde_steps else 0.0

        indices = torch.tensor([self.index_for_timestep(t.item()) for t in timestep])
        mask = torch.isin(indices, self.current_sde_steps)
        return torch.where(mask, self.noise_level, 0.0).to(timestep.dtype)

    def get_noise_level_for_sigma(
        self, sigma: Union[float, torch.Tensor]
    ) -> Union[float, torch.Tensor]:
        """Return the noise level for a specific sigma or a batch of sigmas."""
        # Convert scalar sigma to tensor for unified processing
        if not isinstance(sigma, torch.Tensor):
            sigma_tensor = torch.tensor([sigma], device=self.sigmas.device, dtype=self.sigmas.dtype)
            is_scalar = True
        else:
            sigma_tensor = sigma
            is_scalar = False

        # Find matching indices in self.sigmas for each input sigma
        # (num_input_sigmas, 1) == (1, num_scheduler_sigmas)
        match_mask = sigma_tensor.unsqueeze(-1) == self.sigmas.unsqueeze(0)

        # Check if all input sigmas have a match in scheduler sigmas
        if not match_mask.any(dim=-1).all():
            missing_sigmas = sigma_tensor[~match_mask.any(dim=-1)]
            raise ValueError(f"Sigmas {missing_sigmas} not found in scheduler sigmas.")

        # Get the first matching index for each input sigma
        indices = match_mask.int().argmax(dim=-1)

        # Check if these indices are in the current SDE steps
        sde_mask = torch.isin(indices, self.current_sde_steps.to(indices.device))

        # Return noise_level or 0.0 based on the mask
        result = torch.where(
            sde_mask,
            torch.tensor(self.noise_level, device=sigma_tensor.device, dtype=sigma_tensor.dtype),
            torch.tensor(0.0, device=sigma_tensor.device, dtype=sigma_tensor.dtype),
        )

        return result.item() if is_scalar else result

    def stretch_shift_to_terminal(self, t: np.ndarray) -> np.ndarray:
        """Stretch the shifted flow sigmas so the schedule ends at ``config.shift_terminal``.

        A schedule whose final sigma is 1, such as the one-step schedule ``[1.0]``, has
        no interval to rescale and is returned unchanged.

        Args:
            t: Shifted sigmas in schedule order.

        Returns:
            Sigmas whose final value equals ``config.shift_terminal``, or ``t`` itself when
            its final sigma is 1.
        """
        if self._ends_at_unit_sigma(t):
            return t
        return super().stretch_shift_to_terminal(t)

    # Keep the Diffusers signature visible: pipelines inspect it for ``sigmas``/``timesteps``.
    @functools.wraps(UniPCMultistepScheduler.set_timesteps)
    def set_timesteps(self, *args: Any, **kwargs: Any) -> None:
        """Set the schedule as Diffusers does, then reject non-finite values.

        Args:
            *args: Positional arguments of the Diffusers ``set_timesteps``.
            **kwargs: Keyword arguments of the Diffusers ``set_timesteps``.
        """
        super().set_timesteps(*args, **kwargs)
        self._require_finite_schedule()

    def set_seed(self, seed: int):
        """Set the random seed for noise steps."""
        self.seed = seed

    def step(
        self,
        velocity: torch.Tensor,
        timestep: Union[int, float, torch.Tensor],
        latents: torch.Tensor,
        next_latents: Optional[torch.Tensor] = None,
        timestep_next: Optional[Union[float, torch.Tensor]] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        noise_level: Optional[Union[int, float, torch.Tensor]] = None,
        compute_log_prob: bool = True,
        return_dict: bool = True,
        return_kwargs: List[str] = [
            "next_latents",
            "next_latents_mean",
            "std_dev_t",
            "dt",
            "log_prob",
            "velocity",
        ],
        dynamics_type: Optional[Literal["Flow-SDE", "Dance-SDE", "CPS", "ODE"]] = None,
        sigma_max: Optional[float] = None,
    ) -> Union[UniPCMultistepSDESchedulerOutput, Tuple]:
        """SDE step for UniPC scheduler.

        Args:
            velocity (torch.FloatTensor): The predicted flow velocity field.
            timestep (int, float, or torch.Tensor): The current timestep.
            latents (torch.FloatTensor): The current latent tensor.
            next_latents (torch.FloatTensor, optional): If provided, use this as the next
                latents instead of sampling.
            timestep_next (float or torch.Tensor, optional): Next timestep. If provided,
                both sigmas come from ``flow_match_sigma`` instead of the schedule.
            generator (torch.Generator or list of torch.Generator, optional): SDE-step
                noise only. Rollout leaves this unset (constraint #12b); ``None`` uses
                the process RNG. Do not pass the ``inference`` / ``sample`` generator.
            noise_level (int, float, or torch.Tensor, optional): Noise scaling factor for
                SDE sampling. If None, inferred from ``sigma`` via
                ``get_noise_level_for_sigma``.
            compute_log_prob (bool): Whether to compute log probability of the step.
            return_dict (bool): Whether to return a UniPCMultistepSDESchedulerOutput or a tuple.
            return_kwargs (list of str): List of output fields to return in the output dataclass.
            dynamics_type (str, optional): "Flow-SDE", "Dance-SDE", "CPS", or "ODE". If None,
                uses scheduler's dynamics type.
            sigma_max (float, optional): Maximum sigma value for Flow-SDE dynamics.

        Returns:
            ``UniPCMultistepSDESchedulerOutput`` with the ``return_kwargs`` fields, or the
            tuple ``(next_latents, log_prob, next_latents_mean, std_dev_t, dt)`` when
            ``return_dict`` is False. In eval mode the parent UniPC step runs and an
            output with only ``next_latents`` set is returned regardless of ``return_dict``.
        """
        if timestep_next is None:
            # Get step index and the `timestep_next`
            if (
                isinstance(timestep, int)
                or isinstance(timestep, torch.IntTensor)
                or isinstance(timestep, torch.LongTensor)
            ):
                logger.warning(
                    "Passing integer indices (e.g. from `enumerate(timesteps)`) as timesteps to "
                    "`UniPCMultistepSDEScheduler.step()`, rather than one of the "
                    "`scheduler.timesteps` as a timestep."
                )
                step_index = [int(timestep)]  # (1,)
            elif isinstance(timestep, torch.Tensor):
                # Find step_index
                if timestep.ndim == 0:
                    # Scalar tensor
                    step_index = [self.index_for_timestep(timestep)]  # (1,)
                elif timestep.ndim == 1:
                    # Batched 1D tensor (B,)
                    step_index = [self.index_for_timestep(t) for t in timestep]
                else:
                    raise ValueError(
                        f"`timestep` must be a scalar or 1D tensor, got shape {tuple(timestep.shape)}. "
                        f"If using expanded timesteps (e.g. for Wan models), pass the original scalar timestep `t` instead."
                    )
            elif isinstance(timestep, float):
                step_index = [self.index_for_timestep(timestep)]  # (1, )
            else:
                raise TypeError(
                    f"`timestep` must be float, or torch.Tensor, got {type(timestep).__name__}."
                )

            # Update `timestep` and `timestep_next`
            timestep = self.timesteps[step_index]
            timestep_next = torch.as_tensor(
                [
                    (
                        self.timesteps[i + 1]
                        if i + 1 < len(self.timesteps)
                        else torch.tensor(0, device=timestep.device)
                    )
                    for i in step_index
                ],
                device=timestep.device,
            )
            # Update sigma
            sigma = self.sigmas[step_index]
            sigma_prev = self.sigmas[[i + 1 for i in step_index]]
        else:
            # `timestep_next` provided
            sigma = flow_match_sigma(torch.as_tensor(timestep, device=latents.device))
            sigma_prev = flow_match_sigma(torch.as_tensor(timestep_next, device=latents.device))

        # 0. Use super().step() for evaluation
        if self.is_eval:
            next_latents_mean = super().step(velocity, timestep, latents, return_dict=False)[0]
            return UniPCMultistepSDESchedulerOutput(next_latents=next_latents_mean)

        # 1. Numerical Preparation
        # Remember input dtype so we can quantize freshly-sampled next_latents
        # to the same precision that will be used during training (e.g. bfloat16).
        _input_dtype = latents.dtype
        velocity = velocity.float()
        latents = latents.float()
        if next_latents is not None:
            next_latents = next_latents.float()

        # 2. Prepare variables
        dynamics_type = dynamics_type or self.dynamics_type
        if self.is_eval or dynamics_type == "ODE":
            noise_level = 0.0
        elif noise_level is None:
            # Auto-infer the noise_level
            noise_level = self.get_noise_level_for_sigma(sigma)

        noise_level = to_broadcast_tensor(noise_level, latents)  # To (B, 1, 1)
        sigma = to_broadcast_tensor(sigma, latents)
        sigma_prev = to_broadcast_tensor(sigma_prev, latents)
        dt = sigma_prev - sigma  # dt is negative, (batch_size, 1, 1)

        # 3. Compute next sample
        if dynamics_type == "ODE":
            # ODE Sampling
            next_latents_mean = latents + velocity * dt
            # Match the storage-precision boundary used by inference while keeping a
            # float tensor attached to the training graph. Without this round-trip,
            # ODE replay compares an unquantized fp32 mean with the fp16/bf16 point
            # that rollout stored and fed into its next step.
            next_latents_mean = next_latents_mean.to(_input_dtype).float()
            std_dev_t = torch.zeros_like(sigma)

            if next_latents is None:
                next_latents = next_latents_mean

            if compute_log_prob:
                # ODE doesn't support log_prob computation, provide zero
                logger.warning(
                    f"`log_prob` is meaningless when `dynamics_type` is set `ODE`, setting to zero."
                )
                log_prob = torch.zeros(
                    (next_latents.shape[0]), dtype=next_latents.dtype, device=next_latents.device
                )

        elif dynamics_type == "Flow-SDE":
            # FlowGRPO sde
            sigma_max = sigma_max or self.sigmas[1].item()  # To avoid dividing by zero
            sigma_max = to_broadcast_tensor(sigma_max, latents)
            std_dev_t = (
                torch.sqrt(sigma / (1 - torch.where(sigma == 1.0, sigma_max, sigma))) * noise_level
            )  # (batch_size, 1, 1)

            next_latents_mean = (
                latents * (1 + std_dev_t**2 / (2 * sigma) * dt)
                + velocity * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
            )

            if next_latents is None:
                # Non-deterministic step, add noise to it
                variance_noise = randn_tensor(
                    velocity.shape,
                    generator=generator,
                    device=velocity.device,
                    dtype=velocity.dtype,
                )
                # Last term of Equation (9)
                next_latents = next_latents_mean + std_dev_t * torch.sqrt(-1 * dt) * variance_noise
                # Round-trip through storage dtype for train-inference consistency
                next_latents = next_latents.to(_input_dtype).float()

            if compute_log_prob:
                std_variance = std_dev_t * torch.sqrt(-1 * dt)
                log_prob = (
                    -((next_latents.detach() - next_latents_mean) ** 2) / (2 * std_variance**2)
                    - torch.log(std_variance)
                    - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
                )
                log_prob = stable_mean_except_batch(log_prob)

        elif dynamics_type == "Dance-SDE":
            pred_original_sample = latents - sigma * velocity
            std_dev_t = noise_level
            log_term = (
                0.5 * noise_level**2 * (latents - pred_original_sample * (1 - sigma)) / sigma**2
            )
            next_latents_mean = latents + (velocity + log_term) * dt
            if next_latents is None:
                variance_noise = randn_tensor(
                    velocity.shape,
                    generator=generator,
                    device=velocity.device,
                    dtype=velocity.dtype,
                )
                next_latents = next_latents_mean + std_dev_t * torch.sqrt(-1 * dt) * variance_noise
                # Round-trip through storage dtype for train-inference consistency
                next_latents = next_latents.to(_input_dtype).float()

            if compute_log_prob:
                std_variance = std_dev_t * torch.sqrt(-1 * dt)
                log_prob = (
                    (-((next_latents.detach() - next_latents_mean) ** 2) / (2 * std_variance**2))
                    - torch.log(std_variance)
                    - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
                )

                # mean along all but batch dimension
                log_prob = stable_mean_except_batch(log_prob)

        elif dynamics_type == "CPS":
            # FlowCPS
            std_dev_t = sigma_prev * torch.sin(noise_level * torch.pi / 2)
            x0 = latents - sigma * velocity
            x1 = latents + velocity * (1 - sigma)
            next_latents_mean = x0 * (1 - sigma_prev) + x1 * torch.sqrt(
                sigma_prev**2 - std_dev_t**2
            )

            if next_latents is None:
                variance_noise = randn_tensor(
                    velocity.shape,
                    generator=generator,
                    device=velocity.device,
                    dtype=velocity.dtype,
                )
                next_latents = next_latents_mean + std_dev_t * variance_noise
                # Round-trip through storage dtype for train-inference consistency
                next_latents = next_latents.to(_input_dtype).float()

            if compute_log_prob:
                log_prob = -((next_latents.detach() - next_latents_mean) ** 2)
                log_prob = stable_mean_except_batch(log_prob)

        if not compute_log_prob:
            log_prob = None  # Use None to save memory

        if not return_dict:
            return (next_latents, log_prob, next_latents_mean, std_dev_t, dt)

        d = {}
        for k in return_kwargs:
            if k in locals():
                d[k] = locals()[k]
            else:
                logger.warning(
                    f"Requested return keyword '{k}' is not available in the step output."
                )

        return UniPCMultistepSDESchedulerOutput.from_dict(d)
