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

"""Model-agnostic deterministic DPM-Solver++ 2M scheduler for flow prediction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import torch

from diffusers import DPMSolverMultistepScheduler

from ..contracts.scheduler import DPMPP_2M_SOLVER_CAPABILITIES, SolverCapabilities
from .abc import SDESchedulerMixin, SDESchedulerOutput

_SHIFT_META_KEYS = ("base_shift", "max_shift", "base_image_seq_len", "max_image_seq_len")


class FlowDPMpp2MScheduler(DPMSolverMultistepScheduler, SDESchedulerMixin):
    """Deterministic DPM-Solver++ 2M ODE rollout scheduler for standard flow prediction."""

    capabilities: ClassVar[SolverCapabilities] = DPMPP_2M_SOLVER_CAPABILITIES
    dynamics_type = "ODE"
    noise_level = 0.0
    num_sde_steps = 0

    def __init__(
        self,
        seed: int = 42,
        replay_steps: Any = "auto",
        *,
        num_train_timesteps: int = 1000,
        flow_shift: float = 3.0,
        use_dynamic_shifting: bool = False,
        time_shift_type: str = "exponential",
        shift_metadata: Mapping[str, Any] | None = None,
    ):
        super().__init__(
            num_train_timesteps=num_train_timesteps,
            algorithm_type="dpmsolver++",
            prediction_type="flow_prediction",
            solver_order=2,
            solver_type="midpoint",
            use_flow_sigmas=True,
            flow_shift=flow_shift,
            use_dynamic_shifting=use_dynamic_shifting,
            time_shift_type=time_shift_type,
            # Below every lambda on the finite training grid, so clipping is inactive.
            # Use a finite value for the exact-resume configuration digest.
            lambda_min_clipped=-1e30,
            lower_order_final=True,
            final_sigmas_type="zero",
        )
        if shift_metadata:
            for key in _SHIFT_META_KEYS:
                if key in shift_metadata and shift_metadata[key] is not None:
                    self._internal_dict[key] = shift_metadata[key]
        self.seed = seed
        self._is_eval = False
        self.set_replay_steps(replay_steps)

    @classmethod
    def from_pipeline_config(
        cls,
        pipeline_config: Mapping[str, Any],
        *,
        seed: int = 42,
        replay_steps: Any = "auto",
    ) -> "FlowDPMpp2MScheduler":
        """Build a DPM++ 2M flow scheduler inheriting shift and dynamic-shift settings."""
        cfg = dict(pipeline_config or {})
        raw_shift = cfg.get("flow_shift")
        if raw_shift is None:
            raw_shift = cfg.get("shift")
        flow_shift = 3.0 if raw_shift is None else float(raw_shift)
        use_dynamic_shifting = bool(cfg.get("use_dynamic_shifting", False))
        time_shift_type = str(cfg.get("time_shift_type") or "exponential")
        num_train_timesteps = int(cfg.get("num_train_timesteps", 1000))
        shift_metadata = {k: cfg[k] for k in _SHIFT_META_KEYS if k in cfg and cfg[k] is not None}
        return cls(
            seed=seed,
            replay_steps=replay_steps,
            num_train_timesteps=num_train_timesteps,
            flow_shift=flow_shift,
            use_dynamic_shifting=use_dynamic_shifting,
            time_shift_type=time_shift_type,
            shift_metadata=shift_metadata or None,
        )

    def _dynamic_shift_factor(self, mu: float) -> float:
        shift_type = getattr(self.config, "time_shift_type", "exponential")
        if shift_type == "exponential":
            return float(np.exp(mu))
        if shift_type == "linear":
            return float(mu)
        raise ValueError(
            f"Unsupported time_shift_type={shift_type!r} for FlowDPMpp2MScheduler; "
            "expected 'exponential' or 'linear'"
        )

    def _reset_multistep_state(
        self,
        sigmas: np.ndarray,
        timesteps: np.ndarray,
        device: str | torch.device | None,
    ) -> None:
        self.sigmas = torch.from_numpy(sigmas.astype(np.float32)).to("cpu")
        self.timesteps = torch.from_numpy(timesteps.astype(np.int64)).to(
            device=device, dtype=torch.int64
        )
        self.num_inference_steps = len(timesteps)
        self.model_outputs = [None] * self.config.solver_order
        self.lower_order_nums = 0
        self._step_index = None
        self._begin_index = None
        self._require_finite_schedule()

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        mu: float | None = None,
        sigmas: Sequence[float] | np.ndarray | None = None,
        timesteps: Sequence[float] | np.ndarray | None = None,
    ):
        """Configure flow schedule for fixed shift, dynamic ``mu``, custom sigmas, or timesteps."""
        if timesteps is not None:
            ts = np.asarray(timesteps, dtype=np.float64)
            sig = np.clip(ts / float(self.config.num_train_timesteps), 0.0, 1.0)
            sig = np.concatenate([sig, [0.0]])
            self._reset_multistep_state(sig, np.round(ts), device)
            return
        if sigmas is not None:
            raw = np.asarray(sigmas, dtype=np.float64)
            if self.config.use_dynamic_shifting and mu is not None:
                shift = self._dynamic_shift_factor(mu)
                self.config.flow_shift = shift
            else:
                shift = float(self.config.flow_shift)
            shifted = shift * raw / (1.0 + (shift - 1.0) * raw)
            ts = shifted * float(self.config.num_train_timesteps)
            sig = np.concatenate([shifted, [0.0]])
            self._reset_multistep_state(sig, ts, device)
            return
        if self.config.use_dynamic_shifting and mu is not None:
            self.config.flow_shift = self._dynamic_shift_factor(mu)
        super().set_timesteps(num_inference_steps, device=device, mu=None)
        self._require_finite_schedule()

    @property
    def is_eval(self):
        return self._is_eval

    def train(self, mode=True):
        self._is_eval = not mode

    def eval(self):
        self.train(False)

    def rollout(self, mode=True):
        self.train(mode)

    def set_seed(self, seed):
        self.seed = seed

    @property
    def sde_steps(self):
        return torch.empty(0, dtype=torch.long)

    current_sde_steps = sde_steps

    def get_train_timesteps(self):
        return self.timesteps[self.train_timesteps]

    def get_train_sigmas(self):
        return self.sigmas[self.train_timesteps]

    def get_noise_levels(self):
        return torch.zeros_like(self.timesteps, dtype=torch.float32)

    def get_noise_level_for_timestep(self, timestep):
        if isinstance(timestep, torch.Tensor) and timestep.ndim:
            return torch.zeros_like(timestep, dtype=torch.float32)
        return 0.0

    def get_noise_level_for_sigma(self, sigma):
        return self.get_noise_level_for_timestep(sigma)

    def step(
        self,
        velocity,
        timestep,
        latents,
        timestep_next=None,
        next_latents=None,
        compute_log_prob=False,
        return_dict=True,
        return_kwargs=("next_latents",),
        noise_level=None,
        generator=None,
        sigma=None,
        sigma_next=None,
    ):
        if compute_log_prob or next_latents is not None:
            raise ValueError("DPM++ 2M supports deterministic generation and velocity queries")
        fields = set(return_kwargs)
        unsupported = fields - {"velocity", "next_latents", "next_latents_mean", "log_prob"}
        if unsupported:
            raise ValueError(f"Unsupported DPM++ 2M return fields: {sorted(unsupported)}")
        result = SDESchedulerOutput(velocity=velocity if "velocity" in fields else None)
        if fields.intersection(("next_latents", "next_latents_mean")):
            updated = super().step(velocity, timestep, latents).prev_sample
            result = SDESchedulerOutput(
                velocity=result.velocity,
                next_latents=updated if "next_latents" in fields else None,
                next_latents_mean=updated if "next_latents_mean" in fields else None,
            )
        return result if return_dict else result.to_tuple()
