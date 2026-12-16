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

"""Reward-weighted MMD directions and fixed-bandwidth training state."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch


@torch.no_grad()
def centered_reward_weights(rewards: torch.Tensor) -> torch.Tensor:
    """Return Appendix C weights, including zero for a tied group."""
    if rewards.ndim != 1 or rewards.numel() < 2 or not torch.isfinite(rewards).all():
        raise ValueError("FlowRDM requires at least two finite scalar rewards per group")
    rewards = rewards.double()
    centered = rewards - rewards.mean()
    mad = centered.abs().mean()
    return centered / ((rewards.numel() - 1) * torch.where(mad > 0, mad, 1.0))


def feature_matrix(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Remove inactive latent coordinates before comparing two endpoints."""
    if mask is not None:
        values = torch.where(mask, values, 0)
    return values.flatten(1).double()


@torch.no_grad()
def witness_direction(
    features: torch.Tensor, weights: torch.Tensor, bandwidth: float | None
) -> torch.Tensor:
    """Differentiate the MMD witness with its reference support held fixed.

    A missing bandwidth denotes a linear kernel. For the Gaussian kernel, the
    matrix product avoids an explicit sample-by-sample-by-feature tensor.
    """
    features = features.double()
    weights = weights.to(features)
    if bandwidth is None:
        return (weights @ features).expand_as(features)
    h2 = bandwidth**2
    kernel = torch.exp(-torch.cdist(features, features).square() / (2 * h2))
    slopes = kernel * (weights / h2)[None, :]
    return slopes @ features - slopes.sum(1, keepdim=True) * features


@torch.no_grad()
def normalize_direction(direction: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Normalize a full group's direction without changing relative sample lengths."""
    direction = direction.double()
    if mask is None:
        energy = direction.square().mean()
    else:
        direction = torch.where(mask, direction, 0)
        energy = direction.square().sum() / mask.expand_as(direction).sum().clamp_min(1)
    rms = energy.sqrt()
    return torch.where(rms > 1e-12, direction / rms.clamp_min(1e-12), 0).float()


@torch.no_grad()
def pair_distances(features: torch.Tensor) -> torch.Tensor:
    """Return each distinct pair's distance for first-rollout calibration."""
    return torch.pdist(features.double())


@dataclass
class BandwidthState:
    """Store the calibrated bandwidth of each feature on every logical replica."""

    values: dict[str, list[float]] = field(default_factory=dict)

    def state_dict(self) -> dict[str, dict[str, list[float]]]:
        return {"values": self.values}

    def validate_state_dict(self, state: Mapping) -> None:
        if set(state) != {"values"} or not isinstance(state["values"], dict):
            raise ValueError("Invalid FlowRDM bandwidth state")
        for name, widths in state["values"].items():
            if not isinstance(name, str) or not isinstance(widths, list) or not widths:
                raise ValueError(f"Invalid FlowRDM bandwidth entry {name!r}")
            if any(type(w) is not float or not math.isfinite(w) or w <= 0 for w in widths):
                raise ValueError(f"Invalid FlowRDM bandwidths for {name!r}")

    def load_state_dict(self, state: Mapping) -> None:
        self.validate_state_dict(state)
        self.values = {name: list(widths) for name, widths in state["values"].items()}
