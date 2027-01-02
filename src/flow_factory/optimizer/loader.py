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

"""Build one optimizer root from per-variant optimizer configurations."""

from typing import Any, Dict, List, Sequence, Tuple

import torch

from ..hparams.optimizer_args import (
    AdamWOptimizerArguments,
    MuonOptimizerArguments,
    OptimizerArguments,
)
from .composite import CompositeOptimizer
from .offloaded_adamw import OffloadedAdamW

# Muon orthogonalizes matrices. Anything else - biases, normalization scales,
# 1D embeddings - is rejected by torch.optim.Muon and goes to the AdamW half.
MUON_MINIMUM_DIMENSIONS = 2


def validate_muon_available() -> None:
    """Require the optional PyTorch Muon implementation.

    Raises:
        ValueError: If this PyTorch build does not expose ``torch.optim.Muon``.
    """
    if not hasattr(torch.optim, "Muon"):
        raise ValueError(
            f"torch.optim.Muon is unavailable in PyTorch {torch.__version__}. Install a "
            "PyTorch build that provides Muon (standard releases include it from 2.9), "
            "or select the adamw optimizer."
        )


def split_muon_parameters(
    parameters: Sequence[torch.nn.Parameter],
) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    """Split parameters into the Muon-eligible matrices and the AdamW remainder.

    Args:
        parameters: Parameters owned by one variant.

    Returns:
        The matrix parameters and everything else, in the input order.
    """
    matrices = [p for p in parameters if p.ndim == MUON_MINIMUM_DIMENSIONS]
    remainder = [p for p in parameters if p.ndim != MUON_MINIMUM_DIMENSIONS]
    return matrices, remainder


def _adamw_group(
    config: OptimizerArguments,
    parameters: Sequence[torch.nn.Parameter],
    *,
    betas: Tuple[float, float],
    eps: float,
) -> Dict[str, Any]:
    """Build one AdamW parameter group tagged with the variant it belongs to."""
    group = {
        "params": list(parameters),
        "role_name": config.name,
        "lr": config.learning_rate,
        "betas": betas,
        "weight_decay": config.weight_decay,
        "eps": eps,
    }
    if isinstance(config, AdamWOptimizerArguments) and config.foreach is not None:
        group["foreach"] = config.foreach
    return group


def offloads_adamw_state(configs: Sequence[OptimizerArguments]) -> bool:
    """Resolve host moment storage consistently across the single prepared optimizer."""
    enabled = [isinstance(c, AdamWOptimizerArguments) and c.offload_state for c in configs]
    if any(enabled) and not all(enabled):
        raise ValueError(
            "AdamW offload_state requires all roles to use AdamW with offload_state=True"
        )
    return any(enabled)


def build_optimizer(
    configs: Sequence[OptimizerArguments],
    parameters_by_name: Dict[str, Sequence[torch.nn.Parameter]],
    *,
    fallback_parameters_by_name: Dict[str, Sequence[torch.nn.Parameter]] | None = None,
) -> torch.optim.Optimizer:
    """Build the single optimizer root covering every configured variant.

    All-AdamW runs, the common case, produce one ``torch.optim.AdamW`` or its
    CPU-moment subclass when every role requests offload. As soon as one
    variant asks for Muon the result is a :class:`CompositeOptimizer`, because
    ``torch.optim.Muon`` accepts only matrices and the remaining parameters (including
    any algorithm-owned auxiliary heads passed via ``fallback_parameters_by_name``)
    still need AdamW.

    Args:
        configs: One configuration per trainable role, in optimizer-group order.
        parameters_by_name: Backbone parameters owned by each configured role.
        fallback_parameters_by_name: Optional auxiliary parameters owned by a role
            that always use AdamW (or a Muon role's AdamW fallback hyperparameters).

    Returns:
        One optimizer whose ``param_groups`` carry a ``role_name`` per group.

    Raises:
        ValueError: If a configuration has no parameters, uses an unknown optimizer type,
            selects Muon without matrix parameters, or the current PyTorch build lacks
            ``torch.optim.Muon``.
    """
    offload = offloads_adamw_state(configs)
    adamw_groups: List[Dict[str, Any]] = []
    muon_groups: List[Dict[str, Any]] = []
    fallback_map = fallback_parameters_by_name or {}

    for config in configs:
        parameters = list(parameters_by_name.get(config.name, ()))
        fallback_parameters = list(fallback_map.get(config.name, ()))
        if not parameters and not fallback_parameters:
            raise ValueError(f"expected optimizer {config.name!r} to own parameters, received none")
        if isinstance(config, MuonOptimizerArguments):
            matrices, remainder = split_muon_parameters(parameters)
            remainder.extend(fallback_parameters)
            if not matrices:
                raise ValueError(
                    f"expected variant {config.name!r} to own at least one matrix parameter "
                    "for Muon, received none; use the adamw optimizer instead"
                )
            muon_groups.append(
                {
                    "params": matrices,
                    "role_name": config.name,
                    "lr": config.learning_rate,
                    "weight_decay": config.weight_decay,
                    "momentum": config.momentum,
                    "nesterov": config.nesterov,
                    "ns_coefficients": config.ns_coefficients,
                    "ns_steps": config.ns_steps,
                    "eps": config.eps,
                    "adjust_lr_fn": config.adjust_lr_fn,
                }
            )
            if remainder:
                adamw_groups.append(
                    _adamw_group(
                        config,
                        remainder,
                        betas=config.fallback_betas,
                        eps=config.fallback_eps,
                    )
                )
            continue
        if isinstance(config, AdamWOptimizerArguments):
            combined = [*parameters, *fallback_parameters]
            group = _adamw_group(config, combined, betas=config.betas, eps=config.eps)
            if any(hasattr(p, "_flow_factory_expert_group") for p in combined):
                from deepspeed.moe.utils import split_params_into_different_moe_groups_for_optimizer

                # The controller owns all groups carrying this role name. The
                # engine looks up the expert data group by its own name field.
                group["name"] = config.name
                split = split_params_into_different_moe_groups_for_optimizer(
                    [group], max_group_size=None
                )
                adamw_groups.extend(g for g in split if g["params"])
            else:
                adamw_groups.append(group)
            continue
        raise ValueError(
            f"expected a registered optimizer arguments type for {config.name!r}, "
            f"received {type(config).__name__}"
        )

    if offload:
        return OffloadedAdamW(adamw_groups)
    if not muon_groups:
        return torch.optim.AdamW(adamw_groups)

    validate_muon_available()
    children: List[torch.optim.Optimizer] = [torch.optim.Muon(muon_groups)]
    if adamw_groups:
        children.append(torch.optim.AdamW(adamw_groups))
    return CompositeOptimizer(children)


def uses_muon(configs: Sequence[OptimizerArguments]) -> bool:
    """Return whether any configuration selects Muon.

    Args:
        configs: Optimizer configurations for this run.

    Returns:
        True when at least one variant is optimized with Muon.
    """
    return any(isinstance(config, MuonOptimizerArguments) for config in configs)
