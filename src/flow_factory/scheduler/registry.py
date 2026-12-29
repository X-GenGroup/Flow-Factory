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

# src/flow_factory/scheduler/registry.py
"""Scheduler registry.

Maps diffusers scheduler classes to custom SDE scheduler implementations.
"""

import importlib
from typing import Any, Callable, Dict, Optional, Type

from ..contracts.scheduler import (
    DPMPP_2M_SOLVER_CAPABILITIES,
    PIPELINE_SOLVER_CAPABILITIES,
    SolverCapabilities,
    register_solver_capabilities,
)
from ..utils.logger_utils import setup_logger
from .abc import SDESchedulerMixin

logger = setup_logger(__name__)

# Maps diffusers scheduler class names to custom SDE scheduler paths
_SCHEDULER_REGISTRY: Dict[str, str] = {
    "FlowMatchEulerDiscreteScheduler": "flow_factory.scheduler.flow_match_euler_discrete.FlowMatchEulerDiscreteSDEScheduler",
    "MiniMaxH3Scheduler": "flow_factory.scheduler.minimax_h3.MiniMaxH3SDEScheduler",
    "UniPCMultistepScheduler": "flow_factory.scheduler.unipc_multistep.UniPCMultistepSDEScheduler",
}

SolverFactory = Callable[[Any, Any], SDESchedulerMixin]


def _build_pipeline_scheduler(pipeline_scheduler: Any, scheduler_args: Any) -> SDESchedulerMixin:
    sde_class = get_sde_scheduler_class(pipeline_scheduler)
    base_config = {
        key: value
        for key, value in dict(pipeline_scheduler.config).items()
        if not key.startswith("_")
    }
    base_config.update(scheduler_args.to_dict())
    base_config["replay_steps"] = scheduler_args.replay_candidates
    scheduler = sde_class(**base_config)
    logger.info(f"Loaded SDE scheduler: {sde_class.__name__}")
    return scheduler


def _build_dpmpp_2m_scheduler(pipeline_scheduler: Any, scheduler_args: Any) -> SDESchedulerMixin:
    from .dpmpp_multistep import FlowDPMpp2MScheduler

    pipeline_config = dict(getattr(pipeline_scheduler, "config", {}) or {})
    return FlowDPMpp2MScheduler.from_pipeline_config(
        pipeline_config,
        seed=scheduler_args.seed,
        replay_steps=scheduler_args.replay_steps,
    )


_SOLVER_FACTORY_REGISTRY: Dict[str, SolverFactory] = {
    "pipeline": _build_pipeline_scheduler,
    "dpmpp_2m": _build_dpmpp_2m_scheduler,
}


def register_solver(
    name: str,
    factory: SolverFactory,
    *,
    capabilities: SolverCapabilities,
) -> None:
    """Register a named scheduler solver factory together with its mathematical capabilities."""
    register_solver_capabilities(name, capabilities)
    _SOLVER_FACTORY_REGISTRY[name] = factory
    logger.debug(f"Registered scheduler solver: {name}")


def get_solver_factory(name: str) -> SolverFactory:
    """Resolve the factory callable for a registered scheduler solver."""
    if name not in _SOLVER_FACTORY_REGISTRY:
        raise ValueError(
            f"Unknown scheduler.solver {name!r}; registered solvers: "
            f"{sorted(_SOLVER_FACTORY_REGISTRY)}"
        )
    return _SOLVER_FACTORY_REGISTRY[name]


def list_registered_solver_factories() -> Dict[str, SolverFactory]:
    """Return a copy of registered solver factories."""
    return _SOLVER_FACTORY_REGISTRY.copy()


def register_scheduler(diffusers_class_name: str, sde_class_path: str) -> None:
    """Register a custom SDE scheduler for a diffusers scheduler class."""
    _SCHEDULER_REGISTRY[diffusers_class_name] = sde_class_path
    logger.debug(f"Registered scheduler: {diffusers_class_name} -> {sde_class_path}")


def get_sde_scheduler_class(scheduler) -> Type:
    """Get the SDE scheduler class for a given diffusers scheduler.

    Args:
        scheduler: A diffusers scheduler instance or class

    Returns:
        Corresponding SDE scheduler class

    Raises:
        ImportError: If no matching SDE scheduler is found
    """
    cls = scheduler if isinstance(scheduler, type) else scheduler.__class__

    # Idempotent: an already-wrapped SDE scheduler maps to itself, so callers
    # building an independent twin via load_scheduler() can safely re-wrap.
    if issubclass(cls, SDESchedulerMixin):
        return cls

    class_name = cls.__name__
    if class_name not in _SCHEDULER_REGISTRY:
        raise ImportError(
            f"No SDE scheduler registered for '{class_name}'. "
            f"Registered schedulers: {list(_SCHEDULER_REGISTRY.keys())}"
        )

    class_path = _SCHEDULER_REGISTRY[class_name]
    module_path, cls_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, cls_name)


def list_registered_schedulers() -> Dict[str, str]:
    """Get all registered scheduler mappings."""
    return _SCHEDULER_REGISTRY.copy()
