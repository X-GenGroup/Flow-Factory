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

"""Dependency-neutral scheduler solver capabilities and algorithm requirements.

Separates three orthogonal compatibility axes:
1. Solver capabilities: mathematical properties of a rollout/replay solver
   (stochastic noise injection, transition log-probabilities, saved-step
   replay, first-order Euler formula, stateless single-step Markov transitions).
2. Algorithm scheduler requirements: what an optimization objective actually
   demands from the scheduler. Forward-process / endpoint-only / offline
   algorithms are orthogonal to the rollout solver and inherit
   ``ANY_ROLLOUT_SCHEDULER_REQUIREMENT`` by default.
3. Model adapter solver compatibility: which non-default solvers an adapter
   declares support for via ``BaseAdapter.supported_scheduler_solvers``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Literal, Mapping

STOCHASTIC_DYNAMICS_TYPES: tuple[str, ...] = ("Flow-SDE", "Dance-SDE", "CPS")
VALID_DYNAMICS_TYPES: tuple[str, ...] = (*STOCHASTIC_DYNAMICS_TYPES, "ODE")
VALID_VELOCITY_DIRECTIONS: tuple[str, ...] = ("noise", "data")


def _require_bool(value: object, field_name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"expected bool for {field_name}, got {type(value).__name__}: {value!r}")


@dataclass(frozen=True)
class SolverCapabilities:
    """Mathematical capabilities declared by a scheduler solver or scheduler class."""

    supports_stochastic: bool
    supports_transition_log_prob: bool
    supports_step_replay: bool
    is_first_order_euler: bool
    is_markov_single_step: bool
    required_velocity_direction: Literal["noise", "data"] | None = None

    def __post_init__(self) -> None:
        _require_bool(self.supports_stochastic, "supports_stochastic")
        _require_bool(self.supports_transition_log_prob, "supports_transition_log_prob")
        _require_bool(self.supports_step_replay, "supports_step_replay")
        _require_bool(self.is_first_order_euler, "is_first_order_euler")
        _require_bool(self.is_markov_single_step, "is_markov_single_step")
        if (
            self.required_velocity_direction is not None
            and self.required_velocity_direction not in VALID_VELOCITY_DIRECTIONS
        ):
            raise ValueError(
                "required_velocity_direction must be None or one of "
                f"{VALID_VELOCITY_DIRECTIONS}, got {self.required_velocity_direction!r}"
            )
        if self.supports_transition_log_prob and not self.supports_stochastic:
            raise ValueError("supports_transition_log_prob=True requires supports_stochastic=True")


PIPELINE_SOLVER_CAPABILITIES = SolverCapabilities(
    supports_stochastic=True,
    supports_transition_log_prob=True,
    supports_step_replay=True,
    is_first_order_euler=True,
    is_markov_single_step=True,
    required_velocity_direction=None,
)

DPMPP_2M_SOLVER_CAPABILITIES = SolverCapabilities(
    supports_stochastic=False,
    supports_transition_log_prob=False,
    supports_step_replay=False,
    is_first_order_euler=False,
    is_markov_single_step=False,
    required_velocity_direction="noise",
)

_SOLVER_CAPABILITIES: Dict[str, SolverCapabilities] = {
    "pipeline": PIPELINE_SOLVER_CAPABILITIES,
    "dpmpp_2m": DPMPP_2M_SOLVER_CAPABILITIES,
}


def register_solver_capabilities(solver: str, capabilities: SolverCapabilities) -> None:
    """Register mathematical capabilities for a named scheduler solver."""
    if not isinstance(solver, str) or not solver.strip():
        raise ValueError(
            f"expected non-empty str for solver, got {type(solver).__name__}: {solver!r}"
        )
    if not isinstance(capabilities, SolverCapabilities):
        raise TypeError(
            f"expected SolverCapabilities for solver {solver!r}, got "
            f"{type(capabilities).__name__}: {capabilities!r}"
        )
    _SOLVER_CAPABILITIES[solver] = capabilities


def get_solver_capabilities(solver: str) -> SolverCapabilities:
    """Return declared capabilities for ``solver``, failing fast on unknown names."""
    if not isinstance(solver, str) or solver not in _SOLVER_CAPABILITIES:
        raise ValueError(
            f"Unknown scheduler.solver {solver!r}; registered solvers: "
            f"{sorted(_SOLVER_CAPABILITIES)}"
        )
    return _SOLVER_CAPABILITIES[solver]


def list_registered_solvers() -> tuple[str, ...]:
    """Return sorted registered solver names."""
    return tuple(sorted(_SOLVER_CAPABILITIES))


@dataclass(frozen=True)
class SchedulerRequirement:
    """Declare the scheduler properties required by a training algorithm."""

    require_stochastic: bool = False
    require_ode: bool = False
    require_transition_log_prob: bool = False
    require_step_replay: bool = False
    require_first_order_euler: bool = False
    require_markov_single_step: bool = False
    require_replay_transitions: bool = False

    def __post_init__(self) -> None:
        for field_name in (
            "require_stochastic",
            "require_ode",
            "require_transition_log_prob",
            "require_step_replay",
            "require_first_order_euler",
            "require_markov_single_step",
            "require_replay_transitions",
        ):
            _require_bool(getattr(self, field_name), field_name)
        if self.require_stochastic and self.require_ode:
            raise ValueError(
                "SchedulerRequirement cannot set both require_stochastic=True and require_ode=True"
            )
        if self.require_transition_log_prob and not self.require_stochastic:
            raise ValueError(
                "SchedulerRequirement with require_transition_log_prob=True must also set "
                "require_stochastic=True"
            )


# Orthogonal to rollout solver and dynamics (forward-process / endpoint / offline trainers).
ANY_ROLLOUT_SCHEDULER_REQUIREMENT = SchedulerRequirement()

# Reverse-transition policy-gradient trainers differentiating log p(x_{t-1} | x_t).
STOCHASTIC_LIKELIHOOD_SCHEDULER_REQUIREMENT = SchedulerRequirement(
    require_stochastic=True,
    require_transition_log_prob=True,
    require_step_replay=True,
    require_replay_transitions=True,
)

# First-order Euler ODE replay trainers (ART, ReFL).
EULER_ODE_REPLAY_SCHEDULER_REQUIREMENT = SchedulerRequirement(
    require_ode=True,
    require_step_replay=True,
    require_first_order_euler=True,
    require_replay_transitions=True,
)

# First-order Euler ODE differentiable unroll trainers (DRaFT-K, DRTune).
EULER_ODE_UNROLL_SCHEDULER_REQUIREMENT = SchedulerRequirement(
    require_ode=True,
    require_first_order_euler=True,
)

# Saved-transition replay trainers querying step velocity/state (DMD2, OPD xt).
STEP_STATE_REPLAY_SCHEDULER_REQUIREMENT = SchedulerRequirement(
    require_step_replay=True,
)

# Saved-transition replay trainers requiring at least one retained replay step (FlowRDM).
STEP_VELOCITY_REPLAY_SCHEDULER_REQUIREMENT = SchedulerRequirement(
    require_step_replay=True,
    require_replay_transitions=True,
)

# Saved-transition ODE replay trainers (OPD with v/x0 targets).
ODE_STEP_REPLAY_SCHEDULER_REQUIREMENT = SchedulerRequirement(
    require_ode=True,
    require_step_replay=True,
)

# Single-step stateless Markov ODE trajectory trainers (TDM, TDM-R1).
MARKOV_ODE_SCHEDULER_REQUIREMENT = SchedulerRequirement(
    require_ode=True,
    require_step_replay=True,
    require_markov_single_step=True,
)


def validate_solver_dynamics(solver: str, dynamics_type: str) -> SolverCapabilities:
    """Validate that ``solver`` supports the configured ``dynamics_type``."""
    capabilities = get_solver_capabilities(solver)
    if dynamics_type not in VALID_DYNAMICS_TYPES:
        raise ValueError(
            f"Invalid dynamics type {dynamics_type!r}. Must be one of {list(VALID_DYNAMICS_TYPES)}."
        )
    if dynamics_type != "ODE" and not capabilities.supports_stochastic:
        raise ValueError(
            f"scheduler.solver={solver!r} requires scheduler.dynamics_type='ODE'; "
            f"received dynamics_type={dynamics_type!r}"
        )
    return capabilities


def validate_adapter_scheduler_solver(
    adapter_cls: type,
    solver: str,
    *,
    model_type: str | None = None,
) -> None:
    """Validate mathematical compatibility between ``adapter_cls`` and ``solver``."""
    capabilities = get_solver_capabilities(solver)
    label = model_type if model_type is not None else adapter_cls.__name__
    required_dir = capabilities.required_velocity_direction
    if required_dir is not None:
        actual_dir = getattr(adapter_cls, "flow_velocity_direction", "noise")
        if actual_dir != required_dir:
            raise ValueError(
                f"scheduler.solver={solver!r} requires flow_velocity_direction={required_dir!r}, "
                f"but model {label!r} ({adapter_cls.__name__}) uses "
                f"flow_velocity_direction={actual_dir!r}"
            )
    supported = getattr(adapter_cls, "supported_scheduler_solvers", None)
    if supported is None:
        return
    if not isinstance(supported, (set, frozenset, tuple, list)) or not supported:
        raise TypeError(
            f"{adapter_cls.__name__}.supported_scheduler_solvers must be None or a non-empty "
            f"collection of solver names, got {type(supported).__name__}: {supported!r}"
        )
    if solver not in supported:
        raise ValueError(
            f"Model {label!r} ({adapter_cls.__name__}) does not support "
            f"scheduler.solver={solver!r}; supported_scheduler_solvers={sorted(supported)}"
        )


def _check_capabilities_against_requirement(
    capabilities: SolverCapabilities,
    requirement: SchedulerRequirement,
    *,
    dynamics_type: str | None,
    algorithm_name: str,
    solver_label: str,
    component: str | None = None,
) -> None:
    ctx = "" if component is None else f" for component {component!r}"
    if requirement.require_ode and dynamics_type != "ODE":
        kind = (
            "scheduler.dynamics_type='ODE' (an admitted flow ODE scheduler)"
            if requirement.require_first_order_euler
            else "scheduler.dynamics_type='ODE'"
        )
        raise ValueError(
            f"{algorithm_name} requires {kind}, "
            f"received {solver_label} with dynamics_type={dynamics_type!r}{ctx}"
        )
    if requirement.require_stochastic:
        if not capabilities.supports_stochastic:
            raise ValueError(
                f"{algorithm_name} requires stochastic dynamics, but {solver_label} "
                f"is deterministic-only{ctx}"
            )
        if dynamics_type not in STOCHASTIC_DYNAMICS_TYPES:
            raise ValueError(
                f"{algorithm_name} requires stochastic dynamics ({STOCHASTIC_DYNAMICS_TYPES}), "
                f"received dynamics_type={dynamics_type!r}{ctx}"
            )
    if requirement.require_transition_log_prob and not capabilities.supports_transition_log_prob:
        raise ValueError(
            f"{algorithm_name} requires transition log-probability replay, "
            f"which {solver_label} does not support{ctx}"
        )
    if requirement.require_step_replay and not capabilities.supports_step_replay:
        raise ValueError(
            f"{algorithm_name} requires saved-transition step replay, "
            f"which {solver_label} does not support{ctx}"
        )
    if requirement.require_first_order_euler and not capabilities.is_first_order_euler:
        raise ValueError(
            f"{algorithm_name} requires an admitted flow ODE scheduler with first-order Euler "
            f"semantics, which {solver_label} does not support{ctx}"
        )
    if requirement.require_markov_single_step and not capabilities.is_markov_single_step:
        raise ValueError(
            f"{algorithm_name} requires a single-step Markov ODE scheduler without multistep "
            f"history, which {solver_label} does not support{ctx}"
        )


def validate_scheduler_contract(
    scheduler_args: Any,
    training_args: Any,
    *,
    adapter_cls: type | None = None,
    model_type: str | None = None,
) -> None:
    """Validate solver, dynamics, replay steps, algorithm contract, and adapter support."""
    solver = scheduler_args.solver
    dynamics_type = scheduler_args.dynamics_type
    capabilities = validate_solver_dynamics(solver, dynamics_type)

    if adapter_cls is not None:
        validate_adapter_scheduler_solver(adapter_cls, solver, model_type=model_type)

    requirement_getter = getattr(training_args, "get_scheduler_requirement", None)
    if requirement_getter is not None:
        requirement = requirement_getter()
    else:
        requirement = getattr(
            type(training_args),
            "scheduler_requirement",
            ANY_ROLLOUT_SCHEDULER_REQUIREMENT,
        )
    if not isinstance(requirement, SchedulerRequirement):
        raise TypeError(
            f"{type(training_args).__name__}.scheduler_requirement must be SchedulerRequirement, "
            f"got {type(requirement).__name__}: {requirement!r}"
        )

    algorithm_name = getattr(type(training_args), "algorithm_display_name", None) or getattr(
        training_args, "trainer_type", type(training_args).__name__
    )
    _check_capabilities_against_requirement(
        capabilities,
        requirement,
        dynamics_type=dynamics_type,
        algorithm_name=str(algorithm_name),
        solver_label=f"scheduler.solver={solver!r}",
    )

    if requirement.require_replay_transitions:
        scheduler_args.validate_replay_selection(
            training_args.num_inference_steps,
            require_stochastic=requirement.require_stochastic,
        )


def _iter_component_schedulers(scheduler_group_or_adapter: Any) -> Iterable[tuple[str, Any]]:
    if hasattr(scheduler_group_or_adapter, "names") and hasattr(
        scheduler_group_or_adapter, "__getitem__"
    ):
        for name in scheduler_group_or_adapter.names:
            yield name, scheduler_group_or_adapter[name]
        return
    scheduler_group = getattr(scheduler_group_or_adapter, "scheduler_group", None)
    if scheduler_group is not None:
        for name in scheduler_group.names:
            yield name, scheduler_group[name]
        return
    yield "latent", scheduler_group_or_adapter.scheduler


def validate_realized_scheduler_group(
    scheduler_group_or_adapter: Any,
    requirement: SchedulerRequirement,
    *,
    algorithm_name: str,
) -> None:
    """Validate realized runtime component schedulers against ``requirement``."""
    if not isinstance(requirement, SchedulerRequirement):
        raise TypeError(
            f"expected SchedulerRequirement, got {type(requirement).__name__}: {requirement!r}"
        )
    for component, scheduler in _iter_component_schedulers(scheduler_group_or_adapter):
        capabilities = getattr(scheduler, "capabilities", None)
        dynamics_type = getattr(scheduler, "dynamics_type", None)
        if not isinstance(capabilities, SolverCapabilities):
            if requirement == ANY_ROLLOUT_SCHEDULER_REQUIREMENT:
                continue
            raise ValueError(
                f"{algorithm_name} requires an admitted flow ODE scheduler or SDESchedulerMixin "
                f"declaring SolverCapabilities, received component={component!r} with "
                f"{type(scheduler).__name__} and dynamics_type={dynamics_type!r}"
            )
        _check_capabilities_against_requirement(
            capabilities,
            requirement,
            dynamics_type=dynamics_type,
            algorithm_name=algorithm_name,
            solver_label=type(scheduler).__name__,
            component=component,
        )


__all__ = [
    "ANY_ROLLOUT_SCHEDULER_REQUIREMENT",
    "DPMPP_2M_SOLVER_CAPABILITIES",
    "EULER_ODE_REPLAY_SCHEDULER_REQUIREMENT",
    "EULER_ODE_UNROLL_SCHEDULER_REQUIREMENT",
    "MARKOV_ODE_SCHEDULER_REQUIREMENT",
    "ODE_STEP_REPLAY_SCHEDULER_REQUIREMENT",
    "PIPELINE_SOLVER_CAPABILITIES",
    "STOCHASTIC_DYNAMICS_TYPES",
    "STOCHASTIC_LIKELIHOOD_SCHEDULER_REQUIREMENT",
    "STEP_STATE_REPLAY_SCHEDULER_REQUIREMENT",
    "STEP_VELOCITY_REPLAY_SCHEDULER_REQUIREMENT",
    "VALID_DYNAMICS_TYPES",
    "SchedulerRequirement",
    "SolverCapabilities",
    "get_solver_capabilities",
    "list_registered_solvers",
    "register_solver_capabilities",
    "validate_adapter_scheduler_solver",
    "validate_realized_scheduler_group",
    "validate_scheduler_contract",
    "validate_solver_dynamics",
]
