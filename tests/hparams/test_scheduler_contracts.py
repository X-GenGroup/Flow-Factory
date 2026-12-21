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

"""Orthogonal scheduler capability contract tests across algorithms, solvers, and adapters."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from flow_factory.contracts.scheduler import (
    ANY_ROLLOUT_SCHEDULER_REQUIREMENT,
    DPMPP_2M_SOLVER_CAPABILITIES,
    EULER_ODE_REPLAY_SCHEDULER_REQUIREMENT,
    EULER_ODE_UNROLL_SCHEDULER_REQUIREMENT,
    MARKOV_ODE_SCHEDULER_REQUIREMENT,
    PIPELINE_SOLVER_CAPABILITIES,
    STOCHASTIC_LIKELIHOOD_SCHEDULER_REQUIREMENT,
    SchedulerRequirement,
    SolverCapabilities,
    get_solver_capabilities,
    register_solver_capabilities,
    validate_adapter_scheduler_solver,
    validate_realized_scheduler_group,
    validate_scheduler_contract,
)
from flow_factory.hparams import Arguments
from flow_factory.hparams.scheduler_args import SchedulerArguments
from flow_factory.hparams.training_args import TrainingArguments
from flow_factory.hparams.training_args._registry import list_registered_training_args
from flow_factory.models.abc import BaseAdapter
from flow_factory.models.registry import get_model_adapter_class, list_registered_models
from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Adapter
from flow_factory.scheduler import (
    FlowMatchEulerDiscreteSDEScheduler,
    MiniMaxH3SDEScheduler,
    SchedulerGroup,
    UniPCMultistepSDEScheduler,
)
from flow_factory.scheduler.dpmpp_multistep import FlowDPMpp2MScheduler
from flow_factory.scheduler.loader import load_scheduler
from flow_factory.scheduler.registry import register_solver
from flow_factory.trainers.common.euler_reward import validate_euler_ode_schedulers

# Algorithms that are orthogonal to the rollout solver (forward-process / endpoint / offline).
_SOLVER_ORTHOGONAL_TRAINERS = frozenset(
    {
        "awm",
        "crd",
        "dgpo",
        "dpo",
        "itdm",
        "nft",
        "offline-dpo",
        "pyramid-flow",
        "sft",
        "swd",
    }
)

# Algorithms whose optimization objective mathematically couples to specific scheduler semantics.
_SOLVER_COUPLED_TRAINERS = frozenset(
    {
        "art",
        "diffusion-opd",
        "dmd2",
        "dppo",
        "draft",
        "drtune",
        "flowrdm",
        "grpo",
        "grpo-guard",
        "refl",
        "tdm",
        "tdm-r1",
    }
)


def _minimal_config(
    *,
    trainer_type: str,
    model_type: str = "sd3-5",
    solver: str = "dpmpp_2m",
    dynamics_type: str = "ODE",
) -> dict:
    config: dict = {
        "model": {
            "model_name_or_path": "local/model",
            "model_type": model_type,
            "finetune_type": "lora",
        },
        "data": {"dataset_dir": "data"},
        "scheduler": {
            "solver": solver,
            "dynamics_type": dynamics_type,
        },
        "train": {
            "trainer_type": trainer_type,
            "per_device_batch_size": 1,
            "num_inference_steps": 4,
            "unique_sample_num_per_epoch": 2,
            "group_size": 2,
        },
        "rewards": [
            {
                "name": "score",
                "reward_model": "pickscore",
                "weight": 1.0,
            }
        ],
    }
    if trainer_type in ("sft", "offline-dpo", "pyramid-flow", "swd"):
        config["rewards"] = []
        config["data"] = {
            "datasets": [
                {
                    "name": "offline_train",
                    "dataset_dir": "data",
                    "train": {"enabled": True, "weight": 1},
                }
            ]
        }
        config["train"]["group_size"] = 1
        if trainer_type in ("pyramid-flow", "swd"):
            config["train"]["resolution"] = [128, 128]
            stage1_sigma = "auto" if trainer_type == "pyramid-flow" else 0.7
            stage_steps = 2 if trainer_type == "pyramid-flow" else 1
            config["train"]["scale_schedule"] = [
                {
                    "height": 64,
                    "width": 64,
                    "sigma_start": 1.0,
                    "sigma_end": 0.5,
                    "num_steps": stage_steps,
                },
                {
                    "height": 128,
                    "width": 128,
                    "sigma_start": stage1_sigma,
                    "sigma_end": 0.0,
                    "num_steps": stage_steps,
                },
            ]
            if trainer_type == "swd":
                config["train"]["dmd_loss_weight"] = 0.0
                config["train"]["gan_loss_weight"] = 0.0
                config["train"]["mmd_loss_weight"] = 1.0
                config["train"]["mmd_feature_role"] = "real"
                config["train"]["mmd_taps"] = [{"layer": 0, "stream": "image"}]
    elif trainer_type == "dgpo":
        config["train"]["per_device_batch_size"] = 2
    elif trainer_type == "itdm":
        config["train"]["num_train_timesteps"] = 2
    elif trainer_type == "diffusion-opd":
        config["rewards"] = []
        config["data"] = {
            "datasets": [
                {
                    "name": "prompts",
                    "dataset_dir": "data",
                    "train": {"enabled": True, "weight": 1},
                }
            ]
        }
        config["train"]["teachers"] = [
            {
                "name": "t0",
                "path": "local/teacher",
                "applicable_datasets": ["prompts"],
            }
        ]
    elif trainer_type in ("dmd2", "tdm"):
        config["rewards"] = []
        config["train"]["group_size"] = 1
        config["train"]["gradient_step_per_epoch"] = 1
    elif trainer_type == "tdm-r1":
        config["train"]["group_size"] = 2
        config["train"]["gradient_step_per_epoch"] = 1
    elif trainer_type in ("refl", "draft", "drtune"):
        config["train"]["group_size"] = 1
        config["rewards"] = [
            {
                "name": "score",
                "reward_model": "pickscore",
                "weight": 1.0,
                "async_reward": False,
            }
        ]
    elif trainer_type in ("art", "flowrdm"):
        config["data"]["sampler_type"] = "rank_local"
    return config


def test_every_registered_trainer_is_classified_in_scheduler_contract_matrix():
    registered = set(list_registered_training_args().keys())
    assert _SOLVER_ORTHOGONAL_TRAINERS | _SOLVER_COUPLED_TRAINERS == registered
    assert not (_SOLVER_ORTHOGONAL_TRAINERS & _SOLVER_COUPLED_TRAINERS)


@pytest.mark.parametrize("trainer_type", sorted(_SOLVER_ORTHOGONAL_TRAINERS))
def test_solver_orthogonal_trainers_accept_dpmpp_2m_on_sd3_5(trainer_type, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    cfg = _minimal_config(trainer_type=trainer_type, model_type="sd3-5", solver="dpmpp_2m")
    args = Arguments.from_dict(cfg)
    assert args.scheduler_args.solver == "dpmpp_2m"
    assert args.scheduler_args.dynamics_type == "ODE"


@pytest.mark.parametrize("trainer_type", sorted(_SOLVER_COUPLED_TRAINERS))
def test_solver_coupled_trainers_reject_dpmpp_2m_by_capability(trainer_type, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    cfg = _minimal_config(trainer_type=trainer_type, model_type="sd3-5", solver="dpmpp_2m")
    with pytest.raises(ValueError, match="does not support|deterministic-only|requires"):
        Arguments.from_dict(cfg)


def test_new_custom_forward_algorithm_automatically_admits_dpmpp_2m():
    @dataclass
    class _CustomForwardTrainingArguments(TrainingArguments):
        trainer_type: str = "custom-forward-algo"

    ta = _CustomForwardTrainingArguments(num_inference_steps=8)
    sa = SchedulerArguments(solver="dpmpp_2m", dynamics_type="ODE")
    assert ta.get_scheduler_requirement() == ANY_ROLLOUT_SCHEDULER_REQUIREMENT
    validate_scheduler_contract(sa, ta, adapter_cls=SD3_5Adapter, model_type="sd3-5")


def test_custom_adapter_and_custom_solver_compose_without_args_edits():
    custom_caps = SolverCapabilities(
        supports_stochastic=False,
        supports_transition_log_prob=False,
        supports_step_replay=True,
        is_first_order_euler=True,
        is_markov_single_step=True,
    )

    class _RestrictedAdapter(BaseAdapter):
        supported_scheduler_solvers = frozenset({"pipeline"})

    class _CustomAdapter(BaseAdapter):
        supported_scheduler_solvers = frozenset({"pipeline", "test_custom_ode"})

    class _CustomScheduler(FlowMatchEulerDiscreteSDEScheduler):
        capabilities = custom_caps

    register_solver(
        "test_custom_ode",
        lambda _pipe, _sa: _CustomScheduler(dynamics_type="ODE"),
        capabilities=custom_caps,
    )
    try:
        sa = SchedulerArguments(solver="test_custom_ode", dynamics_type="ODE")
        assert get_solver_capabilities("test_custom_ode") == custom_caps
        validate_adapter_scheduler_solver(_CustomAdapter, "test_custom_ode")
        # Unrestricted adapters (supported_scheduler_solvers=None) also admit custom solvers.
        validate_adapter_scheduler_solver(SD3_5Adapter, "test_custom_ode", model_type="sd3-5")
        loaded = load_scheduler(object(), sa)
        assert isinstance(loaded, _CustomScheduler)
        validate_euler_ode_schedulers(
            SimpleNamespace(
                scheduler=loaded,
                scheduler_group=SchedulerGroup({"latent": loaded}, primary_name="latent"),
            ),
            algorithm_name="CustomEulerAlgo",
        )
        with pytest.raises(ValueError, match="does not support scheduler.solver='test_custom_ode'"):
            validate_adapter_scheduler_solver(
                _RestrictedAdapter, "test_custom_ode", model_type="restricted"
            )
    finally:
        from flow_factory.contracts import scheduler as sched_contract
        from flow_factory.scheduler import registry as sched_registry

        sched_contract._SOLVER_CAPABILITIES.pop("test_custom_ode", None)
        sched_registry._SOLVER_FACTORY_REGISTRY.pop("test_custom_ode", None)


def test_dpmpp_2m_compatibility_is_governed_by_flow_velocity_direction():
    noise_models = []
    data_models = []
    for model_type in sorted(list_registered_models()):
        try:
            adapter_cls = get_model_adapter_class(model_type)
        except ImportError as exc:
            if "flash-attn" in str(exc):
                continue
            raise
        validate_adapter_scheduler_solver(adapter_cls, "pipeline", model_type=model_type)
        if adapter_cls.flow_velocity_direction == "noise":
            validate_adapter_scheduler_solver(adapter_cls, "dpmpp_2m", model_type=model_type)
            noise_models.append(model_type)
        else:
            assert adapter_cls.flow_velocity_direction == "data"
            with pytest.raises(ValueError, match="flow_velocity_direction='noise'"):
                validate_adapter_scheduler_solver(adapter_cls, "dpmpp_2m", model_type=model_type)
            data_models.append(model_type)
    assert {"sd3-5", "flux1", "wan2_t2v", "qwen-image", "z-image"} <= set(noise_models)
    assert {"minimax-h3-t2va", "minimax-h3-fl2va", "minimax-h3-ref2va"} <= set(data_models)


def test_realized_scheduler_group_enforces_capabilities_without_class_allowlist():
    dpm = FlowDPMpp2MScheduler()
    assert dpm.capabilities == DPMPP_2M_SOLVER_CAPABILITIES
    dpm_adapter = SimpleNamespace(
        scheduler=dpm,
        scheduler_group=SchedulerGroup({"latent": dpm}, primary_name="latent"),
    )
    # Orthogonal algorithms accept FlowDPMpp2MScheduler.
    validate_realized_scheduler_group(
        dpm_adapter, ANY_ROLLOUT_SCHEDULER_REQUIREMENT, algorithm_name="NFT"
    )
    # Euler ODE, Markov ODE, and stochastic likelihood algorithms all reject FlowDPMpp2MScheduler.
    for req in (
        EULER_ODE_UNROLL_SCHEDULER_REQUIREMENT,
        EULER_ODE_REPLAY_SCHEDULER_REQUIREMENT,
        MARKOV_ODE_SCHEDULER_REQUIREMENT,
        STOCHASTIC_LIKELIHOOD_SCHEDULER_REQUIREMENT,
    ):
        with pytest.raises(ValueError):
            validate_realized_scheduler_group(dpm_adapter, req, algorithm_name="StrictAlgo")

    # Any custom scheduler declaring first-order Euler capability is admitted without editing a tuple.
    class _CustomEulerScheduler:
        capabilities = PIPELINE_SOLVER_CAPABILITIES
        dynamics_type = "ODE"

    validate_euler_ode_schedulers(
        SimpleNamespace(scheduler=_CustomEulerScheduler()),
        algorithm_name="DRaFT-K",
    )

    # All built-in pipeline SDE schedulers declare PIPELINE_SOLVER_CAPABILITIES.
    for cls in (
        FlowMatchEulerDiscreteSDEScheduler,
        UniPCMultistepSDEScheduler,
        MiniMaxH3SDEScheduler,
    ):
        assert cls.capabilities == PIPELINE_SOLVER_CAPABILITIES


def test_scheduler_requirement_and_capability_invariants_fail_fast():
    with pytest.raises(ValueError, match="supports_stochastic=True"):
        SolverCapabilities(
            supports_stochastic=False,
            supports_transition_log_prob=True,
            supports_step_replay=False,
            is_first_order_euler=False,
            is_markov_single_step=False,
        )
    with pytest.raises(ValueError, match="both require_stochastic=True and require_ode=True"):
        SchedulerRequirement(require_stochastic=True, require_ode=True)
    with pytest.raises(ValueError, match="Unknown scheduler.solver"):
        SchedulerArguments(solver="nonexistent_solver", dynamics_type="ODE")
