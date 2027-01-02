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

"""Tests for execution contracts and four-axis orthogonality across registries."""

import ast
import importlib.util
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import pytest
from accelerate.utils import DistributedType

from flow_factory.contracts.execution import (
    ONLINE_EXECUTION_CONTRACT,
    ONLINE_NO_FEEDBACK_EXECUTION_CONTRACT,
    AcquisitionMode,
    FeedbackMode,
)
from flow_factory.hparams import Arguments
from flow_factory.hparams.training_args import (
    DiffusionOPDTrainingArguments,
    DMD2TrainingArguments,
    TDMR1TrainingArguments,
    TDMTrainingArguments,
    TrainingArguments,
    list_registered_training_args,
)
from flow_factory.models.abc import BaseAdapter
from flow_factory.models.registry import get_model_adapter_class, list_registered_models
from flow_factory.trainers.common.context_parallel import (
    context_parallel_training_capability,
    validate_context_parallel_config,
)
from flow_factory.trainers.multirole.backend import validate_supported_distributed_plan
from flow_factory.trainers.registry import get_trainer_class, list_registered_trainers

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

# Algorithms whose mathematical formulation requires ODE dynamics during pre-load validation.
_ODE_REQUIRED_TRAINERS = frozenset(
    {"art", "diffusion-opd", "dmd2", "draft", "drtune", "refl", "tdm", "tdm-r1"}
)

# Standard finetune modes expected to compose orthogonally with every algorithm.
_STANDARD_FINETUNE_TYPES = ("lora", "full")

# Leaf trainer directories where backend / parallelism / model-family gates must not appear
# outside documented exceptions.
_LEAF_TRAINER_DIRS = (
    REPOSITORY_ROOT / "src/flow_factory/trainers/rl",
    REPOSITORY_ROOT / "src/flow_factory/trainers/offline",
    REPOSITORY_ROOT / "src/flow_factory/trainers/distillation",
)


@dataclass(frozen=True)
class OrthogonalityException:
    """Explicit, documented incompatibility along one of the four framework axes."""

    error_match: str
    reason: str


def _documented_model_algorithm_exceptions() -> dict[tuple[str, str], OrthogonalityException]:
    """Return every sanctioned (trainer_type, model_type) pre-load rejection.

    Per ``.agents/knowledge/constraints.md`` (#11a), every registered algorithm must
    support every registered model by default (and vice versa). Any genuine exception
    must fail fast during pre-load validation with an actionable reason and be listed
    explicitly here. Currently ALL 19 × 19 = 361 pairs compose with zero exceptions.
    """
    return {}


def _documented_finetune_exceptions() -> dict[tuple[str, str], OrthogonalityException]:
    """Return every sanctioned (trainer_type, finetune_type) pre-load rejection.

    All 19 registered algorithms compose with both ``lora`` and ``full`` fine-tuning
    with zero exceptions.
    """
    return {}


def _minimal_preload_config(
    trainer_type: str,
    model_type: str,
    *,
    finetune_type: str = "lora",
) -> dict:
    """Build the minimal valid configuration for pre-load admission validation."""
    trainer_cls = get_trainer_class(trainer_type)
    contract = trainer_cls.execution_contract
    config: dict = {
        "model": {
            "model_type": model_type,
            "model_name_or_path": "/tmp/mock-model",
            "finetune_type": finetune_type,
        },
        "train": {
            "trainer_type": trainer_type,
            "per_device_batch_size": 2,
            "unique_sample_num_per_epoch": 2,
            "group_size": 2,
        },
        "log": {"save_dir": "/tmp/mock-save"},
    }
    if contract.acquisition is AcquisitionMode.DATASET:
        config["data"] = {
            "datasets": [
                {
                    "name": "mock",
                    "dataset_dir": "/tmp/mock-dataset",
                    "train": {"weight": 1.0},
                }
            ]
        }
    elif trainer_type == "diffusion-opd":
        config["data"] = {
            "datasets": [
                {
                    "name": "mock",
                    "dataset_dir": "/tmp/mock-dataset",
                    "train": {"weight": 1.0},
                }
            ]
        }
        config["train"]["teachers"] = [
            {
                "name": "teacher0",
                "path": "/tmp/mock-teacher",
                "applicable_datasets": ["mock"],
            }
        ]
    if trainer_type in _ODE_REQUIRED_TRAINERS:
        config["scheduler"] = {"dynamics_type": "ODE"}
    if contract.feedback is not FeedbackMode.NONE:
        reward_model = (
            "tests.distributed.refl_reward.MediaReward"
            if contract.feedback is FeedbackMode.DIFFERENTIABLE_REWARD
            else "pickscore"
        )
        config["rewards"] = [{"reward_model": reward_model}]
    return config


def _assert_bagel_static_adapter_declarations() -> None:
    """Validate BagelAdapter four-axis declarations via AST when flash_attn is absent on CPU CI."""
    path = REPOSITORY_ROOT / "src/flow_factory/models/bagel/bagel.py"
    cls = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "BagelAdapter"
    )
    assigned_names = {
        target.id
        for node in cls.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    method_names = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
    # Model-algorithm hooks
    assert "differentiable_decode_fields" in assigned_names
    assert "pipeline_io_contract" in assigned_names
    assert "offline_training_forward_overrides" in assigned_names
    assert "_decode_differentiable_state" in method_names
    assert "build_output_state_codec" in method_names
    # Parallelism & sharded materialization hooks
    assert "context_parallel_capability" in assigned_names
    assert "supports_sharded_target_materialization" in assigned_names
    assert "tensor_parallel_plan" in method_names
    assert "sequence_parallel_plan" in method_names
    assert "validate_context_parallel_module" in method_names
    assert "compose_context_parallel_sequence_boundaries" in method_names


def test_builtin_argument_and_trainer_registries_do_not_drift() -> None:
    """Every built-in algorithm pair declares equal execution semantics."""
    argument_registry = list_registered_training_args()
    trainer_registry = list_registered_trainers()

    assert set(argument_registry) == set(trainer_registry)
    for name, arguments_class in argument_registry.items():
        assert arguments_class.execution_contract == get_trainer_class(name).execution_contract


def test_reward_free_distillation_declares_feedback_independently() -> None:
    """Distillation remains generation acquisition while omitting runtime rewards."""
    for arguments_class in (
        DMD2TrainingArguments,
        TDMTrainingArguments,
        DiffusionOPDTrainingArguments,
    ):
        assert arguments_class.execution_contract is ONLINE_NO_FEEDBACK_EXECUTION_CONTRACT
    assert TDMR1TrainingArguments.execution_contract is ONLINE_EXECUTION_CONTRACT


def test_execution_contract_is_not_a_serialized_configuration_field() -> None:
    """Users select semantics through trainer_type rather than raw contract fields."""
    arguments = TrainingArguments()

    assert "execution_contract" not in {field.name for field in fields(arguments)}
    assert "execution_contract" not in arguments.to_dict()


@pytest.mark.parametrize(
    "values",
    [
        {"execution_contract": "dataset"},
        {"extra_kwargs": {"execution_contract": "dataset"}},
    ],
)
def test_user_cannot_override_execution_contract(values: dict) -> None:
    """The selected algorithm owns its execution semantics."""
    with pytest.raises(ValueError, match="selected by trainer_type"):
        TrainingArguments.from_dict(values)


def test_documented_orthogonality_exceptions_are_registered_and_explained() -> None:
    """Keep every documented exception tied to registered entries with an explicit reason."""
    trainers = set(list_registered_trainers())
    models = set(list_registered_models())

    for (trainer_type, model_type), exception in _documented_model_algorithm_exceptions().items():
        assert trainer_type in trainers, f"Unknown trainer in exceptions: {trainer_type!r}"
        assert model_type in models, f"Unknown model in exceptions: {model_type!r}"
        assert exception.reason.strip(), f"Missing reason for {(trainer_type, model_type)!r}"
        assert (
            exception.error_match.strip()
        ), f"Missing error_match for {(trainer_type, model_type)!r}"

    for (trainer_type, finetune_type), exception in _documented_finetune_exceptions().items():
        assert trainer_type in trainers, f"Unknown trainer in exceptions: {trainer_type!r}"
        assert finetune_type in _STANDARD_FINETUNE_TYPES
        assert exception.reason.strip(), f"Missing reason for {(trainer_type, finetune_type)!r}"
        assert (
            exception.error_match.strip()
        ), f"Missing error_match for {(trainer_type, finetune_type)!r}"


def test_registered_model_algorithm_orthogonality_matrix() -> None:
    """Enforce complete Algorithms × Models pre-load closure (all 19 × 19 pairs)."""
    trainers = sorted(list_registered_trainers())
    models = sorted(list_registered_models())
    exceptions = _documented_model_algorithm_exceptions()
    has_flash_attn = importlib.util.find_spec("flash_attn") is not None

    for trainer_type in trainers:
        trainer_cls = get_trainer_class(trainer_type)
        for model_type in models:
            config = _minimal_preload_config(trainer_type, model_type)
            exception = exceptions.get((trainer_type, model_type))

            if model_type == "bagel" and not has_flash_attn:
                _assert_bagel_static_adapter_declarations()
                if exception is not None:
                    with pytest.raises(ValueError, match=exception.error_match):
                        Arguments.from_dict(config)
                elif (
                    trainer_cls.execution_contract.feedback
                    is not FeedbackMode.DIFFERENTIABLE_REWARD
                ):
                    # Differentiable-reward args import BagelAdapter for decode fields;
                    # AST check above verifies BagelAdapter declarations on CPU CI.
                    Arguments.from_dict(config)
                continue

            adapter_cls = get_model_adapter_class(model_type)
            if exception is not None:
                with pytest.raises(ValueError, match=exception.error_match):
                    Arguments.from_dict(config)
                    trainer_cls.validate_adapter_class_execution_contract(adapter_cls)
            else:
                args = Arguments.from_dict(config)
                assert args.training_args.trainer_type == trainer_type
                assert args.model_args.model_type == model_type
                trainer_cls.validate_adapter_class_execution_contract(adapter_cls)


def test_registered_algorithm_finetune_orthogonality_matrix() -> None:
    """Enforce complete Algorithms × {lora, full} closure with fail-fast documented exceptions."""
    trainers = sorted(list_registered_trainers())
    exceptions = _documented_finetune_exceptions()

    for trainer_type in trainers:
        for finetune_type in _STANDARD_FINETUNE_TYPES:
            config = _minimal_preload_config(trainer_type, "sd3-5", finetune_type=finetune_type)
            exception = exceptions.get((trainer_type, finetune_type))
            if exception is not None:
                with pytest.raises(ValueError, match=exception.error_match):
                    Arguments.from_dict(config)
            else:
                args = Arguments.from_dict(config)
                assert args.model_args.finetune_type == finetune_type


def test_registered_models_declare_shared_parallelism_and_capability_contracts() -> None:
    """Check the declared mesh, loading and codec contracts for each registered adapter."""
    models = sorted(list_registered_models())
    has_flash_attn = importlib.util.find_spec("flash_attn") is not None

    for model_type in models:
        if model_type == "bagel" and not has_flash_attn:
            _assert_bagel_static_adapter_declarations()
            continue

        adapter_cls = get_model_adapter_class(model_type)
        if model_type == "magi2":
            assert adapter_cls.supports_expert_parallel
        # TP / SP shared hooks
        assert (
            adapter_cls.tensor_parallel_plan is not BaseAdapter.tensor_parallel_plan
        ), f"{model_type} must declare tensor_parallel_plan()"
        assert (
            adapter_cls.sequence_parallel_plan is not BaseAdapter.sequence_parallel_plan
        ), f"{model_type} must declare sequence_parallel_plan()"
        # CP + TP/CP composition hooks
        capability = adapter_cls.context_parallel_capability
        assert capability is not None, f"{model_type} must declare context_parallel_capability"
        assert (
            capability.tensor_parallel is True
        ), f"{model_type} must support TP+CP composition (context_parallel_capability.tensor_parallel=True)"
        assert (
            adapter_cls.validate_context_parallel_module
            is not BaseAdapter.validate_context_parallel_module
        ), f"{model_type} must declare validate_context_parallel_module()"
        assert (
            adapter_cls.compose_context_parallel_sequence_boundaries
            is not BaseAdapter.compose_context_parallel_sequence_boundaries
        ), f"{model_type} must declare compose_context_parallel_sequence_boundaries()"
        # Sharded FSDP2 materialization, differentiable decoding, and offline output codec
        assert (
            adapter_cls.supports_sharded_target_materialization is True
        ), f"{model_type} must declare supports_sharded_target_materialization=True"
        assert (
            adapter_cls.differentiable_decode_fields
        ), f"{model_type} must declare non-empty differentiable_decode_fields"
        adapter_cls.validate_offline_output_capability()


def test_registered_trainers_declare_parallelism_and_no_ad_hoc_backend_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every registered trainer admits TP/SP/CP and relies on shared distributed backend gating."""
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setattr(
        "flow_factory.trainers.common.context_parallel.version",
        lambda name: {"torch": "2.11.0", "accelerate": "1.15.0", "diffusers": "0.42.1"}[name],
    )
    wan_cls = get_model_adapter_class("wan2_t2v")
    cp_config = Arguments.from_dict(
        {
            "mixed_precision": "bf16",
            "model": {
                "model_type": "wan2_t2v",
                "model_name_or_path": "/tmp/mock-wan",
                "compute_precision_policy": "cross_attention_fp32_v1",
            },
            "parallelism": {
                "dp_replicate_size": 1,
                "dp_shard_size": 2,
                "tp_size": 2,
                "cp_size": 2,
                "sequence_parallel": True,
            },
            "train": {
                "trainer_type": "sft",
                "per_device_batch_size": 1,
                "gradient_accumulation_steps": 1,
            },
            "data": {
                "datasets": [
                    {
                        "name": "mock",
                        "dataset_dir": "/tmp/mock-dataset",
                        "train": {"weight": 1.0},
                    }
                ]
            },
            "acceleration": {
                "shared": [{"name": "attention_backend", "params": {"backend": "native"}}]
            },
            "log": {"save_dir": "/tmp/mock-save"},
        }
    )

    for trainer_type in sorted(list_registered_trainers()):
        trainer_cls = get_trainer_class(trainer_type)
        # Explicit CP capability declared directly on each concrete trainer class.
        capability = context_parallel_training_capability(trainer_cls)
        assert capability.loss_gradient == "full_output"
        validate_context_parallel_config(cp_config, wan_cls, trainer_cls)

    # Centralized distributed backend gate admits DDP, FSDP2, and DeepSpeed ZeRO-1/2,
    # and rejects DeepSpeed ZeRO-3.
    for dist_type, zero_stage in (
        (DistributedType.NO, None),
        (DistributedType.MULTI_GPU, None),
        (DistributedType.FSDP, None),
        (DistributedType.DEEPSPEED, 1),
        (DistributedType.DEEPSPEED, 2),
    ):
        acc = SimpleNamespace(
            distributed_type=dist_type,
            state=SimpleNamespace(
                deepspeed_plugin=(
                    None if zero_stage is None else SimpleNamespace(zero_stage=zero_stage)
                )
            ),
        )
        validate_supported_distributed_plan(acc)

    zero3 = SimpleNamespace(
        distributed_type=DistributedType.DEEPSPEED,
        state=SimpleNamespace(deepspeed_plugin=SimpleNamespace(zero_stage=3)),
    )
    with pytest.raises(ValueError, match="DeepSpeed ZeRO-3"):
        validate_supported_distributed_plan(zero3)

    # Leaf trainer modules must not reject DistributedType.DEEPSPEED or DistributedType.FSDP
    # directly; backend gating belongs to shared multirole/backend validators.
    for directory in _LEAF_TRAINER_DIRS:
        for path in sorted(directory.rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            assert "DistributedType.DEEPSPEED" not in source, (
                f"Leaf trainer {path.relative_to(REPOSITORY_ROOT)} contains a direct "
                "DistributedType.DEEPSPEED gate; use shared backend validation instead."
            )
            assert "DistributedType.FSDP" not in source, (
                f"Leaf trainer {path.relative_to(REPOSITORY_ROOT)} contains a direct "
                "DistributedType.FSDP gate; use shared backend validation instead."
            )


@pytest.mark.parametrize(
    "plan,mode,backend,reason",
    [
        ({"tp_size": 2}, "lora", "MULTI_GPU", "TP and CP require FSDP2"),
        ({"cp_size": 2}, "lora", "MULTI_GPU", "TP and CP require FSDP2"),
        ({"ep_size": 2, "target_materialization": "sharded"}, "lora", "FSDP", "replicated target"),
        ({"ep_size": 2}, "full", "NO", "Trainable experts require DDP, FSDP or ZeRO-1/2"),
        ({"ep_size": 2}, "lora", "DEEPSPEED", "ZeRO stage 1 or 2"),
        ({"ep_size": 2}, "lora", "FSDP", "active FSDP plugin"),
    ],
)
def test_magi2_rejects_incompatible_layout_before_reading_weights(
    monkeypatch, plan, mode, backend, reason
):
    monkeypatch.setenv("WORLD_SIZE", "2")
    data = _minimal_preload_config("sft", "magi2", finetune_type=mode)
    data["parallelism"] = plan
    config = Arguments.from_dict(data)
    cls = get_model_adapter_class("magi2")
    with pytest.raises(ValueError, match=reason):
        cls(config, SimpleNamespace(distributed_type=backend))


def test_ep_rejects_unimplemented_adapter_before_construction(monkeypatch):
    from flow_factory.models.loader import load_model

    monkeypatch.setenv("WORLD_SIZE", "2")
    data = _minimal_preload_config("sft", "sd3-5")
    data["parallelism"] = {"ep_size": 2}
    with pytest.raises(ValueError, match="no expert-parallel implementation"):
        load_model(Arguments.from_dict(data), SimpleNamespace())


@pytest.mark.parametrize(
    "change,reason",
    [
        ("replicas", "single world-wide EP group"),
        ("efficient", "cpu_ram_efficient_loading"),
        ("regex", "ignored_modules regex"),
        ("dtype", "FP32 master"),
        ("partial", "target_modules=all"),
        ("export", "save_model_only=false"),
        ("gather", "SHARDED_STATE_DICT"),
        ("resume", "native base or a training-state checkpoint"),
    ],
)
def test_full_magi2_expert_plan_rejects_unsafe_layouts(monkeypatch, change, reason):
    """Fail before the checkpoint loader can allocate the native transformer."""
    monkeypatch.setenv("WORLD_SIZE", "4")
    data = _minimal_preload_config("sft", "magi2", finetune_type="full")
    data["parallelism"] = dict(ep_size=2 if change == "replicas" else 4, dp_shard_size=4)
    data["model"].update(
        target_modules="default" if change == "partial" else "all",
        trainable_parameters_dtype="bf16" if change == "dtype" else "fp32",
    )
    data["log"].update(save_freq=1, save_model_only=change == "export")
    plugin = SimpleNamespace(
        fsdp_version=2,
        cpu_ram_efficient_loading=change == "efficient",
        state_dict_type=SimpleNamespace(
            name="FULL_STATE_DICT" if change == "gather" else "SHARDED_STATE_DICT"
        ),
        ignored_modules=".*" if change == "regex" else None,
    )
    accelerator = SimpleNamespace(
        distributed_type="FSDP", num_processes=4, state=SimpleNamespace(fsdp_plugin=plugin)
    )
    config = Arguments.from_dict(data)
    if change == "resume":
        config.model_args.resume_type = "full"
    cls = get_model_adapter_class("magi2")
    with pytest.raises(ValueError, match=reason):
        cls(config, accelerator)


@pytest.mark.parametrize(
    "backend,plugin,reason",
    [
        ("DEEPSPEED", SimpleNamespace(zero_stage=3), "ZeRO stage 1 or 2"),
        (
            "FSDP",
            SimpleNamespace(fsdp_version=1, cpu_ram_efficient_loading=True, use_orig_params=True),
            "cpu_ram_efficient_loading=false",
        ),
        (
            "FSDP",
            SimpleNamespace(fsdp_version=1, cpu_ram_efficient_loading=False, use_orig_params=False),
            "use_orig_params=true",
        ),
    ],
)
def test_magi2_expert_buffers_require_safe_backend_preparation(
    monkeypatch, backend, plugin, reason
):
    monkeypatch.setenv("WORLD_SIZE", "2")
    data = _minimal_preload_config("sft", "magi2", finetune_type="lora")
    data["parallelism"] = {"ep_size": 2}
    state = SimpleNamespace(
        fsdp_plugin=plugin if backend == "FSDP" else None,
        deepspeed_plugin=plugin if backend == "DEEPSPEED" else None,
    )
    cls = get_model_adapter_class("magi2")
    with pytest.raises(ValueError, match=reason):
        cls(Arguments.from_dict(data), SimpleNamespace(distributed_type=backend, state=state))
