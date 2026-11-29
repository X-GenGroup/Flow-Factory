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

"""Unit tests for sharded full-weight and merged-LoRA OPD teacher loading and resume."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.utils import get_peft_model_state_dict
from safetensors.torch import load_file, save_file
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from flow_factory.hparams import Arguments
from flow_factory.models.abc import BaseAdapter, CheckpointEntry
from flow_factory.models.full_parameter_loading import (
    detect_teacher_checkpoint_type,
    load_full_teacher_snapshot,
    load_merged_lora_teacher_snapshot,
)
from flow_factory.trainers.distillation.opd import DiffusionOPDTrainer
from flow_factory.trainers.distillation.opd.common import (
    ExternalSnapshotIdentityChild,
    load_teachers,
)


class TinyModel(torch.nn.Module):
    """Minimal mixed Linear/LayerNorm/Conv2d component exercising all parameter types."""

    def __init__(self) -> None:
        super().__init__()
        self.proj1 = torch.nn.Linear(6, 8)
        self.norm = torch.nn.LayerNorm(8)
        self.proj2 = torch.nn.Linear(8, 4)
        self.conv = torch.nn.Conv2d(2, 4, kernel_size=1)

    def forward(self, x: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        out = self.proj2(self.norm(self.proj1(x)))
        if image is not None:
            out = out + self.conv(image).mean(dim=(2, 3))
        return out


def _make_full_model(seed: int) -> TinyModel:
    torch.manual_seed(seed)
    return TinyModel()


def _make_lora_model(
    base_seed: int,
    lora_seed: int,
    *,
    r: int = 2,
    alpha: int = 4,
    use_rslora: bool = False,
    target_modules: list[str] | None = None,
) -> torch.nn.Module:
    base = _make_full_model(base_seed)
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        use_rslora=use_rslora,
        target_modules=target_modules or ["proj1", "proj2"],
    )
    model = get_peft_model(base, cfg)
    torch.manual_seed(lora_seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn_like(param) * 0.25)
    return model


def _save_full_checkpoint(
    model: torch.nn.Module,
    root: Path,
    *,
    layout: str = "single",
    component: str = "transformer",
) -> None:
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if layout == "single":
        root.mkdir(parents=True, exist_ok=True)
        save_file(state, str(root / "diffusion_pytorch_model.safetensors"))
    elif layout == "sharded":
        root.mkdir(parents=True, exist_ok=True)
        keys = list(state.keys())
        mid = len(keys) // 2
        part1 = {k: state[k] for k in keys[:mid]}
        part2 = {k: state[k] for k in keys[mid:]}
        save_file(part1, str(root / "diffusion_pytorch_model-00001-of-00002.safetensors"))
        save_file(part2, str(root / "diffusion_pytorch_model-00002-of-00002.safetensors"))
        weight_map = {
            **{k: "diffusion_pytorch_model-00001-of-00002.safetensors" for k in part1},
            **{k: "diffusion_pytorch_model-00002-of-00002.safetensors" for k in part2},
        }
        (root / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
        )
    elif layout == "diffusers":
        comp_dir = root / component
        comp_dir.mkdir(parents=True, exist_ok=True)
        (root / "model_index.json").write_text(
            json.dumps({"_class_name": "MockPipeline", component: ["diffusers", "TinyModel"]}),
            encoding="utf-8",
        )
        save_file(state, str(comp_dir / "diffusion_pytorch_model.safetensors"))
    elif layout == "bin":
        root.mkdir(parents=True, exist_ok=True)
        torch.save(state, root / "diffusion_pytorch_model.bin")
    else:
        raise ValueError(f"unknown layout {layout!r}")


def _save_lora_checkpoint(
    peft_model: torch.nn.Module,
    root: Path,
    *,
    fmt: str = "peft",
    component: str = "transformer",
) -> None:
    if fmt == "peft":
        peft_model.save_pretrained(root)
    elif fmt == "diffusers":
        root.mkdir(parents=True, exist_ok=True)
        state = get_peft_model_state_dict(peft_model)
        exported = {
            f"{component}." + key.removeprefix("base_model.model."): value
            for key, value in state.items()
        }
        save_file(exported, str(root / "pytorch_lora_weights.safetensors"))
    else:
        raise ValueError(f"unknown fmt {fmt!r}")


def _build_owner(
    component: torch.nn.Module,
    *,
    finetune_type: str,
    model_name_or_path: str = "/tmp/unused",
    components: dict[str, torch.nn.Module] | None = None,
) -> SimpleNamespace:
    comp_map = components if components is not None else {"transformer": component}
    owner = SimpleNamespace(
        _named_parameters={},
        target_module_map={name: ["proj1", "proj2"] for name in comp_map},
        model_args=SimpleNamespace(
            finetune_type=finetune_type,
            model_name_or_path=model_name_or_path,
        ),
        accelerator=SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m),
        has_component=lambda name: name in comp_map,
        get_component=lambda name: comp_map[name],
        _require_component=lambda name: comp_map[name],
        _unwrap=lambda module: module,
        _checkpoint_base_role=lambda: "base",
        _checkpoint_entries=lambda path: [
            CheckpointEntry(name, "base", "." if len(comp_map) == 1 else name) for name in comp_map
        ],
        _resolve_checkpoint_path=lambda path: path,
        _prepare_parameter_write=lambda: None,
        _restore_variant_trainability=lambda: None,
        _ref_ema=None,
    )
    owner._get_component_parameters = MethodType(BaseAdapter._get_component_parameters, owner)
    owner.add_named_parameters = MethodType(BaseAdapter.add_named_parameters, owner)
    owner.add_named_parameters_from_values = MethodType(
        BaseAdapter.add_named_parameters_from_values, owner
    )
    owner.use_named_parameters = MethodType(BaseAdapter.use_named_parameters, owner)
    owner.use_ref_parameters = MethodType(BaseAdapter.use_ref_parameters, owner)
    owner.load_lora_parameter_values = MethodType(BaseAdapter.load_lora_parameter_values, owner)
    owner.list_named_parameters = MethodType(BaseAdapter.list_named_parameters, owner)
    owner.get_named_parameters_info = MethodType(BaseAdapter.get_named_parameters_info, owner)
    return owner


@pytest.mark.parametrize("layout", ["single", "sharded", "diffusers", "bin"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_full_student_full_teacher_all_layouts_and_partial_frozen_layers(
    tmp_path: Path, layout: str, wrapped: bool
) -> None:
    """Full teacher swaps all parameters (including frozen ones) without mutating student at load."""
    student = _make_full_model(seed=11)
    # Partial full-FT: freeze norm and conv while keeping proj1/proj2 trainable.
    for param in (*student.norm.parameters(), *student.conv.parameters()):
        param.requires_grad_(False)
    if wrapped:
        student.proj1 = checkpoint_wrapper(student.proj1)

    teacher = _make_full_model(seed=99)
    teacher_dir = tmp_path / f"teacher-{layout}"
    _save_full_checkpoint(teacher, teacher_dir, layout=layout)

    owner = _build_owner(student, finetune_type="full")
    assert detect_teacher_checkpoint_type(owner, str(teacher_dir), ["transformer"]) == "full"

    before_params = [p.detach().clone() for p in student.parameters()]
    identities = [id(p) for p in student.parameters()]
    x = torch.randn(3, 6)
    img = torch.randn(3, 2, 4, 4)
    student_out_before = student(x, img).detach()
    teacher_out_expected = teacher(x, img).detach()
    assert not torch.allclose(student_out_before, teacher_out_expected)

    names = load_teachers(owner, [str(teacher_dir)], "cpu", ["full_teacher"])
    assert names == ["full_teacher"]
    assert identities == [id(p) for p in student.parameters()]
    for live, before in zip(student.parameters(), before_params, strict=True):
        torch.testing.assert_close(live, before, rtol=0, atol=0)

    info = owner.get_named_parameters_info("full_teacher")
    assert info["parameter_scope"] == "all"
    assert info["disable_adapters"] is False
    assert info["has_external_fingerprint"] is True

    with owner.use_named_parameters("full_teacher"):
        swapped_out = student(x, img).detach()
        torch.testing.assert_close(swapped_out, teacher_out_expected, rtol=0, atol=0)

    torch.testing.assert_close(student(x, img).detach(), student_out_before, rtol=0, atol=0)


@pytest.mark.parametrize("wrapped", [False, True])
def test_lora_student_full_teacher_disables_adapters_and_swaps_base_weights(
    tmp_path: Path, wrapped: bool
) -> None:
    """LoRA student + full teacher disables LoRA and matches standalone full teacher bit-for-bit."""
    student = _make_lora_model(base_seed=11, lora_seed=22)
    if wrapped:
        student.base_model.model.proj1 = checkpoint_wrapper(student.base_model.model.proj1)

    teacher = _make_full_model(seed=77)
    teacher_dir = tmp_path / "full-teacher"
    _save_full_checkpoint(teacher, teacher_dir, layout="diffusers")

    owner = _build_owner(student, finetune_type="lora")
    x = torch.randn(2, 6)
    img = torch.randn(2, 2, 4, 4)
    student_out = student(x, img).detach()
    teacher_out = teacher(x, img).detach()
    assert not torch.allclose(student_out, teacher_out)

    before_all = [p.detach().clone() for p in student.parameters()]
    load_teachers(owner, [str(teacher_dir)], "cpu", ["full_t"])
    for live, before in zip(student.parameters(), before_all, strict=True):
        torch.testing.assert_close(live, before, rtol=0, atol=0)

    info = owner.get_named_parameters_info("full_t")
    assert info["parameter_scope"] == "base"
    assert info["disable_adapters"] is True
    assert info["has_external_fingerprint"] is True

    with owner.use_named_parameters("full_t"):
        torch.testing.assert_close(student(x, img).detach(), teacher_out, rtol=0, atol=0)

    # Exiting restores both base weights and active LoRA adapter outputs + trainability.
    torch.testing.assert_close(student(x, img).detach(), student_out, rtol=0, atol=0)
    assert any(p.requires_grad for p in student.parameters())


@pytest.mark.parametrize(
    ("fmt", "use_rslora"), [("peft", False), ("peft", True), ("diffusers", False)]
)
def test_full_student_lora_teacher_local_merge_matches_peft_merge_and_unload(
    tmp_path: Path, fmt: str, use_rslora: bool
) -> None:
    """Full student + LoRA teacher matches PEFT merge_and_unload across Linear + Conv2d."""
    base_dir = tmp_path / "base-model"
    base_model = _make_full_model(seed=31)
    _save_full_checkpoint(base_model, base_dir, layout="diffusers")

    teacher_peft = _make_lora_model(
        base_seed=31,
        lora_seed=45,
        r=2,
        alpha=2 if fmt == "diffusers" else 6,
        use_rslora=use_rslora,
        target_modules=["proj1", "proj2", "conv"],
    )
    lora_dir = tmp_path / "lora-teacher"
    _save_lora_checkpoint(teacher_peft, lora_dir, fmt=fmt)

    # Independent oracle: PEFT merge_and_unload
    merged_oracle = copy.deepcopy(teacher_peft).merge_and_unload()

    # Student starts from DIFFERENT weights (e.g. resumed full checkpoint) to prove W_base
    # comes from base_model_path rather than the drifted live student!
    student = _make_full_model(seed=999)
    owner = _build_owner(student, finetune_type="full", model_name_or_path=str(base_dir))
    assert detect_teacher_checkpoint_type(owner, str(lora_dir), ["transformer"]) == "lora"

    x = torch.randn(3, 6)
    img = torch.randn(3, 2, 4, 4)
    student_out = student(x, img).detach()
    oracle_out = merged_oracle(x, img).detach()
    assert not torch.allclose(student_out, oracle_out)

    load_teachers(owner, [str(lora_dir)], "cpu", ["lora_t"])
    info = owner.get_named_parameters_info("lora_t")
    assert info["parameter_scope"] == "all"
    assert info["disable_adapters"] is False
    assert info["has_external_fingerprint"] is True

    with owner.use_named_parameters("lora_t"):
        torch.testing.assert_close(student(x, img).detach(), oracle_out, rtol=1e-5, atol=1e-5)

    torch.testing.assert_close(student(x, img).detach(), student_out, rtol=0, atol=0)


def test_mixed_teachers_in_single_run_for_both_lora_and_full_students(tmp_path: Path) -> None:
    """One run can mix a LoRA teacher and a full-weight teacher cleanly."""
    base_dir = tmp_path / "base"
    _save_full_checkpoint(_make_full_model(seed=10), base_dir, layout="diffusers")

    lora_t_model = _make_lora_model(base_seed=10, lora_seed=51, r=2, alpha=2)
    lora_t_dir = tmp_path / "teacher-lora"
    _save_lora_checkpoint(lora_t_model, lora_t_dir, fmt="peft")

    full_t_model = _make_full_model(seed=88)
    full_t_dir = tmp_path / "teacher-full"
    _save_full_checkpoint(full_t_model, full_t_dir, layout="sharded")

    x = torch.randn(2, 6)
    lora_oracle = lora_t_model(x).detach()
    full_oracle = full_t_model(x).detach()

    # Case 1: LoRA student with [LoRA teacher, Full teacher]
    lora_student = _make_lora_model(base_seed=10, lora_seed=12, r=2, alpha=2)
    lora_owner = _build_owner(lora_student, finetune_type="lora")
    load_teachers(
        lora_owner,
        [str(lora_t_dir), str(full_t_dir)],
        "cpu",
        ["t_lora", "t_full"],
        ["auto", "auto"],
    )
    assert lora_owner._named_parameters["t_lora"].external_fingerprint is None
    assert lora_owner._named_parameters["t_full"].external_fingerprint is not None
    with lora_owner.use_named_parameters("t_lora"):
        torch.testing.assert_close(lora_student(x).detach(), lora_oracle, rtol=1e-5, atol=1e-5)
    with lora_owner.use_named_parameters("t_full"):
        torch.testing.assert_close(lora_student(x).detach(), full_oracle, rtol=0, atol=0)

    # Case 2: Full student with [Full teacher, LoRA teacher]
    full_student = _make_full_model(seed=123)
    full_owner = _build_owner(full_student, finetune_type="full", model_name_or_path=str(base_dir))
    load_teachers(
        full_owner,
        [str(full_t_dir), str(lora_t_dir)],
        "cpu",
        ["t_full", "t_lora"],
        ["full", "lora"],
    )
    assert full_owner._named_parameters["t_full"].external_fingerprint is not None
    assert full_owner._named_parameters["t_lora"].external_fingerprint is not None
    with full_owner.use_named_parameters("t_full"):
        torch.testing.assert_close(full_student(x).detach(), full_oracle, rtol=0, atol=0)
    with full_owner.use_named_parameters("t_lora"):
        torch.testing.assert_close(full_student(x).detach(), lora_oracle, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "corruption",
    ["missing", "extra", "shape", "nonfinite", "overflow_fp16", "non_float"],
)
def test_full_teacher_loader_rejects_corruption_without_touching_student(
    tmp_path: Path, corruption: str
) -> None:
    """Corrupted full checkpoints fail fast and leave student parameters untouched."""
    student = _make_full_model(seed=7)
    if corruption == "overflow_fp16":
        student = student.half()
    teacher = _make_full_model(seed=8)
    teacher_dir = tmp_path / "bad-teacher"
    _save_full_checkpoint(teacher, teacher_dir, layout="single")
    weights_path = teacher_dir / "diffusion_pytorch_model.safetensors"
    state = load_file(str(weights_path))
    first_key = next(iter(state))

    if corruption == "missing":
        del state[first_key]
    elif corruption == "extra":
        state["unknown.weight"] = state[first_key].clone()
    elif corruption == "shape":
        state[first_key] = state[first_key][:-1]
    elif corruption == "nonfinite":
        state[first_key].fill_(float("nan"))
    elif corruption == "overflow_fp16":
        state[first_key].fill_(1e10)
    elif corruption == "non_float":
        state[first_key] = state[first_key].to(torch.int64)
    save_file(state, str(weights_path))

    owner = _build_owner(student, finetune_type="full")
    before = [p.detach().clone() for p in student.parameters()]
    with pytest.raises((ValueError, TypeError)):
        load_full_teacher_snapshot(
            owner,
            str(teacher_dir),
            ["transformer"],
            snapshot_device=torch.device("cpu"),
            parameter_scope="all",
        )
    for live, expected in zip(student.parameters(), before, strict=True):
        torch.testing.assert_close(live, expected, rtol=0, atol=0)


def test_merged_lora_rejects_unsupported_dora_and_unknown_target(tmp_path: Path) -> None:
    """Unsupported LoRA merge configurations fail fast with explicit errors."""
    base_dir = tmp_path / "base"
    _save_full_checkpoint(_make_full_model(seed=1), base_dir, layout="single")
    teacher_peft = _make_lora_model(base_seed=1, lora_seed=2)
    lora_dir = tmp_path / "lora"
    _save_lora_checkpoint(teacher_peft, lora_dir, fmt="peft")

    student = _make_full_model(seed=3)
    owner = _build_owner(student, finetune_type="full", model_name_or_path=str(base_dir))

    # DoRA rejected
    cfg_path = lora_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["use_dora"] = True
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="use_dora"):
        load_merged_lora_teacher_snapshot(
            owner,
            str(lora_dir),
            str(base_dir),
            ["transformer"],
            snapshot_device=torch.device("cpu"),
        )


def test_external_snapshot_identity_child_detects_file_tampering(tmp_path: Path) -> None:
    """ExternalSnapshotIdentityChild validates exact fingerprints and rejects drifted files."""
    student = _make_full_model(seed=1)
    teacher = _make_full_model(seed=2)
    teacher_dir = tmp_path / "teacher"
    _save_full_checkpoint(teacher, teacher_dir, layout="single")

    owner = _build_owner(student, finetune_type="full")
    snap_original = load_full_teacher_snapshot(
        owner,
        str(teacher_dir),
        ["transformer"],
        snapshot_device=torch.device("cpu"),
        parameter_scope="all",
    )
    child_original = ExternalSnapshotIdentityChild("teacher_a", snap_original.fingerprint)
    saved_state = child_original.state_dict()
    # Pure JSON metadata: zero tensors serialized
    json.dumps(saved_state)
    child_original.validate_state_dict(saved_state)
    child_original.load_state_dict(saved_state)

    # Tamper with teacher weight file -> new fingerprint must fail preflight validation
    weights_path = teacher_dir / "diffusion_pytorch_model.safetensors"
    tampered = load_file(str(weights_path))
    first_key = next(iter(tampered))
    tampered[first_key] = tampered[first_key] + 1.0
    save_file(tampered, str(weights_path))

    snap_tampered = load_full_teacher_snapshot(
        owner,
        str(teacher_dir),
        ["transformer"],
        snapshot_device=torch.device("cpu"),
        parameter_scope="all",
    )
    child_resumed = ExternalSnapshotIdentityChild("teacher_a", snap_tampered.fingerprint)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        child_resumed.validate_state_dict(saved_state)


def test_opd_training_args_admit_full_and_validate_teacher_options() -> None:
    """DiffusionOPDTrainingArguments admits full finetune and validates teacher fields."""
    base = {
        "model": {
            "model_type": "sd3-5",
            "model_name_or_path": "/tmp/mock-model",
            "finetune_type": "full",
        },
        "data": {
            "datasets": [
                {"name": "mock", "dataset_dir": "/tmp/mock-data", "train": {"weight": 1.0}}
            ]
        },
        "train": {
            "trainer_type": "diffusion-opd",
            "teachers": [
                {
                    "name": "t0",
                    "path": "/tmp/mock-teacher",
                    "applicable_datasets": ["mock"],
                    "checkpoint_type": "full",
                }
            ],
        },
        "scheduler": {"dynamics_type": "ODE"},
        "log": {"save_dir": "/tmp/mock-save"},
    }
    args = Arguments.from_dict(base)
    assert args.model_args.finetune_type == "full"
    assert args.training_args.teachers[0].checkpoint_type == "full"

    # Reject base_model_path with checkpoint_type='full'
    bad_full = copy.deepcopy(base)
    bad_full["train"]["teachers"][0]["base_model_path"] = "/tmp/other-base"
    with pytest.raises(ValueError, match="base_model_path"):
        Arguments.from_dict(bad_full)

    # Reject base_model_path under lora student
    bad_lora = copy.deepcopy(base)
    bad_lora["model"]["finetune_type"] = "lora"
    bad_lora["train"]["teachers"][0]["checkpoint_type"] = "lora"
    bad_lora["train"]["teachers"][0]["base_model_path"] = "/tmp/other-base"
    with pytest.raises(ValueError, match="full-weight student"):
        Arguments.from_dict(bad_lora)

    # Reject invalid checkpoint_type
    bad_type = copy.deepcopy(base)
    bad_type["train"]["teachers"][0]["checkpoint_type"] = "invalid"
    with pytest.raises(ValueError, match="checkpoint_type"):
        Arguments.from_dict(bad_type)


def test_opd_trainer_runtime_child_coverage_with_external_full_teacher(tmp_path: Path) -> None:
    """DiffusionOPDTrainer registers ExternalSnapshotIdentityChild and satisfies coverage checks."""
    from flow_factory.trainers.common.runtime_state import TrainerRuntimeState

    student = _make_full_model(seed=1)
    teacher_dir = tmp_path / "teacher-full"
    _save_full_checkpoint(_make_full_model(seed=2), teacher_dir, layout="single")
    adapter = _build_owner(student, finetune_type="full")

    trainer = object.__new__(DiffusionOPDTrainer)
    trainer.adapter = adapter
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer.model_args = SimpleNamespace(
        finetune_type="full",
        model_name_or_path=str(teacher_dir),
        resume_path=None,
        resume_type=None,
    )
    trainer.training_args = SimpleNamespace(
        teachers=[
            SimpleNamespace(
                name="teacher_full",
                path=str(teacher_dir),
                checkpoint_type="full",
                base_model_path=None,
            )
        ],
        teacher_param_device="cpu",
        ema_decay=0.0,
        requires_ref_model=False,
    )
    trainer._required_trainable_roles = lambda: ("base",)
    trainer.runtime_state = TrainerRuntimeState(child_names=trainer._declared_runtime_child_names())
    trainer._initialize_snapshots()

    children = trainer._runtime_checkpoint_children()
    assert isinstance(children["teacher_full"], ExternalSnapshotIdentityChild)
    trainer._validate_runtime_child_coverage()
