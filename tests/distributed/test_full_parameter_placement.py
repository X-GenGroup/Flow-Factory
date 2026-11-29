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

"""CPU 2x2 DTensor placement proofs for sharded full-weight and merged-LoRA OPD teachers."""

from __future__ import annotations

import copy
import json
import traceback
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
import torch.distributed as dist
from conftest import run_gloo_ranks
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

from flow_factory.models.abc import BaseAdapter, CheckpointEntry
from flow_factory.trainers.distillation.opd.common import load_teachers


class _ShardedBlock(torch.nn.Module):
    """Two-layer linear block exercising Colwise, Rowwise, and Replicate placements."""

    def __init__(self) -> None:
        super().__init__()
        self.col = torch.nn.Linear(8, 8)
        self.row = torch.nn.Linear(8, 8)
        self.norm = torch.nn.LayerNorm(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.row(self.col(x)))


def _placements_for(name: str, parameter: torch.nn.Parameter):
    """Assign realistic 2D (FSDP2 x TP) placements across weights and biases."""
    if parameter.ndim == 2:
        if "col" in name:
            return (_StridedShard(0, split_factor=2), Shard(0))
        if "row" in name:
            return (Shard(0), Shard(1))
    if parameter.ndim == 1 and "col.bias" in name:
        return (_StridedShard(0, split_factor=2), Shard(0))
    return (Shard(0), Replicate())


def _shard_module(module: torch.nn.Module, mesh: DeviceMesh) -> None:
    """Replace every parameter with a DTensor using the 2x2 FSDP2 x TP mesh."""
    for name, parameter in tuple(module.named_parameters()):
        placements = _placements_for(name, parameter)
        parent_name, leaf = name.rsplit(".", 1)
        sharded = distribute_tensor(parameter.detach(), mesh, placements, src_data_rank=None)
        setattr(
            module.get_submodule(parent_name),
            leaf,
            torch.nn.Parameter(sharded, requires_grad=parameter.requires_grad),
        )


def _owner(module: torch.nn.Module, finetune_type: str, base_path: str) -> SimpleNamespace:
    owner = SimpleNamespace(
        _named_parameters={},
        target_module_map={"transformer": ["col", "row"]},
        model_args=SimpleNamespace(finetune_type=finetune_type, model_name_or_path=base_path),
        accelerator=SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m),
        has_component=lambda name: name == "transformer",
        get_component=lambda name: module,
        _require_component=lambda name: module,
        _unwrap=lambda m: m,
        _checkpoint_base_role=lambda: "base",
        _checkpoint_entries=lambda path: [CheckpointEntry("transformer", "base", ".")],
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
    owner.list_named_parameters = MethodType(BaseAdapter.list_named_parameters, owner)
    return owner


def _write_sharded_full(model: torch.nn.Module, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    keys = list(state.keys())
    half = len(keys) // 2
    p1 = {k: state[k] for k in keys[:half]}
    p2 = {k: state[k] for k in keys[half:]}
    save_file(p1, str(directory / "diffusion_pytorch_model-00001-of-00002.safetensors"))
    save_file(p2, str(directory / "diffusion_pytorch_model-00002-of-00002.safetensors"))
    weight_map = {
        **{k: "diffusion_pytorch_model-00001-of-00002.safetensors" for k in p1},
        **{k: "diffusion_pytorch_model-00002-of-00002.safetensors" for k in p2},
    }
    (directory / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )


def _worker(rank: int, store_path: str, result_dir: str, options: dict) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=4)
    result = {"rank": rank}
    try:
        root = Path(result_dir)
        base_dir = root / "base"
        full_teacher_dir = root / "full_teacher"
        lora_teacher_dir = root / "lora_teacher"

        torch.manual_seed(101)
        base_model = _ShardedBlock()
        torch.manual_seed(202)
        full_teacher = _ShardedBlock()
        lora_teacher = get_peft_model(
            copy.deepcopy(base_model),
            LoraConfig(r=2, lora_alpha=6, target_modules=["col", "row"]),
        )
        torch.manual_seed(303)
        with torch.no_grad():
            for name, param in lora_teacher.named_parameters():
                if "lora_" in name:
                    param.copy_(torch.randn_like(param) * 0.3)
        merged_oracle = copy.deepcopy(lora_teacher).merge_and_unload()

        if rank == 0:
            _write_sharded_full(base_model, base_dir)
            _write_sharded_full(full_teacher, full_teacher_dir)
            lora_teacher.save_pretrained(lora_teacher_dir)
        dist.barrier()

        mesh = DeviceMesh("cpu", torch.arange(4).reshape(2, 2))

        # 1. full student + [full teacher, lora teacher] under 2x2 _StridedShard / Shard mesh
        torch.manual_seed(404)
        full_student = _ShardedBlock()
        _shard_module(full_student, mesh)
        full_owner = _owner(full_student, "full", str(base_dir))
        live_full = full_owner._get_component_parameters(["transformer"], scope="all")
        identities_full = [id(p) for p in live_full]
        local_before_full = [p.to_local().detach().clone() for p in live_full]

        load_teachers(
            full_owner,
            [str(full_teacher_dir), str(lora_teacher_dir)],
            "cpu",
            ["t_full", "t_lora"],
            ["full", "lora"],
        )
        assert identities_full == [
            id(p) for p in full_owner._get_component_parameters(["transformer"], scope="all")
        ]
        for param, before in zip(live_full, local_before_full, strict=True):
            torch.testing.assert_close(param.to_local(), before, rtol=0, atol=0)

        for teacher_name, expected_model, tol in (
            ("t_full", full_teacher, (0.0, 0.0)),
            ("t_lora", merged_oracle, (1e-5, 1e-5)),
        ):
            expected_params = list(expected_model.parameters())
            stored = full_owner._named_parameters[teacher_name].ema_wrapper.ema_parameters
            for live, snap, expected in zip(live_full, stored, expected_params, strict=True):
                assert isinstance(snap, DTensor)
                assert snap.device_mesh == live.device_mesh
                assert snap.placements == live.placements
                torch.testing.assert_close(snap.full_tensor(), expected, rtol=tol[0], atol=tol[1])
            with full_owner.use_named_parameters(teacher_name):
                for live, expected in zip(live_full, expected_params, strict=True):
                    torch.testing.assert_close(
                        live.full_tensor(), expected, rtol=tol[0], atol=tol[1]
                    )
            for live, before in zip(live_full, local_before_full, strict=True):
                torch.testing.assert_close(live.to_local(), before, rtol=0, atol=0)

        # 2. lora student + full teacher under 2x2 _StridedShard / Shard mesh
        torch.manual_seed(505)
        lora_student = get_peft_model(
            _ShardedBlock(),
            LoraConfig(r=2, lora_alpha=4, target_modules=["col", "row"]),
        )
        _shard_module(lora_student, mesh)
        lora_owner = _owner(lora_student, "lora", str(base_dir))
        live_base = lora_owner._get_component_parameters(["transformer"], scope="base")
        local_before_base = [p.to_local().detach().clone() for p in live_base]

        load_teachers(lora_owner, [str(full_teacher_dir)], "cpu", ["t_full"], ["full"])
        for live, before in zip(live_base, local_before_base, strict=True):
            torch.testing.assert_close(live.to_local(), before, rtol=0, atol=0)

        expected_full_params = list(full_teacher.parameters())
        with lora_owner.use_named_parameters("t_full"):
            for live, expected in zip(live_base, expected_full_params, strict=True):
                torch.testing.assert_close(live.full_tensor(), expected, rtol=0, atol=0)
        for live, before in zip(live_base, local_before_base, strict=True):
            torch.testing.assert_close(live.to_local(), before, rtol=0, atol=0)

        result.update(
            status="pass",
            strided_full_teacher=True,
            strided_merged_lora_teacher=True,
            strided_lora_student_full_teacher=True,
        )
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result, indent=2))
        dist.destroy_process_group()


def test_cpu_strided_mesh_full_and_merged_lora_teacher_import(tmp_path: Path) -> None:
    """Verify sharded 2x2 DTensor local-slice full and merged-LoRA teacher snapshots."""
    for result in run_gloo_ranks(_worker, tmp_path, 4, {}):
        assert "error" not in result, result.get("error")
        assert result["status"] == "pass"
