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

"""Native GPU closure for model-agnostic DRaFT-K and DRTune across models, backends, and TP/SP/CP."""

from __future__ import annotations

import json
import os
import traceback
from dataclasses import fields, replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from conftest import run_gloo_ranks
from test_model_preparation import runtime_observation
from test_refl_models import MODELS, build_model_fixture


def _euler_model_config(
    root: Path,
    output: Path,
    algorithm: str,
    model: str,
    *,
    finetune_type: str = "full",
    tp: int = 1,
    cp: int = 1,
    dp: int = 1,
    backend: str = "fsdp2",
    stop_range: tuple[int, int] | None = None,
):
    from importlib import import_module

    from flow_factory.hparams import (
        DRaFTTrainingArguments,
        DRTuneTrainingArguments,
        ParallelismArguments,
    )
    from flow_factory.hparams.reward_args import MultiRewardArguments
    from flow_factory.hparams.scheduler_args import SchedulerArguments

    module = import_module(MODELS[model][0])
    options = {
        "algorithm": "grpo-guard",
        "training_mode": finetune_type,
        "tp_size": 2,
        "cp_size": 1,
        "dp_size": 1,
        **MODELS[model][1],
    }
    if model.startswith("minimax-h3") or model.startswith("ltx2"):
        options["algorithm"] = "grpo"
    if model == "sd3-5":
        options["algorithm"] = "dppo"
    with patch.dict(os.environ, {"WORLD_SIZE": "2"}):
        if model == "minimax-h3-t2va":
            base = module.make_config(root, output, options, "t2va")
        else:
            base = module.make_config(root, output, options)

    args_cls = DRaFTTrainingArguments if algorithm == "draft" else DRTuneTrainingArguments
    train = {
        field.name: getattr(base.training_args, field.name)
        for field in fields(args_cls)
        if field.init and hasattr(base.training_args, field.name)
    }
    train.update(
        trainer_type=algorithm,
        max_epochs=2,
        group_size=1,
        ema_decay=0.0,
        unique_sample_num_per_epoch=dp,
        gradient_step_per_epoch=1,
        gradient_accumulation_steps="auto",
        num_inner_epochs=1,
        num_inference_steps=3,
        seed=57,
    )
    if algorithm == "draft":
        train["draft_backprop_steps"] = 2
    else:
        train["drtune_backprop_steps"] = 2
        train["drtune_stop_step_range"] = stop_range

    base.log_args.save_freq = 0
    base.eval_args.eval_freq = 0
    if backend == "fsdp2":
        parallelism = ParallelismArguments(
            dp_shard_size=dp,
            dp_replicate_size=1,
            tp_size=tp,
            cp_size=cp,
            sequence_parallel=tp > 1,
        )
    else:
        parallelism = ParallelismArguments(
            dp_shard_size=1,
            dp_replicate_size=dp,
            tp_size=1,
            cp_size=1,
            sequence_parallel=False,
        )

    return replace(
        base,
        num_processes=tp * cp * dp,
        training_args=args_cls(**train),
        parallelism_args=parallelism,
        scheduler_args=SchedulerArguments(dynamics_type="ODE", seed=17),
        reward_args=MultiRewardArguments.from_dict(
            [
                {
                    "name": "media",
                    "reward_model": "refl_reward.MediaReward",
                    "device": "cuda",
                }
            ]
        ),
        eval_reward_args=None,
    )


def _run_euler_training(
    root: Path,
    algorithm: str,
    model: str,
    *,
    finetune_type: str = "full",
    tp: int = 1,
    cp: int = 1,
    dp: int = 1,
    backend: str = "fsdp2",
    stop_range: tuple[int, int] | None = None,
) -> dict:
    from flow_factory.trainers.loader import load_trainer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    trainer = load_trainer(
        _euler_model_config(
            root / "fixture",
            root / "run",
            algorithm,
            model,
            finetune_type=finetune_type,
            tp=tp,
            cp=cp,
            dp=dp,
            backend=backend,
            stop_range=stop_range,
        )
    )
    parameters = trainer.adapter.get_trainable_parameters()

    def _local(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to_local() if hasattr(tensor, "to_local") else tensor

    initial = [_local(p).detach().clone() for p in parameters]
    decoded_gradients: dict[str, list[float]] = {}
    latent_gradients: dict[str, list[float]] = {}
    step_grad_norms: list[float] = []
    original_decode = trainer.adapter.decode_differentiable_state
    original_step = trainer._apply_optimizer_step

    def observed_decode(state, **kwargs):
        for name, value in state.components.items():
            value.register_hook(
                lambda grad, field=name: latent_gradients.setdefault(field, []).append(
                    grad.detach().float().norm().item()
                )
            )
        media = original_decode(state, **kwargs)
        for name, value in media.items():
            value.register_hook(
                lambda grad, field=name: decoded_gradients.setdefault(field, []).append(
                    grad.detach().float().norm().item()
                )
            )
        return media

    def observed_step(info):
        values = [_local(p.grad).float().norm() for p in parameters if p.grad is not None]
        if values:
            norm = torch.stack(values).norm().item()
        else:
            norm = 0.0
        assert norm == norm  # finite
        step_grad_norms.append(norm)
        return original_step(info)

    trainer.adapter.decode_differentiable_state = observed_decode
    trainer._apply_optimizer_step = observed_step
    try:
        trainer.start()
        assert trainer.progress.optimizer_step == 2
        assert len(step_grad_norms) == 2
        # Under ZeRO-2 / DeepSpeed, parameter.grad may be cleared before step; check weight change!
        changed = any(
            not torch.equal(before, _local(after))
            for before, after in zip(initial, parameters, strict=True)
        )
        assert changed, f"{algorithm}/{model}/{backend} produced zero parameter update"
        expected_media = set(trainer.adapter.differentiable_decode_fields)
        assert set(decoded_gradients) == expected_media
        assert all(len(norms) == 2 and min(norms) > 0 for norms in decoded_gradients.values())
        expected_components = set(trainer.adapter.trajectory_component_order)
        assert set(latent_gradients) == expected_components
        assert all(len(norms) == 2 and min(norms) > 0 for norms in latent_gradients.values())
        for name in trainer.adapter.differentiable_decode_modules:
            decoder = trainer.adapter._require_component(name)
            assert not decoder.training
            assert all(not p.requires_grad and p.grad is None for p in decoder.parameters())
        for scorer in trainer.reward_models.values():
            assert all(not p.requires_grad and p.grad is None for p in scorer.model.parameters())
        result = {
            "algorithm": algorithm,
            "model": model,
            "backend": backend,
            "finetune_type": finetune_type,
            "tp": tp,
            "cp": cp,
            "dp": dp,
            "media_gradient_norms": decoded_gradients,
            "latent_gradient_norms": latent_gradients,
            "runtime": runtime_observation(trainer.accelerator),
        }
        return result
    finally:
        trainer.cleanup(wait=True)


def _worker(rank, store_path, result_dir, options):
    world = options["world"]
    backend = options["backend"]
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(options.get("master_port", 29881)),
        ACCELERATE_USE_FSDP=str(backend == "fsdp2").lower(),
        ACCELERATE_USE_DEEPSPEED=str(backend == "zero2").lower(),
    )
    if backend == "fsdp2":
        os.environ.update(
            FSDP_VERSION="2",
            FSDP_AUTO_WRAP_POLICY="TRANSFORMER_BASED_WRAP",
            FSDP_TRANSFORMER_CLS_TO_WRAP=options["wrap_cls"],
            FSDP_CPU_RAM_EFFICIENT_LOADING="false",
            FSDP_RESHARD_AFTER_FORWARD="true",
            FSDP_ACTIVATION_CHECKPOINTING="true",
        )
    elif backend == "zero2":
        ds_config_path = Path(options["root"]) / "ds_zero2.json"
        os.environ.update(
            DEEPSPEED_CONFIG_FILE=str(ds_config_path),
            ACCELERATE_DEEPSPEED_ZERO_STAGE="2",
            ACCELERATE_DEEPSPEED_OFFLOAD_OPTIMIZER_DEVICE="none",
            ACCELERATE_DEEPSPEED_OFFLOAD_PARAM_DEVICE="none",
        )
    torch.cuda.set_device(rank)
    result = {"rank": rank}
    try:
        dist.init_process_group(
            "nccl",
            store=dist.FileStore(store_path, world),
            rank=rank,
            world_size=world,
            timeout=timedelta(seconds=240),
        )
        result.update(
            _run_euler_training(
                Path(options["root"]),
                options["algorithm"],
                options["model"],
                finetune_type=options.get("finetune_type", "full"),
                tp=options.get("tp", 1),
                cp=options.get("cp", 1),
                dp=options.get("dp", 2),
                backend=backend,
                stop_range=options.get("stop_range"),
            )
        )
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()


def _write_zero2_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "bf16": {"enabled": True},
                "zero_optimization": {
                    "stage": 2,
                    "overlap_comm": False,
                    "contiguous_gradients": True,
                    "reduce_bucket_size": 50000000,
                },
                "gradient_accumulation_steps": "auto",
                "train_micro_batch_size_per_gpu": "auto",
                "gradient_clipping": "auto",
                "steps_per_print": 2000,
                "wall_clock_breakdown": False,
            },
            indent=2,
        )
    )


@pytest.mark.parametrize(
    ("trainer_type", "model", "finetune_type", "dist_backend", "wrap_cls", "stop_range"),
    [
        ("draft", "flux1", "lora", "zero2", "", None),
        ("drtune", "flux1", "lora", "zero2", "", (2, 2)),
        ("draft", "wan2_t2v", "full", "ddp", "", None),
        ("drtune", "wan2_t2v", "full", "ddp", "", (2, 3)),
        ("draft", "minimax-h3-t2va", "full", "ddp", "", None),
        ("drtune", "minimax-h3-t2va", "full", "ddp", "", (2, 3)),
        ("draft", "ltx2_i2av", "lora", "ddp", "", None),
        ("drtune", "ltx2_i2av", "lora", "ddp", "", (2, 2)),
    ],
)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_cuda_euler_reward_models_and_backends(
    tmp_path, trainer_type, model, finetune_type, dist_backend, wrap_cls, stop_range
):
    """Verify DRaFT-K and DRTune across image/video/AV, LoRA/full, DDP, and DeepSpeed ZeRO-2."""
    build_model_fixture(tmp_path / "fixture", model)
    if dist_backend == "zero2":
        _write_zero2_config(tmp_path / "ds_zero2.json")
    results = run_gloo_ranks(
        _worker,
        tmp_path / "ranks",
        2,
        {
            "root": str(tmp_path),
            "algorithm": trainer_type,
            "model": model,
            "finetune_type": finetune_type,
            "backend": dist_backend,
            "wrap_cls": wrap_cls,
            "stop_range": stop_range,
            "world": 2,
            "dp": 2,
        },
        timeout=360,
    )
    assert all("error" not in r for r in results), results
    expected_dist = {"ddp": "MULTI_GPU", "fsdp2": "FSDP", "zero2": "DEEPSPEED"}[dist_backend]
    for record in results:
        assert record["runtime"]["distributed_type"] == expected_dist
        if dist_backend == "zero2":
            assert record["runtime"]["zero_stage"] == 2
    print(json.dumps({"case": f"{trainer_type}-{model}-{dist_backend}", "ranks": results}))


@pytest.mark.parametrize(
    ("trainer_type", "stop_range"),
    [
        ("draft", None),
        ("drtune", (2, 3)),
    ],
)
@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires eight CUDA devices")
def test_cuda_euler_reward_ltx2_joint_tp_sp_cp(tmp_path, trainer_type, stop_range):
    """Verify DRaFT-K and DRTune on 8-GPU LTX-2 I2AV with FSDP2 + TP2 + SP + CP2 + DP2."""
    build_model_fixture(tmp_path / "fixture", "ltx2_i2av")
    results = run_gloo_ranks(
        _worker,
        tmp_path / "ranks",
        8,
        {
            "root": str(tmp_path),
            "algorithm": trainer_type,
            "model": "ltx2_i2av",
            "finetune_type": "full",
            "backend": "fsdp2",
            "wrap_cls": "LTX2VideoTransformerBlock",
            "stop_range": stop_range,
            "world": 8,
            "tp": 2,
            "cp": 2,
            "dp": 2,
        },
        timeout=600,
    )
    assert all("error" not in r for r in results), results
    for record in results:
        assert record["runtime"]["distributed_type"] == "FSDP"
        assert record["runtime"]["fsdp_version"] == 2
        assert set(record["media_gradient_norms"]) == {"video", "audio"}
    print(json.dumps({"case": f"{trainer_type}-ltx2-tp2-sp-cp2-dp2", "ranks": results}))
