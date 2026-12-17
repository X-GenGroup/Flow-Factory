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

"""End-to-end CUDA FSDP2 TPxCP training, exact-state resume, pixel_encode, and progressive eval."""

import json
import os
import subprocess
import sys
import traceback
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from conftest import run_gloo_ranks
from PIL import Image
from test_model_preparation import runtime_observation
from torch.distributed.tensor import DTensor

from flow_factory.hparams import Arguments
from flow_factory.models.multiscale import ScaleGeometry
from flow_factory.samples import LatentState
from flow_factory.trainers.loader import load_trainer


def _build_sd35_offline_fixture(root: Path) -> Path:
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("sd35_cp_fixture.py")), str(root), "medium"],
        check=True,
    )
    ds = root / "offline_ds"
    img_dir = ds / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for idx in range(4):
        img_path = img_dir / f"img_{idx}.png"
        Image.new("RGB", (96, 96), color=(40 * idx, 80, 200 - 30 * idx)).save(img_path)
        records.append(
            {
                "schema_version": 2,
                "input": {"prompt": f"a synthetic scene {idx}", "media": []},
                "supervision": {
                    "type": "demonstration",
                    "target": {"media": [{"type": "image", "path": f"images/img_{idx}.png"}]},
                },
                "metadata": {"index": idx},
            }
        )
    (ds / "train.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return ds


def _make_config(
    fixture_root: Path,
    ds_dir: Path,
    save_dir: Path,
    *,
    world_size: int,
    tp_size: int,
    cp_size: int,
    max_epochs: int,
    stage_encoding_mode: str = "latent_resample",
    resume_path: Path | None = None,
) -> Arguments:
    dp_shard = world_size // (tp_size * cp_size)
    return Arguments.from_dict(
        {
            "mixed_precision": "bf16",
            "num_processes": world_size,
            "data": {
                "datasets": [{"name": "demo", "dataset_dir": str(ds_dir), "train": {"weight": 1}}],
                "enable_preprocess": True,
                "preprocessing_batch_size": 2,
                "dataloader_num_workers": 0,
                "sampler_type": "auto",
                "cache_dir": str(fixture_root / "cache"),
            },
            "model": {
                "model_type": "sd3-5",
                "model_name_or_path": str(fixture_root / "model"),
                "finetune_type": "lora",
                "target_modules": "default",
                "lora_rank": 4,
                "lora_alpha": 4,
                "resume_path": None if resume_path is None else str(resume_path),
                "resume_type": None if resume_path is None else "state",
            },
            "train": {
                "trainer_type": "pyramid-flow",
                "max_epochs": max_epochs,
                "per_device_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "transition_mode": "corrected_noise",
                "upsample_mode": "tight_frame",
                "stage_encoding_mode": stage_encoding_mode,
                "condition_dropout": 0.0,
                "scale_schedule": [
                    {
                        "height": 64,
                        "width": 64,
                        "sigma_start": 1.0,
                        "sigma_end": 0.5,
                        "num_steps": 2,
                    },
                    {
                        "height": 96,
                        "width": 96,
                        "sigma_start": "auto",
                        "sigma_end": 0.0,
                        "num_steps": 2,
                    },
                ],
                "ema_decay": 0.0,
                "seed": 123,
            },
            "parallelism": {
                "dp_shard_size": dp_shard,
                "tp_size": tp_size,
                "cp_size": cp_size,
                "sequence_parallel": tp_size > 1,
            },
            "acceleration": {
                "shared": (
                    [{"name": "attention_backend", "params": {"backend": "native"}}]
                    if cp_size > 1
                    else []
                ),
                "rollout": [],
            },
            "scheduler": {"dynamics_type": "ODE"},
            "eval": {"eval_freq": 0},
            "log": {
                "run_name": "pf_run",
                "logging_backend": "none",
                "save_dir": str(save_dir),
                "save_freq": 1,
                "save_model_only": False,
            },
            "optimizers": [{"name": "default", "learning_rate": 1e-3, "weight_decay": 0.0}],
        }
    )


def _snapshot_trainable(trainer) -> dict[str, torch.Tensor]:
    snap = {}
    for name, param in trainer.model_bundle.named_parameters():
        if not param.requires_grad:
            continue
        val = param.detach()
        if isinstance(val, DTensor):
            val = val.full_tensor()
        snap[name] = val.float().cpu().clone()
    return snap


def _worker(rank, store_path, result_dir, options):
    result = {"rank": rank}
    try:
        world_size = options["world_size"]
        tp_size = options["tp_size"]
        cp_size = options["cp_size"]
        mode = options["mode"]
        stage_encoding_mode = options.get("stage_encoding_mode", "latent_resample")
        fixture_root = Path(options["fixture_root"])
        ds_dir = Path(options["ds_dir"])
        work_dir = Path(options["work_dir"])

        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(options["master_port"])
        os.environ["ACCELERATE_USE_FSDP"] = "true"
        os.environ["FSDP_VERSION"] = "2"
        os.environ["FSDP_AUTO_WRAP_POLICY"] = "TRANSFORMER_BASED_WRAP"
        os.environ["FSDP_TRANSFORMER_CLS_TO_WRAP"] = "JointTransformerBlock"
        os.environ["FSDP_STATE_DICT_TYPE"] = "SHARDED_STATE_DICT"
        os.environ["FSDP_RESHARD_AFTER_FORWARD"] = "true"
        os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "false"
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl",
            store=dist.FileStore(store_path, world_size),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=180),
        )

        if mode == "baseline":
            cfg = _make_config(
                fixture_root,
                ds_dir,
                work_dir / "base",
                world_size=world_size,
                tp_size=tp_size,
                cp_size=cp_size,
                max_epochs=2,
                stage_encoding_mode=stage_encoding_mode,
            )
            trainer = load_trainer(cfg)
            result["runtime"] = runtime_observation(trainer.accelerator)
            curve = []
            orig_log = trainer.log_data

            def _capture_log(values, step=None):
                if "train/loss" in values:
                    curve.append(
                        {
                            "step": int(step) if step is not None else len(curve),
                            "loss": float(values["train/loss"]),
                            "grad_norm": float(values.get("train/grad_norm", 0.0)),
                            "stage": float(values.get("train/pyramid_stage", -1.0)),
                        }
                    )
                return orig_log(values, step=step)

            trainer.log_data = _capture_log
            init_snap = _snapshot_trainable(trainer)
            trainer.start()
            final_snap = _snapshot_trainable(trainer)
            assert any(not torch.equal(init_snap[k], final_snap[k]) for k in init_snap)
            assert len(curve) == 4 and all(c["grad_norm"] > 0 for c in curve)
            torch.save(final_snap, work_dir / f"base_final_rank_{rank}.pt")

            # Verify train-consistent progressive sampling on the trained model.
            from flow_factory.trainers.common.offline_batch import (
                bind_prepared_condition_output,
                resolve_offline_condition,
            )

            batch_raw = next(iter(trainer.dataloader))
            cond_raw = resolve_offline_condition(dict(batch_raw.condition), trainer)
            cond = trainer.adapter.prepare_condition_state(cond_raw)
            sbatch = bind_prepared_condition_output(cond, {})
            c = int(trainer.adapter.pipeline.transformer.config.in_channels)
            init_noise = LatentState(
                {
                    "latent": torch.randn(
                        (1, c, 8, 8),
                        generator=torch.Generator(device=trainer.accelerator.device).manual_seed(7),
                        device=trainer.accelerator.device,
                    )
                }
            )
            out = trainer.sample_progressive(
                sbatch,
                init_noise,
                initial_geometry=ScaleGeometry(64, 64),
                generator=torch.Generator(device=trainer.accelerator.device).manual_seed(8),
            )
            assert out.components["latent"].shape == (1, c, 12, 12)
            assert torch.isfinite(out.components["latent"]).all()
            trainer.cleanup(wait=True)
            result["ok"] = True
            result["curve"] = curve
        elif mode == "pixel_encode":
            cfg = _make_config(
                fixture_root,
                ds_dir,
                work_dir / "pixel_encode",
                world_size=world_size,
                tp_size=tp_size,
                cp_size=cp_size,
                max_epochs=1,
                stage_encoding_mode="pixel_encode",
            )
            trainer = load_trainer(cfg)
            result["runtime"] = runtime_observation(trainer.accelerator)
            curve = []
            orig_log = trainer.log_data

            def _capture_log(values, step=None):
                if "train/loss" in values:
                    curve.append(
                        {
                            "step": int(step) if step is not None else len(curve),
                            "loss": float(values["train/loss"]),
                            "grad_norm": float(values.get("train/grad_norm", 0.0)),
                            "stage": float(values.get("train/pyramid_stage", -1.0)),
                        }
                    )
                return orig_log(values, step=step)

            trainer.log_data = _capture_log
            trainer.start()
            assert len(curve) == 2 and all(c["grad_norm"] > 0 for c in curve)
            trainer.cleanup(wait=True)
            result["ok"] = True
            result["curve"] = curve
        else:
            ckpt = work_dir / "base" / "pf_run" / "checkpoints" / "checkpoint-1"
            cfg = _make_config(
                fixture_root,
                ds_dir,
                work_dir / "resumed",
                world_size=world_size,
                tp_size=tp_size,
                cp_size=cp_size,
                max_epochs=2,
                stage_encoding_mode=stage_encoding_mode,
                resume_path=ckpt,
            )
            trainer = load_trainer(cfg)
            result["runtime"] = runtime_observation(trainer.accelerator)
            trainer.start()
            resumed_snap = _snapshot_trainable(trainer)
            base_snap = torch.load(work_dir / f"base_final_rank_{rank}.pt", weights_only=True)
            for key in base_snap:
                torch.testing.assert_close(resumed_snap[key], base_snap[key], atol=1e-5, rtol=1e-5)
            trainer.cleanup(wait=True)
            result["ok"] = True
        dist.barrier()
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()


def test_cuda_pyramid_flow_fsdp2_tp_cp_training_resume_and_progressive_eval(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 8:
        pytest.skip("requires 8 CUDA GPUs for FSDP2 TP2xCP2xDP2 Pyramid-Flow native test")
    fixture_root = tmp_path / "fixture"
    ds_dir = _build_sd35_offline_fixture(fixture_root)
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "world_size": 8,
        "tp_size": 2,
        "cp_size": 2,
        "fixture_root": str(fixture_root),
        "ds_dir": str(ds_dir),
        "work_dir": str(work_dir),
    }
    base_records = run_gloo_ranks(
        _worker,
        work_dir / "base_ranks",
        8,
        {**common, "mode": "baseline", "master_port": 29711},
        timeout=300,
    )
    errors = [r["error"] for r in base_records if "error" in r]
    assert not errors, "\n\n".join(errors)
    for row in base_records[0]["curve"]:
        print(
            f"CURVE [pyramid-flow][latent_resample][step={row['step']}] "
            f"stage={int(row['stage'])} loss={row['loss']:.6f} grad_norm={row['grad_norm']:.6f}"
        )

    res_records = run_gloo_ranks(
        _worker,
        work_dir / "res_ranks",
        8,
        {**common, "mode": "resumed", "master_port": 29712},
        timeout=300,
    )
    errors = [r["error"] for r in res_records if "error" in r]
    assert not errors, "\n\n".join(errors)

    px_records = run_gloo_ranks(
        _worker,
        work_dir / "px_ranks",
        8,
        {**common, "mode": "pixel_encode", "master_port": 29713},
        timeout=300,
    )
    errors = [r["error"] for r in px_records if "error" in r]
    assert not errors, "\n\n".join(errors)
    for row in px_records[0]["curve"]:
        print(
            f"CURVE [pyramid-flow][pixel_encode][step={row['step']}] "
            f"stage={int(row['stage'])} loss={row['loss']:.6f} grad_norm={row['grad_norm']:.6f}"
        )
