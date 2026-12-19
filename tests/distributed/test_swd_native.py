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

"""End-to-end 8-GPU FSDP2 TP2xCP2xDP2 SwD (L_MMD+L_DMD+L_GAN+EMA+pixel_encode) and full-weight DDP."""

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
from flow_factory.trainers.common.offline_batch import (
    bind_prepared_condition_output,
    resolve_offline_condition,
)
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
        Image.new("RGB", (96, 96), color=(50 * idx, 100, 220 - 40 * idx)).save(img_path)
        records.append(
            {
                "schema_version": 2,
                "input": {"prompt": f"a distilled scene {idx}", "media": []},
                "supervision": {
                    "type": "demonstration",
                    "target": {"media": [{"type": "image", "path": f"images/img_{idx}.png"}]},
                },
                "metadata": {"index": idx},
            }
        )
    (ds / "train.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return ds


def _make_swd_config(
    fixture_root: Path,
    ds_dir: Path,
    save_dir: Path,
    *,
    world_size: int,
    tp_size: int,
    cp_size: int,
    max_epochs: int,
    finetune_type: str = "lora",
    full_objectives: bool = True,
    stage_encoding_mode: str = "pixel_encode",
    ema_decay: float = 0.5,
    resume_path: Path | None = None,
) -> Arguments:
    dp_shard = world_size // (tp_size * cp_size) if (tp_size > 1 or cp_size > 1) else 1
    model_cfg = {
        "model_type": "sd3-5",
        "model_name_or_path": str(fixture_root / "model"),
        "finetune_type": finetune_type,
        "resume_path": None if resume_path is None else str(resume_path),
        "resume_type": None if resume_path is None else "state",
    }
    if finetune_type == "lora":
        model_cfg.update({"target_modules": "default", "lora_rank": 4, "lora_alpha": 4})

    if full_objectives:
        train_loss_cfg = {
            "dmd_loss_weight": 1.0,
            "mmd_loss_weight": 1.0,
            "gan_loss_weight": 0.2,
            "gan_discriminator_weight": 1.0,
            "mmd_feature_role": "real",
            "mmd_kernel": "linear",
            "mmd_huber_c": 1e-3,
            "mmd_taps": [{"stream": "image", "layer": 0}],
            "gan_taps": [{"stream": "image", "layer": 0}],
            "gan_head_hidden_dim": 32,
            "gan_head_num_layers": 2,
        }
        opt_cfg = [
            {
                "name": "generator",
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "update_frequency": 1,
            },
            {"name": "fake", "learning_rate": 1e-3, "weight_decay": 0.0, "update_frequency": 2},
        ]
    else:
        # Pure L_MMD full-weight mode (single generator role, frozen real teacher input-VJP).
        train_loss_cfg = {
            "dmd_loss_weight": 0.0,
            "mmd_loss_weight": 1.0,
            "gan_loss_weight": 0.0,
            "mmd_feature_role": "real",
            "mmd_kernel": "linear",
            "mmd_huber_c": 1e-3,
            "mmd_taps": [{"stream": "image", "layer": 0}],
        }
        opt_cfg = [
            {
                "name": "generator",
                "learning_rate": 1e-4,
                "weight_decay": 0.0,
                "update_frequency": 1,
            },
        ]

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
            "model": model_cfg,
            "train": {
                "trainer_type": "swd",
                "max_epochs": max_epochs,
                "per_device_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "upsample_mode": "bicubic",
                "stage_encoding_mode": stage_encoding_mode,
                **train_loss_cfg,
                "teacher_guidance_scale": 1.0,
                "fake_guidance_scale": 1.0,
                "scale_schedule": [
                    {
                        "height": 64,
                        "width": 64,
                        "sigma_start": 1.0,
                        "sigma_end": 0.5,
                        "num_steps": 1,
                    },
                    {
                        "height": 96,
                        "width": 96,
                        "sigma_start": 0.5,
                        "sigma_end": 0.0,
                        "num_steps": 1,
                    },
                ],
                "ema_decay": ema_decay,
                "ema_update_interval": 1,
                "seed": 321,
            },
            "parallelism": (
                {
                    "dp_shard_size": dp_shard,
                    "tp_size": tp_size,
                    "cp_size": cp_size,
                    "sequence_parallel": tp_size > 1,
                }
                if (tp_size > 1 or cp_size > 1)
                else {
                    "dp_replicate_size": world_size,
                    "dp_shard_size": 1,
                    "tp_size": 1,
                    "cp_size": 1,
                    "sequence_parallel": False,
                }
            ),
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
                "run_name": "swd_run",
                "logging_backend": "none",
                "save_dir": str(save_dir),
                "save_freq": 1,
                "save_model_only": False,
            },
            "optimizers": opt_cfg,
        }
    )


def _snapshot_all_role_params(trainer) -> dict[str, torch.Tensor]:
    snap = {}
    for name, param in trainer.model_bundle.named_parameters():
        if not param.requires_grad and "__aux__" not in name and "lora_" not in name:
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
        use_fsdp = options.get("use_fsdp", True)
        fixture_root = Path(options["fixture_root"])
        ds_dir = Path(options["ds_dir"])
        work_dir = Path(options["work_dir"])

        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(options["master_port"])
        if use_fsdp:
            os.environ["ACCELERATE_USE_FSDP"] = "true"
            os.environ["FSDP_VERSION"] = "2"
            os.environ["FSDP_AUTO_WRAP_POLICY"] = "TRANSFORMER_BASED_WRAP"
            os.environ["FSDP_TRANSFORMER_CLS_TO_WRAP"] = "JointTransformerBlock"
            os.environ["FSDP_STATE_DICT_TYPE"] = "SHARDED_STATE_DICT"
            os.environ["FSDP_RESHARD_AFTER_FORWARD"] = "true"
            os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "false"
        else:
            os.environ["ACCELERATE_USE_FSDP"] = "false"
            os.environ.pop("FSDP_VERSION", None)
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl",
            store=dist.FileStore(store_path, world_size),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=180),
        )

        if mode == "fullweight_mmd":
            cfg = _make_swd_config(
                fixture_root,
                ds_dir,
                work_dir / "fw_mmd",
                world_size=world_size,
                tp_size=1,
                cp_size=1,
                max_epochs=1,
                finetune_type="full",
                full_objectives=False,
                stage_encoding_mode="latent_resample",
                ema_decay=0.5,
            )
            trainer = load_trainer(cfg)
            result["runtime"] = runtime_observation(trainer.accelerator)
            curve = []
            orig_log = trainer.log_data

            def _capture(values, step=None):
                curve.append(
                    {
                        "step": int(step) if step is not None else len(curve),
                        **{k: float(v) for k, v in values.items() if isinstance(v, (int, float))},
                    }
                )
                return orig_log(values, step=step)

            trainer.log_data = _capture
            init_snap = _snapshot_all_role_params(trainer)
            trainer.start()
            final_snap = _snapshot_all_role_params(trainer)
            assert any(not torch.equal(init_snap[k], final_snap[k]) for k in init_snap)
            assert curve and any(c.get("train/generator_grad_norm", 0.0) > 0 for c in curve)
            trainer.cleanup(wait=True)
            result["ok"] = True
            result["curve"] = curve
        elif mode == "baseline":
            cfg = _make_swd_config(
                fixture_root,
                ds_dir,
                work_dir / "base",
                world_size=world_size,
                tp_size=tp_size,
                cp_size=cp_size,
                max_epochs=2,
                finetune_type="lora",
                full_objectives=True,
                stage_encoding_mode="pixel_encode",
                ema_decay=0.5,
            )
            trainer = load_trainer(cfg)
            result["runtime"] = runtime_observation(trainer.accelerator)
            curve = []
            orig_log = trainer.log_data

            def _capture(values, step=None):
                curve.append(
                    {
                        "step": int(step) if step is not None else len(curve),
                        **{k: float(v) for k, v in values.items() if isinstance(v, (int, float))},
                    }
                )
                return orig_log(values, step=step)

            trainer.log_data = _capture
            init_snap = _snapshot_all_role_params(trainer)
            trainer.start()
            final_snap = _snapshot_all_role_params(trainer)
            gen_changed = any(
                not torch.equal(init_snap[k], final_snap[k])
                for k in init_snap
                if "lora_" in k and "default" in k
            )
            disc_changed = any(
                not torch.equal(init_snap[k], final_snap[k])
                for k in init_snap
                if "__aux__discriminator" in k
            )
            assert gen_changed, "generator LoRA weights did not update"
            assert disc_changed, "discriminator auxiliary head weights did not update"
            # Verify generator EMA actually stepped on completed generator updates (real ema_wrapper).
            ema_wrapper = getattr(trainer.adapter, "ema_wrapper", None)
            assert ema_wrapper is not None, "expected real ema_wrapper when ema_decay=0.5"
            assert (
                getattr(ema_wrapper, "num_updates", 0) > 0
            ), f"expected ema_wrapper.num_updates > 0, got {getattr(ema_wrapper, 'num_updates', 0)}"
            torch.save(final_snap, work_dir / f"base_final_rank_{rank}.pt")

            # Verify save_checkpoint() with save_model_only=True saves auxiliary/discriminator.pt,
            # while export_student_checkpoint() exports ONLY student weights (zero roles/aux).
            model_only_dir = work_dir / "model_only_ckpt"
            orig_save_model_only = trainer.log_args.save_model_only
            trainer.log_args.save_model_only = True
            try:
                assert trainer.save_checkpoint(save_directory=str(model_only_dir))
            finally:
                trainer.log_args.save_model_only = orig_save_model_only
            export_dir = work_dir / "student_export"
            trainer.export_student_checkpoint(save_directory=str(export_dir))
            trainer.accelerator.wait_for_everyone()
            if rank == 0:
                from safetensors import safe_open

                assert (model_only_dir / "auxiliary" / "discriminator.pt").is_file()
                assert not (export_dir / "auxiliary").exists()
                assert not (export_dir / "roles").exists()
                sf_files = list(export_dir.rglob("*.safetensors"))
                assert sf_files, "expected exported student safetensors"
                for sf in sf_files:
                    with safe_open(str(sf), framework="pt") as handle:
                        assert not [k for k in handle.keys() if "__aux__" in k]

            # Verify progressive 2-step evaluation matches training schedule.
            batch_raw = next(iter(trainer.dataloader))
            cond = trainer.adapter.prepare_condition_state(
                resolve_offline_condition(dict(batch_raw.condition), trainer)
            )
            sbatch = bind_prepared_condition_output(cond, {})
            c = int(trainer.adapter.pipeline.transformer.config.in_channels)
            init_noise = LatentState(
                {
                    "latent": torch.randn(
                        (1, c, 8, 8),
                        generator=torch.Generator(device=trainer.accelerator.device).manual_seed(5),
                        device=trainer.accelerator.device,
                    )
                }
            )
            out = trainer.sample_progressive(
                sbatch,
                init_noise,
                initial_geometry=ScaleGeometry(64, 64),
                generator=torch.Generator(device=trainer.accelerator.device).manual_seed(6),
            )
            assert out.components["latent"].shape == (1, c, 12, 12)
            assert torch.isfinite(out.components["latent"]).all()
            trainer.cleanup(wait=True)
            result["ok"] = True
            result["curve"] = curve
        else:
            ckpt = work_dir / "base" / "swd_run" / "checkpoints" / "checkpoint-1"
            cfg = _make_swd_config(
                fixture_root,
                ds_dir,
                work_dir / "resumed",
                world_size=world_size,
                tp_size=tp_size,
                cp_size=cp_size,
                max_epochs=2,
                finetune_type="lora",
                full_objectives=True,
                stage_encoding_mode="pixel_encode",
                ema_decay=0.5,
                resume_path=ckpt,
            )
            trainer = load_trainer(cfg)
            result["runtime"] = runtime_observation(trainer.accelerator)
            trainer.start()
            resumed_snap = _snapshot_all_role_params(trainer)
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


def test_cuda_swd_fsdp2_tp_cp_full_objectives_exact_resume_and_pure_export(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 8:
        pytest.skip("requires 8 CUDA GPUs for FSDP2 TP2xCP2xDP2 SwD native test")
    fixture_root = tmp_path / "fixture"
    ds_dir = _build_sd35_offline_fixture(fixture_root)
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "world_size": 8,
        "tp_size": 2,
        "cp_size": 2,
        "use_fsdp": True,
        "fixture_root": str(fixture_root),
        "ds_dir": str(ds_dir),
        "work_dir": str(work_dir),
    }
    base_records = run_gloo_ranks(
        _worker,
        work_dir / "base_ranks",
        8,
        {**common, "mode": "baseline", "master_port": 29811},
        timeout=300,
    )
    errors = [r["error"] for r in base_records if "error" in r]
    assert not errors, "\n\n".join(errors)
    for row in base_records[0]["curve"]:
        print(f"CURVE [swd][full_8gpu] {json.dumps(row, sort_keys=True)}")

    res_records = run_gloo_ranks(
        _worker,
        work_dir / "res_ranks",
        8,
        {**common, "mode": "resumed", "master_port": 29812},
        timeout=300,
    )
    errors = [r["error"] for r in res_records if "error" in r]
    assert not errors, "\n\n".join(errors)


def test_cuda_swd_fullweight_real_mmd_vjp_ddp(tmp_path):
    """Verify full-weight pure L_MMD (mmd_feature_role='real') input-VJP on 2-GPU DDP."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires 2 CUDA GPUs for full-weight DDP SwD test")
    fixture_root = tmp_path / "fixture"
    ds_dir = _build_sd35_offline_fixture(fixture_root)
    work_dir = tmp_path / "work_fw"
    work_dir.mkdir(parents=True, exist_ok=True)
    records = run_gloo_ranks(
        _worker,
        work_dir / "fw_ranks",
        2,
        {
            "world_size": 2,
            "tp_size": 1,
            "cp_size": 1,
            "use_fsdp": False,
            "fixture_root": str(fixture_root),
            "ds_dir": str(ds_dir),
            "work_dir": str(work_dir),
            "mode": "fullweight_mmd",
            "master_port": 29813,
        },
        timeout=240,
    )
    errors = [r["error"] for r in records if "error" in r]
    assert not errors, "\n\n".join(errors)
    for row in records[0]["curve"]:
        print(f"CURVE [swd][fullweight_mmd_ddp] {json.dumps(row, sort_keys=True)}")
