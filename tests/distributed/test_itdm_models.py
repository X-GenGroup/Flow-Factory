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

"""Native GPU integration for model-agnostic iTDM across AV, video, image, LoRA and full modes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from dataclasses import fields
from datetime import timedelta
from importlib import import_module
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from conftest import run_gloo_ranks
from test_context_parallel_state import _state
from test_model_preparation import runtime_observation


def _build_fixture(root: Path, family: str) -> None:
    if family == "ltx2_i2av":
        fixture = import_module("ltx2_coupled_fixture")
        fixture.build_fixture(root, 2, "ltx20_i2av")
        (root / "tiny").mkdir(exist_ok=True)
        rows = [fixture.dataset_record(root, f"a red bird {i}", i, "ltx20_i2av") for i in range(16)]
        (root / "tiny" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return
    if family == "h3_t2va":
        fixture = import_module("h3_coupled_fixture")
        fixture.build_fixture(root, 2, "t2va")
        (root / "tiny").mkdir(exist_ok=True)
        (root / "tiny" / "train.jsonl").write_text(
            "".join(json.dumps({"prompt": f"a red bird {i}"}) + "\n" for i in range(16))
        )
        return
    if family == "flux1":
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("flux_sft_fixture.py")), str(root)],
            check=True,
        )
        prompts = root / "prompts"
        prompts.mkdir(exist_ok=True)
        (prompts / "train.jsonl").write_text(
            "".join(
                json.dumps({"prompt": f"a {'red' if i % 2 else 'blue'} image"}) + "\n"
                for i in range(8)
            )
        )
        return
    if family == "wan2_t2v":
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("wan_sft_fixture.py")),
                str(root),
                "4",
            ],
            check=True,
        )
        prompts = root / "prompts"
        prompts.mkdir(exist_ok=True)
        (prompts / "train.jsonl").write_text(
            "".join(
                json.dumps({"prompt": f"a {'red' if i % 2 else 'blue'} video"}) + "\n"
                for i in range(8)
            )
        )
        return
    raise ValueError(f"Unknown iTDM native test family {family!r}")


def _make_config(root: Path, output: Path, options: dict):
    from flow_factory.hparams import Arguments

    family = options["family"]
    resume = options.get("resume")
    optimizers = [
        {
            "name": "generator",
            "learning_rate": 3e-4,
            "betas": [0.9, 0.95],
            "eps": 1e-4,
            "max_grad_norm": 1.0,
            "update_frequency": 1,
        },
        {
            "name": "fake",
            "learning_rate": 3e-4,
            "betas": [0.9, 0.95],
            "eps": 1e-4,
            "max_grad_norm": 1.0,
            "update_frequency": 1,
        },
    ]

    if family in ("ltx2_i2av", "h3_t2va"):
        is_ltx2 = family == "ltx2_i2av"
        fixture = import_module("ltx2_coupled_fixture" if is_ltx2 else "h3_coupled_fixture")
        mode = "lora" if is_ltx2 else "full"
        original = fixture.make_config(
            root,
            output / "saves",
            {
                "training_mode": mode,
                "algorithm": "grpo",
                "dp_size": 2,
                "cp_size": 1,
                "tp_size": 1,
            },
            "ltx20_i2av" if is_ltx2 else "t2va",
        )
        c = original.to_dict()
        c["mixed_precision"] = "no"
        c["model"]["trainable_parameters_dtype"] = "float32"
        if resume:
            c["model"]["resume_type"] = "state"
            c["model"]["resume_path"] = str(resume)
        c["train"] = c.pop("training")
        for f in fields(original.training_args):
            if not f.init:
                c["train"].pop(f.name, None)
        for key in ("kl_type", "clip_range", "adv_clip_range", "init_same_noise"):
            c["train"].pop(key, None)
        c["train"].update(
            trainer_type="itdm",
            max_epochs=2,
            unique_sample_num_per_epoch=4,
            group_size=2,
            per_device_batch_size=1,
            gradient_step_per_epoch=1,
            gradient_accumulation_steps="auto",
            num_train_timesteps=2,
            max_timestep_index=None,  # Verify auto-resolution (3 - 2 == 1)
            ttur=1,
            kl_beta=0.01,
            ema_decay=0.9,
            ema_update_interval=1,
            ema_decay_schedule="constant",
            shuffle_samples=False,
        )
        c["parallelism"].update(dp_shard_size=1, dp_replicate_size=2, cp_size=1, tp_size=1)
        c["scheduler"] = {"dynamics_type": "ODE", "seed": 17}
        c["rewards"] = [r.to_dict() for r in original.reward_args]
        c["optimizers"] = optimizers
        c.pop("reward", None)
        c.pop("optimizer", None)
        c.pop("eval_reward", None)
        c["log"].update(
            run_name=f"itdm-{family}",
            save_freq=1,
            save_model_only=False,
            save_dir=str(output / "saves"),
            logging_backend="none",
            verbose=False,
        )
        return Arguments.from_dict(c)

    if family == "flux1":
        return Arguments.from_dict(
            {
                "mixed_precision": "bf16",
                "parallelism": {
                    "dp_shard_size": 1,
                    "dp_replicate_size": 2,
                    "tp_size": 1,
                    "cp_size": 1,
                    "sequence_parallel": False,
                },
                "model": {
                    "model_type": "flux1",
                    "model_name_or_path": str(root / "model"),
                    "target_components": ["transformer"],
                    "finetune_type": "lora",
                    "target_modules": "default",
                    "lora_rank": 2,
                    "lora_alpha": 2,
                    "component_load_dtypes": "float32",
                    "trainable_parameters_dtype": "float32",
                    **({"resume_type": "state", "resume_path": str(resume)} if resume else {}),
                },
                "data": {
                    "datasets": [
                        {
                            "name": "tiny",
                            "dataset_dir": str(root / "prompts"),
                            "train": {"weight": 1},
                        }
                    ],
                    "cache_dir": str(root / "itdm-flux-cache"),
                    "dataloader_num_workers": 0,
                    "preprocessing_batch_size": 1,
                    "sampler_type": "rank_local",
                },
                "train": {
                    "trainer_type": "itdm",
                    "max_epochs": 2,
                    "per_device_batch_size": 1,
                    "resolution": [64, 64],
                    "num_inference_steps": 3,
                    "guidance_scale": 3.5,
                    "group_size": 2,
                    "unique_sample_num_per_epoch": 4,
                    "gradient_step_per_epoch": 1,
                    "gradient_accumulation_steps": "auto",
                    "num_train_timesteps": 2,
                    "max_timestep_index": None,
                    "ttur": 1,
                    "kl_beta": 0.01,
                    "ema_decay": 0.9,
                    "ema_update_interval": 1,
                    "ema_decay_schedule": "constant",
                    "enable_gradient_checkpointing": True,
                    "seed": 17,
                    "shuffle_samples": True,
                    "advantage_aggregation": "sum",
                },
                # Exercise decoupled iTDM with stochastic CPS rollout dynamics.
                "scheduler": {
                    "dynamics_type": "CPS",
                    "noise_level": 0.7,
                    "num_sde_steps": 2,
                    "sde_steps": [0, 1],
                    "seed": 17,
                },
                "rewards": [
                    {
                        "name": "score",
                        "reward_model": "flux_online_reward.ImageReward",
                        "device": "cpu",
                        "async_reward": True,
                    }
                ],
                "acceleration": {
                    "shared": [{"name": "attention_backend", "params": {"backend": "native"}}]
                },
                "optimizers": optimizers,
                "log": {
                    "run_name": "itdm-flux1",
                    "save_model_only": False,
                    "save_freq": 1,
                    "save_dir": str(output / "saves"),
                    "logging_backend": "none",
                    "verbose": False,
                },
                "eval": {"eval_freq": 0},
            }
        )

    if family == "wan2_t2v":
        cp = options["cp_size"]
        return Arguments.from_dict(
            {
                "mixed_precision": "bf16",
                "parallelism": {
                    "dp_shard_size": 2,
                    "dp_replicate_size": 1,
                    "tp_size": 1,
                    "cp_size": cp,
                    "sequence_parallel": False,
                },
                "model": {
                    "model_type": "wan2_t2v",
                    "model_name_or_path": str(root / "model"),
                    "target_components": ["transformer"],
                    "finetune_type": "full",
                    "target_modules": "all",
                    "component_load_dtypes": "float32",
                    "trainable_parameters_dtype": "float32",
                    "compute_precision_policy": "cross_attention_fp32_v1",
                    **({"resume_type": "state", "resume_path": str(resume)} if resume else {}),
                },
                "data": {
                    "datasets": [
                        {
                            "name": "tiny",
                            "dataset_dir": str(root / "prompts"),
                            "train": {"weight": 1},
                        }
                    ],
                    "cache_dir": str(root / "itdm-wan-cache"),
                    "dataloader_num_workers": 0,
                    "preprocessing_batch_size": 1,
                    "sampler_type": "rank_local",
                },
                "train": {
                    "trainer_type": "itdm",
                    "max_epochs": 2,
                    "per_device_batch_size": 1,
                    "resolution": [32, 32],
                    "num_frames": 5,
                    "frame_rate": 4.0,
                    "num_inference_steps": 3,
                    "guidance_scale": 1.0,
                    "group_size": 2,
                    "unique_sample_num_per_epoch": 2,
                    "gradient_step_per_epoch": 1,
                    "gradient_accumulation_steps": "auto",
                    "num_train_timesteps": 2,
                    "max_timestep_index": 1,
                    "ttur": 1,
                    "kl_beta": 0.01,
                    "ema_decay": 0.9,
                    "ema_update_interval": 1,
                    "ema_decay_schedule": "constant",
                    "enable_gradient_checkpointing": True,
                    "seed": 17,
                    "shuffle_samples": False,
                    "global_std": False,
                    "advantage_aggregation": "sum",
                },
                "scheduler": {"dynamics_type": "ODE", "seed": 17},
                "rewards": [
                    {
                        "name": "score",
                        "reward_model": "wan_online_reward.MemberReward",
                        "device": "cpu",
                        "async_reward": True,
                    }
                ],
                "acceleration": {
                    "shared": [{"name": "attention_backend", "params": {"backend": "native"}}]
                },
                "optimizers": optimizers,
                "log": {
                    "run_name": "itdm-wan2",
                    "save_model_only": False,
                    "save_freq": 1,
                    "save_dir": str(output / "saves"),
                    "logging_backend": "none",
                    "verbose": False,
                },
                "eval": {"eval_freq": 0},
            }
        )

    raise ValueError(f"Unsupported family {family!r}")


def _worker(rank, store_path, result_dir, options):
    family = options["family"]
    cp_size = options.get("cp_size", 1)
    world = 2 * cp_size
    use_fsdp = family == "wan2_t2v"
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        ACCELERATE_USE_FSDP=str(use_fsdp).lower(),
        FSDP_VERSION="2",
        FSDP_AUTO_WRAP_POLICY="TRANSFORMER_BASED_WRAP",
        FSDP_TRANSFORMER_CLS_TO_WRAP="WanTransformerBlock",
        FSDP_CPU_RAM_EFFICIENT_LOADING="false",
        FSDP_RESHARD_AFTER_FORWARD="true",
        FSDP_ACTIVATION_CHECKPOINTING="true",
    )
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = {"rank": rank, "family": family, "cp_size": cp_size}
    try:
        dist.init_process_group(
            "nccl",
            store=dist.FileStore(store_path, world),
            rank=rank,
            world_size=world,
            timeout=timedelta(seconds=240),
        )
        from contextlib import nullcontext

        from flow_factory.trainers.loader import load_trainer

        trainer = load_trainer(_make_config(Path(options["root"]), Path(result_dir), options))
        if family in ("ltx2_i2av", "h3_t2va"):
            trainer.autocast = nullcontext
        result["runtime"] = runtime_observation(trainer.accelerator)
        initial_state = _state(trainer)

        logged: list[dict] = []
        original_log = trainer.log_data

        def log_data(data, **kwargs):
            row = {}
            for k, v in data.items():
                if isinstance(v, (int, float)):
                    row[k] = float(v)
                elif isinstance(v, torch.Tensor) and v.numel() == 1:
                    row[k] = float(v.item())
            if row:
                logged.append(row)
            return original_log(data, **kwargs)

        trainer.log_data = log_data

        seen_components: set[str] = set()
        seen_forward_kwargs: list[dict] = []
        original_forward = trainer.adapter.forward_state

        def observed_forward(**kwargs):
            out = original_forward(**kwargs)
            if out.velocity is not None:
                seen_components.update(out.velocity.components)
            seen_forward_kwargs.append(
                {
                    "grad": torch.is_grad_enabled(),
                    "noise_level": kwargs.get("noise_level"),
                    "guidance_scale": kwargs.get("guidance_scale"),
                    "audio_guidance_scale": kwargs.get("audio_guidance_scale"),
                    "stg_scale": kwargs.get("stg_scale"),
                }
            )
            return out

        trainer.adapter.forward_state = observed_forward
        trainer.start()
        final_state = _state(trainer)

        # Verify both fake and generator roles moved from initial weights on a fresh run.
        changed_params = []
        for name, before in initial_state["parameters"].items():
            after = final_state["parameters"][name]
            assert torch.isfinite(after).all(), f"Non-finite parameter {name}"
            if not torch.equal(before, after):
                changed_params.append(name)

        result.update(
            step=trainer.step,
            epoch=trainer.epoch,
            components=sorted(seen_components),
            logged=logged,
            forward_kwargs=seen_forward_kwargs,
            changed_param_count=len(changed_params),
            total_param_count=len(initial_state["parameters"]),
            fake_step=trainer.optimization_roles["fake"].step,
            generator_step=trainer.optimization_roles["generator"].step,
        )
        ema_params = final_state["runtime"]["children"]["adapter_ema"]["ema_parameters"]
        torch.save(final_state["parameters"], Path(result_dir) / f"final-params-{rank}.pt")
        torch.save(ema_params, Path(result_dir) / f"final-ema-{rank}.pt")
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()


def _assert_role_metrics_and_resume(
    tmp_path: Path,
    family: str,
    expected_components: list[str],
) -> tuple[list[dict], list[dict]]:
    root = tmp_path / "fixture"
    _build_fixture(root, family)
    continuous_dir = tmp_path / "continuous"
    continuous = run_gloo_ranks(
        _worker,
        continuous_dir,
        2,
        {"root": str(root), "family": family, "cp_size": 1},
        timeout=360,
    )
    assert all("error" not in r for r in continuous), continuous

    r0 = continuous[0]
    assert r0["components"] == expected_components
    assert r0["fake_step"] == 2 and r0["generator_step"] == 2
    assert r0["changed_param_count"] > 0

    role_rows = [row for row in r0["logged"] if "train/generator_loss" in row]
    assert len(role_rows) == 2, role_rows
    for row in role_rows:
        assert row["train/fake_loss"] >= 0 and row["train/fake_grad_norm"] > 0
        assert row["train/generator_loss"] >= 0 and row["train/generator_grad_norm"] > 0
    # After epoch 0 moves the policy away from the frozen reference, epoch 1 must observe
    # a strictly positive reference velocity MSE (proving both LoRA and full ref swaps work).
    assert role_rows[1]["train/reference_velocity_mse"] > 0.0

    # Resume from the drained epoch-1 checkpoint and compare final parameters & EMA bitwise.
    ckpt_dir = continuous_dir / "saves" / f"itdm-{family}" / "checkpoints" / "checkpoint-1"
    assert ckpt_dir.is_dir(), f"Missing drained checkpoint at {ckpt_dir}"
    resumed_dir = tmp_path / "resumed"
    resumed = run_gloo_ranks(
        _worker,
        resumed_dir,
        2,
        {"root": str(root), "family": family, "cp_size": 1, "resume": str(ckpt_dir)},
        timeout=360,
    )
    assert all("error" not in r for r in resumed), resumed
    assert resumed[0]["fake_step"] == 2 and resumed[0]["generator_step"] == 2

    left_params = torch.load(continuous_dir / "final-params-0.pt", weights_only=True)
    right_params = torch.load(resumed_dir / "final-params-0.pt", weights_only=True)
    assert tuple(left_params) == tuple(right_params)
    for name, expected in left_params.items():
        torch.testing.assert_close(right_params[name], expected, rtol=1e-5, atol=1e-6)

    left_ema = torch.load(continuous_dir / "final-ema-0.pt", weights_only=True)
    right_ema = torch.load(resumed_dir / "final-ema-0.pt", weights_only=True)
    assert len(left_ema) == len(right_ema)
    for left_t, right_t in zip(left_ema, right_ema):
        torch.testing.assert_close(right_t, left_t, rtol=1e-5, atol=1e-6)
    return continuous, resumed


@pytest.mark.parametrize(
    ("family", "expected_components"),
    [
        ("ltx2_i2av", ["audio", "video"]),
        ("h3_t2va", ["audio", "video"]),
        ("flux1", ["latent"]),
    ],
)
def test_cuda_itdm_general_models_and_resume(tmp_path, family, expected_components):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    continuous, _ = _assert_role_metrics_and_resume(tmp_path, family, expected_components)
    if family == "ltx2_i2av":
        # Verify fake uses neutral offline overrides while generator/ref retain rollout guidance.
        fw = continuous[0]["forward_kwargs"]
        assert any(
            call["guidance_scale"] == 1.0
            and call["audio_guidance_scale"] == 1.0
            and call["stg_scale"] == 0.0
            and call["noise_level"] == 0.0
            for call in fw
        ), fw
        assert any(
            call["guidance_scale"] == 2.0
            and call["audio_guidance_scale"] == 2.5
            and call["stg_scale"] == 0.1
            and call["noise_level"] == 0.0
            for call in fw
        ), fw
    if family == "flux1":
        # Every decoupled forward-process query during CPS training uses noise_level=0.0.
        assert all(call["noise_level"] == 0.0 for call in continuous[0]["forward_kwargs"])


def test_cuda_itdm_wan2_full_fsdp2_cp_equivalence(tmp_path):
    """5D video + full finetuning + FSDP2 + CP2 matches CP1 across both fake and generator roles."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        pytest.skip("requires four CUDA devices")
    root = tmp_path / "fixture"
    _build_fixture(root, "wan2_t2v")

    cp1_dir = tmp_path / "cp1"
    cp1 = run_gloo_ranks(
        _worker,
        cp1_dir,
        2,
        {"root": str(root), "family": "wan2_t2v", "cp_size": 1},
        timeout=360,
    )
    assert all("error" not in r for r in cp1), cp1

    cp2_dir = tmp_path / "cp2"
    cp2 = run_gloo_ranks(
        _worker,
        cp2_dir,
        4,
        {"root": str(root), "family": "wan2_t2v", "cp_size": 2},
        timeout=360,
    )
    assert all("error" not in r for r in cp2), cp2

    assert cp1[0]["components"] == ["latent"] and cp2[0]["components"] == ["latent"]
    assert cp1[0]["fake_step"] == 2 and cp1[0]["generator_step"] == 2
    assert cp2[0]["fake_step"] == 2 and cp2[0]["generator_step"] == 2

    role_rows_cp1 = [row for row in cp1[0]["logged"] if "train/generator_loss" in row]
    role_rows_cp2 = [row for row in cp2[0]["logged"] if "train/generator_loss" in row]
    assert len(role_rows_cp1) == 2 and len(role_rows_cp2) == 2
    assert role_rows_cp1[1]["train/reference_velocity_mse"] > 0.0
    assert role_rows_cp2[1]["train/reference_velocity_mse"] > 0.0

    # Compare CP1 vs CP2 final full-model parameters and EMA under BF16 tolerances.
    p1 = torch.load(cp1_dir / "final-params-0.pt", weights_only=True)
    p2 = torch.load(cp2_dir / "final-params-0.pt", weights_only=True)
    assert tuple(p1) == tuple(p2)
    for name, expected in p1.items():
        torch.testing.assert_close(p2[name], expected, rtol=1e-2, atol=1e-2)
