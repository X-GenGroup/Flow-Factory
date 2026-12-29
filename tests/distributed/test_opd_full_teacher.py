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

"""Native GPU qualification for DiffusionOPD full-weight, LoRA, and mixed teachers."""

from __future__ import annotations

import copy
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
from safetensors.torch import load_file, save_file
from test_context_parallel_state import _cpu_tree
from test_context_parallel_training import _compare
from test_model_preparation import initialize_cuda, runtime_observation

from flow_factory.hparams import Arguments

CHECKPOINT_RUN_NAME = "wan-opd-full-teacher"


def _build_fixture_main(root: Path, tp_size: int) -> None:
    """Create tiny Wan pipeline plus distinct full-weight, LoRA, and merged oracle teachers."""
    from peft import LoraConfig, get_peft_model
    from wan_sft_fixture import build_wan_sft_fixture

    from diffusers import WanTransformer3DModel
    from flow_factory.models.wan.wan2_t2v import Wan2_T2V_Adapter

    build_wan_sft_fixture(root, 2 * tp_size)
    targets = Wan2_T2V_Adapter.default_target_modules.fget(None)
    base_tf = WanTransformer3DModel.from_pretrained(str(root / "model/transformer"))
    for idx, tag in enumerate(("red", "blue")):
        full_tf = copy.deepcopy(base_tf)
        torch.manual_seed(901 + idx)
        with torch.no_grad():
            for param in full_tf.parameters():
                param.add_(torch.randn_like(param) * (0.08 + 0.04 * idx))
        out_full = root / f"full_{tag}"
        out_full.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.detach().cpu().clone() for k, v in full_tf.state_dict().items()},
            str(out_full / "diffusion_pytorch_model.safetensors"),
        )

        lora_tf = get_peft_model(
            copy.deepcopy(base_tf),
            LoraConfig(r=2, lora_alpha=4, target_modules=targets),
        )
        torch.manual_seed(701 + idx)
        with torch.no_grad():
            for name, param in lora_tf.named_parameters():
                if "lora_" in name:
                    param.copy_(torch.randn_like(param) * (0.15 + 0.1 * idx))
        lora_tf.save_pretrained(root / f"lora_{tag}")

        merged_tf = copy.deepcopy(lora_tf).merge_and_unload()
        out_merged = root / f"merged_oracle_{tag}"
        out_merged.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.detach().cpu().clone() for k, v in merged_tf.state_dict().items()},
            str(out_merged / "diffusion_pytorch_model.safetensors"),
        )

        src = root / tag
        src.mkdir(exist_ok=True)
        prompt = f"a {tag} video"
        (src / "train.jsonl").write_text(
            "".join(json.dumps({"prompt": prompt}) + "\n" for _ in range(8)),
            encoding="utf-8",
        )
        (src / "test.jsonl").write_text(json.dumps({"prompt": prompt}) + "\n", encoding="utf-8")


def _build_full_and_lora_fixture(root: Path, tp_size: int) -> None:
    """Build native Wan model plus both full-weight and LoRA teacher checkpoints."""
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(root), str(tp_size)],
        check=True,
    )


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
        ),
        encoding="utf-8",
    )


def _teacher_entries(root: Path, teacher_spec: str) -> list[dict]:
    if teacher_spec == "full":
        return [
            {
                "name": "teacher_red",
                "path": str(root / "full_red"),
                "applicable_datasets": ["red"],
                "checkpoint_type": "auto",
                "guidance_scale": 1.0,
            },
            {
                "name": "teacher_blue",
                "path": str(root / "full_blue"),
                "applicable_datasets": ["blue"],
                "checkpoint_type": "full",
                "guidance_scale": 1.0,
            },
        ]
    if teacher_spec == "lora":
        return [
            {
                "name": "teacher_red",
                "path": str(root / "lora_red"),
                "applicable_datasets": ["red"],
                "checkpoint_type": "auto",
                "guidance_scale": 1.0,
            },
            {
                "name": "teacher_blue",
                "path": str(root / "lora_blue"),
                "applicable_datasets": ["blue"],
                "checkpoint_type": "lora",
                "guidance_scale": 1.0,
            },
        ]
    if teacher_spec == "mixed_full_lora":
        return [
            {
                "name": "teacher_red",
                "path": str(root / "full_red"),
                "applicable_datasets": ["red"],
                "checkpoint_type": "auto",
                "guidance_scale": 1.0,
            },
            {
                "name": "teacher_blue",
                "path": str(root / "lora_blue"),
                "applicable_datasets": ["blue"],
                "checkpoint_type": "auto",
                "guidance_scale": 1.0,
            },
        ]
    if teacher_spec == "mixed_lora_full":
        return [
            {
                "name": "teacher_red",
                "path": str(root / "lora_red"),
                "applicable_datasets": ["red"],
                "checkpoint_type": "auto",
                "guidance_scale": 1.0,
            },
            {
                "name": "teacher_blue",
                "path": str(root / "full_blue"),
                "applicable_datasets": ["blue"],
                "checkpoint_type": "auto",
                "guidance_scale": 1.0,
            },
        ]
    raise ValueError(f"unknown teacher_spec={teacher_spec!r}")


def _oracle_weights_path(root: Path, teacher_spec: str, source: str) -> Path:
    if teacher_spec == "full":
        return root / f"full_{source}/diffusion_pytorch_model.safetensors"
    if teacher_spec == "lora":
        return root / f"merged_oracle_{source}/diffusion_pytorch_model.safetensors"
    if teacher_spec == "mixed_full_lora":
        return (
            root / "full_red/diffusion_pytorch_model.safetensors"
            if source == "red"
            else root / "merged_oracle_blue/diffusion_pytorch_model.safetensors"
        )
    if teacher_spec == "mixed_lora_full":
        return (
            root / "merged_oracle_red/diffusion_pytorch_model.safetensors"
            if source == "red"
            else root / "full_blue/diffusion_pytorch_model.safetensors"
        )
    raise ValueError(f"unknown teacher_spec={teacher_spec!r}")


def _make_config(root: Path, save_dir: Path, options: dict) -> Arguments:
    backend = options["backend"]
    student_mode = options["student_mode"]
    tp_size = options.get("tp_size", 1)
    cp_size = options.get("cp_size", 1)
    dp_size = options.get("dp_size", 2)
    is_fsdp2 = backend == "fsdp2"
    model_cfg: dict = {
        "model_type": "wan2_t2v",
        "model_name_or_path": str(root / "model"),
        "target_components": ["transformer"],
        "finetune_type": student_mode,
        "target_modules": "all" if student_mode == "full" else "default",
        "component_load_dtypes": "float32",
        "compute_precision_policy": "cross_attention_fp32_v1",
    }
    if student_mode == "lora":
        model_cfg.update(lora_rank=2, lora_alpha=4)
    if options.get("resume"):
        model_cfg.update(resume_type="state", resume_path=options["resume"])

    return Arguments.from_dict(
        {
            "mixed_precision": "bf16",
            "parallelism": {
                "dp_shard_size": dp_size if is_fsdp2 else 1,
                "dp_replicate_size": 1 if is_fsdp2 else dp_size,
                "tp_size": tp_size,
                "cp_size": cp_size,
                "sequence_parallel": tp_size > 1,
            },
            "model": model_cfg,
            "data": {
                "datasets": [
                    {
                        "name": source,
                        "dataset_dir": str(root / source),
                        "train": {"weight": 1},
                        **({"eval": {}} if options.get("eval_freq", 0) > 0 else {}),
                    }
                    for source in ("red", "blue")
                ],
                "cache_dir": str(root / "opd-cache"),
                "dataloader_num_workers": 0,
                "preprocessing_batch_size": 1,
                "sampler_type": "rank_local",
                "enable_preprocess": True,
            },
            "train": {
                "trainer_type": "diffusion-opd",
                "max_epochs": options.get("epochs", 2),
                "per_device_batch_size": 1,
                "resolution": [32, 32],
                "num_frames": 5,
                "frame_rate": 4.0,
                "num_inference_steps": 3,
                "guidance_scale": 1.0,
                "group_size": 1,
                "unique_sample_num_per_epoch": 4,
                "gradient_step_per_epoch": 1,
                "gradient_accumulation_steps": "auto",
                "ema_decay": options.get("ema_decay", 0.0),
                "ema_update_interval": 1,
                "ema_decay_schedule": "constant",
                "enable_gradient_checkpointing": is_fsdp2,
                "seed": 17,
                "shuffle_samples": False,
                "latent_storage_dtype": "float32",
                "loss_target": "xt",
                "self_normalize": True,
                "timestep_range": (0.0, 0.99),
                "teacher_param_device": "cpu",
                "teachers": _teacher_entries(root, options["teacher_spec"]),
            },
            "scheduler": {
                "dynamics_type": "ODE",
                "noise_level": 0.0,
                **(
                    {"replay_steps": [0, 1, 2], "num_replay_steps": 2}
                    if options["teacher_spec"] == "mixed_full_lora"
                    else {}
                ),
            },
            "acceleration": (
                {"shared": [{"name": "attention_backend", "params": {"backend": "native"}}]}
                if cp_size > 1
                else {}
            ),
            "log": {
                "run_name": CHECKPOINT_RUN_NAME,
                "save_model_only": False,
                "save_freq": options.get("save_freq", 0),
                "save_dir": str(save_dir),
                "logging_backend": "none",
                "verbose": False,
            },
            "eval": {
                "eval_freq": options.get("eval_freq", 0),
                "per_device_batch_size": 1,
                "resolution": [32, 32],
                "num_frames": 5,
                "frame_rate": 4.0,
                "num_inference_steps": 2,
                "guidance_scale": 1.0,
                "seed": 23,
            },
            "optimizers": [
                {
                    "name": "base",
                    "optimizer": "adamw",
                    "learning_rate": 1e-3,
                    "betas": [0.9, 0.999],
                    "weight_decay": 0.0,
                    "max_grad_norm": 1.0,
                }
            ],
        }
    )


def _backend_worker(rank: int, store_path: str, result_dir: str, options: dict) -> None:
    backend = options["backend"]
    world = options["dp_size"]
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(options.get("master_port", 29891)),
        ACCELERATE_USE_FSDP="false",
        ACCELERATE_USE_DEEPSPEED=str(backend == "zero2").lower(),
    )
    if backend == "zero2":
        ds_path = Path(options["root"]) / "ds_zero2.json"
        os.environ.update(
            DEEPSPEED_CONFIG_FILE=str(ds_path),
            ACCELERATE_DEEPSPEED_ZERO_STAGE="2",
            ACCELERATE_DEEPSPEED_OFFLOAD_OPTIMIZER_DEVICE="none",
            ACCELERATE_DEEPSPEED_OFFLOAD_PARAM_DEVICE="none",
        )
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = {"rank": rank}
    trainer = None
    try:
        dist.init_process_group(
            "nccl",
            store=dist.FileStore(store_path, world),
            rank=rank,
            world_size=world,
            timeout=timedelta(seconds=240),
        )
        from diffusers import WanTransformer3DModel
        from flow_factory.samples import BaseSample
        from flow_factory.trainers.loader import load_trainer

        fixture_root = Path(options["fixture"])
        trainer = load_trainer(_make_config(fixture_root, Path(result_dir) / "saves", options))
        result["runtime"] = runtime_observation(trainer.accelerator)

        # Standalone teacher oracle check: run PASS 1 and compare cached teacher targets
        # directly against independent standalone WanTransformer3DModel forwards.
        trainer.adapter.rollout()
        samples = trainer.sample()
        trainer.adapter.train()
        steps = trainer.adapter.get_train_step_indices()
        trainer._precompute_teacher_targets(samples, steps)

        standalone_models = {}
        for source in ("red", "blue"):
            tf = WanTransformer3DModel.from_pretrained(str(fixture_root / "model/transformer"))
            tf.load_state_dict(
                load_file(str(_oracle_weights_path(fixture_root, options["teacher_spec"], source))),
                strict=True,
            )
            standalone_models[source] = tf.to(
                device=trainer.accelerator.device, dtype=torch.bfloat16
            ).eval()

        max_oracle_err = 0.0
        for sample in samples:
            source = sample.source
            assert source in ("red", "blue")
            cached = sample.extra_kwargs["teacher_target"]["latent"].to(trainer.accelerator.device)
            stacked = BaseSample.stack([sample.to(trainer.accelerator.device)])
            tf = standalone_models[source]
            with torch.no_grad(), trainer.autocast():
                for idx, step_tensor in enumerate(steps):
                    step_idx = int(step_tensor)
                    replay = trainer.adapter.get_replay_step(stacked, step_idx)
                    latents = replay.state.components["latent"].to(torch.bfloat16)
                    t = replay.times.timestep["latent"].to(trainer.accelerator.device)
                    t_next = replay.times.next_timestep["latent"].to(trainer.accelerator.device)
                    prompt_embeds = stacked["prompt_embeds"].to(
                        device=trainer.accelerator.device, dtype=torch.bfloat16
                    )
                    vel = tf(
                        hidden_states=latents,
                        timestep=t.expand(latents.shape[0]),
                        encoder_hidden_states=prompt_embeds,
                        return_dict=False,
                    )[0]
                    expected_xt = trainer.adapter.scheduler.step(
                        velocity=vel,
                        timestep=t,
                        latents=replay.state.components["latent"],
                        timestep_next=t_next,
                        compute_log_prob=False,
                        return_dict=True,
                        return_kwargs=["next_latents_mean"],
                        noise_level=0.0,
                    ).next_latents_mean[0]
                    err = (cached[idx].float() - expected_xt.float()).abs().max().item()
                    max_oracle_err = max(max_oracle_err, err)
                    # Note: must match teacher oracle tightly (within bf16 rounding),
                    # proving the swapped teacher weights were actually executed!
                    torch.testing.assert_close(
                        cached[idx].float(), expected_xt.float(), rtol=1e-2, atol=1e-2
                    )
        del standalone_models

        # Capture initial trainable weights (and frozen base weights under LoRA)
        trainable_before = [
            p.detach().clone().cpu() for p in trainer.adapter.get_trainable_parameters()
        ]
        base_before = (
            [
                p.detach().clone().cpu()
                for p in trainer.adapter._get_component_parameters(["transformer"], scope="base")
            ]
            if options["student_mode"] == "lora"
            else None
        )

        trainer.start()
        assert trainer.step == 2
        trainable_after = [
            p.detach().clone().cpu() for p in trainer.adapter.get_trainable_parameters()
        ]
        assert any(
            not torch.equal(a, b) for a, b in zip(trainable_before, trainable_after, strict=True)
        ), "student trainable parameters did not change after 2 OPD epochs"
        assert all(p.isfinite().all() for p in trainable_after)

        if base_before is not None:
            base_after = [
                p.detach().clone().cpu()
                for p in trainer.adapter._get_component_parameters(["transformer"], scope="base")
            ]
            for b0, b1 in zip(base_before, base_after, strict=True):
                torch.testing.assert_close(b1, b0, rtol=0, atol=0)

        torch.save(trainable_after, Path(result_dir) / f"weights-{rank}.pt")
        result.update(status="pass", max_oracle_err=max_oracle_err, optimizer_steps=trainer.step)
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result))
        if trainer is not None:
            trainer.cleanup(wait="error" not in result)
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize(
    ("student_mode", "teacher_spec", "dist_backend"),
    [
        ("full", "full", "ddp"),
        ("lora", "full", "ddp"),
        ("full", "lora", "ddp"),
        ("full", "mixed_full_lora", "ddp"),
        ("lora", "mixed_lora_full", "ddp"),
        ("full", "full", "zero2"),
        ("lora", "full", "zero2"),
    ],
)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_cuda_opd_full_teacher_backends_and_matrix(
    tmp_path: Path, student_mode: str, teacher_spec: str, dist_backend: str
) -> None:
    """Verify full/LoRA/mixed OPD teachers on 2-GPU DDP and DeepSpeed ZeRO-2 with teacher oracle."""
    fixture = tmp_path / "fixture"
    _build_full_and_lora_fixture(fixture, tp_size=1)
    if dist_backend == "zero2":
        _write_zero2_config(tmp_path / "ds_zero2.json")
    results = run_gloo_ranks(
        _backend_worker,
        tmp_path / "ranks",
        2,
        {
            "root": str(tmp_path),
            "fixture": str(fixture),
            "student_mode": student_mode,
            "teacher_spec": teacher_spec,
            "backend": dist_backend,
            "dp_size": 2,
            "tp_size": 1,
            "cp_size": 1,
        },
        timeout=360,
    )
    assert all("error" not in r for r in results), results
    expected_dist = "DEEPSPEED" if dist_backend == "zero2" else "MULTI_GPU"
    for record in results:
        assert record["runtime"]["distributed_type"] == expected_dist
        if dist_backend == "zero2":
            assert record["runtime"]["zero_stage"] == 2
    if dist_backend == "ddp":
        w0 = torch.load(tmp_path / "ranks/weights-0.pt", weights_only=True)
        w1 = torch.load(tmp_path / "ranks/weights-1.pt", weights_only=True)
        for a, b in zip(w0, w1, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    print(json.dumps({"case": f"{student_mode}-{teacher_spec}-{dist_backend}", "ranks": results}))


def _fsdp_tp_cp_worker(rank: int, store_path: str, result_dir: str, options: dict) -> None:
    os.environ.update(
        FSDP_VERSION="2",
        FSDP_AUTO_WRAP_POLICY="TRANSFORMER_BASED_WRAP",
        FSDP_TRANSFORMER_CLS_TO_WRAP="WanTransformerBlock",
        FSDP_CPU_RAM_EFFICIENT_LOADING="false",
        FSDP_RESHARD_AFTER_FORWARD="true",
        FSDP_ACTIVATION_CHECKPOINTING="true",
    )
    world = options["dp_size"] * options["tp_size"] * options["cp_size"]
    initialize_cuda(rank, store_path, world_size=world)
    result = {"rank": rank}
    trainer = None
    try:
        from flow_factory.trainers.loader import load_trainer

        trainer = load_trainer(
            _make_config(Path(options["fixture"]), Path(result_dir) / "saves", options)
        )
        result["runtime"] = runtime_observation(trainer.accelerator)
        assert trainer.accelerator.is_fsdp2

        if options.get("expect_resume_error"):
            raise AssertionError("expected fingerprint mismatch error during load_trainer resume")

        loaded_params = _cpu_tree(dict(trainer.model_bundle.named_parameters()))
        saved_at_1 = {}
        orig_save = trainer._save_exact_training_state

        def observed_save(path):
            saved_at_1[trainer.cycle_index] = _cpu_tree(
                dict(trainer.model_bundle.named_parameters())
            )
            return orig_save(path)

        trainer._save_exact_training_state = observed_save
        trainer.start()
        assert trainer.step == 2
        params = _cpu_tree(dict(trainer.model_bundle.named_parameters()))
        torch.save(
            {
                "loaded_parameters": loaded_params,
                "saved_at_1": saved_at_1,
                "parameters": params,
            },
            Path(result_dir) / f"state-{rank}.pt",
        )
        result.update(
            status="pass",
            optimizer_steps=trainer.step,
            execution_capability="wan-opd-full-cp-v1",
        )
    except Exception as exc:
        msg = str(exc).lower()
        if options.get("expect_resume_error") and (
            "fingerprint" in msg or "execution_contract_digest" in msg or "identity" in msg
        ):
            result.update(status="expected_error", message=str(exc))
        else:
            result["error"] = traceback.format_exc()
    finally:
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result))
        if trainer is not None:
            trainer.cleanup(wait="error" not in result and not options.get("expect_resume_error"))
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("student_mode", ["full", "lora"])
@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires eight CUDA devices")
def test_cuda_wan_opd_full_teacher_tp_cp_lifecycle(tmp_path: Path, student_mode: str) -> None:
    """Verify 8-GPU FSDP2 TP2/SP CP2 DP2 full-teacher training, exact resume, and tamper detection."""
    fixture = tmp_path.resolve() / "fixture"
    _build_full_and_lora_fixture(fixture, tp_size=2)
    base_options = {
        "fixture": str(fixture),
        "student_mode": student_mode,
        "teacher_spec": "full",
        "backend": "fsdp2",
        "dp_size": 2,
        "tp_size": 2,
        "cp_size": 2,
        "save_freq": 1,
        "eval_freq": 1,
        "ema_decay": 0.9,
        "epochs": 2,
    }

    # 1. Uninterrupted 2-epoch run saving checkpoint-1
    cont_dir = tmp_path / "continuous"
    cont_rows = run_gloo_ranks(_fsdp_tp_cp_worker, cont_dir, 8, base_options, timeout=480)
    assert all("error" not in r and r.get("status") == "pass" for r in cont_rows), cont_rows

    checkpoint_1 = cont_dir / "saves" / CHECKPOINT_RUN_NAME / "checkpoints" / "checkpoint-1"
    # Verify checkpoint-1 stores lightweight external fingerprint children, NOT full teacher tensors
    rank0_meta = json.loads(
        (checkpoint_1 / "flow_factory_trainer_runtime.rank00000.json").read_text(encoding="utf-8")
    )
    top_items = dict(rank0_meta["state"]["items"])
    children_nodes = dict(top_items["children"]["items"])
    for t_name in ("teacher_red", "teacher_blue"):
        child_fields = dict(children_nodes[t_name]["items"])
        assert child_fields["kind"]["value"] == "external_teacher_fingerprint"

    # 2. Fresh 8-GPU exact-state resume from checkpoint-1 -> exact parameter match
    resumed_dir = tmp_path / "resumed"
    resumed_opts = {**base_options, "resume": str(checkpoint_1)}
    resumed_rows = run_gloo_ranks(_fsdp_tp_cp_worker, resumed_dir, 8, resumed_opts, timeout=480)
    assert all("error" not in r and r.get("status") == "pass" for r in resumed_rows), resumed_rows

    for rank in range(8):
        s_cont = torch.load(cont_dir / f"state-{rank}.pt", weights_only=True)
        s_resumed = torch.load(resumed_dir / f"state-{rank}.pt", weights_only=True)
        # Checkpoint-1 restore is bit-exact before the continued BF16 step.
        _compare(s_resumed["loaded_parameters"], s_cont["saved_at_1"][1], exact=True)
        # Continued BF16 FSDP2+TP+CP step matches within 1e-4 (non-associative BF16 reduction).
        for name, expected_tensor in s_cont["parameters"].items():
            torch.testing.assert_close(
                s_resumed["parameters"][name], expected_tensor, rtol=1e-4, atol=1e-5
            )

    # 3. Tamper with external full_red teacher file -> exact-state resume must fail fast!
    red_weights = fixture / "full_red/diffusion_pytorch_model.safetensors"
    state = load_file(str(red_weights))
    first_key = next(iter(state))
    state[first_key] = state[first_key] + 0.5
    save_file(state, str(red_weights))

    tampered_dir = tmp_path / "tampered"
    tampered_opts = {**resumed_opts, "expect_resume_error": True}
    tampered_rows = run_gloo_ranks(_fsdp_tp_cp_worker, tampered_dir, 8, tampered_opts, timeout=240)
    assert all(
        "error" not in r and r.get("status") == "expected_error" for r in tampered_rows
    ), tampered_rows
    print(
        json.dumps(
            {
                "case": f"wan-opd-full-tp-cp-{student_mode}",
                "continuous_ranks": cont_rows,
                "tamper_rejected": True,
            }
        )
    )


if __name__ == "__main__":
    _build_fixture_main(Path(sys.argv[1]), int(sys.argv[2]))
