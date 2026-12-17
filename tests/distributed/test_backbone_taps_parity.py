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

"""Verify unnormalized backbone tap feature, input-grad, and parameter-grad parity under FSDP2 TP/SP/CP."""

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
from test_model_preparation import runtime_observation
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.tensor import DTensor


def _build_fixture(root: Path) -> None:
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("sd35_cp_fixture.py")), str(root), "medium"],
        check=True,
    )
    prompts = root / "prompts"
    prompts.mkdir()
    (prompts / "train.jsonl").write_text(
        "".join(json.dumps({"prompt": f"a red image {i}"}) + "\n" for i in range(8))
    )


def _config(root: Path, output: Path, size: int):
    from flow_factory.hparams import Arguments

    return Arguments.from_dict(
        {
            "mixed_precision": "bf16",
            "parallelism": {
                "dp_shard_size": 2,
                "cp_size": size,
                "tp_size": size,
                "sequence_parallel": size > 1,
            },
            "model": {
                "model_type": "sd3-5",
                "model_name_or_path": str(root / "model"),
                "target_components": ["transformer"],
                "finetune_type": "lora",
                "target_modules": "default",
                "component_load_dtypes": "float32",
                "lora_rank": 2,
                "lora_alpha": 2,
            },
            "data": {
                "datasets": [
                    {"name": "tiny", "dataset_dir": str(root / "prompts"), "train": {"weight": 1}}
                ],
                "cache_dir": str(root / "cache"),
                "dataloader_num_workers": 0,
                "preprocessing_batch_size": 1,
                "sampler_type": "rank_local",
            },
            "train": {
                "trainer_type": "flowrdm",
                "latent_weight": 0.0,
                "feature_normalization": "joint",
                "feature_batch_size": 2,
                "backbone_taps": [
                    {"stream": "text", "layer": 0, "sigma": 0.5, "token_limit": 77},
                    {"stream": "image", "layer": 0, "sigma": 0.5},
                ],
                "max_epochs": 1,
                "per_device_batch_size": 1,
                "resolution": [64, 64],
                "num_inference_steps": 2,
                "guidance_scale": 1.0,
                "group_size": 2,
                "unique_sample_num_per_epoch": 4,
                "gradient_step_per_epoch": 1,
                "gradient_accumulation_steps": "auto",
                "num_inner_epochs": 1,
                "enable_gradient_checkpointing": False,
                "seed": 17,
                "shuffle_samples": False,
            },
            "scheduler": {
                "dynamics_type": "Flow-SDE",
                "sde_steps": [0, 1],
                "num_sde_steps": None,
                "noise_level": 0.7,
                "replay_steps": "all",
                "seed": 17,
            },
            "rewards": [
                {
                    "name": "member",
                    "reward_model": "wan_online_reward.MemberReward",
                    "device": "cpu",
                    "batch_size": 2,
                }
            ],
            "acceleration": {
                "shared": [{"name": "attention_backend", "params": {"backend": "native"}}]
            },
            "optimizers": [{"name": "default", "learning_rate": 1e-3, "max_grad_norm": 1.0}],
            "log": {
                "save_model_only": False,
                "save_freq": 0,
                "save_dir": str(output),
                "run_name": "taps-parity",
                "logging_backend": "none",
                "verbose": False,
            },
            "eval": {"eval_freq": 0},
        }
    )


def _gather_full_param_grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        grad = param.grad
        if isinstance(grad, DTensor):
            grad = grad.full_tensor()
        canonical = name.replace("._checkpoint_wrapped_module.", ".")
        grads[canonical] = grad.detach().float().cpu()
    return grads


def _probe_taps_and_mmd(trainer, *, expect_checkpoint_wrappers: bool):
    from flow_factory.models.backbone_features import resolve_backbone_taps
    from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Sample
    from flow_factory.samples import LatentState
    from flow_factory.trainers.common.backbone_taps import (
        build_device_batch,
        capture_backbone_features,
    )
    from flow_factory.trainers.distillation.feature_matching import multi_tap_patch_mmd_loss
    from flow_factory.utils.noise_schedule import TIMESTEP_MAX

    # Give LoRA B matrices nonzero deterministic weights so both lora_A and lora_B carry
    # nontrivial gradients on step 0 without altering parity across topologies.
    with torch.no_grad():
        for name, param in trainer.model_bundle.named_parameters():
            if param.requires_grad and "lora_B" in name:
                if isinstance(param, DTensor):
                    full = torch.full(
                        tuple(param.shape), 0.1, dtype=param.dtype, device=param.device
                    )
                    param.copy_(
                        DTensor.from_local(
                            full,
                            param.device_mesh,
                            [torch.distributed.tensor.Replicate()] * param.device_mesh.ndim,
                        ).redistribute(param.device_mesh, param.placements)
                    )
                else:
                    param.fill_(0.1)

    wrappers = [m for m in trainer.model_bundle.modules() if isinstance(m, CheckpointWrapper)]
    if expect_checkpoint_wrappers:
        assert wrappers, "expected FSDP2 CheckpointWrapper modules to be installed"
    orig_ckpt_fns = [w.checkpoint_fn for w in wrappers]

    taps = resolve_backbone_taps(trainer.adapter, trainer.training_args.backbone_taps)
    device = trainer.accelerator.device
    gen = torch.Generator().manual_seed(2026)

    def rand(shape):
        return torch.randn(shape, generator=gen)

    # Identical inputs on every DP replica so DP-averaged parameter gradients match across topologies.
    real_latents = rand((1, 16, 8, 8)).to(device=device, dtype=torch.float32)
    fake_base = rand((1, 16, 8, 8)).to(device=device, dtype=torch.float32)
    sample = SD3_5Sample(prompt_embeds=rand((144, 32)), pooled_prompt_embeds=rand((16,)))
    batch = build_device_batch([sample], device, upcast_to_fp32=True)
    times = trainer.adapter.build_training_component_times(
        torch.full((1,), 0.5 * TIMESTEP_MAX, device=device, dtype=torch.float32),
        batch=batch,
    )

    with torch.no_grad(), trainer.adapter.use_ref_parameters():
        real_captured = capture_backbone_features(
            trainer,
            batch,
            LatentState({"latent": real_latents}),
            times,
            taps,
            pause_gradient_checkpointing=True,
        ).captured

    out = {"features": {k: v.tokens.detach().float().cpu() for k, v in real_captured.items()}}
    for kernel in ("linear", "rbf"):
        # 1. Exact unnormalized input gradient dL/d(fake_leaf) in a clean single forward/backward.
        trainer.model_bundle.zero_grad(set_to_none=True)
        fake_leaf = fake_base.clone().detach().requires_grad_(True)
        with trainer.accelerator.no_sync(trainer.model_bundle):
            fake_captured = capture_backbone_features(
                trainer,
                batch,
                LatentState({"latent": fake_leaf}),
                times,
                taps,
                pause_gradient_checkpointing=True,
            ).captured
            for cap in fake_captured.values():
                assert cap.tokens.requires_grad, "captured tokens lost autograd link"
            loss_in = multi_tap_patch_mmd_loss(
                real_captured,
                fake_captured,
                taps,
                kernel=kernel,
                huber_c=1e-3,
                rbf_sigma=2.0,
            )
            (input_grad,) = torch.autograd.grad(loss_in, fake_leaf)

        # 2. Exact unnormalized parameter gradients via _backward_full_output_loss.
        trainer.model_bundle.zero_grad(set_to_none=True)
        fake_captured_p = capture_backbone_features(
            trainer,
            batch,
            LatentState({"latent": fake_base.clone().detach()}),
            times,
            taps,
            pause_gradient_checkpointing=True,
        ).captured
        loss_p = multi_tap_patch_mmd_loss(
            real_captured,
            fake_captured_p,
            taps,
            kernel=kernel,
            huber_c=1e-3,
            rbf_sigma=2.0,
        )
        trainer._backward_full_output_loss(loss_p)
        param_grads = _gather_full_param_grads(trainer.model_bundle)
        assert param_grads, "expected nonzero trainable parameter gradients"
        assert any(torch.count_nonzero(g) > 0 for g in param_grads.values())

        out[kernel] = {
            "loss": float(loss_p.detach().float().cpu().item()),
            "fake_features": {
                k: v.tokens.detach().float().cpu() for k, v in fake_captured_p.items()
            },
            "input_grad": input_grad.detach().float().cpu(),
            "param_grads": param_grads,
        }

    # Verify CheckpointWrapper.checkpoint_fn was restored after exiting capture_backbone_features.
    for wrapper, orig_fn in zip(wrappers, orig_ckpt_fns):
        assert wrapper.checkpoint_fn is orig_fn
    return out


def _worker(rank, store, directory, options):
    from flow_factory.trainers.loader import load_trainer

    size = options["size"]
    use_ckpt = options["activation_checkpointing"]
    result = {"rank": rank}
    directory = Path(directory)
    world = 2 * size**2
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        ACCELERATE_USE_FSDP="true",
        ACCELERATE_MIXED_PRECISION="no",
        FSDP_VERSION="2",
        FSDP_AUTO_WRAP_POLICY="TRANSFORMER_BASED_WRAP",
        FSDP_TRANSFORMER_CLS_TO_WRAP="JointTransformerBlock",
        FSDP_STATE_DICT_TYPE="FULL_STATE_DICT",
        FSDP_CPU_RAM_EFFICIENT_LOADING="false",
        FSDP_RESHARD_AFTER_FORWARD="true",
        FSDP_SYNC_MODULE_STATES="true",
        FSDP_ACTIVATION_CHECKPOINTING="true" if use_ckpt else "false",
    )
    torch.cuda.set_device(rank)
    try:
        dist.init_process_group(
            "nccl",
            store=dist.FileStore(store, world),
            rank=rank,
            world_size=world,
            timeout=timedelta(seconds=180),
        )
        trainer = load_trainer(_config(Path(options["fixture"]), directory, size))
        result["runtime"] = runtime_observation(trainer.accelerator)
        payload = _probe_taps_and_mmd(trainer, expect_checkpoint_wrappers=use_ckpt)
        torch.save(payload, directory / f"probe-{rank}.pt")
        trainer.cleanup(wait=True)
        dist.barrier()
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        (directory / f"rank-{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(directory: Path, fixture: Path, size: int, *, activation_checkpointing: bool = False):
    count = 2 * size**2
    directory.mkdir(parents=True, exist_ok=True)
    records = run_gloo_ranks(
        _worker,
        directory,
        count,
        {
            "fixture": str(fixture),
            "size": size,
            "activation_checkpointing": activation_checkpointing,
        },
        timeout=240,
    )
    assert all("error" not in record for record in records), records
    return [torch.load(directory / f"probe-{rank}.pt", weights_only=True) for rank in range(count)]


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires 8 CUDA GPUs")
def test_cuda_backbone_taps_unnormalized_mmd_and_checkpoint_wrapper_parity(tmp_path):
    fixture = tmp_path / "fixture"
    _build_fixture(fixture)

    control = _run(tmp_path / "dp2", fixture, size=1, activation_checkpointing=False)[0]
    composed = _run(tmp_path / "tp2_cp2_dp2", fixture, size=2, activation_checkpointing=False)
    ckpt_composed = _run(
        tmp_path / "tp2_cp2_dp2_ckpt", fixture, size=2, activation_checkpointing=True
    )

    for label, ranks in (("tp2_cp2_dp2", composed), ("tp2_cp2_dp2_ckpt", ckpt_composed)):
        leader = ranks[0]
        for rank_idx, value in enumerate(ranks):
            for key in leader["features"]:
                torch.testing.assert_close(
                    value["features"][key], leader["features"][key], atol=1e-5, rtol=1e-5
                )
            for kernel in ("linear", "rbf"):
                torch.testing.assert_close(
                    torch.tensor(value[kernel]["loss"]),
                    torch.tensor(leader[kernel]["loss"]),
                    atol=1e-5,
                    rtol=1e-5,
                )
                torch.testing.assert_close(
                    value[kernel]["input_grad"],
                    leader[kernel]["input_grad"],
                    atol=1e-4,
                    rtol=1e-4,
                    msg=f"{label} rank {rank_idx} {kernel} input_grad diverged from rank 0",
                )

        # Unnormalized numerical parity against 2-GPU DP=2 control (catches any T, C, or T*C inflation)
        for kernel in ("linear", "rbf"):
            c = control[kernel]
            m = leader[kernel]
            loss_rel = abs(m["loss"] - c["loss"]) / max(abs(c["loss"]), 1e-8)
            in_rel = float(
                (m["input_grad"] - c["input_grad"]).norm() / c["input_grad"].norm().clamp_min(1e-8)
            )
            in_ratio = float(m["input_grad"].norm() / c["input_grad"].norm().clamp_min(1e-8))
            assert set(m["param_grads"]) == set(c["param_grads"])
            p_num = 0.0
            p_den = 0.0
            m_norm_sq = 0.0
            c_norm_sq = 0.0
            for pname in sorted(c["param_grads"]):
                diff = m["param_grads"][pname] - c["param_grads"][pname]
                p_num += float(diff.pow(2).sum().item())
                p_den += float(c["param_grads"][pname].pow(2).sum().item())
                m_norm_sq += float(m["param_grads"][pname].pow(2).sum().item())
                c_norm_sq += float(c["param_grads"][pname].pow(2).sum().item())
            p_rel = (p_num**0.5) / max(p_den**0.5, 1e-8)
            p_ratio = (m_norm_sq**0.5) / max(c_norm_sq**0.5, 1e-8)

            print(
                f"PARITY [{label}][{kernel}]: "
                f"loss_dp2={c['loss']:.6f} loss_8gpu={m['loss']:.6f} loss_rel={loss_rel:.3e} | "
                f"input_grad_rel={in_rel:.3e} input_grad_ratio={in_ratio:.6f} | "
                f"param_grad_rel={p_rel:.3e} param_grad_ratio={p_ratio:.6f}"
            )
            assert loss_rel < 1e-3, f"{label} {kernel} loss_rel={loss_rel}"
            assert (
                in_rel < 2e-2 and abs(in_ratio - 1.0) < 2e-2
            ), f"{label} {kernel} input_grad parity failed: rel={in_rel}, ratio={in_ratio}"
            assert (
                p_rel < 2e-2 and abs(p_ratio - 1.0) < 2e-2
            ), f"{label} {kernel} param_grad parity failed: rel={p_rel}, ratio={p_ratio}"
