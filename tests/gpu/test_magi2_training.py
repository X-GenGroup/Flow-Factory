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

"""Run an actual MAGI-2 update with torchrun. See guidance/parallelism/expert_parallelism.md."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import wave
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import torch
import yaml
from safetensors import safe_open
from torch import distributed as dist

from flow_factory.hparams import Arguments
from flow_factory.models.magi2.moe import MultiHeadExperts
from flow_factory.models.magi2.transformer import MagiConfig
from flow_factory.trainers.loader import load_trainer
from tests.distributed import magi2_fixture


def _clip(root, index, frames):
    with av.open(str(root / f"v{index}.mp4"), mode="w") as file:
        stream = file.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        for j in range(frames):
            frame = av.VideoFrame.from_ndarray(
                np.full((16, 16, 3), index * 154 + 10 * j, dtype=np.uint8), format="rgb24"
            )
            file.mux(stream.encode(frame))
        file.mux(stream.encode())
    with wave.open(str(root / f"a{index}.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        x = (np.sin(np.arange(1764 * frames) * 0.112) * 2400 * (index + 1)).astype("<i2")
        w.writeframes(np.repeat(x, 2).tobytes())
    return {
        "media": [
            {"type": "video", "path": f"v{index}.mp4", "fps": 25.0},
            {"type": "audio", "path": f"a{index}.wav", "sample_rate": 44100},
        ]
    }


def _fixture(root, native, ep, dp, mode):
    if not native:
        cfg = magi2_fixture.tiny_config().model_dump()
        cfg.update(hidden_size=64, num_heads_q=4, num_heads_kv=2, head_dim=32)
        cfg["moe_config"].update(
            num_experts=max(16, ep), split_merge_intermediate_size=128, expert_intermediate_size=64
        )
        magi2_fixture.write_checkpoint(root / "base", MagiConfig(**cfg))
    if mode in ("sft", "offline_dpo"):
        sup = (
            {"type": "demonstration", "target": _clip(root, 0, 6)}
            if mode == "sft"
            else {"type": "preference", "chosen": _clip(root, 0, 6), "rejected": _clip(root, 1, 6)}
        )
        recs = [
            json.dumps(
                {
                    "schema_version": 2,
                    "input": {"prompt": f"A blue bird {i}", "media": []},
                    "supervision": sup,
                }
            )
            for i in range(dp)
        ]
        (root / "train.jsonl").write_text("\n".join(recs) + "\n")
    else:
        (root / "train.txt").write_text("".join(f"A blue bird {i}\n" for i in range(max(4, dp))))


def _config(root, options, world):
    mode, backend, transport = options.algorithm, options.layout, options.transport
    ep = options.ep or world
    tp = 2 if backend == "combo" else 1
    cp = options.cp if backend == "combo" else 1
    dp = world // tp // cp
    native = options.native
    frames = options.frames
    offline = mode in ("sft", "offline_dpo")
    distill = mode in ("tdm", "dmd2")
    conf = yaml.safe_load(
        Path(f"examples/{mode if offline else 'grpo'}/lora/magi2/default.yaml").read_text()
    )
    conf.update(
        config_file=None,
        num_processes=world,
        num_machines=int(os.getenv("GROUP_WORLD_SIZE", 1)),
        parallelism=dict(
            ep_size=ep,
            ep_backend=transport,
            target_materialization="sharded" if ep == 1 else "replicated",
        ),
    )
    if backend in ("combo", "fsdp2"):
        conf["parallelism"].update(
            dp_shard_size=dp, tp_size=tp, cp_size=cp, sequence_parallel=tp > 1
        )
    if cp > 1:
        conf["acceleration"] = {
            "shared": [dict(name="attention_backend", params={"backend": "native"})]
        }
    conf["data"].update(
        cache_dir=str(root / "cache"),
        dataloader_num_workers=0,
        preprocess_parallelism="local" if options.node_local else "global",
    )
    conf["data"]["datasets"][0].update(dataset_dir=str(options.dataset_dir or root))
    conf["model"].update(
        model_name_or_path=os.environ["MAGI2_CKPT_ROOT"] if native else str(root),
        lora_rank=options.lora_rank,
        lora_alpha=2 * options.lora_rank,
    )
    if options.full:
        for key in ("lora_rank", "lora_alpha"):
            conf["model"].pop(key, None)
        conf["model"].update(finetune_type="full", target_modules="all")
    train = conf["train"]
    train.update(
        resolution=options.resolution,
        num_frames=frames,
        frame_rate=options.fps,
        num_inference_steps=options.denoising_steps or (2 if mode == "tdm" else 3),
        max_epochs=options.epochs,
        seed=17,
    )
    if not offline:
        train.update(
            trainer_type=mode,
            shuffle_samples=False,
            unique_sample_num_per_epoch=dp,
            group_size=1 if distill or mode == "refl" else 2,
            offload_samples_to_cpu=False,
        )
        conf["scheduler"] = (
            dict(dynamics_type="ODE", noise_level=0.0)
            if mode != "grpo"
            else dict(dynamics_type="CPS", noise_level=0.8, num_sde_steps=1, sde_steps=[0], seed=17)
        )
        conf["rewards"] = [
            dict(
                name="member",
                reward_model="tests.distributed.wan_online_reward.MemberReward",
                device="cpu",
                batch_size=2,
            )
        ]
        if mode == "refl":
            conf["rewards"] = [
                dict(
                    name="media",
                    reward_model="tests.distributed.refl_reward.MediaReward",
                    device="cuda",
                )
            ]
            train.pop("kl_beta")
            train.update(refl_reward_scale=0.001)
        if mode == "nft":
            train.update(nft_beta=0.1)
        if distill:
            train.pop("kl_beta")
            train.update(
                real_guidance_scale=1.0,
                replay_rtol=0.0,
                replay_atol=0.0,
                gradient_accumulation_steps=1,
            )
            conf["rewards"] = []
            if mode == "tdm":
                # TDM backpropagates once per boundary. Accumulate one
                # complete trajectory per optimizer update.
                train["gradient_accumulation_steps"] = train["num_inference_steps"]
            conf["optimizers"] = [
                dict(
                    name=role,
                    learning_rate=1.0e-4,
                    eps=1.0e-4,
                    max_grad_norm=1.0,
                    update_frequency=1,
                )
                for role in ("generator", "fake")
            ]
    if options.full:
        for optimizer in conf["optimizers"]:
            optimizer["foreach"] = False
            if options.offload_state:
                optimizer["offload_state"] = True
        if options.offload_state:
            train["ref_param_device"] = "cpu"
    if options.rewards is not None:
        conf["rewards"] = yaml.safe_load(options.rewards.read_text())["rewards"]
    conf["log"].update(
        save_dir=str(options.checkpoint_dir or options.output / "runs"),
        save_freq=int(options.save_state),
        run_name="magi2",
        verbose=False,
        save_model_only=not options.save_state,
    )

    if options.resume:
        conf["model"].update(resume_type="state", resume_path=str(options.resume))
    return Arguments.from_dict(conf)


def _verify_bank(model, base, ep, transport, options):
    """Verify actual buffers after preparation against the canonical head-major checkpoint."""
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    banks = [m for m in model.modules() if isinstance(m, MultiHeadExperts)]
    assert banks and len(banks) == len(banks[0].config.moe_layers)
    for layer, bank in zip(banks[0].config.moe_layers, banks, strict=True):
        assert (
            bank.ep.size == ep
            and bank.ep.backend == transport
            and bank.ep.rank == dist.get_rank() % ep
        )
        # Per-head recomputation is specific to trainable EP shards.
        assert bank.checkpoint_experts == (options.full and ep > 1)
        count = bank.config.num_experts // ep
        if ep == 1:
            from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

            for attr in ("W_gate_up", "W_down"):
                actual = getattr(bank, attr)
                assert actual.requires_grad == options.full
                if options.full and options.resume:
                    continue
                shape, offset = compute_local_shape_and_global_offset(
                    actual.shape, actual.device_mesh, actual.placements
                )
                name = f"block.layers.{layer}.mlp.moe_mlp.{attr}"
                with safe_open(base / index[name], framework="pt") as f:
                    expected = f.get_slice(name)[offset[0] : offset[0] + shape[0], :2, :8]
                torch.testing.assert_close(
                    actual.to_local()[:, :2, :8].cpu(), expected.to(actual.dtype), rtol=0, atol=0
                )
            continue
        assert len(bank.shards) == bank.config.num_heads
        # Check each layer on every rank, rotating the selected head across layers.
        head = layer % len(bank.shards)
        start = head * bank.config.num_experts + bank.ep.rank * count
        for attr in ("W_gate_up", "W_down"):
            name = f"block.layers.{layer}.mlp.moe_mlp.{attr}"
            actual = getattr(bank.shards[head], attr)
            assert actual.requires_grad == options.full
            if options.full:
                if options.layout in ("combo", "fsdp2"):
                    assert actual.shape[0] == bank.config.num_experts
                    assert all(getattr(p, "dim", None) == 0 for p in actual.placements)
                    actual = actual.to_local()
                else:
                    assert not hasattr(actual, "placements")
                if options.layout.startswith("zero"):
                    assert actual.allreduce is False and actual.group_name == f"ep_size_{ep}"
                    assert actual.dtype in (torch.bfloat16, torch.float32)
                else:
                    assert actual.dtype == torch.float32
            assert actual.shape[0] == count and actual.is_cuda
            if options.full and options.resume:
                continue
            with safe_open(base / index[name], framework="pt") as f:
                expected = f.get_slice(name)[start : start + count, :2, :8]
            torch.testing.assert_close(
                actual[:, :2, :8].cpu(), expected.to(actual.dtype), rtol=0, atol=0
            )
    return banks


def _local(value):
    value = value.detach()
    return (value.to_local() if hasattr(value, "to_local") else value).float().clone()


def _run(trainer, options, config):
    accelerator = trainer.accelerator
    rank = dist.get_rank()
    plan = config.parallelism_args
    registry = trainer.adapter.component_variant_registry
    modules = registry.bundle_members()
    model = modules["transformer"]
    banks = _verify_bank(
        model,
        Path(config.model_args.model_name_or_path) / "base",
        plan.ep_size,
        plan.ep_backend,
        options,
    )
    assert (banks[0].sequence_mesh is not None) == bool(plan.sequence_parallel)
    expected = {"ddp": "MULTI_GPU", "zero1": "DEEPSPEED", "zero2": "DEEPSPEED"}.get(
        options.layout, "FSDP"
    )
    assert accelerator.distributed_type.value == expected
    if expected == "FSDP":
        assert accelerator.state.fsdp_plugin.fsdp_version == (1 if options.layout == "fsdp1" else 2)
    if expected == "DEEPSPEED":
        assert accelerator.state.deepspeed_plugin.zero_stage == int(options.layout[-1])
        if options.full:
            assert trainer.model_bundle.has_moe_layers
            zero_optimizer = trainer.model_bundle.optimizer
            assert any(zero_optimizer.is_moe_param_group)
            for i, expert in enumerate(zero_optimizer.is_moe_param_group):
                group = zero_optimizer.real_dp_process_group[i]
                assert dist.get_world_size(group) == (1 if expert else plan.ep_size)
                assert zero_optimizer.single_partition_of_fp32_groups[i].dtype == torch.float32
    if options.layout == "combo":
        assert model.context_mesh.size() == options.cp and banks[0].sequence_mesh.size() == 2
        assert any(
            "linear_qkv" in name and any(getattr(p, "dim", None) == 1 for p in param.placements)
            for name, param in model.named_parameters()
        )
    params = {name: p for name, p in model.named_parameters() if ".lora_" in name}
    if options.full:
        assert not params
        groups = {}
        for role in registry.variant_names:
            module = modules[registry.resolve_route(role, "transformer")]
            if module is not model:
                _verify_bank(
                    module,
                    Path(config.model_args.model_name_or_path) / "base",
                    plan.ep_size,
                    plan.ep_backend,
                    options,
                )
            owned = {id(p) for p in registry.parameters(role)}
            assert owned == {id(p) for p in module.parameters()}
            for name, p in module.named_parameters():
                if name.endswith((".W_gate_up", ".W_down")):
                    group = "experts"
                else:
                    group = "router" if ".router." in name else "dense"
                key = f"{role}.{name}"
                params[key] = p
                groups[key] = f"{role}.{group}"
    assert params

    def snapshot():
        if options.native and options.full:
            # Avoid copying the full model into memory for the update probe.
            return {
                k: (p.detach().to_local() if hasattr(p, "to_local") else p.detach())
                .flatten()[:4096]
                .float()
                .clone()
                for k, p in params.items()
            }
        return {k: _local(p) for k, p in params.items()}

    initial = snapshot()
    metrics = {}
    log_data = trainer.log_data
    updates = []
    reward_stats = {}
    last_time = None
    setup_peak = torch.cuda.max_memory_allocated()

    def observe(data, step):
        nonlocal last_time
        if options.profile:
            if updates and any(k.startswith("timing/") for k in data):
                timing = {
                    k.removeprefix("timing/"): float(v)
                    for k, v in data.items()
                    if k.startswith("timing/")
                }
                assert all(math.isfinite(t) and t >= 0 for t in timing.values()), timing
                updates[-1].setdefault("timing", {}).update(timing)
            # Online acquisition reports its group statistics before replay.
            reward_stats.update(
                {
                    k.removeprefix("train/"): float(v)
                    for k, v in data.items()
                    if k.startswith("train/reward_")
                }
            )
        if options.profile and any(
            key.startswith("train/") and key.endswith("grad_norm") for key in data
        ):
            torch.cuda.synchronize()
            now = time.perf_counter()
            stats = {
                k.removeprefix("train/"): float(v)
                for k, v in data.items()
                if k.startswith("train/")
                and (
                    "loss" in k
                    or k.endswith(("grad_norm", "implicit_accuracy", "_err"))
                    or "ratio_" in k
                    or "reward" in k
                )
            }
            stats.update(reward_stats)
            reward_stats.clear()
            assert all(math.isfinite(value) for value in stats.values()), stats
            assert all(v > 0 for k, v in stats.items() if k.endswith("grad_norm")), stats
            row = dict(
                step=int(step),
                seconds=now - last_time,
                allocated_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(),
                metrics=stats,
            )
            updates.append(row)
            if rank == 0:
                print("UPDATE", json.dumps(row), flush=True)
            torch.cuda.reset_peak_memory_stats()
            last_time = now
        for key, value in data.items():
            if key.startswith("train/"):
                metrics.setdefault(key.removeprefix("train/"), value)
        return log_data(data, step)

    scores = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(trainer, "log_data", observe))
        if options.capture_ep_input:

            def capture(module, inputs):
                handle.remove()
                rows = inputs[0].detach().to(device="cpu", copy=True).contiguous()
                torch.save(rows, options.output / f"ep-input-{rank}.pt")

            handle = banks[0].register_forward_pre_hook(capture)
            stack.callback(handle.remove)
        if options.algorithm == "refl":
            if options.rewards is not None:
                from flow_factory.rewards.pick_score import PickScoreRewardModel as MediaReward
            else:
                from tests.distributed.refl_reward import MediaReward

            score = MediaReward.score_differentiable

            def record_reward(self, **kwargs):
                result = score(self, **kwargs)
                assert result.rewards.requires_grad
                scores.append(result.rewards.detach().float().flatten())
                return result

            stack.enter_context(patch.object(MediaReward, "score_differentiable", record_reward))
        if options.profile:
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            last_time = time.perf_counter()
        trainer.start()
        if options.profile:
            assert len(updates) >= options.min_updates, len(updates)
    assert trainer.step > 0
    checks = {}
    if options.algorithm in ("grpo", "nft"):
        # Names come from the reward configuration. Between-prompt variance
        # alone cannot produce advantages within a rollout group.
        deviations = [
            float(value)
            for name, value in metrics.items()
            if name.startswith("reward_") and name.endswith("_group_std_mean")
        ]
        assert deviations and all(math.isfinite(x) for x in deviations), deviations
        checks["reward_std"] = max(deviations)
        assert 0 < checks["reward_std"] < float("inf")
    if options.algorithm == "refl":
        values = torch.cat(scores)
        low, high = values.min(), values.max()
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        checks["reward_range"] = float(high - low)
        assert 0 < checks["reward_range"] < float("inf")
    if options.algorithm == "grpo" and not options.resume:
        checks.update(ratio_min=float(metrics["ratio_min"]), ratio_max=float(metrics["ratio_max"]))
        assert checks["ratio_min"] == checks["ratio_max"] == 1.0
    if options.algorithm == "offline_dpo" and not options.resume:
        for arm in ("w", "l"):
            checks[f"initial_{arm}_error_delta"] = float(metrics[f"theta_{arm}_err"]) - float(
                metrics[f"ref_{arm}_err"]
            )
            assert checks[f"initial_{arm}_error_delta"] == 0
    if options.transport != "torch":
        ep = banks[0].ep
        if options.transport == "deep_ep_hybrid":
            ep = ep.intra_node
            assert ep is not None and ep.size == int(os.environ["LOCAL_WORLD_SIZE"])
        assert ep.buffer is not None
    if options.offload_state:
        assert trainer.optimizer.state
        for state in trainer.optimizer.state.values():
            assert state["exp_avg"].device.type == "cpu"
            assert state["exp_avg_sq"].device.type == "cpu"
        checks["moments_on_cpu"] = True
    values = snapshot()
    roles = ["default", "fake"] if options.algorithm in ("dmd2", "tdm") else ["default"]
    deltas = {}
    norms = ["fake_grad_norm", "generator_grad_norm"] if len(roles) > 1 else ["grad_norm"]
    for key in norms:
        value = float(metrics[key])
        assert 0 < value < float("inf"), (key, value)
    if options.full:
        roles = [
            f"{role}.{group}"
            for role in registry.variant_names
            for group in ("experts", "router", "dense")
        ]
    for role in roles:
        changes = [
            (values[k] - initial[k]).abs().max()
            for k in params
            if (groups[k] == role if options.full else f".{role}." in k) and values[k].numel()
        ]
        # Some LoRA dimensions can be smaller than the FSDP shard group.
        delta = (
            torch.stack(changes).max() if changes else torch.zeros((), device=accelerator.device)
        )
        dist.all_reduce(delta, op=dist.ReduceOp.MAX)
        assert torch.isfinite(delta) and delta > 0, (role, delta)
        deltas[role] = float(delta)
    if options.compare:
        baseline = torch.load(
            options.compare / f"rank-{rank}.pt", map_location="cpu", weights_only=True
        )
        torch.testing.assert_close(
            {k: v.cpu() for k, v in values.items()}, baseline, rtol=0, atol=0
        )
    torch.save({k: v.cpu() for k, v in values.items()}, options.output / f"rank-{rank}.pt")
    result = dict(
        rank=rank,
        mode=options.algorithm,
        case="native" if options.native else "tiny",
        tuning="full" if options.full else "lora",
        backend=expected,
        world=dist.get_world_size(),
        ep=plan.ep_size,
        tp=plan.effective_tensor_parallel_size,
        cp=plan.effective_context_parallel_size,
        sp=bool(plan.sequence_parallel),
        transport=plan.ep_backend,
        step=trainer.step,
        deltas=deltas,
        checked_banks=len(banks),
        checks=checks,
        fsdp_version=accelerator.state.fsdp_plugin.fsdp_version if expected == "FSDP" else None,
        zero_stage=(
            accelerator.state.deepspeed_plugin.zero_stage if expected == "DEEPSPEED" else None
        ),
        gradient_norms={k: float(metrics[k]) for k in norms},
        peak_GiB=round(
            max(
                setup_peak,
                torch.cuda.max_memory_allocated(),
                *(u["allocated_bytes"] for u in updates),
            )
            / 2**30,
            3,
        ),
    )
    if options.profile:
        result.update(
            updates=updates,
            setup_peak_bytes=setup_peak,
            resolution=options.resolution,
            frames=options.frames,
            fps=options.fps,
        )
    if options.check_optimizer:
        from tests.gpu.magi2_optimizer_reference import check_optimizer

        checks["optimizer_norm_tolerance_fraction"] = check_optimizer(accelerator, options.layout)
        checks["optimizer_reference_steps"] = 3
        checks["expert_update_parity"] = True
    (options.output / f"rank-{rank}.json").write_text(json.dumps(result))
    print("RESULT", json.dumps(result), flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "algorithm", choices=("sft", "offline_dpo", "grpo", "nft", "refl", "dmd2", "tdm")
    )
    parser.add_argument(
        "--layout", choices=("ddp", "zero1", "zero2", "fsdp1", "fsdp2", "combo"), default="combo"
    )
    parser.add_argument(
        "--transport",
        choices=("torch", "deep_ep", "deep_ep_hybrid", "deep_ep_internode"),
        default="torch",
    )
    parser.add_argument("--ep", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--native",
        action="store_true",
        help="Use MAGI2_CKPT_ROOT, including native text and AV codecs.",
    )
    parser.add_argument(
        "--node-local", action="store_true", help="Generate identical node-local inputs and caches."
    )
    parser.add_argument(
        "--dataset-dir", type=Path, help="Existing local Flow-Factory dataset, read-only."
    )
    parser.add_argument(
        "--rewards",
        type=Path,
        help="YAML rewards for the online benchmark. Use PickScore for ReFL.",
    )
    parser.add_argument(
        "--resolution", type=int, nargs=2, default=[16, 16], metavar=("HEIGHT", "WIDTH")
    )
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--cp", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--denoising-steps", type=int)
    parser.add_argument("--lora-rank", type=int, default=2)
    parser.add_argument(
        "--capture-ep-input",
        action="store_true",
        help="Export the first routed layer's local inputs for a private benchmark replay.",
    )
    parser.add_argument(
        "--profile", action="store_true", help="Record synchronized per-update metrics."
    )
    parser.add_argument("--min-updates", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--offload-state",
        action="store_true",
        help="Use CPU-resident AdamW moments and keep full-parameter reference snapshots on CPU.",
    )
    parser.add_argument("--save-state", action="store_true")
    parser.add_argument(
        "--check-optimizer",
        action="store_true",
        help="Compare three clipped FP32 updates with a dense reference after training.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Shared state directory for native datasets when --output is node-local.",
    )
    parser.add_argument(
        "--check-kernels",
        action="store_true",
        help="Also run the standalone CUDA transport oracles after the single-node step.",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--compare", type=Path, help="Directory containing the uninterrupted run's rank files."
    )
    return parser


def main():
    parser = _parser()
    options = parser.parse_args()
    if options.denoising_steps is not None and options.denoising_steps < 1:
        parser.error("--denoising-steps must be positive")
    rank, local, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    torch.cuda.set_device(local)
    ep = options.ep or world
    if options.check_optimizer and (
        not options.full or options.layout not in ("ddp", "fsdp1", "zero1", "zero2")
    ):
        parser.error("--check-optimizer requires full training with local expert parameters")
    if options.check_kernels and int(os.environ["LOCAL_WORLD_SIZE"]) != world:
        parser.error("Use --check-kernels on a single node or run the standalone --hybrid oracle.")
    mesh = 2 * options.cp if options.layout == "combo" else 1
    dp = world // mesh
    online = options.algorithm in ("grpo", "nft", "refl")
    if options.checkpoint_dir and not (options.dataset_dir and options.save_state):
        parser.error("--checkpoint-dir requires --dataset-dir and --save-state")
    if options.dataset_dir is not None:
        if not options.dataset_dir.is_dir() or not options.native:
            parser.error("Supply a local dataset directory and --native")
        if online and not options.rewards:
            parser.error("Specify real --rewards when using an online dataset")
    elif (options.frames, options.resolution, options.fps) != (6, [16, 16], 25.0):
        parser.error("Changing fixture geometry requires --dataset-dir")
    if options.rewards is not None and not online:
        parser.error("--rewards requires an online trainer")
    if options.min_updates != 1 and not options.profile:
        parser.error("--min-updates requires --profile")
    if ep == 1 and (options.layout not in ("combo", "fsdp2") or options.transport != "torch"):
        parser.error("Run the EP1 comparison using FSDP2 and torch.")
    if ep < 1 or world % ep or dp < 2 or world % mesh:
        parser.error("Use at least two data ranks with EP and TP × CP dividing the world.")
    if options.offload_state and not options.full:
        parser.error("--offload-state requires --full")
    if options.full:
        os.environ["FSDP_STATE_DICT_TYPE"] = "SHARDED_STATE_DICT"
    if options.layout.startswith("zero"):
        os.environ.update(
            ACCELERATE_USE_DEEPSPEED="true", ACCELERATE_DEEPSPEED_ZERO_STAGE=options.layout[-1]
        )
    if options.layout == "fsdp1":
        os.environ.update(
            ACCELERATE_USE_FSDP="true",
            FSDP_VERSION="1",
            FSDP_AUTO_WRAP_POLICY="TRANSFORMER_BASED_WRAP",
            FSDP_TRANSFORMER_CLS_TO_WRAP="MagiBlock",
            FSDP_CPU_RAM_EFFICIENT_LOADING="false",
            FSDP_SYNC_MODULE_STATES="true",
            FSDP_USE_ORIG_PARAMS="true",
        )
    if options.layout in ("combo", "fsdp2"):
        os.environ.update(
            ACCELERATE_USE_FSDP="true",
            FSDP_VERSION="2",
            FSDP_AUTO_WRAP_POLICY="TRANSFORMER_BASED_WRAP",
            FSDP_TRANSFORMER_CLS_TO_WRAP="MagiBlock",
            FSDP_CPU_RAM_EFFICIENT_LOADING="false",
            FSDP_RESHARD_AFTER_FORWARD="true",
            FSDP_ACTIVATION_CHECKPOINTING="true",
        )

    options.output = options.output.resolve()
    # Generated fixtures live beside the original checkpoint. External inputs
    # have their own identity and only need a local preprocessing cache.
    root = options.output
    if options.resume and options.dataset_dir is None:
        root = options.resume.resolve().parents[3]
    options.output.mkdir(parents=True, exist_ok=True)
    # The marker follows the last closed input file. Never consume a previous run's marker.
    if not options.resume:
        if (local if options.node_local else rank) == 0:
            if (root / "ready").exists():
                raise FileExistsError("Use a new output directory for each run")
            if options.dataset_dir is None:
                _fixture(root, options.native, ep, dp, options.algorithm)
            (root / "ready").touch()
        else:
            deadline = time.monotonic() + 180
            while not (root / "ready").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Missing fixture at {root}")
                time.sleep(0.2)
    config = _config(root, options, world)
    with (
        nullcontext()
        if options.native
        else patch("flow_factory.models.magi2.adapter.load_media", magi2_fixture.media_components)
    ):
        trainer = load_trainer(config)
    try:
        _run(trainer, options, config)
        if options.check_kernels:
            from tests.gpu.test_magi2_ep_cuda import check_kernels

            check_kernels(deep_ep=options.transport == "deep_ep")
    finally:
        trainer.cleanup(wait=True)
    # A rank can fail while peers are still inside a collective. On failure
    # let torchrun report the original exception and stop the other ranks.
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
