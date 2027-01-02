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

"""Tiny real DiT, PEFT, scheduler and bridge tests. Only media encoders are fixtures."""

import json
import os
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from accelerate import Accelerator

from flow_factory.data_utils.offline_dataset import DecodedMedia
from flow_factory.hparams import Arguments
from flow_factory.models.magi2.adapter import Magi2Adapter
from flow_factory.models.magi2.checkpoint import load_transformer
from flow_factory.models.magi2.media import Geometry
from flow_factory.models.magi2.transformer import sink_attention
from flow_factory.models.parallelism.expert import ExpertParallel
from flow_factory.models.registry import get_model_adapter_class
from flow_factory.samples import BaseSample
from flow_factory.trainers.common.flow_matching import (
    build_noised_output_state,
    flow_matching_per_sample_loss,
)
from tests.distributed.magi2_fixture import media_components, write_checkpoint


def arguments(root, mode="lora", *, trainer="sft"):
    online = trainer == "grpo"
    return Arguments.from_dict(
        {
            "model": {
                "model_type": "magi2",
                "model_name_or_path": str(root),
                "target_modules": "default" if mode == "lora" else "all",
                "finetune_type": mode,
                "trainable_parameters_dtype": "fp32",
                "lora_rank": 2,
            },
            "train": {
                "trainer_type": trainer,
                "per_device_batch_size": 1,
                "resolution": [16, 16],
                "num_frames": 6,
                "frame_rate": 25.0,
                "num_inference_steps": 3,
                "guidance_scale": 1.0,
                "gradient_accumulation_steps": 1,
                "enable_gradient_checkpointing": True,
                "max_epochs": 1,
            },
            "eval": {"eval_freq": 0},
            "scheduler": (
                {
                    "dynamics_type": "CPS",
                    "noise_level": 0.8,
                    "sde_steps": [0, 1],
                    "num_sde_steps": 2,
                }
                if online
                else {"dynamics_type": "ODE"}
            ),
            "rewards": (
                [{"name": "alignment", "reward_model": "clap", "weight": 1.0}] if online else []
            ),
            "data": {
                "datasets": [{"name": "demo", "dataset_dir": str(root), "train": {"weight": 1}}]
            },
            "log": {"logging_backend": "none", "save_dir": str(root)},
        }
    )


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr("flow_factory.models.magi2.adapter.load_media", media_components)
    write_checkpoint(tmp_path / "base")
    return tmp_path


def test_checkpoint_and_sharding(tmp_path):
    model = write_checkpoint(tmp_path / "base")
    ep = ExpertParallel()
    ep.size, ep.rank = 2, 1
    loaded = load_transformer(tmp_path / "base", ep)
    local = loaded.block.layers[1].mlp.moe_mlp
    original = model.block.layers[1].mlp.moe_mlp
    for name in ("W_down", "W_gate_up"):
        torch.testing.assert_close(
            torch.cat([getattr(shard, name) for shard in local.shards]),
            getattr(original, name)[[2, 3, 6, 7]],
        )
    torch.testing.assert_close(local.router.weight, original.router.weight)
    assert not any("W_down" in key for key in loaded.state_dict())
    from flow_factory.models.precision import cast_module_role_dtypes

    cast_module_role_dtypes(
        loaded,
        component_name="transformer",
        trainable_dtype=torch.float32,
        frozen_dtype=None,
        force_uniform_dtype=torch.float32,
    )
    assert local.shards[0].W_down.dtype == torch.bfloat16
    (tmp_path / "base/model.safetensors.index.json").write_text('{"weight_map":{}}')
    with pytest.raises(ValueError, match="index mismatch"):
        load_transformer(tmp_path / "base", ep)


def test_sink_attention_derivatives():
    torch.manual_seed(12)
    q, k, v, bias = [
        torch.randn(*s, requires_grad=True) for s in [(5, 4, 16), (5, 2, 16), (5, 2, 16), (4,)]
    ]
    actual = sink_attention(q, k, v, bias)
    scores = torch.einsum("thd,shd->ths", q, k.repeat_interleave(2, 1)) / 4
    probabilities = torch.cat([scores, bias[None, :, None].expand(5, -1, -1)], -1).softmax(-1)
    expected = torch.einsum("ths,shd->thd", probabilities[:, :, :-1], v.repeat_interleave(2, 1))
    torch.testing.assert_close(actual, expected)
    for g, h in zip(
        *(torch.autograd.grad(x.square().sum(), (q, k, v, bias)) for x in (actual, expected))
    ):
        torch.testing.assert_close(g, h)


def test_geometry():
    assert Geometry(512, 896, 250, 25).latent_shapes == {
        "video": (1, 48, 63, 32, 56),
        "audio": (1, 431, 64),
    }
    assert Geometry(512, 896, 125, 12.5).decoded_frames == 125
    with pytest.raises(ValueError, match="num_frames"):
        Geometry(512, 896, 249, 25)


def _media():
    return (
        (
            DecodedMedia(
                type="video",
                path="out.mp4",
                payload=np.zeros((6, 16, 16, 3), dtype=np.uint8),
                fps=25.0,
            ),
            DecodedMedia(
                type="audio", path="out.wav", payload=torch.zeros(2, 10584), sample_rate=44100
            ),
        ),
    )


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_training_and_checkpoint(root, mode):
    assert get_model_adapter_class("magi2") is Magi2Adapter
    config = arguments(root, mode)
    accelerator = Accelerator(cpu=True)
    adapter = Magi2Adapter(config, accelerator)
    embeds = adapter.preprocess_func(["a"])["prompt_embeds"]
    condition = {"prompt_embeds": torch.stack(embeds)}
    encoded = adapter.encode_output_state(_media(), condition)
    times, noised = build_noised_output_state(
        adapter, encoded.clean_state, torch.tensor([875.0]), batch=condition
    )
    torch.testing.assert_close(times.sigma["audio"], torch.tensor([0.75]))
    output = adapter.forward_state(
        batch=condition, state=noised.state, times=times, return_fields=("velocity",)
    )
    loss = flow_matching_per_sample_loss(adapter, output.velocity, noised).mean()
    params = adapter.get_trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert any(p.grad.abs().max() > 0 for p in params)
    if mode == "full":
        assert adapter.transformer.block.layers[1].mlp.moe_mlp.W_down.grad.abs().max() > 0
    before = [p.detach().clone() for p in params]
    optimizer.step()
    assert any(not torch.equal(p, old) for p, old in zip(params, before))
    adapter.save_checkpoint(str(root / "saved"), save_ema=False, dtype=None)
    resume = arguments(root, mode)
    resume.model_args.resume_path = str(root / "saved")
    resume.model_args.resume_type = mode
    restored = Magi2Adapter(resume, accelerator)
    for p, q in zip(params, restored.get_trainable_parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_rollout_replay(root):
    config = arguments(root, trainer="grpo")
    adapter = Magi2Adapter(config, Accelerator(cpu=True))
    adapter.train()
    kwargs = dict(
        prompt=["a"],
        height=16,
        width=16,
        num_frames=6,
        frame_rate=25.0,
        num_inference_steps=3,
        compute_log_prob=True,
        generator=torch.Generator().manual_seed(5),
    )
    samples = adapter.inference(
        **kwargs, trajectory_indices=[0, 1, -1], extra_call_back_kwargs=["velocity"]
    )
    assert samples[0].video.shape == (6, 3, 16, 16)
    assert samples[0].all_latents is None
    batch = BaseSample.stack(samples)
    replay = adapter.get_replay_step(batch, 0)
    result = adapter.forward_state(
        batch=batch,
        state=replay.state,
        times=replay.times,
        next_state=replay.next_state,
        compute_log_prob=True,
        return_fields=("velocity", "log_prob", "next_latents_mean", "dt", "std_dev_t"),
    )
    torch.testing.assert_close(result.log_prob, replay.log_prob)
    assert result.log_prob.requires_grad
    callback = adapter.get_replay_callback(batch, 0, "velocity")
    for name in ("video", "audio"):
        torch.testing.assert_close(
            result.component_log_probs[name], replay.component_log_probs[name]
        )
        torch.testing.assert_close(result.velocity.components[name], callback.components[name])
    result.log_prob.sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().max() > 0 for p in adapter.get_trainable_parameters()
    )
    sparse = adapter.inference(**kwargs, trajectory_indices=[-1])
    terminal = adapter.get_terminal_state(BaseSample.stack(sparse))
    assert terminal.components["audio"].shape == (1, 11, 64)


def _ep_model_worker(rank, rendezvous, base):
    from datetime import timedelta

    from peft import LoraConfig, get_peft_model
    from torch import distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from flow_factory.models.model_bundle import ModelBundle

    dist.init_process_group(
        "gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(minutes=8)
    )
    try:

        def build(ep):
            model = load_transformer(base, ep)
            model.enable_gradient_checkpointing()
            torch.manual_seed(91)
            return get_peft_model(
                model, LoraConfig(r=2, target_modules=Magi2Adapter.default_target_modules)
            )

        reference = build(ExpertParallel())
        distributed = build(ExpertParallel(2))
        ddp = DistributedDataParallel(ModelBundle({"transformer": distributed}))
        torch.manual_seed(535 + rank)
        channels = reference.arch.text_in_channels
        inputs = dict(
            video=torch.randn(48, 1, 1, 1),
            audio=torch.randn(4, 64),
            text=torch.randn(2 + rank, channels),
            video_sigma=torch.tensor([0.875]),
            audio_sigma=torch.tensor([0.75]),
            fps=25.0,
        )
        expected = reference(**inputs)
        predicted = ddp("transformer", **inputs)
        for left, right in zip(expected, predicted, strict=True):
            torch.testing.assert_close(left, right)
        for result in (expected, predicted):
            sum(field.square().mean() for field in result).backward()
        gradients = {name: p.grad for name, p in reference.named_parameters() if p.requires_grad}
        for name, p in distributed.named_parameters():
            if p.requires_grad:
                grad = gradients[name]
                dist.all_reduce(grad)
                torch.testing.assert_close(p.grad, grad / 2, rtol=0.03, atol=2e-5)
        assert any(
            "split_linear" in name and grad.abs().max() > 0 for name, grad in gradients.items()
        )
        optimizer = torch.optim.SGD(
            (p for p in distributed.parameters() if p.requires_grad), lr=0.01
        )
        optimizer.step()
        originals = dict(reference.named_parameters())
        for name, p in distributed.named_parameters():
            if p.requires_grad:
                torch.testing.assert_close(
                    p, originals[name] - 0.005 * gradients[name], rtol=0.03, atol=2e-7
                )
    finally:
        dist.destroy_process_group()


def test_ep_magi2_matches_unsharded_lora_with_checkpointing(root):
    torch.multiprocessing.spawn(
        _ep_model_worker, args=((root / "gloo").as_uri(), root / "base"), nprocs=2
    )


def _candidate(root: Path, frames: int, index: int):
    import av

    with av.open(str(root / f"clip{index}.mp4"), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.codec_context.width = stream.codec_context.height = 16
        stream.codec_context.pix_fmt = "yuv420p"
        pixels = np.full((16, 16, 3), 200 * index, dtype=np.uint8)
        for _ in range(frames):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        container.mux(stream.encode())
    with wave.open(str(root / f"sound{index}.wav"), "wb") as sound:
        sound.setnchannels(2)
        sound.setsampwidth(2)
        sound.setframerate(44100)
        sound.writeframes(bytes(1764 * frames * 4))
    return {
        "media": [
            {"type": "video", "path": f"clip{index}.mp4", "fps": 25.0},
            {"type": "audio", "path": f"sound{index}.wav", "sample_rate": 44100},
        ]
    }


def _offline_epoch(root: Path, model_root: Path, algorithm: str, frames: int, monkeypatch):
    """Read V2 files and run the production trainer, optimizer and checkpoint publisher."""
    from flow_factory.trainers.loader import load_trainer

    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    target = _candidate(root, frames, 0)
    if algorithm == "sft":
        supervision = {"type": "demonstration", "target": target}
    else:
        supervision = {
            "type": "preference",
            "chosen": target,
            "rejected": _candidate(root, frames, 1),
        }
    record = {
        "schema_version": 2,
        "input": {"prompt": "雨", "media": []},
        "supervision": supervision,
    }
    (root / "train.jsonl").write_text(json.dumps(record) + "\n")
    path = Path(__file__).resolve().parents[3] / "examples" / algorithm / "lora/magi2/default.yaml"
    config = yaml.safe_load(path.read_text())
    config.update(
        config_file=None, num_processes=1, num_machines=1, mixed_precision="no", parallelism={}
    )
    config["data"].update(cache_dir=str(root / "cache"), dataloader_num_workers=0)
    config["data"]["datasets"][0].update(dataset_dir=str(root))
    config["model"].update(model_name_or_path=str(model_root), lora_rank=2, lora_alpha=4)
    config["train"].update(resolution=[16, 16], num_frames=frames, num_inference_steps=3)
    config["log"].update(save_dir=str(root / "run"))
    trainer = load_trainer(Arguments.from_dict(config))
    try:
        params = trainer.adapter.get_trainable_parameters()
        initial = [param.detach().clone() for param in params]
        trainer.start()
        assert trainer.step == 1
        changes = [(p - a).abs().max().item() for p, a in zip(params, initial, strict=True)]
        assert all(np.isfinite(changes)) and max(changes) > 0
        assert len(list((root / "run").rglob("adapter_model.safetensors"))) == 1
    finally:
        trainer.cleanup(wait=True)


@pytest.mark.parametrize("algorithm", ["sft", "offline_dpo"])
def test_offline_optimizer_step(root, algorithm, monkeypatch):
    _offline_epoch(root, root, algorithm, 6, monkeypatch)


@pytest.mark.parametrize(
    "name,layout",
    [("sft", "default"), ("offline_dpo", "default"), ("grpo", "default"), ("sft", "tp_sp_cp_ep")],
)
def test_magi2_examples(monkeypatch, name, layout):
    from types import SimpleNamespace

    monkeypatch.setenv("WORLD_SIZE", "16")
    path = Path(__file__).resolve().parents[3] / "examples" / name / f"lora/magi2/{layout}.yaml"
    args = Arguments.load_from_yaml(str(path))
    adapter = object.__new__(Magi2Adapter)
    adapter.config = args
    adapter.model_args = args.model_args
    adapter.training_args = args.training_args
    adapter.eval_args = args.eval_args
    combo = layout == "tp_sp_cp_ep"
    adapter.accelerator = SimpleNamespace(
        distributed_type="FSDP" if combo else "MULTI_GPU",
        state=SimpleNamespace(fsdp_plugin=SimpleNamespace(fsdp_version=2)),
    )
    adapter._validate_plan()
    assert args.parallelism_args.ep_size == 16
    assert args.parallelism_args.resolve_topology(16).data_parallel_size == (4 if combo else 16)
    assert args.parallelism_args.ep_backend == "torch"


def test_native_checkpoint_headers():
    if not (root := os.getenv("MAGI2_CKPT_ROOT")):
        pytest.skip("set MAGI2_CKPT_ROOT to check the released DiT headers")
    for size in (1, 8):
        ep = ExpertParallel()
        ep.size = size
        model = load_transformer(Path(root) / "base", ep, metadata_only=True)
        tensors = list(model.parameters()) + list(model.buffers())
        assert len(tensors) == (856 if size == 1 else 856 + 72 * 15)
        assert all(t.is_meta for t in tensors)
        if size == 1:
            assert sum(p.numel() for p in model.parameters()) == 482259313024


@pytest.mark.skipif(
    os.getenv("MAGI2_RUN_LARGE_EP") != "1", reason="opt-in 482B CPU/Gloo comparison"
)
def test_released_magi2_ep_matches_unsharded_lora(tmp_path):
    base = Path(os.environ["MAGI2_CKPT_ROOT"]) / "base"
    torch.multiprocessing.spawn(
        _ep_model_worker, args=((tmp_path / "gloo").as_uri(), base), nprocs=2
    )


def test_grpo_optimizer_steps(root):
    from flow_factory.models.model_bundle import ModelBundle
    from flow_factory.trainers.execution import TrainingProgress
    from flow_factory.trainers.rl.grpo import GRPOTrainer
    from flow_factory.utils.group_coordinator import GroupCoordinator

    config = arguments(root, trainer="grpo")
    trainer = object.__new__(GRPOTrainer)
    trainer.config = config
    trainer.training_args = config.training_args
    trainer.log_args = config.log_args
    trainer.accelerator = Accelerator(cpu=True)
    trainer.adapter = adapter = Magi2Adapter(config, trainer.accelerator)
    trainer.model_bundle = ModelBundle({"transformer": adapter.transformer})
    trainer.group_coordinator = GroupCoordinator(
        trainer.accelerator, sampler_type="group_distributed"
    )
    trainer.epoch = 0
    trainer.progress = TrainingProgress()
    trainer.autocast = trainer.accelerator.autocast
    params = adapter.get_trainable_parameters()
    trainer.optimizer = torch.optim.SGD(params, lr=0.01)
    steps = []

    def step(metrics):
        assert all(torch.isfinite(x).all() for values in metrics.values() for x in values)
        steps.append(max(p.grad.abs().max().item() for p in params))
        trainer.optimizer.step()
        trainer.optimizer.zero_grad()
        return defaultdict(list)

    trainer._apply_optimizer_step = step
    adapter.rollout()
    samples = adapter.inference(
        prompt=["rain"],
        height=16,
        width=16,
        num_frames=6,
        frame_rate=25.0,
        num_inference_steps=3,
        compute_log_prob=True,
        generator=torch.Generator().manual_seed(4),
    )
    samples[0].extra_kwargs["advantage"] = torch.tensor(0.9)
    trainer.optimize(samples)
    assert len(steps) == 2 and min(steps) > 0


@pytest.mark.skipif(os.getenv("MAGI2_RUN_CPU_STEP") != "1", reason="opt-in 482B CPU LoRA step")
def test_released_magi2_cpu_step(tmp_path, monkeypatch):
    """Exercise the released components on a minimal clip. Only the ear VAE attention uses SDPA."""
    import sys
    from importlib.machinery import ModuleSpec
    from types import ModuleType

    def attention(q, k, v):
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    flash = ModuleType("flash_attn")
    flash.__spec__ = ModuleSpec("flash_attn", None)
    flash.flash_attn_func = attention
    with monkeypatch.context() as patches:
        patches.setitem(sys.modules, "flash_attn", flash)
        from inference.model import ear_vae
    monkeypatch.setattr(ear_vae, "flash_attn_func", attention)
    _offline_epoch(tmp_path, Path(os.environ["MAGI2_CKPT_ROOT"]), "sft", 2, monkeypatch)


def _full_worker(rank, rendezvous, base, ddp):
    from torch import distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from flow_factory.models.magi2.moe import MultiHeadExperts

    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard_cp",))

        def build(ep):
            model = load_transformer(base, ep)
            return next(m for m in model.modules() if isinstance(m, MultiHeadExperts))

        expected = build(ExpertParallel()).float()
        actual = build(ExpertParallel(2))
        actual.checkpoint_experts = True
        for shard in actual.shards:
            if ddp:
                shard.make_local_trainable(2)
            else:
                shard.make_trainable(mesh, sequence_degree=1)
        if ddp:
            from flow_factory.models.model_bundle import ModelBundle

            bundle = torch.nn.parallel.DistributedDataParallel(ModelBundle({"moe": actual.float()}))
        else:
            assert actual.shards[0].W_down.to_local().dtype == torch.float32
            actual.float()
        torch.manual_seed(17 + rank)
        rows = torch.randn(9 + rank, expected.config.split_merge_intermediate_size)
        baseline = expected(rows)
        # Exercise nested recomputation as in an FSDP2-wrapped transformer block.
        result = (
            bundle("moe", rows)
            if ddp
            else torch.utils.checkpoint.checkpoint(actual, rows, use_reentrant=False)
        )
        torch.testing.assert_close(result, baseline)
        baseline.square().mean().backward()
        result.square().mean().backward()
        for p in expected.parameters():
            dist.all_reduce(p.grad)
            p.grad.div_(2)
        if not ddp:
            dist.all_reduce(actual.router.weight.grad)
            actual.router.weight.grad.div_(2)
        torch.testing.assert_close(actual.router.weight.grad, expected.router.weight.grad)

        def compare(attr):
            for name in ("W_gate_up", "W_down"):
                parts = [getattr(shard, name) for shard in actual.shards]
                full = getattr(expected, name)
                if attr == "grad":
                    parts = [p.grad for p in parts]
                    full = full.grad
                if ddp:
                    local_heads = torch.stack(parts)
                    peers = [torch.empty_like(local_heads) for _ in range(2)]
                    dist.all_gather(peers, local_heads)
                    gathered = torch.cat(peers, dim=1).flatten(0, 1)
                else:
                    gathered = torch.cat([p.full_tensor() for p in parts])
                assert full.abs().max() > 0
                torch.testing.assert_close(gathered, full, rtol=3e-5, atol=2e-7)

        compare("grad")
        norm = torch.nn.utils.clip_grad_norm_(expected.parameters(), 1e-4)
        local = [p for shard in actual.shards for p in shard.parameters()]
        from torch.distributed.tensor import DTensor, Replicate

        router = actual.router.weight
        if ddp:
            from types import SimpleNamespace

            from flow_factory.trainers.common.gradient_clipping import clip_grad_norm_

            runtime = SimpleNamespace(
                distributed_type="MULTI_GPU", device=rows.device, unscale_gradients=lambda: None
            )
            observed = clip_grad_norm_(runtime, bundle, bundle.parameters(), 1e-4)
            replicated = router
            torch.testing.assert_close(observed, norm)
            torch.testing.assert_close(router.grad, expected.router.weight.grad)
        else:
            replicated = torch.nn.Parameter(
                DTensor.from_local(router.detach(), mesh, [Replicate()])
            )
            replicated.grad = DTensor.from_local(router.grad, mesh, [Replicate()])
            observed = torch.nn.utils.clip_grad_norm_([*local, replicated], 1e-4)
            torch.testing.assert_close(observed.full_tensor(), norm)
        compare("grad")
        torch.optim.AdamW(expected.parameters(), lr=1e-4).step()
        torch.optim.AdamW([*local, replicated], lr=1e-4).step()
        compare("value")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("ddp", [False, True], ids=["dtensor", "ddp"])
def test_full_expert_gradients_clipping_and_update(root, ddp):
    torch.multiprocessing.spawn(
        _full_worker, args=((root / "gloo").as_uri(), root / "base", ddp), nprocs=2
    )


def test_native_slice_materialization_matches_dense_checkpoint(root):
    from flow_factory.loading.checkpoint_slices import checkpoint_reader

    dense = load_transformer(root / "base", ExpertParallel())
    lazy = load_transformer(root / "base", ExpertParallel(), checkpoint_backed=True)
    for (name, weight), (key, placeholder) in zip(
        dense.named_parameters(), lazy.named_parameters(), strict=True
    ):
        reader = checkpoint_reader(placeholder)
        assert reader.key == key == name
        assert placeholder.shape == weight.shape
        block = reader.read([0] * weight.ndim, weight.shape)
        torch.testing.assert_close(block, weight, rtol=0, atol=0)
    torch.testing.assert_close(
        dict(lazy.named_buffers()), dict(dense.named_buffers()), rtol=0, atol=0
    )
    ep = ExpertParallel()
    ep.size = 2
    with pytest.raises(ValueError, match="ep_size=1"):
        load_transformer(root / "base", ep, checkpoint_backed=True)


def test_full_magi2_example(monkeypatch):
    """Admit the EP64 configuration with sharded training-state checkpoints."""
    from types import SimpleNamespace

    monkeypatch.setenv("WORLD_SIZE", "64")
    root = Path(__file__).resolve().parents[3]
    args = Arguments.load_from_yaml(str(root / "examples/sft/full/magi2/default.yaml"))
    adapter = object.__new__(Magi2Adapter)
    adapter.config = args
    adapter.model_args = args.model_args
    adapter.training_args = args.training_args
    adapter.eval_args = args.eval_args
    fsdp = yaml.safe_load((root / args.config_file).read_text())["fsdp_config"]
    plugin = SimpleNamespace(
        fsdp_version=fsdp["fsdp_version"],
        cpu_ram_efficient_loading=fsdp["fsdp_cpu_ram_efficient_loading"],
        state_dict_type=SimpleNamespace(name=fsdp["fsdp_state_dict_type"]),
    )
    adapter.accelerator = SimpleNamespace(
        distributed_type="FSDP", num_processes=64, state=SimpleNamespace(fsdp_plugin=plugin)
    )
    adapter._validate_plan()
    assert args.model_args.finetune_type == "full"
    assert args.parallelism_args.resolve_topology(64).data_parallel_size == 4
    assert args.parallelism_args.ep_size == 64
    assert args.parallelism_args.ep_backend == "deep_ep_internode"
    with pytest.raises(ValueError, match="save_model_only=false"):
        adapter._save_full_model(None, "unused")


@pytest.mark.parametrize("backend", ["MULTI_GPU", "FSDP", "DEEPSPEED"])
def test_full_local_expert_plan_guards(monkeypatch, backend):
    """Reject unsafe local expert layouts before reading the native checkpoint."""
    from types import SimpleNamespace

    monkeypatch.setenv("WORLD_SIZE", "64")
    root = Path(__file__).resolve().parents[3]
    args = Arguments.load_from_yaml(str(root / "examples/sft/full/magi2/default.yaml"))
    plan = args.parallelism_args
    plan.tp_size, plan.cp_size, plan.dp_shard_size, plan.sequence_parallel = 1, 1, 64, False
    args.log_args.save_freq = 0
    adapter = object.__new__(Magi2Adapter)
    adapter.config = args
    adapter.model_args = args.model_args
    adapter.training_args = args.training_args
    adapter.eval_args = args.eval_args
    plugin = SimpleNamespace(
        fsdp_version=1,
        use_orig_params=True,
        cpu_ram_efficient_loading=False,
        ignored_modules=None,
        sharding_strategy=SimpleNamespace(name="FULL_SHARD"),
    )
    state = SimpleNamespace(
        fsdp_plugin=plugin if backend == "FSDP" else None,
        deepspeed_plugin=SimpleNamespace(zero_stage=2) if backend == "DEEPSPEED" else None,
    )
    adapter.accelerator = SimpleNamespace(distributed_type=backend, num_processes=64, state=state)
    adapter._validate_plan()
    args.log_args.save_freq = 1
    with pytest.raises(ValueError, match="checkpoints with trainable experts require FSDP2"):
        adapter._validate_plan()
    args.log_args.save_freq = 0
    args.model_args.resume_type = "state"
    with pytest.raises(ValueError, match="checkpoints with trainable experts require FSDP2"):
        adapter._validate_plan()
    args.model_args.resume_type = None
    plan.ep_size = 8
    with pytest.raises(ValueError, match="world-wide EP"):
        adapter._validate_plan()
    plan.ep_size = 64
    if backend == "DEEPSPEED":
        for option in ("contiguous_gradients", "reduce_scatter"):
            state.deepspeed_plugin.deepspeed_config = {"zero_optimization": {option: False}}
            with pytest.raises(ValueError, match="reduce_scatter and contiguous_gradients"):
                adapter._validate_plan()
        state.deepspeed_plugin.zero_stage = 3
        with pytest.raises(ValueError, match="ZeRO stage 1 or 2"):
            adapter._validate_plan()
    if backend == "FSDP":
        plugin.sharding_strategy.name = "HYBRID_SHARD"
        with pytest.raises(ValueError, match="FULL_SHARD or SHARD_GRAD_OP"):
            adapter._validate_plan()
        plugin.sharding_strategy.name = "SHARD_GRAD_OP"
        adapter._validate_plan()
        plugin.use_orig_params = False
        with pytest.raises(ValueError, match="use_orig_params=true"):
            adapter._validate_plan()


def _full_mesh_worker(rank, rendezvous):
    from torch import distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from flow_factory.models.magi2.moe import MultiHeadExperts
    from tests.distributed.magi2_fixture import tiny_config

    dist.init_process_group("gloo", init_method=rendezvous, world_size=8, rank=rank)
    try:
        mesh = init_device_mesh("cpu", (4, 2), mesh_dim_names=("dp_shard_cp", "tp"))
        cfg = tiny_config().moe_config.model_copy(update={"num_experts": 8})
        ep = ExpertParallel(8)
        torch.manual_seed(92)
        dense = MultiHeadExperts(cfg, ExpertParallel()).float()
        with torch.no_grad():
            for weight in (dense.W_gate_up, dense.W_down):
                weight.copy_(torch.randn_like(weight).bfloat16() * 0.1)
        torch.manual_seed(112 + rank // 4)
        rows = torch.randn(24, cfg.split_merge_intermediate_size)
        expected = dense(rows)
        expected.square().mean().backward()
        for p in dense.parameters():
            dist.all_reduce(p.grad)
            p.grad.div_(8)
        # DP2 x CP2 x TP2. The replicated output objective receives the
        # complete gradient for each CP slice, then the trainer multiplies by CP.
        for sequence_degree in (1, 2):
            local = MultiHeadExperts(cfg, ep)
            local.router.load_state_dict(dense.router.state_dict())
            for head, shard in enumerate(local.shards):
                for name in ("W_gate_up", "W_down"):
                    start = head * cfg.num_experts + rank
                    weight = getattr(dense, name).detach()
                    getattr(shard, name).copy_(weight[start : start + 1])
                shard.make_trainable(mesh, sequence_degree=sequence_degree)

            def chunk(t):
                return t.chunk(2)[rank // 2 % 2].chunk(sequence_degree)[rank % sequence_degree]

            actual = local(chunk(rows))
            torch.testing.assert_close(actual, chunk(expected))
            (2 * actual.square().sum() / expected.numel()).backward()
            for name in ("W_gate_up", "W_down"):
                gathered = torch.cat([getattr(s, name).grad.full_tensor() for s in local.shards])
                oracle = getattr(dense, name).grad
                assert oracle.abs().max() > 0
                torch.testing.assert_close(gathered, oracle, rtol=1e-4, atol=2e-6)
    finally:
        dist.destroy_process_group()


def test_expert_scale_with_replicated_and_sequence_sharded_tp(tmp_path):
    """Compare expert gradients to a two-sample dense batch across CP and TP."""
    torch.multiprocessing.spawn(_full_mesh_worker, args=((tmp_path / "mesh").as_uri(),), nprocs=8)


@pytest.mark.parametrize(("steps", "expected"), [(None, 2), (4, 4)])
def test_tdm_training_probe_accumulates_a_complete_trajectory(
    tmp_path, monkeypatch, steps, expected
):
    from tests.gpu.test_magi2_training import _config, _parser

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    args = ["tdm", "--layout", "combo", "--transport", "torch", "--output", str(tmp_path)]
    if steps is not None:
        args.extend(["--denoising-steps", str(steps)])
    config = _config(tmp_path, _parser().parse_args(args), world=8)
    assert config.training_args.num_inference_steps == expected
    assert config.training_args.gradient_accumulation_steps == expected


@pytest.mark.parametrize("algorithm", ["offline_dpo", "tdm"])
def test_full_probe_offloads_all_role_moments_and_reference(tmp_path, monkeypatch, algorithm):
    from tests.gpu.test_magi2_training import _config, _parser

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    args = [algorithm, "--full", "--offload-state", "--output", str(tmp_path)]
    config = _config(tmp_path, _parser().parse_args(args), world=8)
    assert config.training_args.ref_param_device == "cpu"
    assert len(config.optimizer_args) == (2 if algorithm == "tdm" else 1)
    assert all(entry.offload_state and entry.foreach is False for entry in config.optimizer_args)


def test_native_probe_separates_shared_state_from_local_cache(tmp_path, monkeypatch):
    from tests.gpu.test_magi2_training import _config, _parser

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("MAGI2_CKPT_ROOT", str(tmp_path / "base"))
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    local = tmp_path / "local"
    shared = tmp_path / "shared"
    args = [
        "sft",
        "--native",
        "--node-local",
        "--dataset-dir",
        str(tmp_path),
        "--output",
        str(local),
        "--save-state",
        "--checkpoint-dir",
        str(shared),
    ]
    config = _config(local, _parser().parse_args(args), world=8)
    assert Path(config.log_args.save_dir) == shared
    assert config.log_args.save_freq == 1 and not config.log_args.save_model_only
    assert Path(config.data_args.cache_dir) == local / "cache"
