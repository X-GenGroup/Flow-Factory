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

"""Verify ModelBundle auxiliary GAN heads across DDP, FSDP2 (sharded), ZeRO-2, and TPxCP."""

import json
import os
import subprocess
import sys
import traceback
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from accelerate import DistributedDataParallelKwargs
from accelerate.utils import (
    DeepSpeedPlugin,
    FullyShardedDataParallelPlugin,
    ParallelismConfig,
    ProjectConfiguration,
    set_seed,
)
from conftest import run_gloo_ranks
from test_model_preparation import runtime_observation
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from flow_factory.hparams import Arguments, BackboneTapConfig
from flow_factory.hparams.parallelism_args import ParallelismArguments
from flow_factory.loading import ModelLoadCoordinator
from flow_factory.models.backbone_features import resolve_backbone_taps
from flow_factory.models.loader import load_model
from flow_factory.models.model_bundle import AuxiliaryModuleSpec, composed_forward
from flow_factory.samples import BaseSample, ComponentTimes, LatentState, StackedSampleBatch
from flow_factory.trainers.abc import BaseTrainer
from flow_factory.trainers.common.backbone_taps import capture_backbone_features
from flow_factory.trainers.common.gan_head import (
    FeatureDiscriminatorHead,
    adversarial_discriminator_loss,
    adversarial_generator_loss,
    freeze_role_parameters,
)
from flow_factory.trainers.common.model_preparation import ModelPreparation
from flow_factory.trainers.common.runtime_identity import _optimizer_schema, _parameter_schema
from flow_factory.trainers.loader import Accelerator
from flow_factory.trainers.role_optimization import RolePhase, RoleUpdatePlan


def _full_param_snapshot(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for name, param in module.named_parameters():
        val = param.detach()
        if isinstance(val, DTensor):
            val = val.full_tensor()
        snap[name] = val.float().cpu().clone()
    return snap


def _full_grad_snapshot(named_params) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for name, param in named_params:
        if not param.requires_grad or param.grad is None:
            continue
        grad = param.grad
        if isinstance(grad, DTensor):
            grad = grad.full_tensor()
        snap[name] = grad.detach().float().cpu().clone()
    return snap


def _build_sd35_fixture(root: Path) -> None:
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("sd35_cp_fixture.py")), str(root), "medium"],
        check=True,
    )


def _make_accelerator(backend: str, tmp_dir: Path, *, tp_size: int = 1, cp_size: int = 1):
    project_cfg = ProjectConfiguration(project_dir=str(tmp_dir))
    if backend == "ddp":
        return Accelerator(
            mixed_precision="bf16",
            project_config=project_cfg,
            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        )
    if backend in ("fsdp2", "fsdp2_sharded", "fsdp2_tp_cp"):
        world = dist.get_world_size()
        dp_shard = world // (tp_size * cp_size)
        parallelism_config = (
            ParallelismConfig(
                dp_replicate_size=1,
                dp_shard_size=dp_shard,
                tp_size=tp_size,
                cp_size=cp_size,
            )
            if (tp_size > 1 or cp_size > 1)
            else None
        )
        fsdp_plugin = FullyShardedDataParallelPlugin(
            fsdp_version=2,
            reshard_after_forward=True,
            auto_wrap_policy="transformer_based_wrap",
            transformer_cls_names_to_wrap=["JointTransformerBlock"],
            state_dict_type="SHARDED_STATE_DICT",
            activation_checkpointing=False,
            cpu_ram_efficient_loading=False,
            mixed_precision_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
            ),
        )
        return Accelerator(
            mixed_precision="bf16",
            fsdp_plugin=fsdp_plugin,
            parallelism_config=parallelism_config,
            project_config=project_cfg,
        )
    if backend == "zero2":
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "bf16": {"enabled": True},
            "zero_optimization": {
                "stage": 2,
                "allgather_partitions": True,
                "allgather_bucket_size": 1e7,
                "reduce_scatter": True,
                "reduce_bucket_size": 1e7,
                "overlap_comm": False,
                "contiguous_gradients": True,
            },
            "gradient_clipping": 1.0,
        }
        return Accelerator(
            mixed_precision="bf16",
            deepspeed_plugin=DeepSpeedPlugin(hf_ds_config=ds_config),
            project_config=project_cfg,
        )
    raise ValueError(f"unsupported backend {backend!r}")


def _build_gan_harness(
    *,
    fixture_dir: Path,
    backend: str,
    tmp_dir: Path,
    rank: int,
    tp_size: int = 1,
    cp_size: int = 1,
    resume_state_dir: Path | None = None,
    init_lora_b: bool = False,
):
    accelerator = _make_accelerator(backend, tmp_dir, tp_size=tp_size, cp_size=cp_size)
    # Give every rank a deliberately different RNG seed before constructing the head so the
    # BackendLoadRuntime rank-0 broadcast invariant is actively exercised.
    torch.manual_seed(1000 + rank)
    par_args = ParallelismArguments(
        dp_shard_size=dist.get_world_size() // (tp_size * cp_size),
        tp_size=tp_size,
        cp_size=cp_size,
        sequence_parallel=tp_size > 1,
        target_materialization="sharded" if backend == "fsdp2_sharded" else "replicated",
    )
    args = Arguments.from_dict(
        {
            "mixed_precision": "bf16",
            "model": {
                "model_type": "sd3-5",
                "model_name_or_path": str(fixture_dir / "model"),
                "finetune_type": "lora",
                "target_modules": "default",
                "lora_rank": 4,
                "lora_alpha": 4,
            },
            "scheduler": {"dynamics_type": "ODE"},
            "train": {
                "trainer_type": "dmd2",
                "per_device_batch_size": 1,
                "gradient_accumulation_steps": 1,
            },
            "optimizers": [
                {
                    "name": "generator",
                    "type": "adamw",
                    "learning_rate": 1e-2,
                    "weight_decay": 0.0,
                },
                {
                    "name": "fake",
                    "type": "adamw",
                    "learning_rate": 1e-2,
                    "weight_decay": 0.0,
                },
            ],
            "parallelism": {
                "dp_shard_size": par_args.dp_shard_size,
                "tp_size": tp_size,
                "cp_size": cp_size,
                "sequence_parallel": tp_size > 1,
                "target_materialization": par_args.target_materialization,
            },
            "log": {"save_dir": str(tmp_dir)},
        }
    )
    adapter = load_model(args, accelerator)
    load_coordinator = ModelLoadCoordinator(adapter, accelerator)
    model_preparation = ModelPreparation(load_coordinator, par_args)

    trainer = object.__new__(BaseTrainer)
    trainer.adapter = adapter
    trainer.accelerator = accelerator
    trainer.load_coordinator = load_coordinator
    trainer.model_preparation = model_preparation
    trainer.config = args
    trainer.model_args = args.model_args
    trainer.log_args = args.log_args
    trainer.training_args = SimpleNamespace(
        trainer_type="aux_gan_probe",
        required_backbone_roles=("generator", "fake"),
        required_trainable_roles=("generator", "fake"),
        role_update_plan=lambda freqs: RoleUpdatePlan(
            (RolePhase("fake", freqs["fake"]), RolePhase("generator", freqs["generator"]))
        ),
    )

    hidden_dim = int(adapter.transformer.config.num_attention_heads) * int(
        adapter.transformer.config.attention_head_dim
    )
    disc_head = FeatureDiscriminatorHead(in_dim=hidden_dim, hidden_dim=32, num_layers=2)
    trainer._build_trainer_auxiliary_modules = lambda: {
        "discriminator": AuxiliaryModuleSpec(module=disc_head, role_name="fake")
    }

    trainer._declare_model_variants()
    trainer._init_auxiliary_modules()
    if init_lora_b:
        with torch.no_grad():
            for name, param in adapter.transformer.named_parameters():
                if param.requires_grad and "lora_B" in name:
                    param.fill_(0.05)
    attention_backend = None
    if cp_size > 1:
        from flow_factory.acceleration.attention_backend import AttentionBackendAccelerator

        attention_backend = AttentionBackendAccelerator(backend="native")
    model_preparation.parallelize(attention_backend)
    trainer.optimizer = trainer._init_optimizer()
    trainer._unprepared_optimizer_group_roles = tuple(
        group["role_name"] for group in trainer.optimizer.param_groups
    )
    prepared = model_preparation.prepare(trainer.optimizer)
    trainer.model_bundle = prepared[0]
    trainer.optimizer = prepared[1]
    BaseTrainer._init_prepared_role_optimization(trainer)
    BaseTrainer._validate_multirole_backend(trainer)
    BaseTrainer._validate_trainable_parameters_survived_prepare(trainer)
    model_preparation.install_routes()
    BaseTrainer._patch_deepspeed_autocast(accelerator)
    # Verify exact-resume runtime identity tracks both variant and auxiliary parameters.
    schema, pkeys = _parameter_schema(trainer)
    opt_schema = _optimizer_schema(trainer, pkeys)
    assert any("/__aux__/discriminator/" in entry["key"] for entry in schema)
    assert any(
        "/__aux__/discriminator/" in key
        for group in opt_schema["groups"]
        for key in group["parameters"]
    )
    if resume_state_dir is not None:
        accelerator.load_state(str(resume_state_dir))
    return trainer


def _make_step_inputs(adapter, device: torch.device, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    c = int(adapter.pipeline.transformer.config.in_channels)
    h = 8
    w = 8
    lat_real = torch.randn((1, c, h, w), generator=gen, dtype=torch.float32).to(device)
    lat_fake = torch.randn((1, c, h, w), generator=gen, dtype=torch.float32).to(device)
    joint_dim = int(adapter.pipeline.transformer.config.joint_attention_dim)
    pooled_dim = int(adapter.pipeline.transformer.config.pooled_projection_dim)
    prompt_embeds = torch.randn((1, 8, joint_dim), generator=gen, dtype=torch.float32).to(device)
    pooled = torch.randn((1, pooled_dim), generator=gen, dtype=torch.float32).to(device)
    sample = BaseSample(
        sampling_sample_id=seed,
        sampling_group_id=0,
        sampling_group_member_id=0,
        height=64,
        width=64,
    )
    batch = StackedSampleBatch([sample])
    batch["prompt_embeds"] = prompt_embeds
    batch["pooled_prompt_embeds"] = pooled
    sigma = torch.tensor([0.5], device=device, dtype=torch.float32)
    times = ComponentTimes(
        timestep={"latent": sigma * 1000.0},
        next_timestep={"latent": torch.zeros_like(sigma)},
        sigma={"latent": sigma},
        next_sigma={"latent": torch.zeros_like(sigma)},
    )
    return batch, LatentState({"latent": lat_real}), LatentState({"latent": lat_fake}), times


def _run_one_cycle(trainer, taps, seed: int, *, cp_size: int = 1) -> tuple[float, float]:
    device = trainer.accelerator.device
    batch, real_state, fake_noise, times = _make_step_inputs(trainer.adapter, device, seed)
    disc_proxy = trainer.get_auxiliary_module("discriminator")

    # 1. Fake + Discriminator phase (single composed_forward; updates fake backbone + head).
    with trainer.role_optimization.phase("fake"):
        with trainer.role_optimization.microbatch():
            with trainer.adapter.use_component_variant("fake"):

                def _fake_forward():
                    real_cap = capture_backbone_features(trainer, batch, real_state, times, taps)
                    fake_cap = capture_backbone_features(trainer, batch, fake_noise, times, taps)
                    real_logits = disc_proxy(real_cap.captured[taps[0].name], cp_size=cp_size)
                    fake_logits = disc_proxy(fake_cap.captured[taps[0].name], cp_size=cp_size)
                    return adversarial_discriminator_loss(real_logits, fake_logits)

                d_loss = composed_forward(trainer.model_bundle, _fake_forward)
            trainer._backward_full_output_loss(d_loss, role=True)
            assert trainer.role_optimization.finish_microbatch() is True

    # 2. Generator phase (student predicts latent, passed through frozen fake+discriminator).
    with trainer.role_optimization.phase("generator"):
        with trainer.role_optimization.microbatch():

            def _gen_forward():
                with trainer.adapter.use_component_variant("generator"):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        gen_out = trainer.adapter.forward_state(
                            batch=batch,
                            state=fake_noise,
                            times=times,
                            next_state=None,
                            compute_log_prob=False,
                            return_fields=("velocity",),
                            noise_level=0.0,
                            guidance_scale=1.0,
                        )
                pred_state = LatentState(
                    {
                        "latent": fake_noise.components["latent"]
                        - 0.5 * gen_out.velocity.components["latent"].float()
                    }
                )
                with trainer.adapter.use_component_variant("fake"):
                    with freeze_role_parameters(trainer, "fake"):
                        fake_cap = capture_backbone_features(
                            trainer, batch, pred_state, times, taps
                        )
                        fake_logits = disc_proxy(fake_cap.captured[taps[0].name], cp_size=cp_size)
                        return adversarial_generator_loss(fake_logits)

            with freeze_role_parameters(trainer, "fake"):
                g_loss = composed_forward(trainer.model_bundle, _gen_forward)
                trainer._backward_full_output_loss(g_loss, role=True)
            assert trainer.role_optimization.finish_microbatch() is True
    return float(d_loss.detach().cpu().item()), float(g_loss.detach().cpu().item())


def _probe_gradients(trainer, taps, *, cp_size: int) -> dict:
    """Capture unnormalized fake-backbone, discriminator-head, and generator gradients."""
    device = trainer.accelerator.device
    batch, real_state, fake_noise, times = _make_step_inputs(trainer.adapter, device, seed=777)
    disc_proxy = trainer.get_auxiliary_module("discriminator")

    # Fake + discriminator gradient probe
    trainer.model_bundle.zero_grad(set_to_none=True)
    with trainer.adapter.use_component_variant("fake"):

        def _fake_fwd():
            real_cap = capture_backbone_features(trainer, batch, real_state, times, taps)
            fake_cap = capture_backbone_features(trainer, batch, fake_noise, times, taps)
            real_logits = disc_proxy(real_cap.captured[taps[0].name], cp_size=cp_size)
            fake_logits = disc_proxy(fake_cap.captured[taps[0].name], cp_size=cp_size)
            return adversarial_discriminator_loss(real_logits, fake_logits)

        d_loss = composed_forward(trainer.model_bundle, _fake_fwd)
    trainer._backward_full_output_loss(d_loss)
    fake_backbone_grads = _full_grad_snapshot(
        (f"{r.component_name}.{r.parameter_name}", r.parameter)
        for r in trainer.adapter.component_variant_registry.parameter_records("fake")
    )
    disc_grads = _full_grad_snapshot(disc_proxy.inner.named_parameters())

    # Generator gradient probe (frozen fake + discriminator)
    trainer.model_bundle.zero_grad(set_to_none=True)

    def _gen_fwd():
        with trainer.adapter.use_component_variant("generator"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen_out = trainer.adapter.forward_state(
                    batch=batch,
                    state=fake_noise,
                    times=times,
                    next_state=None,
                    compute_log_prob=False,
                    return_fields=("velocity",),
                    noise_level=0.0,
                    guidance_scale=1.0,
                )
        pred_state = LatentState(
            {
                "latent": fake_noise.components["latent"]
                - 0.5 * gen_out.velocity.components["latent"].float()
            }
        )
        with trainer.adapter.use_component_variant("fake"):
            fake_cap = capture_backbone_features(trainer, batch, pred_state, times, taps)
            fake_logits = disc_proxy(fake_cap.captured[taps[0].name], cp_size=cp_size)
            return adversarial_generator_loss(fake_logits)

    with freeze_role_parameters(trainer, "fake"):
        g_loss = composed_forward(trainer.model_bundle, _gen_fwd)
        trainer._backward_full_output_loss(g_loss)
    gen_backbone_grads = _full_grad_snapshot(
        (f"{r.component_name}.{r.parameter_name}", r.parameter)
        for r in trainer.adapter.component_variant_registry.parameter_records("generator")
    )
    # Verify frozen fake/discriminator parameters received zero gradients.
    assert not _full_grad_snapshot(disc_proxy.inner.named_parameters())
    assert fake_backbone_grads and disc_grads and gen_backbone_grads
    return {
        "d_loss": float(d_loss.detach().float().cpu().item()),
        "g_loss": float(g_loss.detach().float().cpu().item()),
        "fake_backbone_grads": fake_backbone_grads,
        "disc_grads": disc_grads,
        "gen_backbone_grads": gen_backbone_grads,
    }


def _worker(rank, store_path, result_dir, options):
    result = {"rank": rank}
    try:
        world_size = options["world_size"]
        backend = options["backend"]
        tp_size = options.get("tp_size", 1)
        cp_size = options.get("cp_size", 1)
        mode = options["mode"]
        fixture_dir = Path(options["fixture_dir"])
        work_dir = Path(options["work_dir"])
        state_dir = work_dir / "state_ckpt"

        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(options.get("master_port", 29650))
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl",
            store=dist.FileStore(store_path, world_size),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=180),
        )
        set_seed(1234, device_specific=False)

        if mode == "parity_probe":
            trainer = _build_gan_harness(
                fixture_dir=fixture_dir,
                backend=backend,
                tmp_dir=work_dir / "parity",
                rank=rank,
                tp_size=tp_size,
                cp_size=cp_size,
                init_lora_b=True,
            )
            result["runtime"] = runtime_observation(trainer.accelerator)
            taps = resolve_backbone_taps(
                trainer.adapter, (BackboneTapConfig(stream="image", layer=0),)
            )
            payload = _probe_gradients(trainer, taps, cp_size=cp_size)
            torch.save(payload, work_dir / f"parity_rank_{rank}.pt")
            result["ok"] = True
        elif mode == "baseline":
            trainer = _build_gan_harness(
                fixture_dir=fixture_dir,
                backend=backend,
                tmp_dir=work_dir / "base",
                rank=rank,
                tp_size=tp_size,
                cp_size=cp_size,
            )
            result["runtime"] = runtime_observation(trainer.accelerator)
            taps = resolve_backbone_taps(
                trainer.adapter, (BackboneTapConfig(stream="image", layer=0),)
            )
            disc_inner = trainer.get_auxiliary_module("discriminator").inner
            init_disc = _full_param_snapshot(disc_inner)

            # Verify BackendLoadRuntime rank-0 broadcast synchronized initial head identically.
            all_init = [None] * world_size
            dist.all_gather_object(all_init, {k: v.tolist() for k, v in init_disc.items()})
            for peer in range(1, world_size):
                assert all_init[peer] == all_init[0], f"rank {peer} diverged from rank 0 at init"

            # Cycle 1 -> save full state + test save_model_only purity.
            d1, g1 = _run_one_cycle(
                trainer, taps, seed=101 + rank // (tp_size * cp_size), cp_size=cp_size
            )
            mid_disc = _full_param_snapshot(disc_inner)
            assert any(not torch.equal(init_disc[k], mid_disc[k]) for k in init_disc)

            trainer.accelerator.save_state(str(state_dir))

            export_dir = work_dir / "model_only_export"
            trainer.adapter.save_checkpoint(
                save_directory=str(export_dir),
                model_only=True,
                save_ema=False,
                include_training_roles=False,
            )
            trainer.accelerator.wait_for_everyone()
            if rank == 0:
                exported_files = list(export_dir.rglob("*.safetensors"))
                assert exported_files, "expected exported safetensors"
                from safetensors import safe_open

                for sf in exported_files:
                    with safe_open(str(sf), framework="pt") as handle:
                        aux_keys = [k for k in handle.keys() if "__aux__" in k]
                        assert not aux_keys, f"save_model_only leaked auxiliary keys: {aux_keys}"

            # Cycle 2 on baseline run.
            d2, g2 = _run_one_cycle(
                trainer, taps, seed=202 + rank // (tp_size * cp_size), cp_size=cp_size
            )
            final_disc = _full_param_snapshot(disc_inner)
            torch.save(final_disc, work_dir / f"baseline_disc_rank_{rank}.pt")
            result["ok"] = True
            result["d_loss_1"] = d1
            result["g_loss_1"] = g1
            result["d_loss_2"] = d2
            result["g_loss_2"] = g2
        else:
            resumed = _build_gan_harness(
                fixture_dir=fixture_dir,
                backend=backend,
                tmp_dir=work_dir / "resumed",
                rank=rank,
                tp_size=tp_size,
                cp_size=cp_size,
                resume_state_dir=state_dir,
            )
            result["runtime"] = runtime_observation(resumed.accelerator)
            resumed_taps = resolve_backbone_taps(
                resumed.adapter, (BackboneTapConfig(stream="image", layer=0),)
            )
            res_d2, res_g2 = _run_one_cycle(
                resumed, resumed_taps, seed=202 + rank // (tp_size * cp_size), cp_size=cp_size
            )
            res_final_disc = _full_param_snapshot(
                resumed.get_auxiliary_module("discriminator").inner
            )
            base_final_disc = torch.load(
                work_dir / f"baseline_disc_rank_{rank}.pt", weights_only=True
            )
            for key in base_final_disc:
                torch.testing.assert_close(
                    res_final_disc[key], base_final_disc[key], atol=1e-5, rtol=1e-5
                )
            result["ok"] = True
            result["d_loss_2"] = res_d2
            result["g_loss_2"] = res_g2
        dist.barrier()
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()


def _grad_parity_stats(lhs: dict[str, torch.Tensor], rhs: dict[str, torch.Tensor]):
    assert set(lhs) == set(rhs), f"param sets differ: {set(lhs) ^ set(rhs)}"
    diff_sq = 0.0
    rhs_sq = 0.0
    lhs_sq = 0.0
    for key in sorted(rhs):
        diff = lhs[key] - rhs[key]
        diff_sq += float(diff.pow(2).sum().item())
        rhs_sq += float(rhs[key].pow(2).sum().item())
        lhs_sq += float(lhs[key].pow(2).sum().item())
    rel = (diff_sq**0.5) / max(rhs_sq**0.5, 1e-8)
    ratio = (lhs_sq**0.5) / max(rhs_sq**0.5, 1e-8)
    return rel, ratio


@pytest.mark.parametrize(
    "backend,world_size,tp_size,cp_size,port",
    [
        ("ddp", 2, 1, 1, 29611),
        ("fsdp2_sharded", 2, 1, 1, 29612),
        ("zero2", 2, 1, 1, 29613),
        ("fsdp2_tp_cp", 8, 2, 2, 29614),
    ],
)
def test_auxiliary_gan_head_backends_and_exact_resume(
    tmp_path, backend, world_size, tp_size, cp_size, port
):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"{backend} requires {world_size} CUDA GPUs")
    fixture_dir = tmp_path / "sd35_fixture"
    _build_sd35_fixture(fixture_dir)
    work_dir = tmp_path / backend
    work_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "world_size": world_size,
        "backend": backend,
        "tp_size": tp_size,
        "cp_size": cp_size,
        "fixture_dir": str(fixture_dir),
        "work_dir": str(work_dir),
    }
    base_records = run_gloo_ranks(
        _worker,
        work_dir / "baseline_ranks",
        world_size,
        {**common, "mode": "baseline", "master_port": port},
        timeout=300,
    )
    errors = [r["error"] for r in base_records if "error" in r]
    assert not errors, "\n\n".join(errors)

    resumed_records = run_gloo_ranks(
        _worker,
        work_dir / "resumed_ranks",
        world_size,
        {**common, "mode": "resumed", "master_port": port + 100},
        timeout=300,
    )
    errors = [r["error"] for r in resumed_records if "error" in r]
    assert not errors, "\n\n".join(errors)
    for base_rec, res_rec in zip(base_records, resumed_records):
        assert abs(base_rec["d_loss_2"] - res_rec["d_loss_2"]) < 1e-5
        assert abs(base_rec["g_loss_2"] - res_rec["g_loss_2"]) < 1e-5
    r0 = base_records[0]
    print(
        f"AUX_GAN [{backend}] world={world_size} tp={tp_size} cp={cp_size}: "
        f"cycle1=(d={r0['d_loss_1']:.6f}, g={r0['g_loss_1']:.6f}) "
        f"cycle2=(d={r0['d_loss_2']:.6f}, g={r0['g_loss_2']:.6f}) exact_resume=PASS"
    )


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="requires 8 CUDA GPUs")
def test_auxiliary_gan_head_tp_cp_gradient_parity(tmp_path):
    """Verify DP=2 vs FSDP2 TP=2xSPxCP=2xDP=2 parity for backbone AND discriminator head grads."""
    fixture_dir = tmp_path / "sd35_fixture"
    _build_sd35_fixture(fixture_dir)

    dp2_dir = tmp_path / "dp2"
    dp2_dir.mkdir(parents=True, exist_ok=True)
    dp2_records = run_gloo_ranks(
        _worker,
        dp2_dir / "ranks",
        2,
        {
            "world_size": 2,
            "backend": "fsdp2",
            "tp_size": 1,
            "cp_size": 1,
            "fixture_dir": str(fixture_dir),
            "work_dir": str(dp2_dir),
            "mode": "parity_probe",
            "master_port": 29621,
        },
        timeout=240,
    )
    assert all("error" not in r for r in dp2_records), dp2_records
    ctrl = torch.load(dp2_dir / "parity_rank_0.pt", weights_only=True)

    tp_cp_dir = tmp_path / "tp2_cp2_dp2"
    tp_cp_dir.mkdir(parents=True, exist_ok=True)
    tp_cp_records = run_gloo_ranks(
        _worker,
        tp_cp_dir / "ranks",
        8,
        {
            "world_size": 8,
            "backend": "fsdp2_tp_cp",
            "tp_size": 2,
            "cp_size": 2,
            "fixture_dir": str(fixture_dir),
            "work_dir": str(tp_cp_dir),
            "mode": "parity_probe",
            "master_port": 29622,
        },
        timeout=240,
    )
    assert all("error" not in r for r in tp_cp_records), tp_cp_records
    comp = torch.load(tp_cp_dir / "parity_rank_0.pt", weights_only=True)

    d_rel = abs(comp["d_loss"] - ctrl["d_loss"]) / max(abs(ctrl["d_loss"]), 1e-8)
    g_rel = abs(comp["g_loss"] - ctrl["g_loss"]) / max(abs(ctrl["g_loss"]), 1e-8)
    fake_rel, fake_ratio = _grad_parity_stats(
        comp["fake_backbone_grads"], ctrl["fake_backbone_grads"]
    )
    disc_rel, disc_ratio = _grad_parity_stats(comp["disc_grads"], ctrl["disc_grads"])
    gen_rel, gen_ratio = _grad_parity_stats(comp["gen_backbone_grads"], ctrl["gen_backbone_grads"])
    print(
        f"AUX_GAN_PARITY [DP2 vs TP2xSPxCP2xDP2]: "
        f"d_loss_rel={d_rel:.3e} g_loss_rel={g_rel:.3e} | "
        f"fake_backbone=(rel={fake_rel:.3e}, ratio={fake_ratio:.6f}) | "
        f"disc_head=(rel={disc_rel:.3e}, ratio={disc_ratio:.6f}) | "
        f"gen_backbone=(rel={gen_rel:.3e}, ratio={gen_ratio:.6f})"
    )
    assert d_rel < 5e-3 and g_rel < 5e-3
    assert fake_rel < 3e-2 and abs(fake_ratio - 1.0) < 3e-2
    assert disc_rel < 3e-2 and abs(disc_ratio - 1.0) < 3e-2
    assert gen_rel < 3e-2 and abs(gen_ratio - 1.0) < 3e-2
