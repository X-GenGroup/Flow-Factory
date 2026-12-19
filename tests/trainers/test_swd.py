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

"""Unit, config, three-mode objective, and offline multi-role scheduler tests for SwDTrainer."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from flow_factory.hparams import Arguments, BackboneTapConfig, SwDTrainingArguments
from flow_factory.trainers.distillation.offline_multirole import (
    OfflineMultiRoleScheduler,
    OfflineMultiRoleState,
)
from flow_factory.trainers.distillation.swd import SwDTrainer
from flow_factory.trainers.registry import get_trainer_class


def test_swd_registry_and_all_example_configs_parse_and_validate():
    assert get_trainer_class("swd") is SwDTrainer
    examples_root = Path(__file__).resolve().parents[2] / "examples" / "swd"
    configs = sorted(examples_root.rglob("*.yaml"))
    assert len(configs) == 4
    for path in configs:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        args = Arguments.from_dict(raw)
        assert isinstance(args.training_args, SwDTrainingArguments)
        SwDTrainer.validate_training_arguments_contract(args.training_args)


def test_swd_three_loss_modes_dynamic_roles_and_ref_requirements(tmp_path):
    def _parse(train_overrides: dict) -> SwDTrainingArguments:
        raw = {
            "model": {"model_type": "sd3-5", "model_name_or_path": "/tmp/stub"},
            "data": {
                "datasets": [
                    {"name": "demo", "dataset_dir": "dataset/sft_sd3_5", "train": {"weight": 1}}
                ]
            },
            "train": {"trainer_type": "swd", **train_overrides},
            "log": {"save_dir": str(tmp_path)},
        }
        return Arguments.from_dict(raw).training_args

    # Mode 1: Pure L_MMD with frozen teacher -> single-role generator, zero fake/GAN overhead.
    pure_mmd = _parse(
        {
            "dmd_loss_weight": 0.0,
            "mmd_loss_weight": 1.0,
            "gan_loss_weight": 0.0,
            "mmd_feature_role": "real",
            "mmd_taps": [{"stream": "image", "depth": 0.5}],
        }
    )
    assert pure_mmd.uses_fake_role is False
    assert pure_mmd.uses_gan_head is False
    assert pure_mmd.required_trainable_roles == ("generator",)
    assert pure_mmd.requires_ref_model is True
    plan = pure_mmd.role_update_plan({"generator": 1})
    assert [(p.role_name, p.repeats) for p in plan.phases] == [("generator", 1)]

    # Mode 2: Single-scale offline DMD2 + GAN (no MMD).
    offline_dmd_gan = _parse(
        {
            "scale_schedule": [{"height": 512, "width": 512, "sigma_start": 1.0, "sigma_end": 0.0}],
            "dmd_loss_weight": 1.0,
            "mmd_loss_weight": 0.0,
            "gan_loss_weight": 0.1,
            "gan_taps": [{"stream": "image", "depth": 0.5}],
        }
    )
    assert offline_dmd_gan.resolved_scale_schedule.num_stages == 1
    assert offline_dmd_gan.uses_fake_role is True
    assert offline_dmd_gan.uses_gan_head is True
    assert offline_dmd_gan.required_trainable_roles == ("generator", "fake")
    assert offline_dmd_gan.requires_ref_model is True

    # Mode 3: Full progressive L_MMD + L_DMD + L_GAN with fake-backbone MMD.
    full_swd = _parse(
        {
            "dmd_loss_weight": 1.0,
            "mmd_loss_weight": 0.5,
            "gan_loss_weight": 0.1,
            "mmd_feature_role": "fake",
            "mmd_kernel": "rbf",
            "mmd_taps": [{"stream": "image", "depth": 0.5}],
            "gan_taps": [{"stream": "image", "depth": 0.5}],
        }
    )
    assert full_swd.uses_fake_role is True
    assert full_swd.uses_gan_head is True
    assert full_swd.requires_ref_model is True
    plan_multi = full_swd.role_update_plan({"generator": 1, "fake": 5})
    assert [(p.role_name, p.repeats) for p in plan_multi.phases] == [("fake", 5), ("generator", 1)]


def test_swd_args_fail_fast_on_illegal_configs(tmp_path):
    with pytest.raises(ValueError, match="at least one enabled objective"):
        SwDTrainingArguments(dmd_loss_weight=0.0, mmd_loss_weight=0.0, gan_loss_weight=0.0)
    with pytest.raises(ValueError, match="mmd_taps must be non-empty"):
        SwDTrainingArguments(mmd_loss_weight=1.0, mmd_taps=())
    with pytest.raises(ValueError, match="gan_taps must be non-empty"):
        SwDTrainingArguments(gan_loss_weight=0.1, gan_taps=())
    with pytest.raises(ValueError, match="gan_discriminator_weight must be > 0"):
        SwDTrainingArguments(
            gan_loss_weight=0.1,
            gan_discriminator_weight=0.0,
            gan_taps=(BackboneTapConfig(stream="image", depth=0.5),),
        )
    # Invalid tap stream caught pre-load.
    with pytest.raises(ValueError, match="unknown stream"):
        Arguments.from_dict(
            {
                "model": {"model_type": "sd3-5", "model_name_or_path": "/tmp/stub"},
                "data": {
                    "datasets": [
                        {"name": "demo", "dataset_dir": "dataset/sft_sd3_5", "train": {"weight": 1}}
                    ]
                },
                "train": {
                    "trainer_type": "swd",
                    "mmd_loss_weight": 1.0,
                    "mmd_taps": [{"stream": "audio", "depth": 0.5}],
                },
                "log": {"save_dir": str(tmp_path)},
            }
        )


def test_offline_multirole_scheduler_ttur_cadence_and_state_resume():
    events: list[tuple[str, tuple, tuple]] = []

    def fake_run_role_phase(trainer, role_name, work_items, loss_fn, *, frozen_roles=()):
        events.append((role_name, tuple(work_items), tuple(frozen_roles)))
        return True

    state = OfflineMultiRoleState()
    sched = OfflineMultiRoleScheduler(
        accumulation_steps=2,
        fake_update_frequency=3,
        uses_fake_role=True,
        state=state,
    )
    with (
        patch(
            "flow_factory.trainers.distillation.offline_multirole.run_role_phase",
            fake_run_role_phase,
        ),
        patch(
            "flow_factory.trainers.distillation.offline_multirole.log_distillation_metrics",
            lambda _t: None,
        ),
    ):
        # 6 microbatches = 3 GAS windows => 3 fake steps, then 1 generator step on window 3!
        for i in range(6):
            sched.push_microbatch(
                None,
                f"b{i}",
                generator_loss_fn=lambda x: x,
                fake_loss_fn=lambda x: x,
            )
        assert events == [
            ("fake", ("b0", "b1"), ()),
            ("fake", ("b2", "b3"), ()),
            ("fake", ("b4", "b5"), ()),
            ("generator", ("b4", "b5"), ("fake",)),
        ]
        assert state.fake_steps_since_generator == 0

        # Mid-TTUR checkpoint round-trip after 2 fake steps (4 microbatches).
        events.clear()
        for i in range(4):
            sched.push_microbatch(
                None, f"m{i}", generator_loss_fn=lambda x: x, fake_loss_fn=lambda x: x
            )
        assert state.fake_steps_since_generator == 2
        saved = state.state_dict()

        restored_state = OfflineMultiRoleState()
        restored_state.load_state_dict(saved)
        restored_sched = OfflineMultiRoleScheduler(
            accumulation_steps=2,
            fake_update_frequency=3,
            uses_fake_role=True,
            state=restored_state,
        )
        # Next GAS window completes the 3rd fake step and immediately triggers generator!
        restored_sched.push_microbatch(
            None, "m4", generator_loss_fn=lambda x: x, fake_loss_fn=lambda x: x
        )
        ran_fake, ran_gen = restored_sched.push_microbatch(
            None, "m5", generator_loss_fn=lambda x: x, fake_loss_fn=lambda x: x
        )
        assert (ran_fake, ran_gen) == (True, True)
        assert restored_state.fake_steps_since_generator == 0


def test_swd_first_principles_contracts_vjp_ema_optimizer_defaults_taps_and_validation(tmp_path):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import torch.nn as nn

    from flow_factory.hparams import MultiOptimizerArguments
    from flow_factory.models.backbone_features import (
        BackboneFeatureSurface,
        BlockStackSpec,
        CapturedTokens,
        StreamSpec,
        resolve_backbone_taps,
        select_output_tensor,
    )
    from flow_factory.models.multiscale import ScaleGeometry
    from flow_factory.samples import BaseSample, ComponentTimes, LatentState, StackedSampleBatch
    from flow_factory.trainers.distillation.swd import (
        _SwDWorkItem,
        infer_tap_channel_dim,
    )

    # 1. Strict SwD tap & schedule ingress validation.
    with pytest.raises(ValueError, match="must not set explicit sigma"):
        SwDTrainingArguments(
            mmd_loss_weight=1.0,
            mmd_taps=(BackboneTapConfig(stream="image", depth=0.5, sigma=0.3),),
        )
    with pytest.raises(ValueError, match="must use raw token capture"):
        SwDTrainingArguments(
            mmd_loss_weight=1.0,
            mmd_taps=(BackboneTapConfig(stream="image", depth=0.5, pool="mean"),),
        )
    with pytest.raises(ValueError, match="num_steps=1"):
        SwDTrainingArguments(
            scale_schedule=[
                {"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.0, "num_steps": 2}
            ]
        )
    with pytest.raises(ValueError, match="transition='re_noise_x0'"):
        SwDTrainingArguments(
            scale_schedule=[
                {
                    "height": 64,
                    "width": 64,
                    "sigma_start": 1.0,
                    "sigma_end": 0.0,
                    "transition": "corrected_noise",
                }
            ]
        )
    with pytest.raises(ValueError, match="terminal stage sigma_end == 0.0"):
        SwDTrainingArguments(
            scale_schedule=[{"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.1}]
        )
    with pytest.raises(ValueError, match="disagrees with scale_schedule"):
        SwDTrainingArguments(
            resolution=(128, 128),
            scale_schedule=[{"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.0}],
        )

    # 2. OfflineMultiRoleState rejects out-of-range cursor (> max_fake_steps) on resume & fires EMA only on gen step.
    bad_state = OfflineMultiRoleState(max_fake_steps=3)
    with pytest.raises(ValueError, match="must be <= fake_update_frequency"):
        bad_state.load_state_dict({"version": 1, "fake_steps_since_generator": 4})

    ema_calls = []
    st = OfflineMultiRoleState()
    sched = OfflineMultiRoleScheduler(
        accumulation_steps=1, fake_update_frequency=2, uses_fake_role=True, state=st
    )
    with (
        patch(
            "flow_factory.trainers.distillation.offline_multirole.run_role_phase",
            lambda *_a, **_kw: True,
        ),
        patch(
            "flow_factory.trainers.distillation.offline_multirole.log_distillation_metrics",
            lambda _t: None,
        ),
    ):
        sched.push_microbatch(
            None,
            "w0",
            generator_loss_fn=lambda x: x,
            fake_loss_fn=lambda x: x,
            on_generator_step=lambda: ema_calls.append("ema"),
        )
        assert ema_calls == []
        sched.push_microbatch(
            None,
            "w1",
            generator_loss_fn=lambda x: x,
            fake_loss_fn=lambda x: x,
            on_generator_step=lambda: ema_calls.append("ema"),
        )
        assert ema_calls == ["ema"]

    # 3. _optimizer_args_for_role resolves published fake.update_frequency=5 defaults when omitted.
    t_stub = object.__new__(SwDTrainer)
    t_stub.training_args = SwDTrainingArguments(dmd_loss_weight=1.0)
    t_stub.config = SimpleNamespace(optimizer_args=MultiOptimizerArguments())
    assert t_stub._optimizer_args_for_role("fake").update_frequency == 5
    assert t_stub._optimizer_args_for_role("generator").update_frequency == 1

    # 4. infer_tap_channel_dim distinguishes LTX-2-style audio vs video stream widths.
    class _DualStreamBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(64)
            self.audio_norm1 = nn.LayerNorm(24)

    dual_block = _DualStreamBlock()

    class _DualStreamAdapter:
        backbone_feature_surface = BackboneFeatureSurface(
            stacks={
                "blocks": BlockStackSpec(
                    resolve_blocks=lambda _a, _s: (dual_block,),
                    streams={
                        "video": StreamSpec(
                            spatial_rank=3,
                            select_raw=select_output_tensor(None),
                            build=lambda t, _c: CapturedTokens(t),
                        ),
                        "audio": StreamSpec(
                            spatial_rank=0,
                            select_raw=select_output_tensor(None),
                            build=lambda t, _c: CapturedTokens(t),
                            channel_dim_resolver=lambda _a, b: int(
                                b.audio_norm1.normalized_shape[-1]
                            ),
                        ),
                    },
                )
            },
            default_stack="blocks",
        )

        def has_component(self, _n):
            return False

    dual_adapter = _DualStreamAdapter()
    vid_taps = resolve_backbone_taps(dual_adapter, (BackboneTapConfig(stream="video", layer=0),))
    aud_taps = resolve_backbone_taps(dual_adapter, (BackboneTapConfig(stream="audio", layer=0),))
    assert infer_tap_channel_dim(dual_adapter, vid_taps) == 64
    assert infer_tap_channel_dim(dual_adapter, aud_taps) == 24

    # 5. Full-weight mmd_feature_role='real' input-VJP oracle: exact match & zero teacher leakage!
    torch.manual_seed(13)
    w_gen = nn.Parameter(torch.randn(4, 4))
    w_teacher = torch.randn(4, 4)  # frozen reference tensor

    class _FullWeightSwapBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = w_gen

        def forward(self, x):
            return x @ self.w

    block = _FullWeightSwapBlock()

    class _FullWeightStubAdapter:
        flow_velocity_direction = "noise"
        offline_training_forward_overrides = {}
        backbone_feature_surface = BackboneFeatureSurface(
            stacks={
                "blocks": BlockStackSpec(
                    resolve_blocks=lambda _a, _s: (block,),
                    streams={
                        "image": StreamSpec(
                            spatial_rank=2,
                            select_raw=select_output_tensor(None),
                            build=lambda t, _c: CapturedTokens(t),
                        )
                    },
                )
            },
            default_stack="blocks",
        )

        def get_component(self, _name):
            return block

        def has_component(self, _name):
            return True

        @contextmanager
        def use_ref_parameters(self):
            saved = block.w.detach().clone()
            with torch.no_grad():
                block.w.copy_(w_teacher)
            try:
                yield
            finally:
                with torch.no_grad():
                    block.w.copy_(saved)

        def forward_state(self, *, batch, state, times, **kw):
            del batch, times
            seen_guidance.append(kw.get("guidance_scale"))
            return SimpleNamespace(
                velocity=LatentState({"latent": block(state.components["latent"])})
            )

    seen_guidance = []
    fw_adapter = _FullWeightStubAdapter()
    fw_taps = resolve_backbone_taps(fw_adapter, (BackboneTapConfig(stream="image", layer=0),))
    swd_t = object.__new__(SwDTrainer)
    swd_t.adapter = fw_adapter
    swd_t.model_bundle = None
    swd_t.accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        mixed_precision="no",
        num_processes=1,
        parallelism_config=None,
        torch_device_mesh=None,
        state=SimpleNamespace(fsdp_plugin=None),
    )
    swd_t.config = SimpleNamespace(parallelism_args=SimpleNamespace(sequence_parallel=False))
    swd_t.training_args = SwDTrainingArguments(
        dmd_loss_weight=0.0,
        mmd_loss_weight=1.0,
        gan_loss_weight=0.0,
        mmd_feature_role="real",
        mmd_kernel="linear",
        mmd_huber_c=None,
        mmd_taps=(BackboneTapConfig(stream="image", layer=0),),
        teacher_guidance_scale=4.5,
    )
    swd_t._resolved_mmd_taps = fw_taps

    x_in = torch.randn(2, 3, 4)
    x_real = torch.randn(2, 3, 4)
    sigma = torch.full((2,), 0.5)
    t_times = ComponentTimes(
        timestep={"latent": sigma * 1000.0},
        next_timestep={"latent": torch.zeros_like(sigma)},
        sigma={"latent": sigma},
        next_sigma={"latent": torch.zeros_like(sigma)},
    )
    sbatch = StackedSampleBatch([BaseSample(height=64, width=64) for _ in range(2)])
    noised_gen = LatentState({"latent": x_in @ w_gen})
    item = _SwDWorkItem(
        stage_geometry=ScaleGeometry(64, 64),
        stage_batch=sbatch,
        conditioned_anchor=None,
        student_input=LatentState({"latent": x_in}),
        student_times=t_times,
        probe_times=t_times,
        probe_noise=LatentState({"latent": torch.zeros_like(x_in)}),
        noised_real=LatentState({"latent": x_real}),
    )
    surrogate = swd_t._compute_real_role_mmd_vjp_surrogate(item, noised_gen)
    (grad_actual,) = torch.autograd.grad(surrogate, w_gen)

    # Independent oracle with frozen separate teacher weight w_teacher (no weight swap!).
    w_gen_oracle = w_gen.detach().clone().requires_grad_(True)
    feat_gen = (x_in @ w_gen_oracle) @ w_teacher
    feat_real = x_real @ w_teacher
    oracle_loss = (feat_gen.mean(dim=1) - feat_real.mean(dim=1)).pow(2).mean()
    (grad_oracle,) = torch.autograd.grad(oracle_loss, w_gen_oracle)
    torch.testing.assert_close(surrogate.detach(), oracle_loss.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(grad_actual, grad_oracle, atol=1e-6, rtol=1e-6)
    # Teacher weight never leaked into w_gen.grad during use_ref_parameters().
    assert w_gen.grad is None
    # Feature-tap MMD must disable CFG (guidance_scale=1.0) even when teacher_guidance_scale=4.5.
    assert seen_guidance == [1.0, 1.0]


def test_swd_sample_batch_routes_standard_evaluate_under_generator_variant(monkeypatch):
    """Standard evaluate() calls SwDTrainer.sample_batch() under the generator variant."""
    from contextlib import contextmanager
    from dataclasses import dataclass
    from types import SimpleNamespace
    from typing import Optional

    from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Adapter
    from flow_factory.samples import BaseSample, LatentState
    from flow_factory.trainers.abc import BaseTrainer

    @dataclass
    class _ImgSample(BaseSample):
        image: Optional[torch.Tensor] = None

    variants = []

    @contextmanager
    def _use_variant(name):
        variants.append(name)
        yield

    trainer = object.__new__(SwDTrainer)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer.training_args = SwDTrainingArguments(
        scale_schedule=(
            {"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 1},
            {"height": 128, "width": 128, "sigma_start": 0.5, "sigma_end": 0.0, "num_steps": 1},
        )
    )
    trainer.eval_args = SimpleNamespace(guidance_scale=1.0, seed=42)

    init_calls = []

    def _fake_base_sample_batch(self, batch, reward_buffer=None, **kwargs):
        init_calls.append(dict(kwargs))
        return [
            _ImgSample(
                prompt=p,
                height=kwargs["height"],
                width=kwargs["width"],
                all_latents=torch.zeros(1, 4, 8, 8),
            )
            for p in batch["prompt"]
        ]

    monkeypatch.setattr(BaseTrainer, "sample_batch", _fake_base_sample_batch)
    trainer.adapter = SimpleNamespace(
        use_component_variant=_use_variant,
        multiscale_surface=SD3_5Adapter.multiscale_surface,
        pipeline=SimpleNamespace(vae_scale_factor=8),
        decode_latents=lambda lat, output_type="pt": torch.full(
            (lat.shape[0], 3, 128, 128), 0.25, dtype=torch.float32
        ),
    )
    trainer.sample_progressive = lambda stacked, init_state, **_kw: LatentState(
        {"latent": torch.ones(len(stacked["prompt"]), 4, 16, 16)}
    )

    out = trainer.sample_batch({"prompt": ["x"]}, compute_log_prob=False, trajectory_indices=None)
    assert variants == ["generator"]
    assert init_calls[0]["initial_state_only"] is True
    assert init_calls[0]["height"] == 64
    assert out[0].height == 128 and out[0].width == 128 and out[0].all_latents is None
    assert tuple(out[0].image.shape) == (3, 128, 128)


def test_swd_sample_batch_assigns_canonical_video_field_and_clears_image(monkeypatch):
    """Video adapters (5D latents / T2VSample) write canonical (T, C, H, W) video and clear image."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from flow_factory.models.wan.wan2_t2v import Wan2_T2V_Adapter
    from flow_factory.samples import LatentState, T2VSample
    from flow_factory.trainers.abc import BaseTrainer

    variants = []

    @contextmanager
    def _use_variant(name):
        variants.append(name)
        yield

    trainer = object.__new__(SwDTrainer)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer.training_args = SwDTrainingArguments(
        frame_rate=16.0,
        scale_schedule=(
            {
                "height": 240,
                "width": 416,
                "num_frames": 9,
                "sigma_start": 1.0,
                "sigma_end": 0.5,
                "num_steps": 1,
            },
            {
                "height": 480,
                "width": 832,
                "num_frames": 9,
                "sigma_start": 0.5,
                "sigma_end": 0.0,
                "num_steps": 1,
            },
        ),
    )
    trainer.eval_args = SimpleNamespace(guidance_scale=1.0, seed=42)

    def _fake_base_sample_batch(self, batch, reward_buffer=None, **kwargs):
        return [
            T2VSample(
                prompt=p,
                height=kwargs["height"],
                width=kwargs["width"],
                video=torch.zeros(9, 3, 240, 416),
                all_latents=torch.zeros(1, 16, 3, 30, 52),
            )
            for p in batch["prompt"]
        ]

    monkeypatch.setattr(BaseTrainer, "sample_batch", _fake_base_sample_batch)
    trainer.adapter = SimpleNamespace(
        use_component_variant=_use_variant,
        multiscale_surface=Wan2_T2V_Adapter.multiscale_surface,
        pipeline=SimpleNamespace(vae_scale_factor_spatial=8, vae_scale_factor_temporal=4),
        decode_latents=lambda lat, output_type="pt": torch.full(
            (lat.shape[0], 9, 3, 480, 832), 0.6, dtype=torch.float32
        ),
    )
    trainer.sample_progressive = lambda stacked, init_state, **_kw: LatentState(
        {"latent": torch.ones(len(stacked["prompt"]), 16, 3, 60, 104)}
    )

    out = trainer.sample_batch({"prompt": ["rainy neon tokyo"]}, compute_log_prob=False)
    assert variants == ["generator"]
    assert len(out) == 1
    sample = out[0]
    assert sample.height == 480 and sample.width == 832 and sample.all_latents is None
    assert sample.image is None
    assert isinstance(sample.video, torch.Tensor)
    assert tuple(sample.video.shape) == (9, 3, 480, 832)
    assert float(sample.video.mean().item()) == pytest.approx(0.6)


def test_swd_input_vjp_surrogate_and_no_cfg_preprocess_guidance():
    """Verify _compute_input_vjp_surrogate exact parity, zero weight-grad leak, and no-CFG guidance."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from flow_factory.samples import LatentState

    # Explicit teacher_guidance_scale=1.0 + fake_guidance_scale=1.0 yields neutral 1.0 (no-CFG safe).
    args_nocfg = SwDTrainingArguments(
        teacher_guidance_scale=1.0,
        fake_guidance_scale=1.0,
        scale_schedule=(
            {"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 1},
            {"height": 128, "width": 128, "sigma_start": 0.5, "sigma_end": 0.0, "num_steps": 1},
        ),
    )
    assert args_nocfg.get_preprocess_guidance_scale() == 1.0

    # _compute_input_vjp_surrogate matches direct chain rule bit-for-bit without leaking into frozen weights.
    torch.manual_seed(19)
    gen_layer = torch.nn.Linear(6, 6, bias=False)
    frozen_layer = torch.nn.Linear(6, 6, bias=False)
    entered: list[str] = []

    @contextmanager
    def _weight_ctx():
        entered.append("enter")
        try:
            yield
        finally:
            entered.append("exit")

    trainer = object.__new__(SwDTrainer)
    trainer.model_bundle = None
    trainer.accelerator = SimpleNamespace()

    x = torch.randn(2, 6)
    # Direct oracle
    gen_oracle = torch.nn.Linear(6, 6, bias=False)
    gen_oracle.load_state_dict(gen_layer.state_dict())
    oracle_loss = (frozen_layer(gen_oracle(x)) ** 2).mean()
    oracle_loss.backward()
    expected_grad = gen_oracle.weight.grad.detach().clone()
    frozen_layer.zero_grad(set_to_none=True)

    # Surrogate path
    gen_out = gen_layer(x)
    surrogate = trainer._compute_input_vjp_surrogate(
        LatentState({"latent": gen_out}),
        weight_context=_weight_ctx,
        build_leaf_loss=lambda leaf: (frozen_layer(leaf.components["latent"]) ** 2).mean(),
    )
    surrogate.backward()
    assert entered == ["enter", "exit"]
    assert frozen_layer.weight.grad is None
    torch.testing.assert_close(surrogate.detach(), oracle_loss.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gen_layer.weight.grad, expected_grad, atol=1e-6, rtol=1e-6)


def test_swd_p0_fixes_conditioned_coords_cfg_ema_ttur_overflow_nested_nosync_and_config_guards(
    monkeypatch,
):
    """Cover P0-3, P0-5, P0-6, P0-7, P0-8, and P1 nested no_sync/empty-VJP guards."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from flow_factory.models.multiscale import ScaleGeometry, default_restore_conditioned_state
    from flow_factory.samples import BaseSample, LatentState, StackedSampleBatch
    from flow_factory.trainers.distillation import offline_multirole
    from flow_factory.trainers.distillation.offline_multirole import (
        OfflineMultiRoleScheduler,
        OfflineMultiRoleState,
    )

    # 1. P0-3: Unified restore helper preserves explicit latent_condition (7.5) over anchor (3.0)
    #    and falls back to anchor (3.0) when latent_condition is absent.
    clean_frame0 = torch.full((1, 2, 1, 4, 4), 3.0)
    explicit_frame0 = torch.full((1, 2, 1, 4, 4), 7.5)
    noisy_video = torch.randn(1, 2, 3, 4, 4)
    mask = torch.ones((1, 1, 3, 4, 4), dtype=torch.bool)
    mask[:, :, :1] = False
    anchor = LatentState(
        {"video": torch.cat([clean_frame0, torch.zeros(1, 2, 2, 4, 4)], dim=2)},
        active_masks={"video": mask},
    )
    batch_no_cond = StackedSampleBatch([BaseSample(height=64, width=64)])
    preserved_anchor = default_restore_conditioned_state(
        None,
        LatentState({"video": noisy_video}, active_masks={"video": mask}),
        batch_no_cond,
        ScaleGeometry(64, 64),
        anchor_state=anchor,
    )
    torch.testing.assert_close(
        preserved_anchor.components["video"][:, :, :1], clean_frame0, atol=0.0, rtol=0.0
    )
    batch_with_cond = StackedSampleBatch([BaseSample(height=64, width=64)])
    batch_with_cond["latent_condition"] = explicit_frame0
    preserved_explicit = default_restore_conditioned_state(
        None,
        LatentState({"video": noisy_video}, active_masks={"video": mask}),
        batch_with_cond,
        ScaleGeometry(64, 64),
        anchor_state=anchor,
    )
    torch.testing.assert_close(
        preserved_explicit.components["video"][:, :, :1], explicit_frame0, atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        preserved_explicit.components["video"][:, :, 1:], noisy_video[:, :, 1:], atol=0.0, rtol=0.0
    )

    # 2. P0-5: Pure real-role MMD ignores teacher_guidance_scale in preprocess_guidance_scale
    #    (returning 1.0 normally and 0.0 for Z-Image guidance_scale=0.0); rejects layer_norm=True;
    #    fake_guidance_scale > 1.0 fails fast with GAN or fake-role MMD on true-CFG adapters.
    args_pure_mmd = SwDTrainingArguments(
        dmd_loss_weight=0.0,
        mmd_loss_weight=1.0,
        gan_loss_weight=0.0,
        mmd_feature_role="real",
        mmd_taps=({"stream": "image", "depth": 0.5},),
        guidance_scale=4.5,
        scale_schedule=(
            {"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 1},
            {"height": 128, "width": 128, "sigma_start": 0.5, "sigma_end": 0.0, "num_steps": 1},
        ),
    )
    assert args_pure_mmd.get_preprocess_guidance_scale() == 1.0
    args_z_mmd = SwDTrainingArguments(
        dmd_loss_weight=0.0,
        mmd_loss_weight=1.0,
        gan_loss_weight=0.0,
        mmd_feature_role="real",
        mmd_taps=({"stream": "image", "depth": 0.5},),
        guidance_scale=0.0,
        scale_schedule=(
            {"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 1},
            {"height": 128, "width": 128, "sigma_start": 0.5, "sigma_end": 0.0, "num_steps": 1},
        ),
    )
    assert args_z_mmd.get_preprocess_guidance_scale() == 0.0
    with pytest.raises(ValueError, match="layer_norm=False"):
        SwDTrainingArguments(
            dmd_loss_weight=0.0,
            mmd_loss_weight=1.0,
            mmd_taps=({"stream": "image", "depth": 0.5, "layer_norm": True},),
        )

    with pytest.raises(ValueError, match="fake_guidance_scale > 1.0"):
        Arguments.from_dict(
            {
                "model": {"model_type": "sd3-5", "model_name_or_path": "/tmp/sd35"},
                "data": {
                    "datasets": [{"name": "d", "dataset_dir": "/tmp/ds", "train": {"weight": 1}}]
                },
                "train": {
                    "trainer_type": "swd",
                    "dmd_loss_weight": 0.0,
                    "mmd_loss_weight": 0.0,
                    "gan_loss_weight": 1.0,
                    "gan_taps": [{"stream": "image", "depth": 0.5}],
                    "fake_guidance_scale": 2.0,
                },
            }
        )

    z_trainer = object.__new__(SwDTrainer)
    z_trainer.adapter = SimpleNamespace(offline_training_forward_overrides={"guidance_scale": 0.0})
    assert z_trainer._single_pass_tap_kwargs() == {"guidance_scale": 0.0}

    # 3. P0-6: _step_generator_ema passes zero-based completed update index (self.step - 1).
    recorded_ema_steps: list[int] = []
    ema_trainer = object.__new__(SwDTrainer)
    ema_trainer.step = 1
    ema_trainer.adapter = SimpleNamespace(
        use_component_variant=lambda _name: contextmanager(lambda: (yield))(),
        ema_step=lambda *, step: recorded_ema_steps.append(step),
    )
    ema_trainer._step_generator_ema()
    ema_trainer.step = 2
    ema_trainer._step_generator_ema()
    assert recorded_ema_steps == [0, 1]

    # 4. P0-7: OfflineMultiRoleScheduler generator overflow enters generator-pending state,
    #    survives state_dict/load_state_dict roundtrip, skips extra fake steps, and rejects non-bool.
    calls: list[str] = []
    outcomes = iter([True, True, False, True])  # fake1=ok, fake2=ok, gen1=overflow, gen_retry=ok

    def _mock_run_role_phase(_trainer, role, _window, _loss_fn, **_kw):
        calls.append(role)
        return next(outcomes)

    monkeypatch.setattr(offline_multirole, "run_role_phase", _mock_run_role_phase)
    monkeypatch.setattr(offline_multirole, "log_distillation_metrics", lambda _t: None)
    sched = OfflineMultiRoleScheduler(
        accumulation_steps=1, fake_update_frequency=2, uses_fake_role=True
    )
    assert sched.push_microbatch(
        None, "w1", generator_loss_fn=lambda x: x, fake_loss_fn=lambda x: x
    ) == (True, False)
    assert sched.push_microbatch(
        None, "w2", generator_loss_fn=lambda x: x, fake_loss_fn=lambda x: x
    ) == (True, False)
    # Generator overflowed -> generator-pending count == max_fake_steps == 2 is valid & checkpointable!
    assert sched.state.fake_steps_since_generator == 2
    snap = sched.state.state_dict()
    reloaded = OfflineMultiRoleState(max_fake_steps=2)
    reloaded.load_state_dict(snap)
    assert reloaded.fake_steps_since_generator == 2
    # Next microbatch skips fake and retries generator directly!
    assert sched.push_microbatch(
        None, "w3", generator_loss_fn=lambda x: x, fake_loss_fn=lambda x: x
    ) == (False, True)
    assert calls == ["fake", "fake", "generator", "generator"]
    assert sched.state.fake_steps_since_generator == 0

    monkeypatch.setattr(offline_multirole, "run_role_phase", lambda *_a, **_kw: None)
    with pytest.raises(TypeError, match="must return bool"):
        sched.push_microbatch(None, "w4", generator_loss_fn=lambda x: x, fake_loss_fn=lambda x: x)

    # 5. P0-8 & P1: Reject stage-0 sigma_start!=1, mismatched height, non-unit gan_taps weight,
    #    honor upsample_mode override on default schedule, guard nested no_sync & empty VJP.
    with pytest.raises(ValueError, match="sigma_start == 1.0"):
        SwDTrainingArguments(
            scale_schedule=(
                {"height": 64, "width": 64, "sigma_start": 0.7, "sigma_end": 0.3, "num_steps": 1},
                {"height": 128, "width": 128, "sigma_start": 0.3, "sigma_end": 0.0, "num_steps": 1},
            )
        )
    with pytest.raises(ValueError, match="train.height=96"):
        SwDTrainingArguments(
            height=96,
            scale_schedule=(
                {"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 1},
                {"height": 128, "width": 128, "sigma_start": 0.5, "sigma_end": 0.0, "num_steps": 1},
            ),
        )
    with pytest.raises(ValueError, match="non-unit weight"):
        SwDTrainingArguments(
            dmd_loss_weight=0.0,
            gan_loss_weight=1.0,
            gan_taps=({"stream": "image", "depth": 0.5, "weight": 2.0},),
        )
    swd_override = SwDTrainingArguments(upsample_mode="bilinear")
    assert all(
        st.clean_upsample_mode == "bilinear" for st in swd_override.resolved_scale_schedule.stages
    )

    no_sync_entered: list[bool] = []

    @contextmanager
    def _track_no_sync(_mod):
        no_sync_entered.append(True)
        yield

    vjp_trainer = object.__new__(SwDTrainer)
    vjp_trainer.model_bundle = object()
    vjp_trainer.accelerator = SimpleNamespace(sync_gradients=False, no_sync=_track_no_sync)
    leaf_in = torch.randn(1, 4, requires_grad=True)
    vjp_trainer._compute_input_vjp_surrogate(
        LatentState({"latent": leaf_in}),
        weight_context=lambda: contextmanager(lambda: (yield))(),
        build_leaf_loss=lambda st: (st.components["latent"] ** 2).sum(),
    )
    assert no_sync_entered == []  # Did not nest no_sync inside outer sync_gradients=False!

    with pytest.raises(RuntimeError, match="None gradients"):
        vjp_trainer._compute_input_vjp_surrogate(
            LatentState({"latent": leaf_in}),
            weight_context=lambda: contextmanager(lambda: (yield))(),
            build_leaf_loss=lambda _st: torch.tensor(1.0, requires_grad=True),
        )
