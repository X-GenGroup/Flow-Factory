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

"""Regression coverage for model-agnostic iTDM objective, variants, schedules and recipes."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import torch
import yaml

from flow_factory.hparams import Arguments
from flow_factory.models.abc import BaseAdapter
from flow_factory.models.registry import list_registered_models
from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Adapter
from flow_factory.samples import (
    ComponentTimes,
    ComponentTrajectory,
    ImageConditionSample,
    LatentState,
    MultiModalStepOutput,
    NoisedState,
    StructuredTrajectory,
)
from flow_factory.trainers.common import context_parallel
from flow_factory.trainers.registry import get_trainer_class
from flow_factory.trainers.rl import itdm

RECIPES = Path(__file__).resolve().parents[2] / "examples/itdm/lora/sd3_5"


@pytest.mark.parametrize("reward", ["pickscore", "ocr", "geneval"])
def test_itdm_config(reward, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    config = Arguments.load_from_yaml(RECIPES / f"{reward}.yaml")
    args = config.training_args
    assert get_trainer_class(args.trainer_type) is itdm.ITDMTrainer
    assert args.global_std == (reward != "geneval")
    assert args.advantage_aggregation == "gdpo"
    assert (args.unique_sample_num_per_epoch, args.group_size) == (24, 24)
    assert args.gradient_step_per_epoch == 1
    assert args.num_batches_per_epoch == 9
    assert config.scheduler_args.solver == "dpmpp_2m"
    assert (args.num_train_timesteps, args.max_timestep_index) == (4, 8)
    assert (args.num_inference_steps, config.eval_args.num_inference_steps) == (10, 40)
    assert args.gradient_accumulation_steps == 36
    assert args.execution_contract == itdm.ITDMTrainer.execution_contract


@pytest.mark.parametrize("model_type", sorted(list_registered_models()))
@pytest.mark.parametrize("finetune_type", ["lora", "full"])
def test_itdm_admits_all_registered_models_and_finetune_modes(
    model_type, finetune_type, tmp_path, monkeypatch
):
    monkeypatch.setenv("WORLD_SIZE", "8")
    raw = yaml.safe_load((RECIPES / "pickscore.yaml").read_text(encoding="utf-8"))
    raw["log"]["save_dir"] = str(tmp_path)
    raw["model"]["model_type"] = model_type
    raw["model"]["finetune_type"] = finetune_type
    raw["model"]["target_modules"] = "default" if finetune_type == "lora" else "all"
    raw["scheduler"]["solver"] = "pipeline"
    raw["train"].pop("max_timestep_index", None)
    raw["train"]["num_inference_steps"] = 6
    raw["train"]["num_train_timesteps"] = 2

    config = Arguments.from_dict(raw)
    assert get_trainer_class(config.training_args.trainer_type) is itdm.ITDMTrainer
    assert config.model_args.model_type == model_type
    assert config.model_args.finetune_type == finetune_type
    assert config.training_args.max_timestep_index == 4
    assert config.training_args.requires_ref_model is True


@pytest.mark.parametrize("dynamics_type", ["ODE", "Flow-SDE", "CPS"])
def test_itdm_admits_ode_and_sde_dynamics_with_pipeline_solver(
    dynamics_type, tmp_path, monkeypatch
):
    monkeypatch.setenv("WORLD_SIZE", "8")
    raw = yaml.safe_load((RECIPES / "pickscore.yaml").read_text(encoding="utf-8"))
    raw["log"]["save_dir"] = str(tmp_path)
    raw["model"]["model_type"] = "flux1"
    raw["scheduler"]["solver"] = "pipeline"
    raw["scheduler"]["dynamics_type"] = dynamics_type
    if dynamics_type != "ODE":
        raw["scheduler"]["noise_level"] = 0.7
        raw["scheduler"]["num_sde_steps"] = 2

    config = Arguments.from_dict(raw)
    assert config.scheduler_args.dynamics_type == dynamics_type
    assert config.training_args.max_timestep_index == 8


@pytest.mark.parametrize(
    ("num_steps", "num_train", "expected_max_idx"),
    [(10, 4, 8), (6, 2, 4), (3, 2, 1), (1, 1, 0)],
)
def test_itdm_default_max_timestep_index_adapts_to_rollout_steps(
    num_steps, num_train, expected_max_idx, tmp_path, monkeypatch
):
    monkeypatch.setenv("WORLD_SIZE", "8")
    raw = yaml.safe_load((RECIPES / "pickscore.yaml").read_text(encoding="utf-8"))
    raw["log"]["save_dir"] = str(tmp_path)
    raw["scheduler"]["solver"] = "pipeline"
    raw["train"]["num_inference_steps"] = num_steps
    raw["train"]["num_train_timesteps"] = num_train
    raw["train"].pop("max_timestep_index", None)

    config = Arguments.from_dict(raw)
    assert config.training_args.max_timestep_index == expected_max_idx


def test_itdm_auto_accumulation_and_cp_admission(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    versions = {"torch": "2.11.0", "accelerate": "1.15.0", "diffusers": "0.42.1"}
    monkeypatch.setattr(context_parallel, "version", versions.__getitem__)
    raw = yaml.safe_load((RECIPES / "pickscore.yaml").read_text(encoding="utf-8"))
    raw["parallelism"] = {"tp_size": 2, "cp_size": 2, "sequence_parallel": True}
    raw["acceleration"] = {
        "shared": [{"name": "attention_backend", "params": {"backend": "native"}}]
    }
    raw["train"].update(
        per_device_batch_size=1,
        unique_sample_num_per_epoch=2,
        group_size=2,
        gradient_step_per_epoch=2,
    )
    assert raw["train"]["gradient_accumulation_steps"] == "auto"

    config = Arguments.from_dict(raw)
    context_parallel.validate_context_parallel_config(config, SD3_5Adapter, itdm.ITDMTrainer)

    assert config.data_parallel_world_size() == 2
    assert config.parallelism_args.sequence_parallel is True
    args = config.training_args
    assert args.num_batches_per_epoch == 2
    assert args.gradient_accumulation_steps == 4  # One local batch, four backward terms.


@pytest.mark.parametrize(
    "shape",
    [
        (4, 3, 2),  # 3D packed tokens (FLUX, LTX-2, MiniMax-H3)
        (4, 1, 1, 1),  # 4D image latents (SD3.5, Z-Image)
        (4, 2, 2, 2, 2),  # 5D video latents (Wan2.1/2.2)
    ],
)
def test_signed_velocity_revision_and_detach(shape):
    policy = torch.arange(1, 5, dtype=torch.float32).mul(0.1)
    policy = policy.reshape(4, *([1] * (len(shape) - 1))).expand(shape).clone().requires_grad_()
    residual = torch.ones_like(policy, requires_grad=True)
    loss = itdm.revised_velocity_loss(
        policy, residual, torch.zeros_like(policy), torch.tensor([-7.0, 0.0, 2.5, 7.0]), 5.0
    )
    weights = torch.tensor([-1.0, 0.0, 0.5, 1.0])
    torch.testing.assert_close(loss, weights.square().mean())
    loss.backward()
    per_sample_grad = policy.grad.flatten(1).sum(dim=1)
    torch.testing.assert_close(per_sample_grad, 2 * weights / 4)
    assert residual.grad is None


@pytest.mark.parametrize(
    "epoch,expected", [(0, ["fake"] * 2), (1, ["fake"] * 2 + ["generator"] * 2)]
)
@pytest.mark.parametrize("shuffle", [False, True])
def test_ttur_reuses_time_windows(monkeypatch, epoch, expected, shuffle):
    args = SimpleNamespace(
        per_device_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_timesteps=2,
        max_timestep_index=3,
        ttur=2,
        num_inner_epochs=1,
        seed=24,
        shuffle_samples=shuffle,
    )
    phases = [SimpleNamespace(role_name=r) for r in ("fake", "generator")]
    trainer = SimpleNamespace(
        training_args=args,
        epoch=epoch,
        adapter=SimpleNamespace(
            train=lambda: None, requires_preserved_replay_batch_composition=False
        ),
        _role_update_plan=lambda: SimpleNamespace(phases=phases),
        optimization_roles={p.role_name: SimpleNamespace(step=0) for p in phases},
        _loss=lambda *args: None,
    )
    trainer._order_samples_for_optimize = itdm.BaseTrainer._order_samples_for_optimize.__get__(
        trainer
    )
    orders = []
    calls = []

    def record_phase(_, role, work, loss):
        orders.append(list(loss.args[0]))
        calls.append((role, work))

    monkeypatch.setattr(itdm, "run_role_phase", record_phase)
    monkeypatch.setattr(itdm, "log_distillation_metrics", lambda _: None)
    itdm.ITDMTrainer.optimize(trainer, list(range(8)))
    assert sorted(orders[0]) == list(range(8))
    assert (orders[0] != list(range(8))) == shuffle
    assert all(order == orders[0] for order in orders)
    assert [role for role, _ in calls] == expected
    if epoch == 1:
        assert [w for _, w in calls[:2]] == [w for _, w in calls[2:]]


def _seeding_trainer(records, restored, *, storage_mode=None):
    """Build a real ITDMTrainer identity so ``super()`` resolves to the base method."""
    trainer = object.__new__(itdm.ITDMTrainer)
    trainer.restored_training_roles = restored
    registry_kwargs = {
        "base_variant": "generator",
        "parameter_records": records.__getitem__,
    }
    if storage_mode is not None:
        registry_kwargs["get_spec"] = lambda name: SimpleNamespace(storage_mode=storage_mode)
    trainer.adapter = SimpleNamespace(component_variant_registry=SimpleNamespace(**registry_kwargs))
    return trainer


def _records(**roles):
    return {
        role: [
            SimpleNamespace(component_name=comp, parameter_name=name, parameter=tensor)
            for comp, name, tensor in tensors
        ]
        for role, tensors in roles.items()
    }


@pytest.mark.parametrize("restored", [frozenset(), frozenset({"fake"})])
def test_fake_role_is_seeded_from_the_policy_only_when_the_checkpoint_omits_it(
    restored, monkeypatch
):
    """The DSM role starts at the policy it revises, and a resumed role is preserved."""
    policy = [torch.full((2, 2), 0.5), torch.full((2,), 0.25)]
    fake = [torch.zeros(2, 2), torch.ones(2)]
    untouched = [tensor.clone() for tensor in fake]
    names = ("attn.to_q.lora_A.{adapter}.weight", "attn.to_q.lora_B.{adapter}.weight")
    records = _records(
        generator=[("transformer", n.format(adapter="default"), t) for n, t in zip(names, policy)],
        fake=[("transformer", n.format(adapter="fake"), t) for n, t in zip(names, fake)],
    )
    declared = []
    monkeypatch.setattr(
        itdm.BaseTrainer, "_declare_model_variants", lambda self: declared.append(self)
    )
    trainer = _seeding_trainer(records, restored)
    trainer._declare_model_variants()

    assert declared == [trainer], "the base declaration must run before any seeding"
    for actual, expected in zip(fake, untouched if restored else policy):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("restored", [frozenset(), frozenset({"fake"})])
def test_full_storage_mode_skips_eager_copy_to_preserve_sharded_materialization(
    restored, monkeypatch
):
    """Full-finetune variants already clone the policy during materialization without reading slices."""

    class _LazySliceSentinel:
        def copy_(self, _other):
            raise AssertionError("full-mode seeding must not eagerly read checkpoint-backed slices")

    records = _records(
        generator=[("transformer", "blocks.0.attn.weight", _LazySliceSentinel())],
        fake=[("transformer", "blocks.0.attn.weight", _LazySliceSentinel())],
    )
    monkeypatch.setattr(itdm.BaseTrainer, "_declare_model_variants", lambda self: None)
    trainer = _seeding_trainer(records, restored, storage_mode="full")
    trainer._declare_model_variants()


def test_seeding_reports_a_policy_role_that_cannot_cover_the_fake_role(monkeypatch):
    records = _records(
        generator=[], fake=[("transformer", "attn.to_q.lora_A.fake.weight", torch.zeros(1))]
    )
    monkeypatch.setattr(itdm.BaseTrainer, "_declare_model_variants", lambda self: None)
    trainer = _seeding_trainer(records, frozenset())
    with pytest.raises(ValueError, match=r"lora_A\.default\.weight as the counterpart"):
        trainer._declare_model_variants()


class _MultiModalITDMAdapter(BaseAdapter):
    """Minimal multi-modal adapter exercising AV masks, data-ward velocities and role kwargs."""

    trajectory_component_order = ("video", "audio")
    offline_training_forward_overrides = MappingProxyType(
        {"guidance_scale": 1.0, "audio_guidance_scale": 1.0, "stg_scale": 0.0}
    )

    def __init__(self, *, velocity_direction: str = "noise") -> None:
        self.flow_velocity_direction = velocity_direction
        self.active_role = "generator"
        self.recorded_calls: list[dict] = []
        self.weights = {
            "generator": {
                "video": torch.tensor(0.6, requires_grad=True),
                "audio": torch.tensor(-0.3, requires_grad=True),
            },
            "fake": {
                "video": torch.tensor(0.2, requires_grad=True),
                "audio": torch.tensor(0.4, requires_grad=True),
            },
            "reference": {
                "video": torch.tensor(0.0),
                "audio": torch.tensor(0.0),
            },
        }

    def load_pipeline(self):
        raise NotImplementedError

    def decode_latents(self, *args, **kwargs):
        raise NotImplementedError

    def inference(self, *args, **kwargs):
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def build_training_component_times(self, primary_timesteps, *, batch=None):
        del batch
        audio_t = primary_timesteps * 0.5
        return ComponentTimes(
            timestep={"video": primary_timesteps, "audio": audio_t},
            next_timestep={
                "video": torch.zeros_like(primary_timesteps),
                "audio": torch.zeros_like(audio_t),
            },
            sigma={"video": primary_timesteps / 1000.0, "audio": audio_t / 1000.0},
            next_sigma={
                "video": torch.zeros_like(primary_timesteps),
                "audio": torch.zeros_like(audio_t),
            },
        )

    def add_forward_process_noise(self, clean_state, times, *, generator=None):
        noise = LatentState(
            {
                name: torch.randn(
                    clean_state.components[name].shape,
                    generator=generator,
                    device=clean_state.components[name].device,
                    dtype=clean_state.components[name].dtype,
                )
                for name in self.trajectory_component_order
            }
        )
        return self.apply_forward_process_noise(clean_state, times, noise)

    @contextmanager
    def use_component_variant(self, role_name: str):
        prev = self.active_role
        self.active_role = role_name
        try:
            yield
        finally:
            self.active_role = prev

    @contextmanager
    def use_ref_parameters(self):
        prev = self.active_role
        self.active_role = "reference"
        try:
            yield
        finally:
            self.active_role = prev

    def _forward_state(
        self,
        *,
        batch,
        state,
        times,
        next_state,
        compute_log_prob,
        return_fields,
        noise_level,
        forward_kwargs,
    ):
        del times, next_state, compute_log_prob, return_fields
        self.recorded_calls.append(
            {
                "role": self.active_role,
                "grad": torch.is_grad_enabled(),
                "noise_level": noise_level,
                "guidance_scale": forward_kwargs.get("guidance_scale"),
                "audio_guidance_scale": forward_kwargs.get("audio_guidance_scale"),
                "stg_scale": forward_kwargs.get("stg_scale"),
                "has_video_media": batch.get("video") is not None,
                "has_audio_media": batch.get("audio") is not None,
                "has_condition_images": batch.get("condition_images") is not None,
            }
        )
        sign = 1.0 if self.flow_velocity_direction == "noise" else -1.0
        w = self.weights[self.active_role]
        # Deliberately inject huge values on masked-out video tokens (index 0) to prove
        # active_masks completely excludes pinned conditioning tokens from every loss term.
        video_out = sign * w["video"].expand_as(state.components["video"]).clone()
        video_out[:, 0, :] = 1e6
        audio_out = sign * w["audio"].expand_as(state.components["audio"]).clone()
        return MultiModalStepOutput(
            velocity=LatentState(
                {"video": video_out, "audio": audio_out},
                active_masks=state.active_masks,
            )
        )


@pytest.mark.parametrize("velocity_direction", ["noise", "data"])
def test_multimodal_itdm_loss_respects_active_masks_equal_modalities_and_direction(
    velocity_direction,
):
    """Joint AV iTDM handles StructuredTrajectory, active_masks, data-ward velocity and kwargs."""
    adapter = _MultiModalITDMAdapter(velocity_direction=velocity_direction)
    trainer = object.__new__(itdm.ITDMTrainer)
    trainer.adapter = adapter
    trainer.accelerator = SimpleNamespace(
        device=torch.device("cpu"), num_processes=1, process_index=0
    )
    trainer.autocast = nullcontext
    trainer.epoch = 0
    trainer._distillation_metrics = {}
    trainer.training_args = SimpleNamespace(
        per_device_batch_size=2,
        guidance_scale=3.0,
        advantage_clip_range=5.0,
        kl_beta=0.1,
        seed=13,
        extra_kwargs={"audio_guidance_scale": 2.5, "stg_scale": 0.2},
    )

    schedule_v = torch.tensor([1000.0, 500.0, 0.0])
    schedule_a = torch.tensor([1000.0, 250.0, 0.0])
    # Video has 16x more tokens than audio (32 vs 2) plus token 0 masked out (pinned first frame).
    video_mask = torch.ones(33, 1, dtype=torch.bool)
    video_mask[0] = False
    audio_mask = torch.ones(2, 1, dtype=torch.bool)

    samples = []
    for adv in (2.5, -2.5):
        sample = ImageConditionSample(
            video=torch.zeros(2, 3, 4, 4),
            audio=torch.zeros(1, 16),
            condition_images=[torch.zeros(3, 4, 4)],
            trajectory=StructuredTrajectory(
                components={
                    "video": ComponentTrajectory(
                        states=torch.zeros(1, 33, 4),
                        timesteps=schedule_v,
                        sigmas=schedule_v / 1000.0,
                        state_index_map=torch.tensor([-1, -1, 0]),
                        active_mask=video_mask,
                    ),
                    "audio": ComponentTrajectory(
                        states=torch.zeros(1, 2, 4),
                        timesteps=schedule_a,
                        sigmas=schedule_a / 1000.0,
                        state_index_map=torch.tensor([-1, -1, 0]),
                        active_mask=audio_mask,
                    ),
                }
            ),
        )
        sample.extra_kwargs["advantage"] = torch.tensor(adv)
        samples.append(sample)

    # 1. Fake phase: neutral offline overrides, media stripped, condition_images preserved.
    with adapter.use_component_variant("fake"):
        fake_loss = trainer._loss(samples, 0, "fake", (0, 1))
    assert torch.isfinite(fake_loss), "masked 1e6 video token must not leak into fake loss"
    fake_loss.backward()
    assert adapter.recorded_calls[0] == {
        "role": "fake",
        "grad": True,
        "noise_level": 0.0,
        "guidance_scale": 1.0,
        "audio_guidance_scale": 1.0,
        "stg_scale": 0.0,
        "has_video_media": False,
        "has_audio_media": False,
        "has_condition_images": True,
    }

    # 2. Generator phase: fake query uses neutral overrides; generator & ref keep rollout guidance.
    with adapter.use_component_variant("generator"):
        gen_loss = trainer._loss(samples, 0, "generator", (0, 1))
    assert torch.isfinite(gen_loss), "masked 1e6 video token must not leak into generator loss"
    gen_loss.backward()

    # Check exact forward kwargs per role call: [fake_phase, dsm_query, ref_query, generator_live]
    assert [c["role"] for c in adapter.recorded_calls] == [
        "fake",
        "fake",
        "reference",
        "generator",
    ]
    assert adapter.recorded_calls[1]["guidance_scale"] == 1.0
    assert adapter.recorded_calls[1]["audio_guidance_scale"] == 1.0
    assert adapter.recorded_calls[1]["stg_scale"] == 0.0
    for idx in (2, 3):
        assert adapter.recorded_calls[idx]["guidance_scale"] == 3.0
        assert adapter.recorded_calls[idx]["audio_guidance_scale"] == 2.5
        assert adapter.recorded_calls[idx]["stg_scale"] == 0.2
        assert adapter.recorded_calls[idx]["noise_level"] == 0.0

    # 3. Reference velocity MSE is finite and equals equal-component mean of 0.6^2 and (-0.3)^2.
    expected_ref_mse = 0.5 * (0.6**2 + 0.3**2)
    ref_metric = trainer._distillation_metrics["train/reference_velocity_mse"][0]
    assert ref_metric == pytest.approx(expected_ref_mse)

    # 4. Both video and audio weights receive non-trivial, equal-weighted gradients regardless of
    # the 16x token count ratio and regardless of noise-ward vs data-ward velocity direction.
    gv = adapter.weights["generator"]["video"].grad.item()
    ga = adapter.weights["generator"]["audio"].grad.item()
    assert abs(gv) > 1e-3 and abs(ga) > 1e-3

    # Verify noise-ward and data-ward produce identical scalar losses and identical gradients!
    if velocity_direction == "noise":
        test_multimodal_itdm_loss_respects_active_masks_equal_modalities_and_direction._ref = (
            fake_loss.item(),
            gen_loss.item(),
            gv,
            ga,
        )
    else:
        ref_fake, ref_gen, ref_gv, ref_ga = (
            test_multimodal_itdm_loss_respects_active_masks_equal_modalities_and_direction._ref
        )
        torch.testing.assert_close(torch.tensor(fake_loss.item()), torch.tensor(ref_fake))
        torch.testing.assert_close(torch.tensor(gen_loss.item()), torch.tensor(ref_gen))
        torch.testing.assert_close(torch.tensor(gv), torch.tensor(ref_gv))
        torch.testing.assert_close(torch.tensor(ga), torch.tensor(ref_ga))
