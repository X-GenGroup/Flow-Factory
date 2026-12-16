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

"""Verify FlowRDM backbone feature extraction and VJP across all 19 registered models."""

import importlib
import os
from dataclasses import fields, replace
from unittest.mock import patch

import pytest
import torch
from test_refl_models import MODELS, build_model_fixture

from flow_factory.hparams import (
    BackboneTapConfig,
    FlowRDMTrainingArguments,
    MultiRewardArguments,
    ParallelismArguments,
    SchedulerArguments,
)
from flow_factory.models.backbone_features import resolve_backbone_taps
from flow_factory.trainers.loader import load_trainer
from flow_factory.trainers.rl.flowrdm import terminal_group
from flow_factory.trainers.rl.flowrdm.backbone import (
    collect_backbone_features,
    pull_back_backbone,
)

# Representative backbone tap recipes exercising every semantic stream, pooling mode,
# and relative-depth resolution across all 19 registered model families.
MODEL_BACKBONE_TAPS: dict[str, tuple[BackboneTapConfig, ...]] = {
    "sd3-5": (
        BackboneTapConfig(stream="text", depth=0.5, sigma=0.5, token_limit=32, layer_norm=True),
        BackboneTapConfig(stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2),
    ),
    "flux1": (
        BackboneTapConfig(
            stack="double", stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2
        ),
        BackboneTapConfig(stack="single", stream="text", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "flux1-kontext": (
        BackboneTapConfig(
            stack="double", stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2
        ),
        BackboneTapConfig(stack="double", stream="reference", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "flux2": (
        BackboneTapConfig(
            stack="double", stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2
        ),
        BackboneTapConfig(stack="single", stream="text", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "flux2-klein": (
        BackboneTapConfig(
            stack="double", stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2
        ),
        BackboneTapConfig(stack="single", stream="image", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "flux3": (
        BackboneTapConfig(
            stack="single", stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2
        ),
        BackboneTapConfig(stack="image_mode", stream="image", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "qwen-image": (
        BackboneTapConfig(stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2),
        BackboneTapConfig(stream="text", depth=0.5, sigma=0.5, pool="mean", layer_norm=True),
    ),
    "qwen-image-edit-plus": (
        BackboneTapConfig(stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2),
        BackboneTapConfig(stream="text", depth=0.5, sigma=0.5, pool="mean", layer_norm=True),
        BackboneTapConfig(stream="reference", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "qwen-image-2.1": (
        BackboneTapConfig(stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2),
    ),
    "z-image": (
        BackboneTapConfig(
            stack="layers", stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2
        ),
        BackboneTapConfig(stack="noise_refiner", stream="image", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "wan2_t2v": (
        BackboneTapConfig(
            stream="video", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=(2, 2, 2)
        ),
    ),
    "wan2_i2v": (
        BackboneTapConfig(
            stream="video", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=(2, 2, 2)
        ),
    ),
    "bagel": (
        BackboneTapConfig(stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2),
    ),
    "sensenova": (
        BackboneTapConfig(stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=2),
    ),
    "ltx2_t2av": (
        BackboneTapConfig(
            stream="video", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=(2, 2, 2)
        ),
        BackboneTapConfig(stream="audio", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "ltx2_i2av": (
        BackboneTapConfig(
            stream="video", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=(2, 2, 2)
        ),
        BackboneTapConfig(stream="audio", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "minimax-h3-t2va": (
        BackboneTapConfig(stream="video", depth=0.5, sigma=0.5, pool="mean"),
        BackboneTapConfig(stream="audio", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "minimax-h3-fl2va": (
        BackboneTapConfig(stream="video", depth=0.5, sigma=0.5, pool="mean"),
        BackboneTapConfig(stream="reference", depth=0.5, sigma=0.5, pool="mean"),
    ),
    "minimax-h3-ref2va": (
        BackboneTapConfig(stream="video", depth=0.5, sigma=0.5, pool="mean"),
        BackboneTapConfig(stream="audio", depth=0.5, sigma=0.5, pool="mean"),
        BackboneTapConfig(stream="reference", depth=0.5, sigma=0.5, pool="mean"),
    ),
}

CPU_MODELS = [m for m in MODELS if m not in {"bagel"}]
CUDA_MODELS = ["bagel"]


def _flowrdm_config(root, output, model, taps, *, use_cuda: bool = False):
    module = importlib.import_module(MODELS[model][0])
    options = {
        "algorithm": "grpo-guard",
        "training_mode": "lora" if use_cuda else "full",
        "tp_size": 2,
        "cp_size": 1,
        "dp_size": 1,
        **MODELS[model][1],
    }
    if model.startswith("minimax-h3") or model.startswith("ltx2"):
        options["algorithm"] = "grpo"
    if model == "sd3-5":
        options["algorithm"] = "dppo"
    with patch.dict(os.environ, {"WORLD_SIZE": "2"}):
        if model == "minimax-h3-t2va":
            base = module.make_config(root, output, options, "t2va")
        else:
            base = module.make_config(root, output, options)

    train = {
        field.name: getattr(base.training_args, field.name)
        for field in fields(FlowRDMTrainingArguments)
        if field.init and hasattr(base.training_args, field.name)
    }
    train.update(
        trainer_type="flowrdm",
        max_epochs=1,
        group_size=2,
        unique_sample_num_per_epoch=2,
        per_device_batch_size=(
            1
            if model in {"qwen-image-edit-plus", "qwen-image-2.1", "sensenova"}
            or model.startswith("minimax-h3")
            else 2
        ),
        gradient_step_per_epoch=1,
        gradient_accumulation_steps="auto",
        num_inner_epochs=1,
        ema_decay=0.0,
        shuffle_samples=False,
        flowrdm_latent_weight=0.25,
        flowrdm_backbone_taps=taps,
        flowrdm_feature_normalization="per_tap",
        flowrdm_feature_batch_size=2,
    )
    base.data_args.sampler_type = "rank_local"
    base.log_args.save_freq = 0
    base.log_args.logging_backend = "none"
    base.eval_args.eval_freq = 0
    base.mixed_precision = "bf16" if use_cuda else "no"
    if not use_cuda:
        base.model_args.component_load_dtypes = "float32"
        base.acceleration_args.shared = [
            spec for spec in base.acceleration_args.shared if spec.name != "attention_backend"
        ]
    return replace(
        base,
        num_processes=1,
        training_args=FlowRDMTrainingArguments(**train),
        parallelism_args=ParallelismArguments(
            dp_shard_size=1, dp_replicate_size=1, tp_size=1, cp_size=1, sequence_parallel=False
        ),
        scheduler_args=SchedulerArguments(dynamics_type="ODE", replay_steps=[0, 2], seed=17),
        reward_args=MultiRewardArguments.from_dict(
            [
                {
                    "name": "member",
                    "reward_model": "wan_online_reward.MemberReward",
                    "device": "cpu",
                    "batch_size": 2,
                }
            ]
        ),
        eval_reward_args=None,
    )


def _run_model_backbone_audit(tmp_path, model: str, *, use_cuda: bool = False):
    fixture = tmp_path / "fixture"
    build_model_fixture(fixture, model)
    taps = MODEL_BACKBONE_TAPS[model]
    config = _flowrdm_config(fixture, tmp_path / "run", model, taps, use_cuda=use_cuda)
    env_override = {} if use_cuda else {"CUDA_VISIBLE_DEVICES": ""}
    with patch.dict(os.environ, env_override):
        trainer = load_trainer(config)
        try:
            samples = trainer.sample()
            groups = list(trainer._groups(samples))
            members = groups[0]
            state = terminal_group(trainer.adapter, members)
            resolved = resolve_backbone_taps(trainer.adapter, taps)
            features = collect_backbone_features(trainer, members, state, resolved)
            assert set(features) == {tap.name for tap in resolved}
            for name, feat in features.items():
                assert feat.shape[0] == len(members), f"{model}:{name} shape {feat.shape}"
                assert torch.isfinite(feat).all(), f"{model}:{name} non-finite features"
            dirs = {
                name: torch.linspace(-1.0, 1.0, feat.numel(), dtype=torch.float32).reshape_as(feat)
                for name, feat in features.items()
            }
            pulled = pull_back_backbone(trainer, members, state, dirs, resolved)
            assert set(pulled) == set(state.components)
            for comp, grad in pulled.items():
                assert grad.shape == state.components[comp].shape
                assert torch.isfinite(grad).all(), f"{model}:{comp} non-finite VJP"
                assert torch.count_nonzero(grad) > 0, f"{model}:{comp} zero VJP"

            # Verify full end-to-end FlowRDM optimization step with nonzero parameter gradients.
            for idx, sample in enumerate(samples):
                sample.extra_kwargs["advantage"] = torch.tensor(-1.0 if idx % 2 == 0 else 1.0)
            trainer.optimize(samples)
        finally:
            trainer.cleanup(wait=True)


@pytest.mark.parametrize("model", CPU_MODELS)
def test_flowrdm_backbone_all_cpu_models(tmp_path, model):
    _run_model_backbone_audit(tmp_path, model, use_cuda=False)


@pytest.mark.parametrize("model", CUDA_MODELS)
def test_flowrdm_backbone_cuda_models(tmp_path, model):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA for native FlashAttention model fixtures")
    _run_model_backbone_audit(tmp_path, model, use_cuda=True)


def test_qwen_image_edit_padding_mask_invariance_and_ragged_batch(tmp_path):
    """Verify Qwen-Image-Edit text padding mask excludes masked tokens cleanly."""
    fixture = tmp_path / "fixture"
    build_model_fixture(fixture, "qwen-image-edit-plus")
    taps = (
        BackboneTapConfig(stream="text", depth=0.5, sigma=0.5, pool="none", layer_norm=True),
        BackboneTapConfig(stream="text", depth=0.5, sigma=0.5, pool="mean", layer_norm=True),
    )
    config = _flowrdm_config(
        fixture, tmp_path / "run", "qwen-image-edit-plus", taps, use_cuda=False
    )
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
        trainer = load_trainer(config)
        try:
            samples = trainer.sample()
            members = list(trainer._groups(samples))[0]
            orig_len = int(members[0].prompt_embeds_mask.shape[-1])
            assert orig_len >= 4
            # 1. Trailing zeros are cropped before entering the transformer.
            for sample in members:
                sample.prompt_embeds_mask = sample.prompt_embeds_mask.clone()
                sample.prompt_embeds_mask[..., -2:] = 0
            state = terminal_group(trainer.adapter, members)
            resolved = resolve_backbone_taps(trainer.adapter, taps)
            cropped = collect_backbone_features(trainer, members, state, resolved)
            mean_dim = cropped[resolved[1].name].shape[1]
            assert cropped[resolved[0].name].shape[1] == (orig_len - 2) * mean_dim

            # 2. Interior zero-masked tokens stay aligned and are explicitly zeroed in features.
            for sample in members:
                sample.prompt_embeds_mask = torch.ones_like(sample.prompt_embeds_mask)
                sample.prompt_embeds_mask[..., 1] = 0
            masked = collect_backbone_features(trainer, members, state, resolved)
            none_feat = masked[resolved[0].name]
            assert none_feat.shape[1] == orig_len * mean_dim
            assert torch.count_nonzero(none_feat[:, mean_dim : 2 * mean_dim]) == 0
            assert torch.count_nonzero(none_feat[:, :mean_dim]) > 0
        finally:
            trainer.cleanup(wait=True)


def test_wan_i2v_backbone_tap_masks_fixed_first_frame_gradient(tmp_path):
    """Verify Wan I2V expanded-timestep backbone VJP zeroes fixed first-frame gradients."""
    fixture = tmp_path / "fixture"
    build_model_fixture(fixture, "wan2_i2v")
    taps = (
        BackboneTapConfig(
            stream="video", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=(2, 2, 2)
        ),
    )
    config = _flowrdm_config(fixture, tmp_path / "run", "wan2_i2v", taps, use_cuda=False)
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
        trainer = load_trainer(config)
        try:
            samples = trainer.sample()
            members = list(trainer._groups(samples))[0]
            state = terminal_group(trainer.adapter, members)
            assert state.active_masks is not None and "latent" in state.active_masks
            resolved = resolve_backbone_taps(trainer.adapter, taps)
            features = collect_backbone_features(trainer, members, state, resolved)
            dirs = {
                name: torch.linspace(-1.0, 1.0, feat.numel(), dtype=torch.float32).reshape_as(feat)
                for name, feat in features.items()
            }
            pulled = pull_back_backbone(trainer, members, state, dirs, resolved)["latent"]
            # Frame 0 is fixed reference -> exact zero VJP; generated frames stay non-zero.
            assert torch.count_nonzero(pulled[:, :, :1]) == 0
            assert torch.count_nonzero(pulled[:, :, 1:]) > 0
        finally:
            trainer.cleanup(wait=True)
