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

"""End-to-end native MultiScaleSurface & progressive sampling audit on real model fixtures."""

import os
from unittest.mock import patch

import pytest
import torch
from test_flowrdm_backbone_models import _flowrdm_config
from test_refl_models import build_model_fixture

from flow_factory.models.multiscale import (
    JumpOperatorSpec,
    ScaleGeometry,
    ScaleSchedule,
    ScaleStage,
    resample_spatial_grid,
    validate_multiscale_schedule_for_adapter_class,
)
from flow_factory.samples import BaseSample, LatentState
from flow_factory.trainers.common.progressive_sampling import progressive_sample_latents
from flow_factory.trainers.loader import load_trainer
from flow_factory.trainers.rl.velocity_replay import velocity_replay_terminal_state

# Native multi-scale schedules for each model's tiny fixture resolution.
# Each schedule exercises a real non-trivial coarse -> fine spatial jump.
ALL_MODELS = (
    "sd3-5",
    "flux1",
    "flux1-kontext",
    "flux2",
    "flux2-klein",
    "flux3",
    "qwen-image",
    "qwen-image-edit-plus",
    "qwen-image-2.1",
    "z-image",
    "wan2_t2v",
    "wan2_i2v",
    "bagel",
    "sensenova",
    "ltx2_t2av",
    "ltx2_i2av",
    "minimax-h3-t2va",
    "minimax-h3-fl2va",
    "minimax-h3-ref2va",
)


def _build_native_schedule(
    adapter,
    sample: BaseSample,
    *,
    transition: str,
    upsample_mode: str = "area",
) -> ScaleSchedule:
    target_h = int(sample.height)
    target_w = int(sample.width)
    target_f = getattr(sample, "num_frames", None)
    if target_f is not None:
        target_f = int(target_f)
    # Pick coarse resolution strictly smaller when target >= 32 (or 64 for LTX-2 32x stride),
    # else upscale to target * 3 // 2 (or * 2) so every fixture runs a real scale jump.
    surface = adapter.multiscale_surface
    src_h_lat, src_w_lat = surface.resolve_latent_grid(
        adapter, ScaleGeometry(target_h, target_w, target_f)
    )
    vae_ratio_h = target_h // src_h_lat
    vae_ratio_w = target_w // src_w_lat
    # Find largest valid coarse size < target, or upscale if fixture is already minimal.
    coarse_h, coarse_w = target_h, target_w
    fine_h, fine_w = target_h, target_w
    for factor_num, factor_den in ((1, 2), (2, 3)):
        cand_h = (target_h * factor_num) // factor_den
        cand_w = (target_w * factor_num) // factor_den
        try:
            surface.validate_scale_geometry(
                type(adapter), ScaleGeometry(cand_h, cand_w, target_f), 1, 1
            )
            coarse_h, coarse_w = cand_h, cand_w
            break
        except ValueError:
            continue
    if (coarse_h, coarse_w) == (target_h, target_w):
        fine_h, fine_w = target_h + max(vae_ratio_h * 2, 32), target_w + max(vae_ratio_w * 2, 32)
        # Ensure fine satisfies divisibility (round up to 32).
        fine_h = ((fine_h + 31) // 32) * 32
        fine_w = ((fine_w + 31) // 32) * 32

    g0 = ScaleGeometry(coarse_h, coarse_w, target_f)
    g1 = ScaleGeometry(fine_h, fine_w, target_f)
    if transition == "corrected_noise":
        return ScaleSchedule(
            (
                ScaleStage(
                    geometry=g0,
                    sigma_start=1.0,
                    sigma_end=0.5,
                    num_steps=1,
                    transition="corrected_noise",
                    jump_spec=JumpOperatorSpec(upsample=upsample_mode),
                ),
                ScaleStage(
                    geometry=g1,
                    sigma_start="auto",
                    sigma_end=0.0,
                    num_steps=1,
                    transition="corrected_noise",
                    jump_spec=JumpOperatorSpec(upsample=upsample_mode),
                ),
            )
        )
    return ScaleSchedule(
        (
            ScaleStage(
                geometry=g0,
                sigma_start=1.0,
                sigma_end=0.5,
                num_steps=1,
                transition="re_noise_x0",
                clean_upsample_mode="bicubic",
            ),
            ScaleStage(
                geometry=g1,
                sigma_start=0.5,
                sigma_end=0.0,
                num_steps=1,
                transition="re_noise_x0",
                clean_upsample_mode="bicubic",
            ),
        )
    )


def _sample_terminal_state(adapter, sample: BaseSample) -> LatentState:
    return velocity_replay_terminal_state(adapter, sample)


def _build_native_config(fixture, output_dir, model: str, *, use_cuda: bool):
    return _flowrdm_config(fixture, output_dir, model, (), use_cuda=use_cuda)


def _run_multiscale_model_audit(tmp_path, model: str):
    import importlib.util

    use_cuda = torch.cuda.is_available()
    if model == "bagel" and (not use_cuda or importlib.util.find_spec("flash_attn") is None):
        pytest.skip("bagel fixture requires CUDA + flash_attn")
    fixture = tmp_path / "fixture"
    build_model_fixture(fixture, model)
    config = _build_native_config(fixture, tmp_path / "run", model, use_cuda=use_cuda)
    if model == "sensenova" and use_cuda:
        config.model_args.finetune_type = "full"
        config.model_args.component_load_dtypes = "bfloat16"
        config.model_args.trainable_parameters_dtype = torch.bfloat16
        config.model_args.frozen_parameters_dtype = torch.bfloat16
    env_patch = {} if use_cuda else {"CUDA_VISIBLE_DEVICES": ""}
    with patch.dict(os.environ, env_patch):
        trainer = load_trainer(config)
        try:
            adapter = trainer.adapter
            samples = trainer.sample()
            sample = samples[0]
            # Exercise B=2 on every model that supports batched forwards; keep B=1 on adapters
            # explicitly capped at max_forward_batch_size == 1 (packed/edit models).
            bb_surface = getattr(adapter, "backbone_feature_surface", None)
            max_b = getattr(bb_surface, "max_forward_batch_size", None)
            batch_size = (
                1
                if (
                    max_b == 1
                    or model
                    in (
                        "bagel",
                        "sensenova",
                        "qwen-image-2.1",
                        "minimax-h3-t2va",
                        "minimax-h3-fl2va",
                        "minimax-h3-ref2va",
                    )
                )
                else 2
            )
            batch = BaseSample.stack([sample] * batch_size)
            for k in list(batch.keys()):
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(trainer.accelerator.device)
            single_state = _sample_terminal_state(adapter, sample)
            init_state = LatentState(
                {
                    k: torch.cat([v] * batch_size, dim=0).to(trainer.accelerator.device)
                    for k, v in single_state.components.items()
                },
                active_masks=(
                    None
                    if single_state.active_masks is None
                    else {
                        k: torch.cat([v] * batch_size, dim=0).to(trainer.accelerator.device)
                        for k, v in single_state.active_masks.items()
                    }
                ),
            )
            init_geom = ScaleGeometry(
                int(sample.height),
                int(sample.width),
                int(sample.num_frames) if getattr(sample, "num_frames", None) is not None else None,
            )

            for transition, upsample_mode in (
                ("corrected_noise", "area"),
                ("corrected_noise", "tight_frame"),
                ("re_noise_x0", "area"),
            ):
                schedule = _build_native_schedule(
                    adapter, sample, transition=transition, upsample_mode=upsample_mode
                )
                validate_multiscale_schedule_for_adapter_class(type(adapter), schedule)
                out = progressive_sample_latents(
                    adapter,
                    batch,
                    schedule,
                    initial_state=init_state,
                    initial_geometry=init_geom,
                    generator=torch.Generator(device="cpu").manual_seed(42),
                )
                assert set(out.components) == set(init_state.components)
                for comp, tensor in out.components.items():
                    assert tensor.shape[0] == batch_size
                    assert torch.isfinite(
                        tensor
                    ).all(), f"{model}:{comp} non-finite under {transition}"
                    if comp in adapter.multiscale_surface.non_spatial_components:
                        assert tensor.shape == init_state.components[comp].shape
                print(
                    f"MULTISCALE [{model}] dev={trainer.accelerator.device} "
                    f"{schedule.stages[0].geometry.height}x{schedule.stages[0].geometry.width}->"
                    f"{schedule.stages[-1].geometry.height}x{schedule.stages[-1].geometry.width} "
                    f"mode={transition}/{upsample_mode} B={batch_size} PASS"
                )
        finally:
            trainer.cleanup(wait=True)
            from accelerate.state import AcceleratorState

            AcceleratorState._reset_state(True)


@pytest.mark.parametrize("model", ALL_MODELS)
def test_multiscale_surface_native_models(tmp_path, model):
    _run_multiscale_model_audit(tmp_path, model)


def test_fractional_spatial_resampling_values_and_gradients():
    """Check the area jump used in progressive sampling against explicit cell overlaps."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Two unit cells sampled in three equal bins. Only the middle bin straddles a boundary.
    overlap = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=torch.float64)
    source = torch.arange(8, dtype=torch.float64).reshape(2, 2, 2)
    probe = torch.arange(1, 19, dtype=torch.float64).reshape(2, 3, 3)
    latent = source.to(device, torch.float32).requires_grad_()
    output = resample_spatial_grid(latent, (3, 3), mode="area")
    (gradient,) = torch.autograd.grad(output, latent, probe.to(output))
    torch.testing.assert_close(
        output.detach().cpu().double(), overlap @ source @ overlap.T, rtol=0, atol=0
    )
    torch.testing.assert_close(gradient.cpu().double(), overlap.T @ probe @ overlap, rtol=0, atol=0)
    assert torch.count_nonzero(gradient) == gradient.numel()
