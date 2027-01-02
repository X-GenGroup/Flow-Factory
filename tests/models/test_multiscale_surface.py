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

"""Mathematical, geometry, and progressive-sampling contracts for MultiScaleSurface."""

import math
from types import SimpleNamespace

import pytest
import torch

from flow_factory.models.flux.flux1 import Flux1Adapter
from flow_factory.models.flux.flux2 import Flux2Adapter
from flow_factory.models.ltx2.ltx2_t2av import LTX2_T2AV_Adapter
from flow_factory.models.multiscale import (
    JumpOperatorSpec,
    ScaleGeometry,
    ScaleSchedule,
    ScaleStage,
    area_matrix_1d,
    build_upsample_matrix_1d,
    get_separable_jump,
    partial_equalize_area_matrix_1d,
    renoise_upscaled_clean,
    resample_spatial_grid,
    validate_multiscale_schedule_for_adapter_class,
)
from flow_factory.models.qwen_image.qwen_image import QwenImageAdapter
from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Adapter
from flow_factory.models.wan.wan2_i2v import Wan2_I2V_Adapter
from flow_factory.models.wan.wan2_t2v import Wan2_T2V_Adapter
from flow_factory.samples import BaseSample, ComponentTimes, LatentState, StackedSampleBatch
from flow_factory.trainers.common.progressive_sampling import progressive_sample_latents


def test_jump_operator_spec_and_schedule_fail_fast_validation():
    with pytest.raises(ValueError, match="beta is required"):
        JumpOperatorSpec(upsample="area_beta")
    with pytest.raises(ValueError, match="strictly in"):
        JumpOperatorSpec(upsample="area_beta", beta=1.0)
    with pytest.raises(ValueError, match="only valid when"):
        JumpOperatorSpec(upsample="tight_frame", beta=0.5)

    # Infeasible integer-ratio corrected_noise rollback fails fast right at construction.
    with pytest.raises(ValueError, match="infeasible corrected_noise jump"):
        ScaleSchedule(
            (
                ScaleStage(
                    geometry=ScaleGeometry(64, 64),
                    sigma_start=1.0,
                    sigma_end=0.5,
                    transition="corrected_noise",
                ),
                ScaleStage(
                    geometry=ScaleGeometry(128, 128),
                    sigma_start=0.55,  # optimal for 2x at exit=0.5 is 2*0.5 / (1 + 0.5) = 0.6667
                    sigma_end=0.0,
                    transition="corrected_noise",
                ),
            )
        )
    # Non-integer rational infeasible rollback fails fast in resolve_for_latent_grids.
    bad_rational = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64),
                sigma_start=1.0,
                sigma_end=0.5,
                transition="corrected_noise",
            ),
            ScaleStage(
                geometry=ScaleGeometry(96, 96),
                sigma_start=0.51,
                sigma_end=0.0,
                transition="corrected_noise",
            ),
        )
    )
    with pytest.raises(ValueError, match="infeasible corrected_noise jump"):
        bad_rational.resolve_for_latent_grids([(8, 8), (12, 12)])

    # Non-decreasing geometry enforced.
    with pytest.raises(ValueError, match="non-decreasing"):
        ScaleSchedule(
            (
                ScaleStage(geometry=ScaleGeometry(128, 128), sigma_start=1.0, sigma_end=0.5),
                ScaleStage(geometry=ScaleGeometry(64, 64), sigma_start=0.8, sigma_end=0.0),
            )
        )


def test_separable_jump_integer_fast_path_exact_identity():
    # For exact integer ratios (2x, 3x), area / tight_frame / area_beta / nearest collapse identically.
    for factor in (2, 3):
        mats = [
            build_upsample_matrix_1d(4, 4 * factor, JumpOperatorSpec(upsample="nearest")),
            build_upsample_matrix_1d(4, 4 * factor, JumpOperatorSpec(upsample="area")),
            build_upsample_matrix_1d(4, 4 * factor, JumpOperatorSpec(upsample="tight_frame")),
            build_upsample_matrix_1d(
                4, 4 * factor, JumpOperatorSpec(upsample="area_beta", beta=0.5)
            ),
        ]
        for mat in mats[1:]:
            torch.testing.assert_close(mat, mats[0], atol=1e-12, rtol=0)

    # Exact Pyramid-Flow 2x algebraic identity:
    # lift(coarse_noisy) == (1 - sigma_fine) * up(down(x0)) + sigma_fine * z
    jump = get_separable_jump((4, 4), (8, 8), JumpOperatorSpec(upsample="area"))
    assert jump.is_exact_integer_block_copy is True
    assert jump.rho == pytest.approx(2.0)

    sigma_fine = 0.6
    sigma_coarse = jump.coarse_exit_sigma(sigma_fine)
    assert sigma_coarse == pytest.approx(sigma_fine / (2.0 - sigma_fine))
    assert jump.optimal_start_sigma(sigma_coarse) == pytest.approx(sigma_fine)

    torch.manual_seed(0)
    x0 = torch.randn(2, 3, 8, 8)
    z_fine = torch.randn_like(x0)
    # Coarse noise = 2 * down(z_fine) ~ N(0, I), orthogonal to z_fine - up(down(z_fine)).
    z_coarse = 2.0 * jump.down(z_fine)
    x_coarse = (1.0 - sigma_coarse) * jump.down(x0) + sigma_coarse * z_coarse
    kappa = (1.0 - sigma_fine) / (1.0 - sigma_coarse)
    detail = z_fine - jump.up(jump.down(z_fine))
    x_fine_lifted = kappa * jump.up(x_coarse) + sigma_fine * detail
    x_fine_expected = (1.0 - sigma_fine) * jump.up(jump.down(x0)) + sigma_fine * z_fine
    torch.testing.assert_close(x_fine_lifted, x_fine_expected, atol=1e-5, rtol=1e-5)


def test_integer_jump_adjoint_sums_each_repeated_block():
    """A factor-two lift repeats each cell. Its input derivative adds four upstream values."""
    jump = get_separable_jump((2, 3), (4, 6), JumpOperatorSpec(upsample="area"))
    coarse = torch.arange(12, dtype=torch.float32).view(1, 2, 2, 3).requires_grad_()
    probe = torch.arange(1, 49, dtype=torch.float32).view(1, 2, 4, 6)
    fine = jump.up(coarse)
    (gradient,) = torch.autograd.grad(fine, coarse, probe)
    expected = probe.reshape(1, 2, 2, 2, 3, 2).sum(dim=(3, 5))
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
    assert gradient.min() > 0


def test_rational_area_tight_frame_beta_preservation_and_non_exact_grid():
    # Closed-form 2 -> 3 tight frame tile from jump-renoise-general-ratio Example 5.2.
    a = (2.0 + math.sqrt(6.0)) / 4.0
    expected_tile = torch.tensor([[a, 1.0 - a], [0.5, 0.5], [1.0 - a, a]], dtype=torch.float64)
    polar_tile = partial_equalize_area_matrix_1d(2, 3, beta=1.0)
    torch.testing.assert_close(polar_tile, expected_tile, atol=1e-12, rtol=1e-12)

    # Non-exact realistic grid 30x53 -> 45x80 (480p -> 720p under 16x VAE).
    j_nearest = get_separable_jump((30, 53), (45, 80), JumpOperatorSpec(upsample="nearest"))
    j_area = get_separable_jump((30, 53), (45, 80), JumpOperatorSpec(upsample="area"))
    j_beta = get_separable_jump(
        (30, 53), (45, 80), JumpOperatorSpec(upsample="area_beta", beta=0.5)
    )
    j_tight = get_separable_jump((30, 53), (45, 80), JumpOperatorSpec(upsample="tight_frame"))

    expected_rho = math.sqrt((45.0 / 30.0) * (80.0 / 53.0))
    assert j_nearest.rho == pytest.approx(2.0, abs=1e-6)
    assert j_area.rho == pytest.approx(expected_rho, abs=1e-6)
    assert j_beta.rho == pytest.approx(expected_rho, abs=1e-6)
    assert j_tight.rho == pytest.approx(expected_rho, abs=1e-6)

    # Constant, spatial mean, and spatial variance preservation on random 1D signals (60 -> 90).
    torch.manual_seed(7)
    signals = torch.randn(256, 60, dtype=torch.float64)
    in_mean = signals.mean(dim=1)
    in_var = signals.var(dim=1, unbiased=False)

    u_area = area_matrix_1d(60, 90)
    u_beta = partial_equalize_area_matrix_1d(60, 90, 0.5)
    u_tight = partial_equalize_area_matrix_1d(60, 90, 1.0)
    assert float(u_area.min().item()) >= 0.0
    assert float(u_tight.min().item()) < 0.0

    for u in (u_area, u_beta, u_tight):
        torch.testing.assert_close(
            u.sum(dim=1), torch.ones(90, dtype=torch.float64), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(
            u.sum(dim=0), torch.full((60,), 1.5, dtype=torch.float64), atol=1e-12, rtol=0
        )
        out = signals @ u.T
        torch.testing.assert_close(out.mean(dim=1), in_mean, atol=1e-12, rtol=1e-12)

    var_area = (signals @ u_area.T).var(dim=1, unbiased=False).mean().item() / in_var.mean().item()
    var_beta = (signals @ u_beta.T).var(dim=1, unbiased=False).mean().item() / in_var.mean().item()
    var_tight = (signals @ u_tight.T).var(
        dim=1, unbiased=False
    ).mean().item() / in_var.mean().item()
    assert var_area < var_beta < var_tight
    assert var_tight == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize(
    "spec,extra_rollback",
    [
        (JumpOperatorSpec(upsample="area"), 0.0),
        (JumpOperatorSpec(upsample="tight_frame"), 0.0),
        (JumpOperatorSpec(upsample="area_beta", beta=0.5), 0.0),
        (JumpOperatorSpec(upsample="nearest"), 0.0),
        (JumpOperatorSpec(upsample="area"), 0.08),  # feasible interior of Theorem 4.1(b)
    ],
)
def test_separable_jump_monte_carlo_covariance_is_isotropic_identity(spec, extra_rollback):
    jump = get_separable_jump((2, 2), (3, 3), spec)
    exit_sigma = 0.5
    start_sigma = min(0.95, jump.optimal_start_sigma(exit_sigma) + extra_rollback)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    n = 60_000
    signal = torch.randn((n, 2, 2), generator=gen)
    coarse = (1.0 - exit_sigma) * signal + exit_sigma * torch.randn((n, 2, 2), generator=gen)
    lifted, resolved_start = jump.jump(
        coarse, exit_sigma=exit_sigma, start_sigma=start_sigma, generator=gen
    )
    assert resolved_start == pytest.approx(start_sigma)
    residual = (lifted - (1.0 - start_sigma) * jump.up(signal)).reshape(n, 9)
    residual = residual - residual.mean(dim=0, keepdim=True)
    cov = (residual.T @ residual) / (n - 1) / (start_sigma**2)
    torch.testing.assert_close(cov, torch.eye(9), atol=0.025, rtol=0.0)


def test_preload_validation_for_supported_and_unsupported_adapters():
    schedule_2d = ScaleSchedule(
        (
            ScaleStage(geometry=ScaleGeometry(64, 64), sigma_start=1.0, sigma_end=0.5),
            ScaleStage(geometry=ScaleGeometry(96, 96), sigma_start=0.8, sigma_end=0.0),
        )
    )
    for cls in (SD3_5Adapter, Flux1Adapter, QwenImageAdapter):
        validate_multiscale_schedule_for_adapter_class(cls, schedule_2d, tp_size=2, cp_size=2)

    # Bad spatial multiple rejected pre-load.
    bad_mult = ScaleSchedule(
        (ScaleStage(geometry=ScaleGeometry(60, 64), sigma_start=1.0, sigma_end=0.0),)
    )
    with pytest.raises(ValueError, match="spatial_multiple=16"):
        validate_multiscale_schedule_for_adapter_class(Flux1Adapter, bad_mult)

    # Bad TP*CP token divisibility rejected pre-load (48/16=3 => 9 tokens not divisible by 4).
    bad_tp_cp = ScaleSchedule(
        (ScaleStage(geometry=ScaleGeometry(48, 48), sigma_start=1.0, sigma_end=0.0),)
    )
    with pytest.raises(ValueError, match="not divisible by tp_size \\* cp_size"):
        validate_multiscale_schedule_for_adapter_class(
            SD3_5Adapter, bad_tp_cp, tp_size=2, cp_size=2
        )

    # Video & AV models validate temporal + spatial multiples.
    schedule_wan = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64, num_frames=5), sigma_start=1.0, sigma_end=0.5
            ),
            ScaleStage(
                geometry=ScaleGeometry(96, 96, num_frames=5), sigma_start=0.8, sigma_end=0.0
            ),
        )
    )
    validate_multiscale_schedule_for_adapter_class(Wan2_T2V_Adapter, schedule_wan)
    validate_multiscale_schedule_for_adapter_class(Wan2_I2V_Adapter, schedule_wan)

    schedule_ltx = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64, num_frames=9), sigma_start=1.0, sigma_end=0.5
            ),
            ScaleStage(
                geometry=ScaleGeometry(128, 128, num_frames=9), sigma_start=0.8, sigma_end=0.0
            ),
        )
    )
    validate_multiscale_schedule_for_adapter_class(LTX2_T2AV_Adapter, schedule_ltx)

    # Adapter without multiscale_surface fails fast pre-load.
    class _UnsupportedAdapter:
        multiscale_surface = None

    with pytest.raises(ValueError, match="does not declare a multiscale_surface"):
        validate_multiscale_schedule_for_adapter_class(_UnsupportedAdapter, schedule_2d)

    # Every one of the 19 registered model adapters declares a valid MultiScaleSurface.
    import ast
    from pathlib import Path

    from flow_factory.models.multiscale import MultiScaleSurface
    from flow_factory.models.registry import get_model_adapter_class, list_registered_models

    models = list_registered_models()
    assert len(models) >= 19
    for model_key in models:
        try:
            adapter_cls = get_model_adapter_class(model_key)
        except ImportError as exc:
            if model_key == "bagel" and "flash-attn" in str(exc):
                path = (
                    Path(__file__).resolve().parents[2] / "src/flow_factory/models/bagel/bagel.py"
                )
                cls_node = next(
                    node
                    for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(node, ast.ClassDef) and node.name == "BagelAdapter"
                )
                assigned = {
                    target.id
                    for stmt in cls_node.body
                    if isinstance(stmt, ast.Assign)
                    for target in stmt.targets
                    if isinstance(target, ast.Name)
                }
                assert "multiscale_surface" in assigned
                continue
            raise
        assert isinstance(
            adapter_cls.multiscale_surface, MultiScaleSurface
        ), f"{model_key} missing multiscale_surface"
        validate_multiscale_schedule_for_adapter_class(
            adapter_cls,
            ScaleSchedule(
                (
                    ScaleStage(geometry=ScaleGeometry(64, 64), sigma_start=1.0, sigma_end=0.5),
                    ScaleStage(geometry=ScaleGeometry(128, 128), sigma_start=0.8, sigma_end=0.0),
                )
            ),
        )


def test_six_representative_surfaces_transform_context_and_progressive_sampling():
    # --- 1. Flux1 (packed 2D + dynamic img_ids) ---
    def _flux_pack(x, b, c, h, w):
        x = x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(b, (h // 2) * (w // 2), c * 4)

    def _flux_unpack(x, height, width, vae_scale):
        b, _, c4 = x.shape
        h, w = height // vae_scale, width // vae_scale
        return (
            x.view(b, h // 2, w // 2, c4 // 4, 2, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(b, c4 // 4, h, w)
        )

    def _flux_ids(b, h_tok, w_tok, device, dtype):
        ids = torch.zeros(h_tok, w_tok, 3, device=device, dtype=dtype)
        ids[..., 1] = torch.arange(h_tok, device=device, dtype=dtype)[:, None]
        ids[..., 2] = torch.arange(w_tok, device=device, dtype=dtype)[None, :]
        return ids.reshape(h_tok * w_tok, 3)

    flux_stub = SimpleNamespace(
        device=torch.device("cpu"),
        offline_training_forward_overrides={},
        multiscale_surface=Flux1Adapter.multiscale_surface,
        pipeline=SimpleNamespace(
            vae_scale_factor=8,
            _pack_latents=_flux_pack,
            _unpack_latents=_flux_unpack,
            _prepare_latent_image_ids=_flux_ids,
        ),
        build_training_component_times=lambda t, batch=None: ComponentTimes(
            timestep={"latent": t},
            next_timestep={"latent": torch.zeros_like(t)},
            sigma={"latent": t / 1000.0},
            next_sigma={"latent": torch.zeros_like(t)},
        ),
        forward_state=lambda *, batch, state, times, **kw: SimpleNamespace(
            velocity=LatentState({"latent": torch.zeros_like(state.components["latent"])})
        ),
    )
    g0, g1 = ScaleGeometry(64, 64), ScaleGeometry(96, 96)
    flux_batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    flux_batch["img_ids"] = _flux_ids(1, 4, 4, torch.device("cpu"), torch.float32)
    flux_ctx = flux_stub.multiscale_surface.build_scale_forward_context(flux_stub, flux_batch, g1)
    assert flux_ctx["img_ids"].shape == (36, 3)  # (96/16)^2 = 36
    assert flux_ctx["height"] == 96 and flux_ctx["width"] == 96

    # SwD-style non-2x progressive sampling (64 -> 80 -> 96) on packed Flux1.
    swd_sched = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64),
                sigma_start=1.0,
                sigma_end=0.75,
                num_steps=1,
                transition="re_noise_x0",
            ),
            ScaleStage(
                geometry=ScaleGeometry(80, 80),
                sigma_start=0.75,
                sigma_end=0.5,
                num_steps=1,
                transition="re_noise_x0",
            ),
            ScaleStage(
                geometry=ScaleGeometry(96, 96),
                sigma_start=0.5,
                sigma_end=0.0,
                num_steps=1,
                transition="re_noise_x0",
            ),
        )
    )
    init_flux = LatentState({"latent": torch.randn(1, 16, 16)})  # 4x4 tokens, C*4=16
    out_flux = progressive_sample_latents(
        flux_stub,
        flux_batch,
        swd_sched,
        initial_state=init_flux,
        generator=torch.Generator().manual_seed(1),
    )
    assert out_flux.components["latent"].shape == (1, 36, 16)

    # --- 2. Qwen-Image (packed 5D->3D + img_shapes) ---
    qwen_stub = SimpleNamespace(
        multiscale_surface=QwenImageAdapter.multiscale_surface,
        pipeline=SimpleNamespace(
            vae_scale_factor=8,
            _pack_latents=lambda x, b, c, h, w: _flux_pack(x.squeeze(2), b, c, h, w),
            _unpack_latents=lambda x, height, width, s: _flux_unpack(x, height, width, s).unsqueeze(
                2
            ),
        ),
    )
    qwen_batch = StackedSampleBatch(
        [BaseSample(height=64, width=64), BaseSample(height=64, width=64)]
    )
    qwen_ctx = qwen_stub.multiscale_surface.build_scale_forward_context(qwen_stub, qwen_batch, g1)
    assert qwen_ctx["img_shapes"] == [[(1, 6, 6)], [(1, 6, 6)]]
    qwen_out = qwen_stub.multiscale_surface.apply_spatial_transform(
        qwen_stub,
        LatentState({"latent": torch.ones(2, 16, 16)}),
        g0,
        g1,
        lambda grid, hw: resample_spatial_grid(grid, hw, mode="area"),
    )
    assert qwen_out.components["latent"].shape == (2, 36, 16)
    torch.testing.assert_close(qwen_out.components["latent"], torch.ones(2, 36, 16))

    # --- 3. Wan2 I2V (5D + binary first_frame_mask + latent_condition resampling) ---
    wan_stub = SimpleNamespace(
        multiscale_surface=Wan2_I2V_Adapter.multiscale_surface,
        pipeline=SimpleNamespace(vae_scale_factor_spatial=8),
    )
    wan_batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    wan_batch["latent_condition"] = torch.full((1, 4, 2, 8, 8), 3.0)
    mask = torch.ones((1, 1, 2, 8, 8))
    mask[:, :, 0] = 0.0
    wan_batch["first_frame_mask"] = mask
    wan_g1 = ScaleGeometry(96, 96, num_frames=5)
    wan_ctx = wan_stub.multiscale_surface.build_scale_forward_context(wan_stub, wan_batch, wan_g1)
    assert wan_ctx["latent_condition"].shape == (1, 4, 2, 12, 12)
    assert wan_ctx["first_frame_mask"].shape == (1, 1, 2, 12, 12)
    assert torch.all(wan_ctx["first_frame_mask"][:, :, 0] == 0.0)
    assert torch.all(wan_ctx["first_frame_mask"][:, :, 1] == 1.0)

    # --- 4. LTX-2 T2AV (packed 3D video + untouched audio + independent audio clock) ---
    observed_audio_sigmas: list[float] = []
    observed_video_sigmas: list[float] = []

    def _ltx_unpack(x, f, h, w, ps, pt):
        return x.view(x.shape[0], f, h, w, -1).permute(0, 4, 1, 2, 3)

    def _ltx_pack(x, ps, pt):
        b, c, f, h, w = x.shape
        return x.permute(0, 2, 3, 4, 1).reshape(b, f * h * w, c)

    def _ltx_forward(*, batch, state, times, **kw):
        observed_video_sigmas.append(float(times.sigma["video"][0].item()))
        observed_audio_sigmas.append(float(times.sigma["audio"][0].item()))
        assert batch["video_seq_len"] == state.components["video"].shape[1]
        assert batch["video_coords"].shape[1] == state.components["video"].shape[1]
        return SimpleNamespace(
            velocity=LatentState(
                {
                    "video": torch.zeros_like(state.components["video"]),
                    "audio": torch.zeros_like(state.components["audio"]),
                }
            )
        )

    from dataclasses import replace as dc_replace

    ltx_indep_surface = dc_replace(
        LTX2_T2AV_Adapter.multiscale_surface,
        supports_independent_non_spatial_clock=True,
    )
    ltx_stub = SimpleNamespace(
        device=torch.device("cpu"),
        offline_training_forward_overrides={},
        multiscale_surface=ltx_indep_surface,
        pipeline=SimpleNamespace(
            vae_spatial_compression_ratio=32,
            vae_temporal_compression_ratio=8,
            transformer_spatial_patch_size=1,
            transformer_temporal_patch_size=1,
            _unpack_latents=_ltx_unpack,
            _pack_latents=_ltx_pack,
            transformer=SimpleNamespace(
                rope=SimpleNamespace(
                    prepare_video_coords=lambda b, f, h, w, dev, fps=24.0: torch.zeros(
                        b, f * h * w, 3, device=dev
                    )
                )
            ),
        ),
        build_training_component_times=lambda t, batch=None: ComponentTimes(
            timestep={"video": t, "audio": t},
            next_timestep={"video": torch.zeros_like(t), "audio": torch.zeros_like(t)},
            sigma={"video": t / 1000.0, "audio": t / 1000.0},
            next_sigma={"video": torch.zeros_like(t), "audio": torch.zeros_like(t)},
        ),
        forward_state=_ltx_forward,
    )
    ltx_sched = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64, num_frames=9),
                sigma_start=1.0,
                sigma_end=0.5,
                num_steps=2,
                transition="corrected_noise",
                jump_spec=JumpOperatorSpec(upsample="tight_frame"),
            ),
            ScaleStage(
                geometry=ScaleGeometry(96, 96, num_frames=9),
                sigma_start="auto",
                sigma_end=0.0,
                num_steps=2,
                transition="corrected_noise",
                jump_spec=JumpOperatorSpec(upsample="tight_frame"),
            ),
        )
    )
    ltx_batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    ltx_batch["num_frames"] = 9
    ltx_batch["frame_rate"] = 24.0
    audio_init = torch.randn(1, 5, 8)
    ltx_init = LatentState({"video": torch.randn(1, 2 * 2 * 2, 4), "audio": audio_init.clone()})
    ltx_out = progressive_sample_latents(
        ltx_stub,
        ltx_batch,
        ltx_sched,
        initial_state=ltx_init,
        audio_clock="independent",
        generator=torch.Generator().manual_seed(9),
    )
    # 2 latent frames * (96/32) * (96/32) = 18 video tokens; audio untouched in shape and value (zero vel).
    assert ltx_out.components["video"].shape == (1, 18, 4)
    assert ltx_out.components["audio"].shape == audio_init.shape
    torch.testing.assert_close(ltx_out.components["audio"], audio_init)
    # Video rolls back at stage 1 (optimal for 3/2x at exit=0.5 is 1.5*0.5 / 1.25 = 0.6),
    # whereas independent audio clock stays strictly monotonic [1.0, 0.75, 0.5, 0.25].
    assert observed_video_sigmas[2] == pytest.approx(0.6, abs=1e-6)
    assert observed_audio_sigmas == pytest.approx([1.0, 0.75, 0.5, 0.25])
    # Clean renoise helper sanity check.
    up_clean = renoise_upscaled_clean(
        torch.ones(1, 2, 4, 4), (6, 6), sigma_next=0.0, mode="bicubic"
    )
    torch.testing.assert_close(up_clean, torch.ones(1, 2, 6, 6), atol=1e-5, rtol=1e-5)


def test_scale_stage_roundtrip_constant_frames_and_sigma_start_bounds():
    stage = ScaleStage(
        geometry=ScaleGeometry(64, 64, num_frames=9),
        sigma_start=0.75,
        sigma_end=0.25,
        num_steps=2,
        transition="corrected_noise",
        jump_spec=JumpOperatorSpec(upsample="area_beta", beta=0.4),
        clean_upsample_mode="bilinear",
    )
    restored = ScaleStage.from_dict(stage.to_identity_dict())
    assert restored == stage

    with pytest.raises(ValueError, match="cannot specify both"):
        ScaleStage.from_dict(
            {
                "height": 64,
                "width": 64,
                "sigma_start": 0.8,
                "sigma_end": 0.2,
                "jump_spec": {"upsample": "area"},
                "upsample_mode": "tight_frame",
            }
        )

    # Constant num_frames across spatial-only pyramid stages.
    with pytest.raises(ValueError, match="constant num_frames"):
        ScaleSchedule(
            (
                ScaleStage(ScaleGeometry(64, 64, num_frames=9), sigma_start=1.0, sigma_end=0.5),
                ScaleStage(ScaleGeometry(128, 128, num_frames=17), sigma_start=0.5, sigma_end=0.0),
            )
        )

    # corrected_noise on non-stage-0 requires sigma_start strictly < 1.0.
    with pytest.raises(ValueError, match="strictly in \\(0, 1\\)"):
        ScaleSchedule(
            (
                ScaleStage(
                    ScaleGeometry(64, 64),
                    sigma_start=1.0,
                    sigma_end=0.5,
                    transition="corrected_noise",
                ),
                ScaleStage(
                    ScaleGeometry(128, 128),
                    sigma_start=1.0,
                    sigma_end=0.0,
                    transition="corrected_noise",
                ),
            )
        )


def test_sp_aware_divisibility_and_wan22_ti2v_patch_stride():
    from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Adapter
    from flow_factory.models.wan.wan2_i2v import Wan2_I2V_Adapter
    from flow_factory.models.wan.wan2_t2v import Wan2_T2V_Adapter

    # 48x48 at stride 16 -> 3x3 = 9 tokens (odd).
    odd_sched = ScaleSchedule((ScaleStage(ScaleGeometry(48, 48), sigma_start=1.0, sigma_end=0.0),))
    # Without sequence parallelism, TP=2 does NOT shard tokens -> valid!
    validate_multiscale_schedule_for_adapter_class(
        SD3_5Adapter, odd_sched, tp_size=2, cp_size=1, sequence_parallel=False
    )
    # With sequence parallelism enabled, TP=2 DOES shard tokens -> must reject 9 % 2 != 0!
    with pytest.raises(ValueError, match="not divisible"):
        validate_multiscale_schedule_for_adapter_class(
            SD3_5Adapter, odd_sched, tp_size=2, cp_size=1, sequence_parallel=True
        )

    # Wan2.2 TI2V-5B: vae_scale_factor_spatial=16, patch_size=(1, 2, 2) -> required stride 32.
    wan5b_stub = SimpleNamespace(
        pipeline=SimpleNamespace(
            vae_scale_factor_spatial=16,
            transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
        )
    )
    for cls in (Wan2_T2V_Adapter, Wan2_I2V_Adapter):
        assert cls.multiscale_surface.resolve_latent_grid(
            wan5b_stub, ScaleGeometry(64, 64, num_frames=5)
        ) == (4, 4)
        with pytest.raises(ValueError, match="patch_size"):
            cls.multiscale_surface.resolve_latent_grid(
                wan5b_stub, ScaleGeometry(48, 48, num_frames=5)
            )


def test_progressive_sampling_preserves_initial_noise_variance_broadcast_cond_and_independent_audio():
    from dataclasses import replace as dc_replace

    from flow_factory.models.ltx2.ltx2_t2av import LTX2_T2AV_Adapter
    from flow_factory.models.wan.wan2_i2v import Wan2_I2V_Adapter

    # 1. Verify initial_geometry != stage0_geometry draws unit-variance noise (NOT area-averaged)
    # and restores Wan2.2 expanded single-frame broadcast latent_condition (B, C, 1, H, W).
    observed_stage0_var: list[float] = []

    def _wan_fwd(batch, state, times, **_kw):
        if not observed_stage0_var:
            # Measure active (unconditioned) frames variance at stage 0
            active = state.components["latent"][:, :, 1:]
            observed_stage0_var.append(float(active.var().item()))
        return SimpleNamespace(
            velocity=LatentState({"latent": torch.ones_like(state.components["latent"]) * 0.5})
        )

    wan_stub = SimpleNamespace(
        device=torch.device("cpu"),
        offline_training_forward_overrides={},
        multiscale_surface=Wan2_I2V_Adapter.multiscale_surface,
        pipeline=SimpleNamespace(
            vae_scale_factor_spatial=8,
            transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
        ),
        build_training_component_times=lambda t, batch=None: ComponentTimes(
            timestep={"latent": t},
            next_timestep={"latent": torch.zeros_like(t)},
            sigma={"latent": t / 1000.0},
            next_sigma={"latent": torch.zeros_like(t)},
        ),
        forward_state=_wan_fwd,
    )
    # Target template is 256x256 (32x32 latent), stage 0 is 64x64 (8x8 latent) -> 4x spatial downscale!
    # Old buggy area-downsampling would have shrunk variance by 1/16 = 0.0625; fresh noise stays ~1.0.
    wan_sched = ScaleSchedule(
        (
            ScaleStage(
                ScaleGeometry(64, 64, num_frames=5),
                sigma_start=1.0,
                sigma_end=0.5,
                num_steps=1,
                transition="re_noise_x0",
            ),
            ScaleStage(
                ScaleGeometry(128, 128, num_frames=5),
                sigma_start=0.5,
                sigma_end=0.0,
                num_steps=1,
                transition="re_noise_x0",
            ),
        )
    )
    # Expanded single-frame condition (B=2, C=16, T=1, H=32, W=32) + first_frame_mask (frame 0 = False)
    cond_1frame = torch.full((2, 16, 1, 32, 32), 3.25)
    mask_full = torch.ones((2, 1, 2, 32, 32), dtype=torch.bool)
    mask_full[:, :, 0] = False
    wan_batch = StackedSampleBatch([BaseSample(height=256, width=256) for _ in range(2)])
    wan_batch["latent_condition"] = cond_1frame
    wan_batch["first_frame_mask"] = mask_full
    wan_init = LatentState(
        {"latent": torch.randn(2, 16, 2, 32, 32)},
        active_masks={"latent": mask_full},
    )
    wan_out = progressive_sample_latents(
        wan_stub,
        wan_batch,
        wan_sched,
        initial_state=wan_init,
        initial_geometry=ScaleGeometry(256, 256, num_frames=5),
        generator=torch.Generator().manual_seed(123),
    )
    assert (
        0.75 < observed_stage0_var[0] < 1.25
    ), f"initial noise variance corrupted: {observed_stage0_var[0]}"
    # Conditioned frame 0 MUST equal 3.25 exactly after jumps and Euler steps.
    torch.testing.assert_close(
        wan_out.components["latent"][:, :, :1],
        torch.full((2, 16, 1, 16, 16), 3.25),
        atol=1e-5,
        rtol=1e-5,
    )

    # 2. Verify re_noise_x0 + audio_clock='independent' steps audio with Euler (ds = -0.5)
    # rather than projecting audio prematurely to x0 (s = 1.0)!
    audio_after_stage0: list[torch.Tensor] = []

    def _ltx_unpack(t, f, h, w, ps, pt):
        return t.reshape(t.shape[0], f, h, w, t.shape[-1]).permute(0, 4, 1, 2, 3).contiguous()

    def _ltx_pack(g, ps, pt):
        return g.permute(0, 2, 3, 4, 1).reshape(g.shape[0], -1, g.shape[1]).contiguous()

    def _ltx_re_noise_fwd(batch, state, times, **_kw):
        audio_after_stage0.append(state.components["audio"].clone())
        # Constant velocity = 2.0 on both video and audio.
        return SimpleNamespace(
            velocity=LatentState(
                {
                    "video": torch.full_like(state.components["video"], 2.0),
                    "audio": torch.full_like(state.components["audio"], 2.0),
                }
            )
        )

    ltx_indep = dc_replace(
        LTX2_T2AV_Adapter.multiscale_surface,
        supports_independent_non_spatial_clock=True,
    )
    ltx_stub = SimpleNamespace(
        device=torch.device("cpu"),
        offline_training_forward_overrides={},
        multiscale_surface=ltx_indep,
        pipeline=SimpleNamespace(
            vae_spatial_compression_ratio=32,
            vae_temporal_compression_ratio=8,
            transformer_spatial_patch_size=1,
            transformer_temporal_patch_size=1,
            _unpack_latents=_ltx_unpack,
            _pack_latents=_ltx_pack,
            transformer=SimpleNamespace(
                rope=SimpleNamespace(
                    prepare_video_coords=lambda b, f, h, w, dev, fps=24.0: torch.zeros(
                        b, f * h * w, 3, device=dev
                    )
                )
            ),
        ),
        build_training_component_times=lambda t, batch=None: ComponentTimes(
            timestep={"video": t, "audio": t},
            next_timestep={"video": torch.zeros_like(t), "audio": torch.zeros_like(t)},
            sigma={"video": t / 1000.0, "audio": t / 1000.0},
            next_sigma={"video": torch.zeros_like(t), "audio": torch.zeros_like(t)},
        ),
        forward_state=_ltx_re_noise_fwd,
    )
    re_sched = ScaleSchedule(
        (
            ScaleStage(
                ScaleGeometry(64, 64, num_frames=9),
                sigma_start=1.0,
                sigma_end=0.5,
                num_steps=1,
                transition="re_noise_x0",
            ),
            ScaleStage(
                ScaleGeometry(96, 96, num_frames=9),
                sigma_start=0.5,
                sigma_end=0.0,
                num_steps=1,
                transition="re_noise_x0",
            ),
        )
    )
    ltx_batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    ltx_batch["num_frames"] = 9
    ltx_batch["frame_rate"] = 24.0
    # Start audio at 10.0; total_steps=2 -> step 0 audio sigma: 1.0 -> 0.5 (ds=-0.5, v=2.0 -> 10.0 - 1.0 = 9.0).
    # Buggy x0 projection would have set audio to 10.0 - 1.0 * 2.0 = 8.0!
    ltx_out = progressive_sample_latents(
        ltx_stub,
        ltx_batch,
        re_sched,
        initial_state=LatentState(
            {"video": torch.zeros(1, 2 * 2 * 2, 4), "audio": torch.full((1, 5, 8), 10.0)}
        ),
        audio_clock="independent",
        generator=torch.Generator().manual_seed(7),
    )
    torch.testing.assert_close(audio_after_stage0[1], torch.full((1, 5, 8), 9.0))
    # Step 1 audio sigma: 0.5 -> 0.0 (ds=-0.5, v=2.0 -> 9.0 - 1.0 = 8.0).
    torch.testing.assert_close(ltx_out.components["audio"], torch.full((1, 5, 8), 8.0))


def test_pr3b_adapter_edge_contracts_sensenova_qwen21_kontext_edit_and_packed_masks():
    from flow_factory.models.flux.flux1_kontext import Flux1KontextAdapter
    from flow_factory.models.qwen_image.qwen_image_edit_plus import QwenImageEditPlusAdapter
    from flow_factory.models.qwen_image_21.qwen_image_21 import QwenImage21Adapter
    from flow_factory.models.sensenova.sensenova import SenseNovaAdapter

    # 1. SenseNova uses _base_model() (PEFT-safe) and allows U1.0 patch=14, merge=2 -> divisor=28.
    u10_sched = ScaleSchedule((ScaleStage(ScaleGeometry(56, 56), sigma_start=1.0, sigma_end=0.0),))
    validate_multiscale_schedule_for_adapter_class(SenseNovaAdapter, u10_sched)
    u10_stub = SimpleNamespace(
        _base_model=lambda: SimpleNamespace(patch_size=14, downsample_ratio=0.5)
    )
    assert SenseNovaAdapter.multiscale_surface.resolve_latent_grid(
        u10_stub, ScaleGeometry(56, 56)
    ) == (56, 56)
    with pytest.raises(ValueError, match="divisible by 28"):
        SenseNovaAdapter.multiscale_surface.resolve_latent_grid(u10_stub, ScaleGeometry(64, 64))

    # 2. Qwen-Image 2.1 enforces spatial_multiple=32 (vae_scale_factor=16 * 2).
    bad_qwen21 = ScaleSchedule((ScaleStage(ScaleGeometry(48, 48), sigma_start=1.0, sigma_end=0.0),))
    with pytest.raises(ValueError, match="spatial_multiple=32"):
        validate_multiscale_schedule_for_adapter_class(QwenImage21Adapter, bad_qwen21)

    # 3. Flux1Kontext rejects mismatched cross-sample reference latent_ids in B > 1 batches.
    kontext_batch = StackedSampleBatch([BaseSample(height=64, width=64) for _ in range(2)])
    ids0 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    ids1 = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    kontext_batch["latent_ids"] = torch.stack([ids0, ids1], dim=0)
    kontext_stub = SimpleNamespace(
        device=torch.device("cpu"),
        pipeline=SimpleNamespace(vae_scale_factor=8),
    )
    with pytest.raises(ValueError, match="identical reference latent_ids"):
        Flux1KontextAdapter.multiscale_surface.build_scale_forward_context(
            kontext_stub, kontext_batch, ScaleGeometry(32, 32)
        )

    # 4. QwenImageEditPlus rejects missing img_shapes when reference latents are present.
    edit_batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    edit_batch["image_latents"] = torch.zeros(1, 4, 16)
    edit_stub = SimpleNamespace(pipeline=SimpleNamespace(vae_scale_factor=8))
    with pytest.raises(ValueError, match="requires per-sample img_shapes"):
        QwenImageEditPlusAdapter.multiscale_surface.build_scale_forward_context(
            edit_stub, edit_batch, ScaleGeometry(32, 32)
        )

    # 5. Bagel packed layout transform, seq_len mismatch guard, and generation_input invalidation.
    import importlib.util

    if importlib.util.find_spec("flash_attn") is not None:
        from flow_factory.models.bagel.bagel import BagelAdapter

        bagel_stub = SimpleNamespace(
            pipeline=SimpleNamespace(
                bagel=SimpleNamespace(latent_downsample=16, latent_patch_size=2, latent_channel=4)
            )
        )
        bagel_surface = BagelAdapter.multiscale_surface
        # 32x32 -> 2x2 tokens (4 tokens), each token = 2*2*4 = 16 dims -> 64x64 -> 4x4 tokens (16 tokens)
        g0, g1 = ScaleGeometry(32, 32), ScaleGeometry(64, 64)
        st_out = bagel_surface.apply_spatial_transform(
            bagel_stub,
            LatentState({"latent": torch.ones(2, 4, 16)}),
            g0,
            g1,
            lambda grid, hw: resample_spatial_grid(grid, hw, mode="area"),
        )
        assert st_out.components["latent"].shape == (2, 16, 16)
        torch.testing.assert_close(st_out.components["latent"], torch.ones(2, 16, 16))
        with pytest.raises(ValueError, match="disagrees with source geometry"):
            bagel_surface.apply_spatial_transform(
                bagel_stub,
                LatentState({"latent": torch.ones(2, 9, 16)}),
                g0,
                g1,
                lambda grid, hw: resample_spatial_grid(grid, hw, mode="area"),
            )
        bagel_ctx = bagel_surface.build_scale_forward_context(
            bagel_stub,
            StackedSampleBatch([BaseSample(height=32, width=32)]),
            g1,
        )
        assert bagel_ctx["image_shape"] == (64, 64) and bagel_ctx["generation_input"] is None


def test_cross_paradigm_adapter_fixes_h3_aux_skip_and_flat_layout_and_qwen_offline_image_latents(
    monkeypatch,
):
    """Verify H3 skips __aux__ members, syncs flat+nested layout/geometry, and Qwen accepts 3D refs."""
    from flow_factory.models.minimax_h3.adapters import MiniMaxH3Ref2VAAdapter
    from flow_factory.models.model_bundle import AUXILIARY_MEMBER_PREFIX
    from flow_factory.models.qwen_image.qwen_image_edit_plus import QwenImageEditPlusAdapter

    # 1. H3 FSDP2 in-forward checkpointing skips __aux__* trainer heads (e.g. SwD discriminator).
    seen_components: list[torch.nn.Module] = []

    def _fake_install(comp: torch.nn.Module) -> int:
        seen_components.append(comp)
        return 1

    monkeypatch.setattr(
        "flow_factory.models.minimax_h3.adapters.install_h3_in_forward_block_checkpointing",
        _fake_install,
    )
    tx = torch.nn.Linear(4, 4)
    aux = torch.nn.Linear(4, 1)
    bundle = SimpleNamespace(
        members=torch.nn.ModuleDict({"transformer_ref": tx, f"{AUXILIARY_MEMBER_PREFIX}disc": aux})
    )
    h3_adapter = object.__new__(MiniMaxH3Ref2VAAdapter)
    assert h3_adapter.configure_fsdp2_in_forward_activation_checkpointing(bundle) == 1
    assert seen_components == [tx]

    # 2. H3 build_scale_forward_context syncs flat latent_height/width/indices + nested layout + geometry.
    cond_rows = 2
    target_rows_old = 4  # 1 frame * (4/2) * (4/2)
    pos_ids = torch.zeros((cond_rows + target_rows_old, 3), dtype=torch.float64)
    pos_ids[cond_rows:, 0] = 1.0
    token_tags = torch.zeros((cond_rows + target_rows_old,), dtype=torch.long)
    video_indices = torch.arange(cond_rows + target_rows_old, dtype=torch.long)
    layout = {
        "position_ids": pos_ids,
        "token_tags": token_tags,
        "video_indices": video_indices,
        "num_condition_video_rows": cond_rows,
    }
    h3_stub = SimpleNamespace(
        pipeline=SimpleNamespace(
            vae_spatial_compression_ratio=16,
            patch_size=(1, 2, 2),
            video_tag=1,
        )
    )
    batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    batch["layout"] = layout
    batch["position_ids"] = pos_ids
    batch["token_tags"] = token_tags
    batch["video_indices"] = video_indices
    batch["latent_height"] = 4
    batch["latent_width"] = 4
    batch["geometry"] = {"height": 64, "width": 64, "latent_height": 4, "latent_width": 4}
    rebuilt = MiniMaxH3Ref2VAAdapter.multiscale_surface.build_scale_forward_context(
        h3_stub, batch, ScaleGeometry(96, 128)
    )
    # New target rows: 1 * (6/2) * (8/2) = 12 -> total video_indices = 2 + 12 = 14
    assert rebuilt["latent_height"] == 6 and rebuilt["latent_width"] == 8
    assert rebuilt["video_indices"].shape == (14,)
    assert rebuilt["layout"]["video_indices"].shape == (14,)
    assert rebuilt["geometry"]["height"] == 96 and rebuilt["geometry"]["width"] == 128
    assert rebuilt["geometry"]["latent_height"] == 6 and rebuilt["geometry"]["latent_width"] == 8

    # 3. Qwen-Image-Edit-Plus forward accepts both online 2D and offline 3D (1, seq, C) image_latents.
    qwen = object.__new__(QwenImageEditPlusAdapter)
    seen_shapes: list[tuple[int, ...]] = []

    def _fake_qwen_inner(**kwargs):
        seen_shapes.append(tuple(kwargs["image_latents"].shape))
        return SimpleNamespace(to_dict=lambda: {"velocity": kwargs["latents"]})

    qwen._forward = _fake_qwen_inner
    qwen._select_sample_time = lambda t, idx, bsz, name: t
    t = torch.tensor([500.0])
    lat = torch.zeros(1, 4, 8)
    pe = torch.zeros(1, 2, 8)
    pm = torch.ones(1, 2, dtype=torch.long)
    shapes = [[(1, 2, 2), (1, 2, 2)]]
    for img_lat in ([torch.zeros(6, 8)], [torch.zeros(1, 6, 8)]):
        qwen.forward(
            t=t,
            latents=lat,
            prompt_embeds=pe,
            prompt_embeds_mask=pm,
            img_shapes=shapes,
            image_latents=img_lat,
        )
    assert seen_shapes == [(1, 6, 8), (1, 6, 8)]


def test_multiscale_core_fp32_autocast_immunity_schedule_guards_and_anchor_failfast():
    """Verify FP32 SeparableJump under BF16 autocast, strict schedule guards, and anchor restore."""
    from flow_factory.models.multiscale import (
        default_restore_conditioned_state,
        randn_for_generator,
    )

    # 1. SeparableJump math stays exact FP32 even under outer BF16 autocast.
    jump = get_separable_jump((6, 6), (9, 9), JumpOperatorSpec(upsample="tight_frame"))
    x = torch.randn(2, 4, 6, 6, dtype=torch.float32)
    y_fp32, s1 = jump.jump(x, exit_sigma=0.5, generator=torch.Generator().manual_seed(13))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_auto, s2 = jump.jump(x, exit_sigma=0.5, generator=torch.Generator().manual_seed(13))
    assert s1 == s2
    torch.testing.assert_close(y_fp32, y_auto, atol=0.0, rtol=0.0)

    # 2. Per-sample generator list produces identical rows independent of batch ordering.
    g_a = torch.Generator().manual_seed(101)
    g_b = torch.Generator().manual_seed(202)
    row_b_solo = randn_for_generator(
        (1, 4, 6, 6),
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=[torch.Generator().manual_seed(202)],
    )
    rows_ab = randn_for_generator(
        (2, 4, 6, 6), device=torch.device("cpu"), dtype=torch.float32, generator=[g_a, g_b]
    )
    torch.testing.assert_close(rows_ab[1:2], row_b_solo, atol=0.0, rtol=0.0)

    # 3. Pure-noise schedules reject sigma_start != 1.0 and infeasible integer jumps at parse time.
    with pytest.raises(ValueError, match="sigma_start == 1.0"):
        ScaleSchedule.from_sequence(
            [{"height": 64, "width": 64, "sigma_start": 0.8, "sigma_end": 0.0, "num_steps": 1}],
            require_initial_sigma_one=True,
        )
    with pytest.raises(ValueError, match="infeasible corrected_noise jump"):
        ScaleSchedule.from_sequence(
            [
                {"height": 256, "width": 256, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 1},
                {
                    "height": 512,
                    "width": 512,
                    "sigma_start": 0.55,
                    "sigma_end": 0.0,
                    "num_steps": 1,
                },
            ],
            default_transition="corrected_noise",
        )

    # 4. default_restore_conditioned_state restores anchor_state and fails fast when missing.
    mask = torch.ones(1, 2, 4, dtype=torch.bool)
    mask[:, 0, :] = False
    noisy = LatentState({"video": torch.zeros(1, 2, 4)}, active_masks={"video": mask})
    anchor = LatentState({"video": torch.full((1, 2, 4), 7.0)}, active_masks={"video": mask})
    batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    restored = default_restore_conditioned_state(
        None, noisy, batch, ScaleGeometry(64, 64), anchor_state=anchor
    )
    torch.testing.assert_close(restored.components["video"][:, 0, :], torch.full((1, 4), 7.0))
    torch.testing.assert_close(restored.components["video"][:, 1, :], torch.zeros(1, 4))
    with pytest.raises(ValueError, match="inactive conditioned coordinates"):
        default_restore_conditioned_state(None, noisy, batch, ScaleGeometry(64, 64))

    # 5. Explicit stage_batch['latent_condition'] takes precedence over anchor_state.
    batch_with_cond = StackedSampleBatch([BaseSample(height=64, width=64)])
    batch_with_cond["latent_condition"] = torch.full((1, 2, 4), 9.0)
    restored_cond = default_restore_conditioned_state(
        None, noisy, batch_with_cond, ScaleGeometry(64, 64), anchor_state=anchor
    )
    torch.testing.assert_close(restored_cond.components["video"][:, 0, :], torch.full((1, 4), 9.0))

    # 6. validate_and_sync_multiscale_target_geometry rejects floats and accepts 1-elem resolution.
    from flow_factory.hparams.training_args._multiscale import (
        validate_and_sync_multiscale_target_geometry,
    )

    sched_1024 = ScaleSchedule.from_sequence(
        [{"height": 1024, "width": 1024, "sigma_start": 1.0, "sigma_end": 0.0, "num_steps": 1}],
        default_transition="re_noise_x0",
    )
    ns_float = SimpleNamespace(resolution=None, height=1024.5, width=None, num_frames=None)
    with pytest.raises((TypeError, ValueError)):
        validate_and_sync_multiscale_target_geometry(ns_float, sched_1024)
    ns_one = SimpleNamespace(resolution=[1024], height=None, width=None, num_frames=None)
    validate_and_sync_multiscale_target_geometry(ns_one, sched_1024)
    assert ns_one.resolution == (1024, 1024)

    # 7. Loaded-adapter TP/CP check rejects Wan2.2 TI2V-5B 96x96x9 (27 tokens) under TP=2 SP.
    from flow_factory.models.multiscale import (
        make_grid_multiscale_surface,
        resolve_schedule_for_adapter,
    )

    ti2v_stub = SimpleNamespace(
        sequence_parallel_by_default=False,
        multiscale_surface=make_grid_multiscale_surface(
            vae_scale_attr="vae_scale_factor_spatial",
            spatial_multiple=16,
            token_stride=16,
            temporal_stride=4,
            check_transformer_patch_size=True,
        ),
        pipeline=SimpleNamespace(
            vae_scale_factor_spatial=16,
            vae_scale_factor_temporal=4,
            transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
        ),
        config=SimpleNamespace(
            parallelism_args=SimpleNamespace(
                effective_tensor_parallel_size=2,
                effective_context_parallel_size=1,
                sequence_parallel=True,
            )
        ),
    )
    sched_27 = ScaleSchedule.from_sequence(
        [
            {
                "height": 96,
                "width": 96,
                "num_frames": 9,
                "sigma_start": 1.0,
                "sigma_end": 0.0,
                "num_steps": 1,
            }
        ],
        default_transition="re_noise_x0",
    )
    with pytest.raises(ValueError, match="loaded token count 27"):
        resolve_schedule_for_adapter(ti2v_stub, sched_27)
    # When adapter defaults SP off (SimpleNamespace lacks sequence_parallel_plan) and sp=None,
    # TP=2 does NOT shard tokens so 27 tokens is accepted.
    ti2v_stub.config.parallelism_args.sequence_parallel = None
    assert resolve_schedule_for_adapter(ti2v_stub, sched_27).num_stages == 1


def test_minimax_h3_fl2va_and_t2va_layout_rebuild_matches_official_diffusers_bit_for_bit():
    """H3 multi-scale context rebuild matches PrepareLayoutStep on audio width RoPE & FL2VA keyframes."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

    from flow_factory.models.minimax_h3.adapters import MiniMaxH3FL2VAAdapter

    text_tags = torch.ones((5,), dtype=torch.long)
    patch_size = (1, 2, 2)
    # Build official FL2VA layout at 256x256 (16x16 latents -> 8x8 = 64 rows/frame) with 1 first keyframe.
    pos_256, tags_256, vid_256, aud_256, txt_256, cv_256, ca_256 = (
        MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_token_tags=text_tags,
            num_latent_frames=4,
            latent_height=16,
            latent_width=16,
            num_audio_latents=6,
            patch_size=patch_size,
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
            keyframe_anchors=("first",),
        )
    )
    # Official ground truth at 128x128 (8x8 latents -> 4x4 = 16 rows/frame).
    pos_128, tags_128, vid_128, aud_128, txt_128, cv_128, ca_128 = (
        MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_token_tags=text_tags,
            num_latent_frames=4,
            latent_height=8,
            latent_width=8,
            num_audio_latents=6,
            patch_size=patch_size,
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
            keyframe_anchors=("first",),
        )
    )
    assert cv_256 == 64 and cv_128 == 16

    fl2va_stub = SimpleNamespace(
        workflow="fl2va",
        pipeline=SimpleNamespace(
            vae_spatial_compression_ratio=16,
            patch_size=patch_size,
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
        ),
    )
    batch = StackedSampleBatch([BaseSample(height=256, width=256)])
    batch["num_frames"] = 124
    batch["layout"] = {
        "position_ids": pos_256,
        "token_tags": tags_256,
        "video_indices": vid_256,
        "audio_indices": aud_256,
        "text_indices": txt_256,
        "num_condition_video_rows": cv_256,
        "num_condition_audio_rows": ca_256,
    }
    batch["condition_prefixes"] = {
        "video": torch.full((1, 64, 96), 3.0),
        "audio": torch.zeros((1, 0, 8)),
    }

    rebuilt = MiniMaxH3FL2VAAdapter.multiscale_surface.build_scale_forward_context(
        fl2va_stub, batch, ScaleGeometry(128, 128, num_frames=120)
    )
    # 1. Exact bit-for-bit match on position_ids (incl. audio width RoPE!), tags, indices, cond_video=16.
    torch.testing.assert_close(rebuilt["layout"]["position_ids"], pos_128, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rebuilt["layout"]["token_tags"], tags_128, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rebuilt["layout"]["video_indices"], vid_128, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rebuilt["layout"]["audio_indices"], aud_128, atol=0.0, rtol=0.0)
    assert rebuilt["layout"]["num_condition_video_rows"] == cv_128 == 16
    # 2. FL2VA keyframe condition_prefixes['video'] resampled from 64 -> 16 rows preserving constant value.
    assert rebuilt["condition_prefixes"]["video"].shape == (1, 16, 96)
    torch.testing.assert_close(rebuilt["condition_prefixes"]["video"], torch.full((1, 16, 96), 3.0))
    # 3. Already-VAE-aligned num_frames=124 on batch is preserved rather than overwritten by raw 120.
    assert rebuilt["num_frames"] == 124

    # 4. Ref2VA bit-for-bit parity with official MiniMaxH3Ref2VAPrepareLayoutStep when video ref
    #    has the SAME 16x16 latent width as the original target and target shrinks to 8x8!
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3Ref2VAPrepareLayoutStep,
    )

    from flow_factory.models.minimax_h3.adapters import MiniMaxH3Ref2VAAdapter
    from flow_factory.models.model_bundle import ModelBundle, auxiliary_member_key

    refs = [
        SimpleNamespace(kind="video", has_audio=True),
        SimpleNamespace(kind="audio", has_audio=True),
    ]
    ref_cond_latents = [torch.zeros(1, 24, 2, 16, 16)]
    ref_aud_latents = [torch.zeros(8, 8), torch.zeros(6, 8)]
    r_pos_256, r_tags_256, r_vid_256, r_aud_256, r_txt_256, r_cv_256, r_ca_256 = (
        MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            text_token_tags=text_tags,
            references=refs,
            condition_latents=ref_cond_latents,
            audio_condition_latents=ref_aud_latents,
            num_latent_frames=4,
            latent_height=16,
            latent_width=16,
            num_audio_latents=6,
            patch_size=patch_size,
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
        )
    )
    r_pos_128, r_tags_128, r_vid_128, r_aud_128, r_txt_128, r_cv_128, r_ca_128 = (
        MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            text_token_tags=text_tags,
            references=refs,
            condition_latents=ref_cond_latents,
            audio_condition_latents=ref_aud_latents,
            num_latent_frames=4,
            latent_height=8,
            latent_width=8,
            num_audio_latents=6,
            patch_size=patch_size,
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
        )
    )
    ref_stub = SimpleNamespace(
        workflow="ref2va",
        pipeline=SimpleNamespace(
            vae_spatial_compression_ratio=16,
            patch_size=patch_size,
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
        ),
    )
    ref_batch = StackedSampleBatch([BaseSample(height=256, width=256)])
    ref_batch["layout"] = {
        "position_ids": r_pos_256,
        "token_tags": r_tags_256,
        "video_indices": r_vid_256,
        "audio_indices": r_aud_256,
        "text_indices": r_txt_256,
        "num_condition_video_rows": r_cv_256,
        "num_condition_audio_rows": r_ca_256,
    }
    rebuilt_ref = MiniMaxH3Ref2VAAdapter.multiscale_surface.build_scale_forward_context(
        ref_stub, ref_batch, ScaleGeometry(128, 128)
    )
    torch.testing.assert_close(rebuilt_ref["layout"]["position_ids"], r_pos_128, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rebuilt_ref["layout"]["token_tags"], r_tags_128, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        rebuilt_ref["layout"]["video_indices"], r_vid_128, atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        rebuilt_ref["layout"]["audio_indices"], r_aud_128, atol=0.0, rtol=0.0
    )

    # 4b. Reversed Ref2VA order [audio, video_with_audio] (adjacent ref audio spans) matches bit-exact.
    rev_refs = [
        SimpleNamespace(kind="audio", has_audio=True),
        SimpleNamespace(kind="video", has_audio=True),
    ]
    rev_aud_latents = [torch.zeros(6, 8), torch.zeros(8, 8)]
    rev_p256, rev_t256, rev_v256, rev_a256, rev_x256, rev_cv256, rev_ca256 = (
        MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            text_token_tags=text_tags,
            references=rev_refs,
            condition_latents=ref_cond_latents,
            audio_condition_latents=rev_aud_latents,
            num_latent_frames=4,
            latent_height=16,
            latent_width=16,
            num_audio_latents=6,
            patch_size=patch_size,
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
        )
    )
    rev_p128, rev_t128, rev_v128, rev_a128, _, _, _ = (
        MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            text_token_tags=text_tags,
            references=rev_refs,
            condition_latents=ref_cond_latents,
            audio_condition_latents=rev_aud_latents,
            num_latent_frames=4,
            latent_height=8,
            latent_width=8,
            num_audio_latents=6,
            patch_size=patch_size,
            audio_channels=2,
            audio_tag=2,
            video_tag=0,
        )
    )
    rev_batch = StackedSampleBatch([BaseSample(height=256, width=256)])
    rev_batch["layout"] = {
        "position_ids": rev_p256,
        "token_tags": rev_t256,
        "video_indices": rev_v256,
        "audio_indices": rev_a256,
        "text_indices": rev_x256,
        "num_condition_video_rows": rev_cv256,
        "num_condition_audio_rows": rev_ca256,
    }
    rebuilt_rev = MiniMaxH3Ref2VAAdapter.multiscale_surface.build_scale_forward_context(
        ref_stub, rev_batch, ScaleGeometry(128, 128)
    )
    torch.testing.assert_close(rebuilt_rev["layout"]["position_ids"], rev_p128, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rebuilt_rev["layout"]["token_tags"], rev_t128, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rebuilt_rev["layout"]["video_indices"], rev_v128, atol=0.0, rtol=0.0)
    torch.testing.assert_close(rebuilt_rev["layout"]["audio_indices"], rev_a128, atol=0.0, rtol=0.0)

    # 5. Real ModelBundle primary_members() works with H3 FSDP2 checkpointing.
    real_bundle = ModelBundle(
        {
            "transformer_ref": torch.nn.Linear(4, 4),
            auxiliary_member_key("disc"): torch.nn.Linear(4, 1),
        }
    )
    assert list(real_bundle.primary_members().keys()) == ["transformer_ref"]

    # 6. LTX-2 I2AV restore_condition prefers explicit stage_batch condition over anchor_state.
    from flow_factory.models.ltx2.ltx2_i2av import LTX2_I2AV_Adapter

    ltx_mask = torch.ones((1, 4, 1), dtype=torch.bool)
    ltx_mask[:, 0, :] = False
    ltx_state = LatentState({"video": torch.zeros(1, 4, 8)}, active_masks={"video": ltx_mask})
    ltx_anchor = LatentState(
        {"video": torch.full((1, 4, 8), 3.0)}, active_masks={"video": ltx_mask}
    )
    ltx_batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    ltx_batch["latent_condition"] = torch.full((1, 4, 8), 7.0)
    ltx_out = LTX2_I2AV_Adapter.multiscale_surface.restore_conditioned_state(
        None, ltx_state, ltx_batch, ScaleGeometry(64, 64), anchor_state=ltx_anchor
    )
    torch.testing.assert_close(ltx_out.components["video"][:, 0], torch.full((1, 8), 7.0))

    # 7. Qwen-Image-Edit-Plus resolves non-square reference aspect ratio to exact packed token grid.
    from flow_factory.models.multiscale import resolve_effective_schedule_for_batch
    from flow_factory.models.qwen_image.qwen_image_edit_plus import QwenImageEditPlusAdapter

    qwen_stub = SimpleNamespace(
        multiscale_surface=QwenImageEditPlusAdapter.multiscale_surface,
        pipeline=SimpleNamespace(vae_scale_factor=8),
    )
    q_sched = ScaleSchedule.from_sequence(
        [
            {"height": 256, "width": 256, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 1},
            {"height": 512, "width": 512, "sigma_start": 0.5, "sigma_end": 0.0, "num_steps": 1},
        ],
        default_transition="re_noise_x0",
    )
    eff = resolve_effective_schedule_for_batch(
        qwen_stub, q_sched, {"condition_image_sizes": [[(1024, 512)]]}
    )
    assert (eff.stages[0].geometry.height, eff.stages[0].geometry.width) == (192, 352)
    assert (eff.stages[1].geometry.height, eff.stages[1].geometry.width) == (352, 736)
    # Also handles tensor-backed sizes and img_shapes-only stacked eval batches cleanly.
    eff_t = resolve_effective_schedule_for_batch(
        qwen_stub, q_sched, {"condition_image_sizes": torch.tensor([[[1024, 512]]])}
    )
    assert (eff_t.stages[1].geometry.height, eff_t.stages[1].geometry.width) == (352, 736)
    eff_s = resolve_effective_schedule_for_batch(
        qwen_stub, q_sched, {"img_shapes": [[(1, 22, 46), (1, 32, 64)]]}
    )
    assert (eff_s.stages[1].geometry.height, eff_s.stages[1].geometry.width) == (352, 736)
