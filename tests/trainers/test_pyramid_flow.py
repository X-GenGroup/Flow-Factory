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

"""Unit, mathematical, and config contracts for PyramidFlowTrainer."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from flow_factory.contracts import MediaType
from flow_factory.data_utils.offline_dataset import DecodedMedia
from flow_factory.hparams import Arguments, PyramidFlowTrainingArguments
from flow_factory.models.ltx2.ltx2_t2av import LTX2_T2AV_Adapter
from flow_factory.models.minimax_h3.adapters import MiniMaxH3T2VAAdapter
from flow_factory.models.multiscale import (
    JumpOperatorSpec,
    ScaleGeometry,
    ScaleSchedule,
    ScaleStage,
    get_separable_jump,
    make_grid_multiscale_surface,
)
from flow_factory.samples import LatentState
from flow_factory.trainers.common.flow_matching import flow_matching_per_sample_loss
from flow_factory.trainers.offline.pyramid_flow import (
    PyramidFlowTrainer,
    build_pyramid_stage_training_batch,
    resize_decoded_media_batch,
)
from flow_factory.trainers.registry import get_trainer_class


def _grid_adapter(*, velocity_direction: str = "noise"):
    from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Adapter

    adapter = object.__new__(SD3_5Adapter)
    adapter.flow_velocity_direction = velocity_direction
    adapter.trajectory_component_order = ("latent",)
    adapter.multiscale_surface = make_grid_multiscale_surface(
        vae_scale_attr="vae_scale_factor", spatial_multiple=16, token_stride=16
    )
    adapter.pipeline = SimpleNamespace(vae_scale_factor=8)
    return adapter


def test_pyramid_flow_registry_and_example_configs_parse_and_validate():
    assert get_trainer_class("pyramid-flow") is PyramidFlowTrainer
    examples_root = Path(__file__).resolve().parents[2] / "examples" / "pyramid_flow"
    configs = sorted(examples_root.rglob("*.yaml"))
    assert len(configs) == 3
    for path in configs:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        args = Arguments.from_dict(raw)
        assert isinstance(args.training_args, PyramidFlowTrainingArguments)
        assert args.training_args.requires_ref_model is False
        PyramidFlowTrainer.validate_training_arguments_contract(args.training_args)


def test_pyramid_flow_args_reject_illegal_operator_and_schedule_configs(tmp_path):
    with pytest.raises(ValueError, match="beta is required"):
        PyramidFlowTrainingArguments(upsample_mode="area_beta")
    with pytest.raises(ValueError, match="only valid when"):
        PyramidFlowTrainingArguments(upsample_mode="tight_frame", upsample_beta=0.5)
    with pytest.raises(ValueError, match="stage_sampling_weights length"):
        PyramidFlowTrainingArguments(stage_sampling_weights=(1.0,))
    with pytest.raises(ValueError, match="transition_mode='corrected_noise'"):
        PyramidFlowTrainingArguments(transition_mode="re_noise_x0")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="terminal stage sigma_end == 0.0"):
        PyramidFlowTrainingArguments(
            scale_schedule=[{"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.1}]
        )
    with pytest.raises(ValueError, match="disagrees with scale_schedule"):
        PyramidFlowTrainingArguments(
            resolution=(128, 128),
            scale_schedule=[{"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.0}],
        )
    with pytest.raises(ValueError, match="spatial_multiple=16"):
        Arguments.from_dict(
            {
                "model": {"model_type": "sd3-5", "model_name_or_path": "/tmp/stub"},
                "train": {
                    "trainer_type": "pyramid-flow",
                    "scale_schedule": [
                        {"height": 60, "width": 64, "sigma_start": 1.0, "sigma_end": 0.0}
                    ],
                },
                "data": {
                    "datasets": [
                        {"name": "d", "dataset_dir": "dataset/sft_sd3_5", "train": {"weight": 1}}
                    ]
                },
                "log": {"save_dir": str(tmp_path)},
            }
        )
    with pytest.raises(ValueError, match="audio_clock='independent'"):
        Arguments.from_dict(
            {
                "model": {"model_type": "ltx2_t2av", "model_name_or_path": "/tmp/stub"},
                "train": {
                    "trainer_type": "pyramid-flow",
                    "audio_clock": "independent",
                    "frame_rate": 24.0,
                    "scale_schedule": [
                        {
                            "height": 64,
                            "width": 64,
                            "num_frames": 9,
                            "sigma_start": 1.0,
                            "sigma_end": 0.0,
                        }
                    ],
                },
                "data": {
                    "datasets": [
                        {"name": "d", "dataset_dir": "dataset/ltx2_av_sft", "train": {"weight": 1}}
                    ]
                },
                "log": {"save_dir": str(tmp_path)},
            }
        )


@pytest.mark.parametrize(
    "upsample_mode,beta", [("area", None), ("tight_frame", None), ("area_beta", 0.5)]
)
@pytest.mark.parametrize("velocity_direction", ["noise", "data"])
def test_pyramid_stage_endpoints_and_exact_ode_integration(upsample_mode, beta, velocity_direction):
    # Rational 3/2x jump: 64 -> 96 (8x8 -> 12x12 latents).
    adapter = _grid_adapter(velocity_direction=velocity_direction)
    spec = JumpOperatorSpec(upsample=upsample_mode, beta=beta)
    schedule = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64),
                sigma_start=1.0,
                sigma_end=0.5,
                transition="corrected_noise",
                jump_spec=spec,
            ),
            ScaleStage(
                geometry=ScaleGeometry(96, 96),
                sigma_start="auto",
                sigma_end=0.0,
                transition="corrected_noise",
                jump_spec=spec,
            ),
        )
    )
    torch.manual_seed(11)
    x0_full = torch.randn(2, 4, 12, 12)
    clean_state = LatentState({"latent": x0_full})

    # Verify stage 1 straight-line ODE integrates from exact x_start (u=0) to exact x_end (u=1).
    u_zero = torch.zeros(2)
    u_one = torch.ones(2)
    g1 = torch.Generator().manual_seed(99)
    g2 = torch.Generator().manual_seed(99)
    noised_start, times_start = build_pyramid_stage_training_batch(
        adapter, clean_state, schedule, stage_index=1, local_u=u_zero, noise_generator=g1
    )
    noised_end, times_end = build_pyramid_stage_training_batch(
        adapter, clean_state, schedule, stage_index=1, local_u=u_one, noise_generator=g2
    )
    x_start = noised_start.state
    v_target = noised_start.target_velocity
    v_target_2 = noised_end.target_velocity
    # Velocity target is constant along the straight-line path for fixed noise.
    torch.testing.assert_close(v_target.components["latent"], v_target_2.components["latent"])
    # For 3/2x at exit=0.5, optimal sigma_start = 1.5*0.5 / (1 + 0.5*0.5) = 0.6.
    torch.testing.assert_close(times_start.sigma["latent"], torch.full((2,), 0.6))
    torch.testing.assert_close(times_end.sigma["latent"], torch.zeros(2))
    # Euler step across the whole stage from sigma_start -> sigma_end recovers exact x_end == x0_full!
    sign = 1.0 if velocity_direction == "noise" else -1.0
    ds = 0.0 - 0.6
    integrated = x_start.components["latent"] + sign * ds * v_target.components["latent"]
    torch.testing.assert_close(integrated, x0_full, atol=1e-5, rtol=1e-5)

    # Confirm blurred start anchor matches inference jump.up(down(x0)) identically (Lemma 4.1).
    jump = get_separable_jump((8, 8), (12, 12), spec)
    expected_blur = jump.up(jump.down(x0_full))
    g3 = torch.Generator().manual_seed(99)
    z = torch.randn(x0_full.shape, generator=g3)
    torch.testing.assert_close(
        x_start.components["latent"],
        0.4 * expected_blur + 0.6 * z,
        atol=1e-5,
        rtol=1e-5,
    )


def test_pyramid_active_masks_isolate_conditioned_frames_and_use_adapter_reducer():
    adapter = _grid_adapter()
    schedule = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64),
                sigma_start=1.0,
                sigma_end=0.5,
                transition="corrected_noise",
            ),
            ScaleStage(
                geometry=ScaleGeometry(128, 128),
                sigma_start="auto",
                sigma_end=0.0,
                transition="corrected_noise",
            ),
        )
    )
    x0 = torch.randn(2, 4, 2, 16, 16)
    mask = torch.ones(2, 1, 2, 16, 16, dtype=torch.bool)
    mask[:, :, 0] = False  # frame 0 fixed clean condition
    clean = LatentState({"latent": x0}, active_masks={"latent": mask})

    noised, _ = build_pyramid_stage_training_batch(
        adapter,
        clean,
        schedule,
        stage_index=1,
        local_u=torch.tensor([0.3, 0.7]),
        noise_generator=torch.Generator().manual_seed(5),
    )
    # Fixed frame 0 stays clean x0 untouched.
    torch.testing.assert_close(noised.state.components["latent"][:, :, 0], x0[:, :, 0])

    # Canonical flow_matching_per_sample_loss masks frame 0 cleanly with zero gradient leak.
    pred = torch.randn_like(x0, requires_grad=True)
    loss = flow_matching_per_sample_loss(adapter, LatentState({"latent": pred}), noised).mean()
    (grad,) = torch.autograd.grad(loss, pred)
    assert torch.count_nonzero(grad[:, :, 0]) == 0
    assert torch.count_nonzero(grad[:, :, 1]) > 0


def test_resize_decoded_media_batch_handles_image_video_and_audio_cleanly():
    img = Image.new("RGB", (96, 96), color=(100, 150, 200))
    vid_arr = np.full((3, 96, 96, 3), 128, dtype=np.uint8)
    audio_wav = torch.zeros(2, 1600)
    batch = (
        (DecodedMedia(type=MediaType.IMAGE, path="a.png", payload=img),),
        (
            DecodedMedia(type=MediaType.VIDEO, path="v.mp4", payload=vid_arr, fps=24.0),
            DecodedMedia(type=MediaType.AUDIO, path="a.wav", payload=audio_wav, sample_rate=16000),
        ),
    )
    resized = resize_decoded_media_batch(batch, ScaleGeometry(64, 48))
    assert isinstance(resized, tuple) and len(resized) == 2
    assert isinstance(resized[0][0], DecodedMedia)
    assert isinstance(resized[0][0].payload, Image.Image)
    assert resized[0][0].payload.size == (48, 64)
    assert resized[1][0].payload.shape == (3, 64, 48, 3)
    assert resized[1][0].fps == 24.0
    assert resized[1][1].payload is audio_wav and resized[1][1].sample_rate == 16000

    # Also verify pixel_encode clean_prev_state passes directly into stage-k jump anchor.
    adapter = _grid_adapter()
    schedule = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64),
                sigma_start=1.0,
                sigma_end=0.5,
                transition="corrected_noise",
            ),
            ScaleStage(
                geometry=ScaleGeometry(128, 128),
                sigma_start="auto",
                sigma_end=0.0,
                transition="corrected_noise",
            ),
        )
    )
    clean_k = LatentState({"latent": torch.ones(1, 4, 16, 16)})
    clean_prev = LatentState({"latent": torch.full((1, 4, 8, 8), 5.0)})
    noised_px, _ = build_pyramid_stage_training_batch(
        adapter,
        clean_k,
        schedule,
        stage_index=1,
        local_u=torch.zeros(1),
        noise_generator=torch.Generator().manual_seed(7),
        clean_prev_state=clean_prev,
    )
    z = torch.randn((1, 4, 16, 16), generator=torch.Generator().manual_seed(7))
    # For 2x at exit=0.5: optimal sigma_start = 2*0.5 / (1 + 1*0.5) = 2/3.
    expected_start = (1.0 - 2.0 / 3.0) * torch.full((1, 4, 16, 16), 5.0) + (2.0 / 3.0) * z
    torch.testing.assert_close(
        noised_px.state.components["latent"], expected_start, atol=1e-5, rtol=1e-5
    )


def test_pyramid_audio_video_mixed_and_shared_clocks():
    # LTX-2 defaults to shared clock (audio_clock='auto' -> shared); independent raises fail-fast.
    ltx_stub = SimpleNamespace(
        flow_velocity_direction="noise",
        multiscale_surface=LTX2_T2AV_Adapter.multiscale_surface,
        pipeline=SimpleNamespace(
            vae_spatial_compression_ratio=32,
            vae_temporal_compression_ratio=8,
            transformer_spatial_patch_size=1,
            transformer_temporal_patch_size=1,
            _unpack_latents=lambda x, f, h, w, ps, pt: x.view(x.shape[0], f, h, w, -1).permute(
                0, 4, 1, 2, 3
            ),
            _pack_latents=lambda x, ps, pt: x.permute(0, 2, 3, 4, 1).reshape(
                x.shape[0], -1, x.shape[1]
            ),
        ),
    )
    ltx_sched = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64, num_frames=9),
                sigma_start=1.0,
                sigma_end=0.5,
                transition="corrected_noise",
            ),
            ScaleStage(
                geometry=ScaleGeometry(128, 128, num_frames=9),
                sigma_start="auto",
                sigma_end=0.0,
                transition="corrected_noise",
            ),
        )
    )
    ltx_clean = LatentState({"video": torch.randn(1, 2 * 4 * 4, 4), "audio": torch.randn(1, 6, 8)})
    _, times_shared = build_pyramid_stage_training_batch(
        ltx_stub,
        ltx_clean,
        ltx_sched,
        stage_index=1,
        local_u=torch.tensor([0.5]),
        audio_u=torch.tensor([0.2]),
        audio_clock="auto",
    )
    torch.testing.assert_close(times_shared.sigma["video"], times_shared.sigma["audio"])
    with pytest.raises(ValueError, match="does not support independent non-spatial timesteps"):
        build_pyramid_stage_training_batch(
            ltx_stub,
            ltx_clean,
            ltx_sched,
            stage_index=1,
            local_u=torch.tensor([0.5]),
            audio_clock="independent",
        )

    # MiniMax H3 supports independent audio clock natively.
    h3_stub = SimpleNamespace(
        flow_velocity_direction="data",
        multiscale_surface=MiniMaxH3T2VAAdapter.multiscale_surface,
        pipeline=SimpleNamespace(vae_spatial_compression_ratio=16),
    )
    h3_sched = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64),
                sigma_start=1.0,
                sigma_end=0.5,
                transition="corrected_noise",
            ),
            ScaleStage(
                geometry=ScaleGeometry(128, 128),
                sigma_start="auto",
                sigma_end=0.0,
                transition="corrected_noise",
            ),
        )
    )
    h3_clean = LatentState({"video": torch.randn(1, 2 * 4 * 4, 96), "audio": torch.randn(1, 5, 16)})
    _, times_indep = build_pyramid_stage_training_batch(
        h3_stub,
        h3_clean,
        h3_sched,
        stage_index=1,
        local_u=torch.tensor([0.5]),
        audio_u=torch.tensor([0.2]),
        audio_clock="auto",
    )
    assert times_indep.sigma["video"].item() == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert times_indep.sigma["audio"].item() == pytest.approx(0.8, abs=1e-5)


def test_pyramid_flow_sample_batch_routes_standard_evaluate_and_records_clean_dropout_rate(
    monkeypatch,
):
    """Standard evaluate() calls sample_batch() without is_eval and gets progressive 1024px output."""
    from collections import defaultdict
    from dataclasses import dataclass
    from typing import Optional

    from flow_factory.samples import BaseSample
    from flow_factory.trainers.abc import BaseTrainer

    @dataclass
    class _ImgSample(BaseSample):
        image: Optional[torch.Tensor] = None

    trainer = object.__new__(PyramidFlowTrainer)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), sync_gradients=True)
    trainer.training_args = PyramidFlowTrainingArguments(
        scale_schedule=(
            {"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 2},
            {"height": 128, "width": 128, "sigma_start": "auto", "sigma_end": 0.0, "num_steps": 2},
        )
    )
    trainer.eval_args = SimpleNamespace(guidance_scale=4.5, seed=42)

    init_calls = []
    prog_calls = []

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
    from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Adapter

    trainer.adapter = SimpleNamespace(
        multiscale_surface=SD3_5Adapter.multiscale_surface,
        pipeline=SimpleNamespace(vae_scale_factor=8),
        decode_latents=lambda lat, output_type="pt": torch.full(
            (lat.shape[0], 3, 128, 128), 0.5, dtype=torch.float32
        ),
    )

    def _fake_sample_progressive(
        stacked, init_state, *, initial_geometry, generator, forward_kwargs
    ):
        prog_calls.append(
            (initial_geometry, tuple(init_state.components["latent"].shape), forward_kwargs)
        )
        return LatentState({"latent": torch.ones(len(stacked["prompt"]), 4, 16, 16)})

    trainer.sample_progressive = _fake_sample_progressive

    buffered = []
    buf = SimpleNamespace(add_samples=lambda xs: buffered.extend(xs))
    out = trainer.sample_batch(
        {"prompt": ["a", "b"]},
        reward_buffer=buf,
        compute_log_prob=False,
        generator=[torch.Generator().manual_seed(7), torch.Generator().manual_seed(8)],
        trajectory_indices=None,
    )
    assert len(init_calls) == 1
    assert init_calls[0]["initial_state_only"] is True
    assert init_calls[0]["trajectory_indices"] == [0]
    assert init_calls[0]["height"] == 64 and init_calls[0]["width"] == 64
    assert prog_calls == [(ScaleGeometry(64, 64), (2, 4, 8, 8), {"guidance_scale": 4.5})]
    assert len(out) == 2 and len(buffered) == 2
    assert all(s.height == 128 and s.width == 128 and s.all_latents is None for s in out)
    assert all(
        isinstance(s.image, torch.Tensor) and tuple(s.image.shape) == (3, 128, 128) for s in out
    )

    metrics = defaultdict(list)
    trainer._record_condition_metrics(
        metrics,
        batch=None,
        masks=[("text",), (), (), ("text",)],
        loss=torch.tensor(1.0),
    )
    assert list(metrics.keys()) == ["condition_dropout_rate"]
    assert metrics["condition_dropout_rate"][0].item() == pytest.approx(0.5)


def test_offline_dataset_validates_arrow_condition_ids_columnwise(tmp_path):
    """Arrow-backed condition caches must validate IDs via column access without row deserialization."""
    from PIL import Image

    from flow_factory.data_utils.offline_dataset import (
        OFFLINE_CONDITION_ID_COLUMN,
        OfflineDataset,
        compute_offline_condition_id,
    )
    from flow_factory.data_utils.schema import normalize_v2_record

    img_path = tmp_path / "img.png"
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(img_path)
    rec = normalize_v2_record(
        {
            "schema_version": 2,
            "input": {"prompt": "a blue box"},
            "supervision": {
                "type": "demonstration",
                "target": {"media": [{"type": "image", "path": str(img_path)}]},
            },
        },
        dataset_dir=tmp_path,
    )
    cid = compute_offline_condition_id(rec, index=0, source_name="src")

    class _ColumnCache:
        column_names = [OFFLINE_CONDITION_ID_COLUMN, "prompt_embeds"]

        def __len__(self):
            return 1

        def __getitem__(self, key):
            if key == OFFLINE_CONDITION_ID_COLUMN:
                return [cid]
            raise AssertionError(f"row-wise access {key!r} must not occur during __init__")

    ds = OfflineDataset(
        [rec],
        _ColumnCache(),
        source_name="src",
        source_id=0,
        supervision_type="demonstration",
    )
    assert len(ds) == 1


def test_pyramid_time_shift_warps_train_and_inference_with_exact_ode_parity():
    from flow_factory.samples import BaseSample, StackedSampleBatch
    from flow_factory.trainers.common.progressive_sampling import (
        progressive_sample_latents,
        shifted_stage_sigma_grid,
        warp_stage_sigma,
    )

    with pytest.raises(TypeError, match="time_shift"):
        PyramidFlowTrainingArguments(time_shift=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="time_shift"):
        PyramidFlowTrainingArguments(time_shift=0.0)
    with pytest.raises(ValueError, match="time_shift"):
        PyramidFlowTrainingArguments(time_shift=-1.0)

    # shift=3.0 on [1.0, 0.0] matches standard rectified-flow shift 3u/(1+2u).
    grid = shifted_stage_sigma_grid(1.0, 0.0, 4, time_shift=3.0)
    assert grid[0] == pytest.approx(1.0)
    assert grid[-1] == pytest.approx(0.0)
    assert grid[2] == pytest.approx(3.0 * 0.5 / (1.0 + 2.0 * 0.5))  # 0.75
    assert grid[1] > 0.75 > grid[3] > 0.0

    # Restricted to a sub-interval [0.857143, 0.5], endpoints stay exact and midpoint shifts higher.
    sub_grid = shifted_stage_sigma_grid(0.857143, 0.5, 4, time_shift=3.0)
    assert sub_grid[0] == pytest.approx(0.857143)
    assert sub_grid[-1] == pytest.approx(0.5)
    assert sub_grid[2] > 0.5 * (0.857143 + 0.5)

    # Training batch with time_shift=3.0 stays on the exact straight-line ODE segment.
    adapter = _grid_adapter(velocity_direction="noise")
    spec = JumpOperatorSpec(upsample="tight_frame")
    schedule = ScaleSchedule(
        (
            ScaleStage(
                geometry=ScaleGeometry(64, 64),
                sigma_start=1.0,
                sigma_end=0.75,
                num_steps=4,
                transition="corrected_noise",
                jump_spec=spec,
            ),
            ScaleStage(
                geometry=ScaleGeometry(96, 96),
                sigma_start="auto",
                sigma_end=0.0,
                num_steps=4,
                transition="corrected_noise",
                jump_spec=spec,
            ),
        )
    )
    torch.manual_seed(17)
    x0 = torch.randn(2, 4, 12, 12)
    clean = LatentState({"latent": x0})
    u_mid = torch.tensor([0.5, 0.5])
    noised_mid, times_mid = build_pyramid_stage_training_batch(
        adapter,
        clean,
        schedule,
        stage_index=1,
        local_u=u_mid,
        noise_generator=torch.Generator().manual_seed(41),
        time_shift=3.0,
    )
    resolved = schedule.resolve_for_latent_grids([(8, 8), (12, 12)])
    s_start = float(resolved.stages[1].sigma_start)
    expected_sigma = warp_stage_sigma(s_start, 0.0, u_mid, time_shift=3.0)
    torch.testing.assert_close(times_mid.sigma["latent"], expected_sigma)
    # Single Euler step from sigma_mid to 0 along the exact target velocity recovers x0!
    ds = -times_mid.sigma["latent"].reshape(2, 1, 1, 1)
    recovered = (
        noised_mid.state.components["latent"] + ds * noised_mid.target_velocity.components["latent"]
    )
    torch.testing.assert_close(recovered, x0, atol=1e-5, rtol=1e-5)

    # progressive_sample_latents passes the exact shifted sigma schedule to adapter.forward_state.
    seen_sigmas: list[float] = []

    def _build_times(t, batch=None):
        del batch
        s = t / 1000.0
        return SimpleNamespace(
            timestep={"latent": t},
            next_timestep={"latent": torch.zeros_like(t)},
            sigma={"latent": s},
            next_sigma={"latent": torch.zeros_like(s)},
        )

    def _forward_state(batch, state, times, **kwargs):
        del batch, kwargs
        seen_sigmas.append(float(times.sigma["latent"][0].item()))
        return SimpleNamespace(
            velocity=LatentState({"latent": torch.zeros_like(state.components["latent"])})
        )

    adapter.build_training_component_times = _build_times
    adapter.forward_state = _forward_state
    batch = StackedSampleBatch([BaseSample(height=64, width=64)])
    progressive_sample_latents(
        adapter,
        batch,
        schedule,
        initial_state=LatentState({"latent": torch.zeros(1, 4, 8, 8)}),
        initial_geometry=ScaleGeometry(64, 64),
        generator=torch.Generator().manual_seed(3),
        time_shift=3.0,
    )
    expected_stage0 = shifted_stage_sigma_grid(1.0, 0.75, 4, time_shift=3.0)[:-1]
    expected_stage1 = shifted_stage_sigma_grid(s_start, 0.0, 4, time_shift=3.0)[:-1]
    assert seen_sigmas == pytest.approx(expected_stage0 + expected_stage1)


def test_pyramid_flow_sample_batch_assigns_canonical_video_field_and_clears_image(monkeypatch):
    """Video adapters (5D latents / T2VSample) write canonical (T, C, H, W) video and clear image."""
    from flow_factory.models.wan.wan2_t2v import Wan2_T2V_Adapter
    from flow_factory.samples import T2VSample
    from flow_factory.trainers.abc import BaseTrainer

    trainer = object.__new__(PyramidFlowTrainer)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer.training_args = PyramidFlowTrainingArguments(
        frame_rate=16.0,
        scale_schedule=(
            {
                "height": 240,
                "width": 416,
                "num_frames": 9,
                "sigma_start": 1.0,
                "sigma_end": 0.5,
                "num_steps": 2,
            },
            {
                "height": 480,
                "width": 832,
                "num_frames": 9,
                "sigma_start": "auto",
                "sigma_end": 0.0,
                "num_steps": 2,
            },
        ),
    )
    trainer.eval_args = SimpleNamespace(guidance_scale=5.0, seed=42)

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
        multiscale_surface=Wan2_T2V_Adapter.multiscale_surface,
        pipeline=SimpleNamespace(vae_scale_factor_spatial=8, vae_scale_factor_temporal=4),
        # Wan postprocess_video(output_type="pt") returns (B, T, C, H, W) float in [0, 1]
        decode_latents=lambda lat, output_type="pt": torch.full(
            (lat.shape[0], 9, 3, 480, 832), 0.75, dtype=torch.float32
        ),
    )
    trainer.sample_progressive = lambda stacked, init_state, **_kw: LatentState(
        {"latent": torch.ones(len(stacked["prompt"]), 16, 3, 60, 104)}
    )

    out = trainer.sample_batch({"prompt": ["a snowy red panda"]}, compute_log_prob=False)
    assert len(out) == 1
    sample = out[0]
    assert sample.height == 480 and sample.width == 832 and sample.all_latents is None
    assert sample.image is None
    assert isinstance(sample.video, torch.Tensor)
    assert tuple(sample.video.shape) == (9, 3, 480, 832)
    assert float(sample.video.mean().item()) == pytest.approx(0.75)


def test_pyramid_flow_cross_paradigm_stage0_pixel_encode_multimodal_eval_and_condition_ownership(
    monkeypatch,
):
    """Cover stage-0 packed pixel_encode, StructuredTrajectory AV eval, dtype parity, and ownership."""
    from flow_factory.models.condition_state import PreparedConditionState
    from flow_factory.models.multiscale import MultiScaleSurface, clone_batch_with_updates
    from flow_factory.samples import (
        BaseSample,
        ComponentTrajectory,
        LatentState,
        StackedSampleBatch,
        StructuredTrajectory,
        T2AVSample,
    )
    from flow_factory.trainers.abc import BaseTrainer
    from flow_factory.trainers.common.progressive_sampling import progressive_sample_latents
    from flow_factory.trainers.offline.pyramid_flow import _stage_prepared_condition

    # 1. Offline Pyramid-Flow preprocessing always uses neutral guidance_scale=1.0 (no-CFG safe).
    pf_args = PyramidFlowTrainingArguments(
        scale_schedule=(
            {"height": 64, "width": 64, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 1},
            {"height": 128, "width": 128, "sigma_start": "auto", "sigma_end": 0.0, "num_steps": 1},
        )
    )
    assert pf_args.get_preprocess_guidance_scale() == 1.0

    # 2. Stage-0 packed pixel_encode uses clean_full_state directly (never unpacks as target_geometry).
    packed_surface = MultiScaleSurface(
        spatial_components=("latent",),
        apply_spatial_transform=lambda *_a: (_ for _ in ()).throw(
            AssertionError("stage-0 pixel_encode must not downsample already stage-0 encoded state")
        ),
        build_scale_forward_context=lambda _a, b, _g: b,
        validate_scale_geometry=lambda _a, _g: None,
        resolve_latent_grid=lambda _a, g: (g.height // 8, g.width // 8),
    )
    packed_adapter = SimpleNamespace(
        multiscale_surface=packed_surface,
        flow_velocity_direction="noise",
        build_training_component_times=lambda t, batch=None: SimpleNamespace(
            timestep={"latent": t},
            next_timestep={"latent": torch.zeros_like(t)},
            sigma={"latent": t / 1000.0},
            next_sigma={"latent": torch.zeros_like(t)},
        ),
    )
    noised, _ = build_pyramid_stage_training_batch(
        packed_adapter,
        LatentState({"latent": torch.ones(1, 16, 4)}),
        pf_args.resolved_scale_schedule,
        stage_index=0,
        local_u=torch.tensor([0.5]),
        noise_generator=torch.Generator().manual_seed(7),
        clean_is_stage_encoded=True,
    )
    assert noised.state.components["latent"].shape == (1, 16, 4)

    # 3. _stage_prepared_condition respects key ownership (no injection) & syncs both fwd/out layout.
    stub_surface = MultiScaleSurface(
        spatial_components=("video",),
        apply_spatial_transform=lambda _a, s, *_r: s,
        build_scale_forward_context=lambda _a, b, g: {**b, "layout": {"h": g.height}},
        validate_scale_geometry=lambda _a, _g: None,
        resolve_latent_grid=lambda _a, g: (g.height // 8, g.width // 8),
    )
    stub_adapter = SimpleNamespace(multiscale_surface=stub_surface)
    prep = PreparedConditionState(
        condition={"prompt_embeds": torch.zeros(1, 2, 4)},
        forward_context={"layout": {"h": 128}},
        output_context={"layout": {"h": 128}},
    )
    staged = _stage_prepared_condition(
        prep, ScaleGeometry(64, 64, 9), adapter=stub_adapter, batch_size=1
    )
    assert "height" not in staged.condition and "num_frames" not in staged.condition
    assert staged.forward_context["layout"] == {"h": 64}
    assert staged.output_context["layout"] == {"h": 64}

    # 4. StructuredTrajectory multi-modal (video + audio) sample_batch + decode_differentiable_state
    #    + re_noise_x0 independent-audio uniform float16 dtype preservation.
    av_surface = MultiScaleSurface(
        spatial_components=("video",),
        non_spatial_components=("audio",),
        supports_independent_non_spatial_clock=True,
        apply_spatial_transform=lambda _a, st, _s, dst, fn: LatentState(
            {
                "video": fn(st.components["video"], (dst.height // 8, dst.width // 8)),
                "audio": st.components["audio"],
            },
            active_masks=st.active_masks,
        ),
        build_scale_forward_context=lambda _a, b, g: clone_batch_with_updates(
            b, {"height": g.height, "width": g.width}
        ),
        validate_scale_geometry=lambda _a, _g: None,
        resolve_latent_grid=lambda _a, g: (g.height // 8, g.width // 8),
        eval_init_at_target_geometry=True,
    )
    seen_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    def _av_forward(batch, state, times, **_kw):
        seen_dtypes.append((state.components["video"].dtype, state.components["audio"].dtype))
        assert state.components["video"].dtype == state.components["audio"].dtype
        return SimpleNamespace(
            velocity=LatentState(
                {
                    "video": torch.zeros_like(state.components["video"]),
                    "audio": torch.zeros_like(state.components["audio"]),
                }
            )
        )

    av_adapter = SimpleNamespace(
        multiscale_surface=av_surface,
        trajectory_component_order=("video", "audio"),
        differentiable_decode_fields=("video", "audio"),
        flow_velocity_direction="data",
        eval=lambda: None,
        build_training_component_times=lambda t, batch=None: SimpleNamespace(
            timestep={"video": t, "audio": t},
            next_timestep={"video": torch.zeros_like(t), "audio": torch.zeros_like(t)},
            sigma={"video": t / 1000.0, "audio": t / 1000.0},
            next_sigma={"video": torch.zeros_like(t), "audio": torch.zeros_like(t)},
        ),
        forward_state=_av_forward,
        decode_differentiable_state=lambda st, *, batch: {
            "video": torch.full((1, 5, 3, batch["height"], batch["width"]), 0.5),
            "audio": torch.full((1, 2, 160), 0.1),
        },
    )
    swd_av_schedule = ScaleSchedule(
        (
            ScaleStage(ScaleGeometry(32, 32, 5), 1.0, 0.5, 1, transition="re_noise_x0"),
            ScaleStage(ScaleGeometry(64, 64, 5), 0.5, 0.0, 1, transition="re_noise_x0"),
        )
    )
    progressive_sample_latents(
        av_adapter,
        StackedSampleBatch([BaseSample(height=64, width=64)]),
        swd_av_schedule,
        initial_state=LatentState(
            {
                "video": torch.zeros(1, 4, 2, 8, 8, dtype=torch.float16),
                "audio": torch.zeros(1, 8, 4, dtype=torch.float16),
            }
        ),
        initial_geometry=ScaleGeometry(64, 64, 5),
        generator=torch.Generator().manual_seed(3),
        audio_clock="independent",
    )
    assert seen_dtypes == [(torch.float16, torch.float16), (torch.float16, torch.float16)]

    trainer = object.__new__(PyramidFlowTrainer)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), mixed_precision="no")
    trainer.training_args = PyramidFlowTrainingArguments(
        frame_rate=24.0,
        audio_clock="independent",
        scale_schedule=(
            {
                "height": 32,
                "width": 32,
                "num_frames": 5,
                "sigma_start": 1.0,
                "sigma_end": 0.5,
                "num_steps": 1,
            },
            {
                "height": 64,
                "width": 64,
                "num_frames": 5,
                "sigma_start": "auto",
                "sigma_end": 0.0,
                "num_steps": 1,
            },
        ),
    )
    trainer.eval_args = SimpleNamespace(guidance_scale=1.0, seed=42)
    trainer.adapter = av_adapter

    init_heights: list[int] = []

    def _fake_av_base_sample_batch(self, batch, reward_buffer=None, **kwargs):
        init_heights.append(kwargs["height"])
        traj = StructuredTrajectory(
            components={
                "video": ComponentTrajectory(
                    states=torch.zeros(1, 4, 2, 8, 8, dtype=torch.float16),
                    timesteps=torch.tensor([1000.0, 0.0]),
                    state_index_map=torch.tensor([0, 0]),
                ),
                "audio": ComponentTrajectory(
                    states=torch.zeros(1, 8, 4, dtype=torch.float16),
                    timesteps=torch.tensor([1000.0, 0.0]),
                    state_index_map=torch.tensor([0, 0]),
                ),
            }
        )
        return [
            T2AVSample(prompt=p, height=kwargs["height"], width=kwargs["width"], trajectory=traj)
            for p in batch["prompt"]
        ]

    monkeypatch.setattr(BaseTrainer, "sample_batch", _fake_av_base_sample_batch)
    # Surface-declared target-geometry init starts at finest scale (64, not 32).
    out = trainer.sample_batch({"prompt": ["av"], "layout": [{"k": 1}]})
    assert init_heights == [64]
    assert out[0].image is None
    assert tuple(out[0].video.shape) == (5, 3, 64, 64)
    assert tuple(out[0].audio.shape) == (2, 160)
    assert out[0].trajectory is None and out[0].all_latents is None


def test_progressive_sampling_preserves_conditioned_anchor_and_per_sample_rng_invariance(
    monkeypatch,
):
    """P0-2 & P0-9: inactive conditioned frames survive jumps and eval is batch-order invariant."""
    from flow_factory.models.multiscale import (
        MultiScaleSurface,
        ScaleGeometry,
        ScaleSchedule,
        ScaleStage,
        clone_batch_with_updates,
        resample_binary_mask,
    )
    from flow_factory.samples import BaseSample, LatentState, StackedSampleBatch
    from flow_factory.trainers.abc import BaseTrainer
    from flow_factory.trainers.common.progressive_sampling import progressive_sample_latents

    def _apply_video(adapter, state, _src, dst, fn):
        hw = (dst.height // 8, dst.width // 8)
        new_masks = None
        if state.active_masks is not None:
            new_masks = {"video": resample_binary_mask(state.active_masks["video"], hw)}
        return LatentState(
            {"video": fn(state.components["video"], hw)},
            active_masks=new_masks,
        )

    surface = MultiScaleSurface(
        spatial_components=("video",),
        apply_spatial_transform=_apply_video,
        build_scale_forward_context=lambda _a, b, g: clone_batch_with_updates(
            b, {"height": g.height, "width": g.width}
        ),
        validate_scale_geometry=lambda _a, _g: None,
        resolve_latent_grid=lambda _a, g: (g.height // 8, g.width // 8),
        eval_init_at_target_geometry=True,
    )
    adapter = SimpleNamespace(
        multiscale_surface=surface,
        flow_velocity_direction="noise",
        eval=lambda: None,
        build_training_component_times=lambda t, batch=None: SimpleNamespace(
            timestep={"video": t},
            next_timestep={"video": torch.zeros_like(t)},
            sigma={"video": t / 1000.0},
            next_sigma={"video": torch.zeros_like(t)},
        ),
        forward_state=lambda batch, state, times, **_kw: SimpleNamespace(
            velocity=LatentState({"video": state.components["video"] * 0.25 + 0.5})
        ),
        decode_latents=lambda lat, output_type="pt": lat.detach(),
    )

    # 1. P0-2: Conditioned frame 0 (inactive mask=False, NO latent_condition in batch) survives
    #    both corrected_noise AND re_noise_x0 jumps bit-for-bit at target resolution.
    anchor_frame0 = torch.linspace(-2.0, 2.0, 2 * 1 * 8 * 8).reshape(1, 2, 1, 8, 8)
    init_video = torch.randn(1, 2, 3, 8, 8)
    init_video[:, :, :1] = anchor_frame0
    mask = torch.ones((1, 1, 3, 8, 8), dtype=torch.bool)
    mask[:, :, :1] = False
    init_state = LatentState({"video": init_video}, active_masks={"video": mask})

    for transition in ("corrected_noise", "re_noise_x0"):
        sched = ScaleSchedule(
            (
                ScaleStage(ScaleGeometry(32, 32, 3), 1.0, 0.5, 2, transition=transition),
                ScaleStage(
                    ScaleGeometry(64, 64, 3),
                    "auto" if transition == "corrected_noise" else 0.5,
                    0.0,
                    2,
                    transition=transition,
                ),
            )
        )
        out_state = progressive_sample_latents(
            adapter,
            StackedSampleBatch([BaseSample(height=64, width=64)]),
            sched,
            initial_state=init_state,
            initial_geometry=ScaleGeometry(64, 64, 3),
            generator=torch.Generator().manual_seed(17),
        )
        torch.testing.assert_close(
            out_state.components["video"][:, :, :1], anchor_frame0, atol=0.0, rtol=0.0
        )

    # 2. P0-9: Per-sample RNG invariance — prompt B produces identical tensors in [B], [A,B], [C,B].
    trainer = object.__new__(PyramidFlowTrainer)
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), mixed_precision="no")
    trainer.training_args = PyramidFlowTrainingArguments(
        scale_schedule=(
            {"height": 32, "width": 32, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 2},
            {"height": 64, "width": 64, "sigma_start": "auto", "sigma_end": 0.0, "num_steps": 2},
        )
    )
    trainer.eval_args = SimpleNamespace(guidance_scale=1.0, seed=7)
    img_surface = MultiScaleSurface(
        spatial_components=("image",),
        apply_spatial_transform=lambda _a, st, _s, dst, fn: LatentState(
            {"image": fn(st.components["image"], (dst.height // 8, dst.width // 8))},
            active_masks=st.active_masks,
        ),
        build_scale_forward_context=lambda _a, b, g: clone_batch_with_updates(
            b, {"height": g.height, "width": g.width}
        ),
        validate_scale_geometry=lambda _a, _g: None,
        resolve_latent_grid=lambda _a, g: (g.height // 8, g.width // 8),
    )
    trainer.adapter = SimpleNamespace(
        multiscale_surface=img_surface,
        flow_velocity_direction="noise",
        eval=lambda: None,
        build_training_component_times=lambda t, batch=None: SimpleNamespace(
            timestep={"image": t},
            next_timestep={"image": torch.zeros_like(t)},
            sigma={"image": t / 1000.0},
            next_sigma={"image": torch.zeros_like(t)},
        ),
        forward_state=lambda batch, state, times, **_kw: SimpleNamespace(
            velocity=LatentState({"image": state.components["image"] * 0.5})
        ),
        decode_latents=lambda lat, output_type="pt": lat.detach(),
    )

    def _fake_img_base_sample_batch(self, batch, reward_buffer=None, **kwargs):
        gens = kwargs["generator"]
        out = []
        for idx, (prompt, gen) in enumerate(zip(batch["prompt"], gens)):
            lat = torch.randn((4, kwargs["height"] // 8, kwargs["width"] // 8), generator=gen)
            out.append(
                BaseSample(
                    prompt=prompt,
                    height=kwargs["height"],
                    width=kwargs["width"],
                    all_latents=[lat],
                    sampling_sample_id=idx,
                )
            )
        return out

    monkeypatch.setattr(BaseTrainer, "sample_batch", _fake_img_base_sample_batch)
    gen_b_solo = [torch.Generator().manual_seed(202)]
    gen_ab = [torch.Generator().manual_seed(101), torch.Generator().manual_seed(202)]
    gen_cb = [torch.Generator().manual_seed(303), torch.Generator().manual_seed(202)]

    out_b = trainer.sample_batch({"prompt": ["B"]}, generator=gen_b_solo)[0].image
    out_ab = trainer.sample_batch({"prompt": ["A", "B"]}, generator=gen_ab)[1].image
    out_cb = trainer.sample_batch({"prompt": ["C", "B"]}, generator=gen_cb)[1].image
    torch.testing.assert_close(out_b, out_ab, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_b, out_cb, atol=0.0, rtol=0.0)


def test_pyramid_flow_config_guards_sigma_one_target_geometry_and_upsample_override():
    """P0-8 & P1: reject stage0 sigma_start!=1, mismatched height/width, and honor upsample_mode."""
    with pytest.raises(ValueError, match="sigma_start == 1.0"):
        PyramidFlowTrainingArguments(
            scale_schedule=(
                {"height": 256, "width": 256, "sigma_start": 0.8, "sigma_end": 0.4, "num_steps": 4},
                {
                    "height": 512,
                    "width": 512,
                    "sigma_start": "auto",
                    "sigma_end": 0.0,
                    "num_steps": 4,
                },
            )
        )
    with pytest.raises(ValueError, match="train.height=192"):
        PyramidFlowTrainingArguments(
            height=192,
            scale_schedule=(
                {"height": 128, "width": 128, "sigma_start": 1.0, "sigma_end": 0.5, "num_steps": 4},
                {
                    "height": 256,
                    "width": 256,
                    "sigma_start": "auto",
                    "sigma_end": 0.0,
                    "num_steps": 4,
                },
            ),
        )
    args = PyramidFlowTrainingArguments(upsample_mode="tight_frame")
    assert all(
        stage.jump_spec.upsample == "tight_frame" for stage in args.resolved_scale_schedule.stages
    )
