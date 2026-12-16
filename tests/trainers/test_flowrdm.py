"""Numerical, configuration, and backbone-tap contracts for FlowRDM."""

from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from flow_factory.hparams import Arguments, BackboneTapConfig, FlowRDMTrainingArguments
from flow_factory.models.backbone_features import (
    BackboneFeatureSurface,
    BlockStackSpec,
    CapturedTokens,
    StreamSpec,
    backbone_tap_context,
    project_captured_tokens,
    resolve_backbone_taps,
    select_output_tensor,
    suspend_backbone_taps,
    validate_backbone_taps_for_adapter_class,
)
from flow_factory.models.flux.flux1 import Flux1Adapter
from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Adapter
from flow_factory.samples import BaseSample, ComponentTimes, LatentState
from flow_factory.trainers.registry import get_trainer_class
from flow_factory.trainers.rl.art_objective import endpoint_guidance
from flow_factory.trainers.rl.flowrdm import FlowRDMTrainer
from flow_factory.trainers.rl.flowrdm.backbone import (
    collect_backbone_features,
    pull_back_backbone,
)
from flow_factory.trainers.rl.flowrdm.objective import (
    BandwidthState,
    centered_reward_weights,
    feature_matrix,
    normalize_direction,
    witness_direction,
)


def test_gaussian_witness_is_gradient_of_fixed_reward_weighted_group():
    x = torch.tensor([[-3.0], [-1.0], [1.0], [3.0]], dtype=torch.float64)
    weights = centered_reward_weights(torch.tensor([1.0, 0.0, 0.0, 1.0]))
    query = x.clone().requires_grad_()
    kernel = torch.exp(-((query[:, None] - x) ** 2).sum(-1) / 2)
    (expected,) = torch.autograd.grad((kernel @ weights).sum(), query)
    actual = witness_direction(x, weights, 1.0)
    torch.testing.assert_close(actual, expected)
    assert torch.count_nonzero(actual)
    torch.testing.assert_close(
        witness_direction(x, weights, None), torch.zeros_like(x), atol=1e-15, rtol=0
    )


def test_linear_direction_is_art_with_active_coordinates():
    endpoints = torch.tensor([[[1.0, 1000.0]], [[2.0, -2000.0]], [[4.0, 3500.0]]])
    mask = torch.tensor([[[True, False]]]).expand_as(endpoints)
    rewards = torch.tensor([0.0, 0.5, 1.0])
    features = feature_matrix(endpoints, mask)
    linear = witness_direction(features, centered_reward_weights(rewards), None)
    result = normalize_direction(linear.reshape_as(endpoints), mask)
    expected = endpoint_guidance(endpoints, rewards, epsilon=1e-5, active_mask=mask)
    torch.testing.assert_close(result, expected.expand_as(result))
    assert not torch.count_nonzero(
        witness_direction(features, centered_reward_weights(torch.zeros(3)), 1.0)
    )


def test_bandwidth_state_round_trip_and_rejects_invalid_widths():
    state = BandwidthState({"latent": [0.25, 0.5]})
    restored = BandwidthState()
    restored.load_state_dict(state.state_dict())
    assert restored == state
    with pytest.raises(ValueError, match="bandwidths"):
        restored.load_state_dict({"values": {"latent": [0.0]}})
    assert restored == state


@pytest.mark.parametrize("dynamics", ["ODE", "Flow-SDE"])
def test_registry_and_velocity_replay_geometry(dynamics, tmp_path):
    args = Arguments.from_dict(
        {
            "model": {"model_type": "sd3-5", "model_name_or_path": "/tmp/stub"},
            "train": {
                "trainer_type": "flowrdm",
                "num_inference_steps": 3,
                "group_size": 4,
                "unique_sample_num_per_epoch": 2,
                "per_device_batch_size": 1,
                "gradient_step_per_epoch": 2,
                "gradient_accumulation_steps": "auto",
            },
            "scheduler": {"dynamics_type": dynamics, "replay_steps": "all"},
            "log": {"save_dir": str(tmp_path)},
            "rewards": [{"reward_model": "geneval"}],
        }
    )
    assert isinstance(args.training_args, FlowRDMTrainingArguments)
    assert not args.training_args.requires_ref_model
    assert get_trainer_class("flowrdm") is FlowRDMTrainer
    assert FlowRDMTrainer.__module__ == "flow_factory.trainers.rl.flowrdm"
    FlowRDMTrainer.validate_training_arguments_contract(args.training_args)
    assert args.training_args.get_num_train_timesteps(args) == 3
    assert args.training_args.gradient_accumulation_steps == 12


def test_backbone_tap_config_rejects_illegal_states(tmp_path):
    with pytest.raises(ValueError, match="exactly one of 'layer'"):
        BackboneTapConfig(stream="text", sigma=0.5)
    with pytest.raises(ValueError, match="exactly one of 'layer'"):
        BackboneTapConfig(stream="text", sigma=0.5, layer=2, depth=0.5)
    with pytest.raises(TypeError, match="expected int"):
        BackboneTapConfig(stream="text", sigma=0.5, layer=1.0)
    with pytest.raises(TypeError, match="expected int"):
        BackboneTapConfig(stream="text", sigma=0.5, layer=True)
    with pytest.raises(ValueError, match="depth must lie in"):
        BackboneTapConfig(stream="text", sigma=0.5, depth=1.5)
    with pytest.raises(ValueError, match="sigma must lie in"):
        BackboneTapConfig(stream="text", sigma=1.0, layer=0)
    with pytest.raises(ValueError, match="grid is required"):
        BackboneTapConfig(stream="image", sigma=0.5, layer=0, pool="adaptive_grid")
    with pytest.raises(ValueError, match="only valid when pool='adaptive_grid'"):
        BackboneTapConfig(stream="image", sigma=0.5, layer=0, pool="mean", grid=8)
    with pytest.raises(ValueError, match="token_limit cannot be combined"):
        BackboneTapConfig(
            stream="image", sigma=0.5, layer=0, pool="adaptive_grid", grid=8, token_limit=16
        )
    with pytest.raises(ValueError, match="unknown keys"):
        BackboneTapConfig.from_dict({"stream": "text", "layer": 0, "sigma": 0.5, "bogus": 1})

    with pytest.raises(ValueError, match="at least one representation"):
        Arguments.from_dict(
            {
                "model": {"model_type": "sd3-5", "model_name_or_path": "/tmp/stub"},
                "train": {
                    "trainer_type": "flowrdm",
                    "flowrdm_latent_weight": 0.0,
                    "flowrdm_backbone_taps": [],
                    "group_size": 2,
                    "unique_sample_num_per_epoch": 2,
                    "per_device_batch_size": 1,
                },
                "scheduler": {"dynamics_type": "ODE", "replay_steps": "all"},
                "log": {"save_dir": str(tmp_path)},
                "rewards": [{"reward_model": "geneval"}],
            }
        )


def test_preload_surface_validation_catches_bad_stack_stream_and_grid():
    validate_backbone_taps_for_adapter_class(
        SD3_5Adapter,
        (
            BackboneTapConfig(stream="text", layer=6, sigma=0.65, token_limit=77, layer_norm=True),
            BackboneTapConfig(stream="image", depth=0.5, sigma=0.5, pool="adaptive_grid", grid=16),
        ),
    )
    validate_backbone_taps_for_adapter_class(
        Flux1Adapter,
        (
            BackboneTapConfig(
                stack="double",
                stream="image",
                layer=8,
                sigma=0.5,
                pool="adaptive_grid",
                grid=(8, 8),
            ),
            BackboneTapConfig(stack="single", stream="text", depth=0.5, sigma=0.5, pool="mean"),
        ),
    )
    with pytest.raises(ValueError, match="unknown stack"):
        validate_backbone_taps_for_adapter_class(
            SD3_5Adapter, (BackboneTapConfig(stack="single", stream="text", layer=0, sigma=0.5),)
        )
    with pytest.raises(ValueError, match="unknown stream"):
        validate_backbone_taps_for_adapter_class(
            SD3_5Adapter, (BackboneTapConfig(stream="audio", layer=0, sigma=0.5),)
        )
    with pytest.raises(ValueError, match="non-spatial stream"):
        validate_backbone_taps_for_adapter_class(
            SD3_5Adapter,
            (BackboneTapConfig(stream="text", layer=0, sigma=0.5, pool="adaptive_grid", grid=4),),
        )
    with pytest.raises(ValueError, match="grid .* length"):
        validate_backbone_taps_for_adapter_class(
            Flux1Adapter,
            (
                BackboneTapConfig(
                    stream="image", layer=0, sigma=0.5, pool="adaptive_grid", grid=(4, 4, 4)
                ),
            ),
        )


def test_every_registered_model_declares_valid_backbone_feature_surface():
    import ast
    from pathlib import Path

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
                assert "backbone_feature_surface" in assigned
                continue
            raise
        surface = adapter_cls.backbone_feature_surface
        assert isinstance(surface, BackboneFeatureSurface), f"{model_key} missing surface"
        for stack_name, stack_spec in surface.stacks.items():
            for stream_name, stream_spec in stack_spec.streams.items():
                tap = BackboneTapConfig(
                    stack=stack_name,
                    stream=stream_name,
                    depth=0.5,
                    sigma=0.5,
                    pool="adaptive_grid" if stream_spec.spatial_rank > 0 else "mean",
                    grid=2 if stream_spec.spatial_rank > 0 else None,
                )
                validate_backbone_taps_for_adapter_class(adapter_cls, (tap,))
                if stream_spec.spatial_rank == 0:
                    with pytest.raises(ValueError, match="non-spatial stream"):
                        validate_backbone_taps_for_adapter_class(
                            adapter_cls,
                            (
                                BackboneTapConfig(
                                    stack=stack_name,
                                    stream=stream_name,
                                    depth=0.5,
                                    sigma=0.5,
                                    pool="adaptive_grid",
                                    grid=2,
                                ),
                            ),
                        )
        with pytest.raises(ValueError, match="unknown stack"):
            validate_backbone_taps_for_adapter_class(
                adapter_cls,
                (BackboneTapConfig(stack="__missing__", stream="image", depth=0.5, sigma=0.5),),
            )


@pytest.mark.parametrize("pool,grid", [("none", None), ("mean", None), ("adaptive_grid", (2, 2))])
def test_project_captured_tokens_masks_inactive_tokens_in_value_and_gradient(pool, grid):
    mask = torch.tensor([[True, True, False, False], [True, True, False, False]])
    tap = BackboneTapConfig(
        stream="image", layer=0, sigma=0.5, layer_norm=True, pool=pool, grid=grid
    )
    base = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, -5.0], [7.0, -7.0]],
            [[2.0, 1.0], [4.0, 3.0], [-9.0, 9.0], [11.0, -11.0]],
        ]
    )
    perturbed = base.clone()
    perturbed[:, 2:] *= 100.0

    outputs, grads = [], []
    for raw in (base, perturbed):
        x = raw.clone().requires_grad_(True)
        captured = CapturedTokens(tokens=x, valid_mask=mask, spatial_shape=(2, 2))
        projected = project_captured_tokens(captured, tap)
        (grad,) = torch.autograd.grad((projected**2).sum(), x)
        outputs.append(projected.detach())
        grads.append(grad.detach())

    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    torch.testing.assert_close(grads[0], grads[1], atol=0, rtol=0)
    assert torch.count_nonzero(grads[0][:, 2:]) == 0
    assert torch.count_nonzero(grads[0][:, :2]) > 0


def test_project_captured_tokens_supports_3d_video_grid():
    x = torch.arange(1, 1 + 2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3).requires_grad_(True)
    mask = torch.tensor(
        [[False, False, False, False, True, True, True, True]] * 2, dtype=torch.bool
    )
    tap = BackboneTapConfig(
        stream="video", layer=0, sigma=0.5, pool="adaptive_grid", grid=(2, 1, 1)
    )
    projected = project_captured_tokens(
        CapturedTokens(tokens=x, valid_mask=mask, spatial_shape=(2, 2, 2)), tap
    )
    assert projected.shape == (2, 3 * 2 * 1 * 1)
    (grad,) = torch.autograd.grad(projected.sum(), x)
    assert torch.count_nonzero(grad[:, :4]) == 0
    assert torch.count_nonzero(grad[:, 4:]) > 0


def test_backbone_engine_handles_ragged_loops_prefill_suspension_and_seen_invariant():
    class _Block(nn.Module):
        def __init__(self, scale: float):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(scale))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale

    class _StubAdapter:
        trajectory_component_order = ("latent",)
        flow_velocity_direction = "noise"
        offline_training_forward_overrides = {"guidance_scale": 1.0}
        target_components = ("transformer",)

        backbone_feature_surface = BackboneFeatureSurface(
            stacks={
                "blocks": BlockStackSpec(
                    resolve_blocks=lambda adapter, _s: adapter.blocks,
                    streams={
                        "image": StreamSpec(
                            spatial_rank=2,
                            select_raw=select_output_tensor(None),
                            build=lambda tokens, ctx: CapturedTokens(
                                tokens=tokens,
                                spatial_shape=(1, tokens.shape[1]),
                            ),
                        )
                    },
                )
            },
            default_stack="blocks",
        )

        def __init__(self, mode: str = "ragged"):
            self.mode = mode
            self.blocks = nn.ModuleList([_Block(2.0), _Block(3.0)])
            self.transformer = self.blocks

        def has_component(self, name: str) -> bool:
            return name == "transformer"

        def get_component(self, name: str):
            return self.blocks

        def _unwrap(self, module):
            return module

        def use_ref_parameters(self):
            return nullcontext()

        def build_training_component_times(self, primary_timesteps, *, batch=None):
            sigma = primary_timesteps / 1000.0
            return ComponentTimes(
                timestep={"latent": primary_timesteps},
                next_timestep={"latent": torch.zeros_like(primary_timesteps)},
                sigma={"latent": sigma},
                next_sigma={"latent": torch.zeros_like(sigma)},
            )

        def apply_forward_process_noise(self, clean_state, times, noise):
            sigma = times.sigma["latent"].reshape(-1, 1, 1)
            noised = (1 - sigma) * clean_state.components["latent"] + sigma * noise.components[
                "latent"
            ]
            return SimpleNamespace(state=LatentState({"latent": noised}))

        def forward_state(self, *, batch, state, times, **kwargs):
            assert kwargs["guidance_scale"] == 1.0
            x = state.components["latent"]
            if self.mode == "prefill_suspended":
                with suspend_backbone_taps():
                    _ = self.blocks[0](torch.zeros_like(x))
            elif self.mode == "prefill_leak":
                _ = self.blocks[0](torch.zeros_like(x))
            elif self.mode == "cfg_leak":
                x = torch.cat([x, x], dim=0)
            elif self.mode == "skip":
                return SimpleNamespace()

            if self.mode == "ragged":
                for idx in range(x.shape[0]):
                    h = x[idx : idx + 1]
                    with backbone_tap_context(sample_idx=idx):
                        for blk in self.blocks:
                            h = blk(h)
            else:
                h = x
                for blk in self.blocks:
                    h = blk(h)
            return SimpleNamespace()

    samples = [
        BaseSample(sampling_sample_id=0, sampling_group_id=0, sampling_group_member_id=0),
        BaseSample(sampling_sample_id=1, sampling_group_id=0, sampling_group_member_id=1),
    ]
    state = LatentState(
        {"latent": torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])}
    )
    taps = (
        BackboneTapConfig(stream="image", layer=0, sigma=0.5, pool="none"),
        BackboneTapConfig(stream="image", layer=0, sigma=0.5, pool="mean"),
    )

    def make_trainer(mode: str):
        adapter = _StubAdapter(mode)
        accelerator = SimpleNamespace(
            device=torch.device("cpu"),
            num_processes=1,
            torch_device_mesh=None,
            parallelism_config=None,
            state=SimpleNamespace(fsdp_plugin=None),
            no_sync=lambda _m: nullcontext(),
        )
        return SimpleNamespace(
            adapter=adapter,
            accelerator=accelerator,
            model_bundle=None,
            config=SimpleNamespace(parallelism_args=SimpleNamespace(sequence_parallel=False)),
            training_args=SimpleNamespace(
                flowrdm_feature_batch_size=2,
                flowrdm_feature_normalization="joint",
                flowrdm_backbone_taps=taps,
            ),
        )

    # Ragged per-sample loop produces identical features & VJPs to batched pass
    batched_trainer = make_trainer("batched")
    ragged_trainer = make_trainer("ragged")
    prefill_trainer = make_trainer("prefill_suspended")

    resolved = resolve_backbone_taps(batched_trainer.adapter, taps)
    assert len({tap.name for tap in resolved}) == 2  # same block/stream/sigma, distinct keys

    f_batched = collect_backbone_features(batched_trainer, samples, state, resolved)
    f_ragged = collect_backbone_features(ragged_trainer, samples, state, resolved)
    f_prefill = collect_backbone_features(prefill_trainer, samples, state, resolved)
    for key in f_batched:
        torch.testing.assert_close(f_ragged[key], f_batched[key], atol=0, rtol=0)
        torch.testing.assert_close(f_prefill[key], f_batched[key], atol=0, rtol=0)

    dirs = {key: torch.ones_like(val) for key, val in f_batched.items()}
    g_batched = pull_back_backbone(batched_trainer, samples, state, dirs, resolved)["latent"]
    g_ragged = pull_back_backbone(ragged_trainer, samples, state, dirs, resolved)["latent"]
    torch.testing.assert_close(g_ragged, g_batched, atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(g_ragged) == g_ragged.numel()

    # Fail-fast on CFG leak, un-suspended prefill leak, and unexecuted stack
    for bad_mode in ("cfg_leak", "prefill_leak", "skip"):
        bad_trainer = make_trainer(bad_mode)
        with pytest.raises(RuntimeError, match="Backbone tap"):
            collect_backbone_features(bad_trainer, samples, state, resolved)


@pytest.mark.parametrize("algorithm", ["flowrdm", "art"])
@pytest.mark.parametrize("expanded", [True, False])
def test_wan_i2v_velocity_matching_uses_only_generated_coordinates(
    algorithm, expanded, monkeypatch
):
    from test_full_output_backward import _art_trainer, _flowrdm_trainer

    from flow_factory.models.wan.wan2_i2v import Wan2_I2V_Adapter, WanI2VSample
    from flow_factory.trainers.abc import BaseTrainer

    trainer, _, _ = (_flowrdm_trainer if algorithm == "flowrdm" else _art_trainer)()
    adapter = object.__new__(Wan2_I2V_Adapter)
    adapter.pipeline = SimpleNamespace(config=SimpleNamespace(expand_timesteps=expanded))
    adapter.train = lambda: None
    adapter.get_train_step_indices = lambda: torch.tensor([0])
    gradients = []

    def forward_state(**kwargs):
        velocity = torch.zeros_like(kwargs["state"].components["latent"], requires_grad=True)
        velocity.register_hook(lambda grad: gradients.append(grad.detach().clone()))
        return SimpleNamespace(
            velocity=LatentState({"latent": velocity}), dt={"latent": torch.tensor([-0.5])}
        )

    adapter.forward_state = forward_state
    trainer.adapter = adapter
    trainer._apply_optimizer_step = lambda metrics: defaultdict(list)

    def samples(condition_scale):
        return [
            WanI2VSample(
                all_latents=torch.tensor([0.0, 0.0, sign * condition_scale, sign * 2.0]).reshape(
                    2, 1, 2, 1, 1
                ),
                timesteps=torch.tensor([500.0]),
                latent_index_map=torch.tensor([0, 1]),
                first_frame_mask=torch.tensor([0.0, 1.0]).reshape(1, 2, 1, 1) if expanded else None,
                sampling_group_id=0,
                sampling_group_member_id=index,
                sampling_sample_id=index,
                extra_kwargs={
                    "advantage": torch.tensor(sign),
                    "velocity": torch.zeros(1, 1, 2, 1, 1),
                    "callback_index_map": torch.tensor([0]),
                },
            )
            for index, sign in enumerate((-1.0, 1.0))
        ]

    for scale in (2.0, 200.0):
        if algorithm == "flowrdm":
            trainer._flowrdm_bandwidth = BandwidthState()
        trainer.optimize(samples(scale))
        if algorithm == "flowrdm":
            bandwidth = trainer._flowrdm_bandwidth.values["latent"]
            if expanded:
                assert bandwidth == [2.0]

    monkeypatch.setattr(BaseTrainer, "runtime_execution_identity_payload", lambda self: {})
    assert trainer.runtime_execution_identity_payload().get("velocity_replay_mask_fields") == (
        {"latent": "first_frame_mask"} if expanded else None
    )

    before, after = (torch.stack(gradients[:2]), torch.stack(gradients[2:]))
    assert torch.count_nonzero(before[:, :, :, 1]) == 2
    if expanded:
        assert torch.count_nonzero(before[:, :, :, 0]) == 0
        torch.testing.assert_close(before, after, atol=0, rtol=0)
    else:
        assert torch.count_nonzero(before[:, :, :, 0]) == 2
        assert not torch.equal(before, after)


def test_all_flowrdm_example_configs_parse_and_validate():
    from pathlib import Path

    import yaml

    examples_root = Path(__file__).resolve().parents[2] / "examples" / "flowrdm"
    configs = sorted(examples_root.rglob("*.yaml"))
    assert len(configs) >= 5
    for config_path in configs:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        args = Arguments.from_dict(raw)
        assert isinstance(args.training_args, FlowRDMTrainingArguments)
        assert args.training_args.requires_ref_model == bool(
            args.training_args.flowrdm_backbone_taps
        )
