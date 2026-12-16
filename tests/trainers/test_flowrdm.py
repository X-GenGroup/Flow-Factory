"""Numerical and configuration controls for the grouped FlowRDM objective."""

import pytest
import torch

from flow_factory.hparams import Arguments, FlowRDMTrainingArguments
from flow_factory.trainers.registry import get_trainer_class
from flow_factory.trainers.rl.art_objective import endpoint_guidance
from flow_factory.trainers.rl.flowrdm import FlowRDMTrainer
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
    assert get_trainer_class("flowrdm") is FlowRDMTrainer
    assert FlowRDMTrainer.__module__ == "flow_factory.trainers.rl.flowrdm"
    FlowRDMTrainer.validate_training_arguments_contract(args.training_args)
    assert args.training_args.get_num_train_timesteps(args) == 3
    assert args.training_args.gradient_accumulation_steps == 12


@pytest.mark.parametrize("algorithm", ["flowrdm", "art"])
@pytest.mark.parametrize("expanded", [True, False])
def test_wan_i2v_velocity_matching_uses_only_generated_coordinates(
    algorithm, expanded, monkeypatch
):
    from collections import defaultdict
    from types import SimpleNamespace

    from test_full_output_backward import _art_trainer, _flowrdm_trainer

    from flow_factory.models.wan.wan2_i2v import Wan2_I2V_Adapter, WanI2VSample
    from flow_factory.samples import LatentState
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
