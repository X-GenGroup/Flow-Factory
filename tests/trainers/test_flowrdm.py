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
