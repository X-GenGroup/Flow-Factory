"""Regression tests for detection order, tied preferences and global normalization."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from flow_factory.advantage.advantage_processor import AdvantageProcessor
from flow_factory.rewards.geneval import GenEvalRewardModel
from flow_factory.rewards.pick_score import PickScoreRankRewardModel


@pytest.mark.parametrize("right_score", [0.41, 0.99])
def test_geneval_position_is_invariant_to_detector_order(right_score):
    model = object.__new__(GenEvalRewardModel)
    model._detector = None
    model._name_to_idx = {"laptop": 0, "cow": 1}
    model._detection_threshold = 0.3
    model._max_objects = 16
    include = [{"class": "laptop"}, {"class": "cow", "position": ["right of", 0]}]
    boxes = torch.tensor([[5, 10, 25, 30], [85, 10, 105, 30], [45, 10, 65, 30]])
    image = Image.new("RGB", (128, 128))
    for indices in permutations(range(3)):
        order = list(indices)
        pred = SimpleNamespace(
            bboxes=boxes[order],
            labels=torch.tensor([0, 0, 1])[order],
            scores=torch.tensor([0.99, right_score, 0.98])[order],
        )
        model._inference_detector = lambda *args, result=pred: SimpleNamespace(
            pred_instances=result
        )
        # The extra laptop loses its count point. The cow earns the position point.
        assert model._evaluate_single(image, include) == 0.5


def _ranker():
    model = object.__new__(PickScoreRankRewardModel)
    model.config = SimpleNamespace(batch_size=2)
    model._compute_scores_batch = lambda prompts, images: torch.tensor(images, dtype=torch.float32)
    return model


@pytest.mark.parametrize(
    "raw,expected",
    [
        ([20.0] * 16, [7.5 / 16] * 16),
        ([20, 22, 18, 20], [0.375, 0.75, 0, 0.375]),
        ([21, 18, 20, 19], [0.75, 0, 0.5, 0.25]),
        ([1], [0.0]),
    ],
)
def test_pickscore_zero_based_midranks(raw, expected):
    rewards = _ranker()(["prompt"] * len(raw), image=raw).rewards
    torch.testing.assert_close(rewards, torch.tensor(expected))


def test_pickscore_tied_video_means():
    rewards = _ranker()(["prompt"] * 2, video=[[1, 3], [2]]).rewards
    torch.testing.assert_close(rewards, torch.tensor([0.25, 0.25]))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_pickscore_rejects_invalid_raw_scores(invalid):
    with pytest.raises(ValueError, match="finite"):
        _ranker()(["prompt"] * 2, image=[0, invalid])


@pytest.mark.parametrize("rank_local", [False, True])
@pytest.mark.parametrize("offset", [0.5, 1e6])
def test_small_global_std_matches_gathered_values(rank_local, offset):
    calls = []

    def gather(tensor):
        calls.append((tensor.numel(), tensor.dtype))
        return torch.cat([tensor, tensor])

    processor = AdvantageProcessor(
        accelerator=SimpleNamespace(device="cpu", num_processes=2, gather=gather),
        reward_weights={"score": {"default": 1}},
        group_size=2,
        sampler_type="rank_local" if rank_local else "global_batch",
    )
    values = offset + np.array([-1, 1], dtype=np.float64) * 2**-13
    mean, std = processor._global_mean_std(values)
    assert mean == offset
    assert std == pytest.approx(2**-13)
    np.testing.assert_allclose((values - mean) / std, [-1, 1])
    assert processor._global_mean_std(np.ones(2)) == (1.0, 1e-6)
    assert calls == ([(3, torch.float64)] * 2 if rank_local else [])


def test_global_std_combines_unequal_shards_and_between_rank_variance():
    # The other rank has three identical observations, so its local M2 is zero.
    def gather(tensor):
        return torch.cat([tensor, tensor.new_tensor([3, 1e6 + 2**-12, 0]).reshape_as(tensor)])

    processor = AdvantageProcessor(
        accelerator=SimpleNamespace(device="cpu", num_processes=2, gather=gather),
        reward_weights={"score": {"default": 1}},
        group_size=2,
        sampler_type="rank_local",
    )
    for local in (np.array([]), np.array([1e6, 1e6 + 2**-13])):
        full = np.concatenate((local, np.full(3, 1e6 + 2**-12)))
        mean, std = processor._global_mean_std(local)
        assert mean == pytest.approx(full.mean(), rel=0, abs=2e-10)
        assert std == pytest.approx(max(full.std(), 1e-6), rel=1e-6)
