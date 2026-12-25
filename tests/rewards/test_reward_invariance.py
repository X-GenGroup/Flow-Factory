"""Regression tests for detection order, tied preferences and global normalization."""

from itertools import permutations
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from flow_factory.rewards.geneval import GenEvalRewardModel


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
