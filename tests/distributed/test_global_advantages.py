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

"""Population normalization must be independent of the sampler's reward placement."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from conftest import requires_gloo, run_gloo_ranks

from flow_factory.advantage import AdvantageProcessor
from flow_factory.samples import BaseSample


def _worker(rank, store_path, result_dir, options):
    world = options["world"]
    dist.init_process_group(
        "gloo", store=dist.FileStore(store_path, world), rank=rank, world_size=world
    )
    calls = []

    def gather(tensor):
        calls.append((tensor.dtype, tensor.numel()))
        outputs = [torch.empty_like(tensor) for _ in range(world)]
        dist.all_gather(outputs, tensor)
        return torch.cat(outputs)

    def reduce(tensor, reduction):
        assert reduction == "sum"
        result = tensor.clone()
        dist.all_reduce(result)
        return result

    accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        process_index=rank,
        num_processes=world,
        gather=gather,
        reduce=reduce,
    )
    try:
        # Each rank owns a complete pair. Different centers force the between-shard
        # term, while the second score cancels the first in only half the groups.
        signs = np.array([-1.0, 1.0])
        scores = 0.5 + (2 * np.arange(world)[:, None] + signs) * 2**-13
        samples = [BaseSample(sampling_group_id=rank, sampling_group_member_id=i) for i in range(2)]
        layouts = ["rank_local", "contiguous_shard"]
        if world == 4:
            layouts.append("subgroup_tile")

        for layout in layouts:
            processor = AdvantageProcessor(
                accelerator=accelerator,
                reward_weights={"score": {"default": 1}, "second": {"default": 1}},
                group_size=2,
                sampler_type=layout,
                sampler_subgroup_size=2 if layout == "subgroup_tile" else None,
                global_std=True,
            )
            for strategy in ("sum", "gdpo"):
                rewards = {"score": torch.tensor(scores[rank], dtype=torch.float32)}
                expected = (scores[rank] - scores[rank].mean()) / scores.std()
                if strategy == "gdpo":
                    aligned = rank < world // 2
                    rewards["second"] = torch.tensor(signs if aligned else -signs)
                    expected = signs * np.sqrt(2) if aligned else np.zeros(2)

                calls.clear()
                with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reductions:
                    actual = processor.compute_advantages(
                        samples, rewards, aggregation_func=strategy
                    )
                np.testing.assert_allclose(actual.numpy(), expected, atol=1e-12, rtol=1e-12)
                # Full gathers already have all rewards. Other layouts need only
                # one summary plus the existing SUM and MIN for log metrics.
                if layout == "contiguous_shard":
                    assert [dtype for dtype, _ in calls] == [torch.float32, torch.int64]
                    assert reductions.call_count == 0
                else:
                    assert calls == [(torch.float64, 3)]
                    assert reductions.call_count == 2

        result = {
            "rank": dist.get_rank(),
            "world_size": dist.get_world_size(),
            "backend": dist.get_backend(),
        }
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


@requires_gloo
@pytest.mark.parametrize("world", [2, 4])
def test_global_advantage_placement(tmp_path, world):
    results = run_gloo_ranks(_worker, tmp_path, world, {"world": world})
    assert results == [
        {"rank": rank, "world_size": world, "backend": "gloo"} for rank in range(world)
    ]
