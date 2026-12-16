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

"""Check that the endpoint VJP includes every CP rank's input token gradients."""

import json
import traceback
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from conftest import requires_gloo, run_gloo_ranks
from torch.distributed.device_mesh import init_device_mesh

from flow_factory.models.flow_representation import FlowFeature
from flow_factory.models.parallelism.collectives import gather_tokens
from flow_factory.samples import LatentState
from flow_factory.trainers.rl import flowrdm_backbone
from flow_factory.trainers.rl.flowrdm_objective import normalize_direction


def _worker(rank, store_path, result_dir, _options):
    result = {"rank": rank}
    try:
        dist.init_process_group(
            "gloo", store=dist.FileStore(store_path, 2), rank=rank, world_size=2
        )
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        entries = (FlowFeature(0, 0.5, 0), FlowFeature(1, 0.5, 0))
        adapter = SimpleNamespace(
            flow_feature_entries=entries,
            flow_feature_component="latent",
            use_ref_parameters=nullcontext,
        )
        accelerator = SimpleNamespace(
            device=torch.device("cpu"),
            num_processes=2,
            torch_device_mesh=mesh,
            parallelism_config=SimpleNamespace(cp_size=2, dp_shard_size=1),
            no_sync=nullcontext,
        )
        trainer = SimpleNamespace(
            adapter=adapter,
            accelerator=accelerator,
            model_bundle=None,
            training_args=SimpleNamespace(flowrdm_feature_batch_size=2),
        )
        x = torch.arange(1, 17).reshape(2, 8).float()

        def feature_pass(_trainer, _samples, latent, block_entries, **_kwargs):
            local = latent.chunk(2, dim=1)[rank]
            gathered = gather_tokens(local, mesh, dim=1)
            return {entry.name: gathered * (entry.block + 1) for entry in block_entries}

        weights = {entry.name: torch.full_like(x, float(entry.block + 1)) * x for entry in entries}
        analytic_gradient = sum(
            weight * (entry.block + 1) for entry, weight in zip(entries, weights.values())
        )
        with patch.object(flowrdm_backbone, "_feature_pass", feature_pass):
            for separate in (False, True):
                adapter.flow_feature_normalize_entries = separate
                actual = flowrdm_backbone.pull_back_backbone(
                    trainer, [None, None], LatentState({"latent": x}), weights
                )["latent"]
                torch.testing.assert_close(actual, normalize_direction(analytic_gradient))
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        Path(result_dir, f"rank-{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()


@requires_gloo
def test_flowrdm_input_vjp_reconstructs_replicated_latent(tmp_path):
    records = run_gloo_ranks(_worker, tmp_path, 2, {}, timeout=60)
    assert all("error" not in record for record in records), records
