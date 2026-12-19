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

"""Check that multi-component endpoint VJPs include every CP rank's input token gradients."""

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

from flow_factory.hparams.training_args.flowrdm import BackboneTapConfig
from flow_factory.models.backbone_features import (
    BlockStackSpec,
    CapturedTokens,
    ResolvedBackboneTap,
    StreamSpec,
    select_output_tensor,
)
from flow_factory.models.parallelism.collectives import (
    all_reduce_input_gradient,
    gather_replicated_tokens,
)
from flow_factory.samples import LatentState
from flow_factory.trainers.rl.flowrdm import backbone
from flow_factory.trainers.rl.flowrdm.objective import normalize_direction


def _make_resolved_taps() -> tuple[ResolvedBackboneTap, ...]:
    stream = StreamSpec(
        spatial_rank=0,
        select_raw=select_output_tensor(0),
        build=lambda tokens, _ctx: CapturedTokens(tokens),
    )
    stack = BlockStackSpec(resolve_blocks=lambda _a, _s: (), streams={"video": stream})
    configs = (
        BackboneTapConfig(stream="video", layer=0, sigma=0.5, weight=1.0),
        BackboneTapConfig(stream="video", layer=1, sigma=0.5, weight=2.0),
    )
    return tuple(
        ResolvedBackboneTap(
            index=index,
            config=cfg,
            stack_name="blocks",
            stack_spec=stack,
            stream_spec=stream,
            block_index=cfg.layer,
            num_layers=2,
        )
        for index, cfg in enumerate(configs)
    )


def _worker(rank, store_path, result_dir, _options):
    result = {"rank": rank}
    try:
        dist.init_process_group(
            "gloo", store=dist.FileStore(store_path, 2), rank=rank, world_size=2
        )
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        resolved_taps = _make_resolved_taps()
        adapter = SimpleNamespace(
            use_ref_parameters=nullcontext,
            backbone_feature_surface=None,
        )
        accelerator = SimpleNamespace(
            device=torch.device("cpu"),
            num_processes=2,
            torch_device_mesh=mesh,
            parallelism_config=SimpleNamespace(cp_size=2, dp_shard_size=1),
            no_sync=nullcontext,
        )
        training_args = SimpleNamespace(
            per_device_batch_size=2,
            feature_batch_size=None,
            feature_normalization="joint",
            backbone_taps=tuple(t.config for t in resolved_taps),
        )
        trainer = SimpleNamespace(
            adapter=adapter,
            accelerator=accelerator,
            model_bundle=None,
            training_args=training_args,
        )
        video = torch.arange(1, 17).reshape(2, 8).float()
        audio = torch.arange(17, 33).reshape(2, 8).float()
        state = LatentState({"video": video, "audio": audio})

        def feature_pass(_trainer, _samples, leaf_state, _sigma, group_taps, **_kwargs):
            full_video = all_reduce_input_gradient(leaf_state.components["video"], mesh)
            full_audio = all_reduce_input_gradient(leaf_state.components["audio"], mesh)
            local_video = full_video.chunk(2, dim=1)[rank]
            local_audio = full_audio.chunk(2, dim=1)[rank]
            gathered_video = gather_replicated_tokens(local_video, mesh, dim=1)
            gathered_audio = gather_replicated_tokens(local_audio, mesh, dim=1)
            return {
                tap.name: gathered_video * (tap.block_index + 1)
                + gathered_audio * (tap.block_index + 3)
                for tap in group_taps
            }

        directions = {
            tap.name: torch.full_like(video, float(tap.block_index + 1)) * video
            for tap in resolved_taps
        }
        with patch.object(backbone, "_feature_pass", feature_pass):
            for mode in ("joint", "per_tap"):
                training_args.feature_normalization = mode
                actual = backbone.pull_back_backbone(
                    trainer, [None, None], state, directions, resolved_taps
                )
                for comp, scale_offset in (("video", 1), ("audio", 3)):
                    per_tap_grads = [
                        directions[tap.name] * (tap.block_index + scale_offset)
                        for tap in resolved_taps
                    ]
                    if mode == "joint":
                        expected = normalize_direction(
                            sum(
                                tap.config.weight * grad
                                for tap, grad in zip(resolved_taps, per_tap_grads)
                            )
                        )
                    else:
                        expected = normalize_direction(
                            sum(
                                tap.config.weight * normalize_direction(grad)
                                for tap, grad in zip(resolved_taps, per_tap_grads)
                            )
                        )
                    torch.testing.assert_close(actual[comp], expected)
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
