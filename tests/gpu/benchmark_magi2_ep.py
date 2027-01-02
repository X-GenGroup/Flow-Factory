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

"""Pair the first MAGI-2 routed layer with an EP1 reference on identical inputs."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from flow_factory.models.magi2.moe import MoEConfig, MultiHeadExperts
from flow_factory.models.parallelism.expert import ExpertParallel


def load_layer(base: Path, config: MoEConfig, ep: ExpertParallel) -> MultiHeadExperts:
    """Load only the first routed layer. The dense baseline never allocates the full DiT."""
    prefix = f"block.layers.{config.moe_layers[0]}.mlp.moe_mlp."
    files = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    with torch.device("meta"):
        layer = MultiHeadExperts(config, ep)
    layer.to_empty(device="cuda").requires_grad_(False)
    for name, value in (*layer.named_parameters(), *layer.named_buffers()):
        key = prefix + name.split(".")[-1] if name.startswith("shards.") else prefix + name
        with safe_open(base / files[key], framework="pt") as f:
            if name.startswith("shards."):
                start = int(name.split(".")[1]) * config.num_experts
                local = ep.partition(config.num_experts)
                data = f.get_slice(key)[start + local.start : start + local.stop]
            else:
                data = f.get_tensor(key)
            assert value.shape == data.shape and value.dtype == data.dtype
            value.copy_(data)
    return layer


def profile(layer, rows, upstream, warmup, repeat):
    """Time forward and the input adjoint together, as used with frozen experts in LoRA."""
    x = rows.detach().requires_grad_(True)
    dist.barrier()
    torch.cuda.synchronize()
    durations = []
    for i in range(warmup + repeat):
        x.grad = None
        if i == warmup:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = layer(x)
        out.backward(upstream)
        torch.cuda.synchronize()
        if i >= warmup:
            durations.append(time.perf_counter() - start)
    elapsed = torch.tensor(durations, device=rows.device)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    memory = torch.tensor(
        [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
        device=rows.device,
    )
    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    times = sorted(elapsed.tolist())
    median = statistics.median(times)
    count = torch.tensor(len(rows), device=rows.device)
    dist.all_reduce(count)
    stats = dict(
        ep=layer.ep.size,
        transport=layer.ep.backend,
        median_ms=median * 1000,
        p95_ms=times[math.ceil(0.95 * repeat) - 1] * 1000,
        tokens=int(count),
        tokens_per_second=int(count) / median,
        peak_allocated_GiB=memory[0].item() / 2**30,
        peak_reserved_GiB=memory[1].item() / 2**30,
        repeat=repeat,
        warmup=warmup,
    )
    return out.detach().cpu(), x.grad.cpu(), stats


class _RoutingProbe:
    """Mark the compute boundary inside one otherwise unchanged EP forward."""

    def __init__(self, ep: ExpertParallel):
        self.ep = ep
        self.size = ep.size
        self.events = []
        self.assignments = []

    def __call__(self, rows, ids, weights, experts, compute):
        start, dispatched, computed, end = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

        def timed_compute(received, indices):
            dispatched.record()
            self.assignments.append(indices.numel())
            output = compute(received, indices)
            computed.record()
            return output

        start.record()
        result = self.ep(rows, ids, weights, experts, timed_compute)
        end.record()
        self.events.append((start, dispatched, computed, end))
        return result


@torch.no_grad()
def profile_routing(layer: MultiHeadExperts, rows: torch.Tensor) -> dict:
    """Replay after timing and report maximum-rank sums across all routed heads."""
    original = layer.ep
    probe = _RoutingProbe(original)
    layer.ep = probe
    try:
        dist.barrier()
        torch.cuda.synchronize()
        layer(rows)
        torch.cuda.synchronize()
    finally:
        layer.ep = original
    assert len(probe.assignments) == len(probe.events) == layer.config.num_heads
    intervals = torch.tensor(
        [
            [start.elapsed_time(routed), routed.elapsed_time(done), done.elapsed_time(end)]
            for start, routed, done, end in probe.events
        ],
        device=rows.device,
    ).sum(dim=0)
    dist.all_reduce(intervals, op=dist.ReduceOp.MAX)
    counts = torch.tensor([len(rows), *probe.assignments], device=rows.device)
    peers = torch.empty(
        dist.get_world_size(), counts.numel(), dtype=counts.dtype, device=rows.device
    )
    dist.all_gather_into_tensor(peers.view(-1), counts)
    expected = int(peers[:, 0].sum()) * layer.config.top_k * layer.config.num_heads
    loads = peers[:, 1:].sum(dim=1)
    assigned = int(loads.sum())
    # The hybrid transport pads an empty intra-node source with a dummy slot.
    assert assigned >= expected > 0
    if original.intra_node is None:
        assert assigned == expected
    assert torch.isfinite(intervals).all()
    return dict(
        dispatch_ms=float(intervals[0]),
        compute_ms=float(intervals[1]),
        combine_ms=float(intervals[2]),
        assignments=expected,
        padding=assigned - expected,
        min_rank_rows=int(loads.min()),
        max_rank_rows=int(loads.max()),
        max_over_mean=float(loads.max() / loads.float().mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument(
        "--transport",
        choices=("torch", "deep_ep", "deep_ep_internode", "deep_ep_hybrid"),
        required=True,
    )
    parser.add_argument("--ep", type=int, required=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeat < 2 or args.ep < 2:
        parser.error("Require warmup >= 1, repeat >= 2, and ep >= 2.")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        base = Path(os.environ["MAGI2_CKPT_ROOT"]) / "base"
        config = MoEConfig(**json.loads((base / "config.json").read_text())["moe_config"])
        rank = dist.get_rank()
        rows = torch.load(
            args.input_dir / f"ep-input-{rank}.pt", map_location="cpu", weights_only=True
        ).cuda()
        assert (
            rows.ndim == 2
            and rows.shape[1] == config.split_merge_intermediate_size
            and rows.dtype == torch.bfloat16
        )
        torch.manual_seed(1905 + rank)
        upstream = torch.randn_like(rows)
        dense = load_layer(base, config, ExpertParallel())
        ref, dref, baseline = profile(dense, rows, upstream, args.warmup, args.repeat)
        del dense
        gc.collect()
        torch.cuda.empty_cache()
        sharded = load_layer(base, config, ExpertParallel(args.ep, args.transport))
        out, grad, measured = profile(sharded, rows, upstream, args.warmup, args.repeat)
        measured["routing"] = profile_routing(sharded, rows)
        errors = []
        for actual, expected in ((out, ref), (grad, dref)):
            delta = torch.linalg.vector_norm(actual.float() - expected.float())
            scale = torch.linalg.vector_norm(expected.float())
            assert torch.isfinite(scale) and scale > 0
            errors.append(float(delta / scale))
        maxima = torch.tensor(errors, device=rows.device)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        assert torch.isfinite(maxima).all() and (maxima < 0.03).all(), maxima
        print(
            "LAYER",
            json.dumps(
                dict(
                    rank=rank,
                    world=dist.get_world_size(),
                    ep1=baseline,
                    sharded=measured,
                    relative_l2_output=float(maxima[0]),
                    relative_l2_input_grad=float(maxima[1]),
                )
            ),
            flush=True,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
