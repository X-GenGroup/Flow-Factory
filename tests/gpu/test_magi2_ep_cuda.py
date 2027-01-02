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

"""Run with torchrun --standalone --nproc-per-node=2 tests/gpu/test_magi2_ep_cuda.py [--deep-ep]."""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from flow_factory.models.magi2.moe import _expert_forward, swiglu
from flow_factory.models.magi2.transformer import sink_attention
from flow_factory.models.parallelism.expert import ExpertParallel


def _check_dispatch(ep: ExpertParallel, skewed: bool) -> None:
    """Compare the BF16 transport and adjoints against an independent local objective."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(293 + ep.rank)
    n, experts, k = 29 + ep.rank, 256, 8
    source = torch.randn(n, 512, device=device, dtype=torch.bfloat16)
    scores = torch.randn(n, experts, device=device)
    if skewed:
        scores[:, max(k, experts // ep.size) :] = -100
    ids = scores.topk(k, dim=-1).indices
    gains = torch.linspace(0.3, 1.5, experts, device=device)
    upstream = torch.randn_like(source)

    def run(distributed):
        rows = source.detach().requires_grad_()
        logits = scores.detach().requires_grad_()
        probabilities = logits.gather(1, ids).softmax(dim=1)
        selected = gains[ep.partition(experts)] if distributed else gains
        weight = selected.clone().requires_grad_()

        def compute(x, indices):
            return (x.float() * weight[indices, None]).to(x)

        if distributed:
            y = ep(rows, ids, probabilities, experts, compute)
        else:
            routed = compute(rows[:, None, :].expand(-1, k, -1).reshape(-1, 512), ids.flatten())
            y = (routed.float().view(n, k, -1) * probabilities[..., None]).sum(1).to(rows)
        y.backward(upstream)
        return y, rows.grad, logits.grad, weight.grad

    expected = run(False)
    actual = run(True)
    if ep.backend == "deep_ep_internode":
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(run(True)[0], actual[0], rtol=0, atol=0)
    dist.all_reduce(expected[-1])
    for observed, oracle in zip(actual[:-1], expected[:-1], strict=True):
        torch.testing.assert_close(observed, oracle, rtol=0.025, atol=0.035)
    torch.testing.assert_close(
        actual[-1], expected[-1][ep.partition(experts)], rtol=0.025, atol=0.05
    )


def _check_attention_replay() -> None:
    """Exercise the released GQA dimensions under both inference and autograd."""
    torch.manual_seed(123)
    q, k, v = [
        torch.randn(97, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for h in (64, 8, 8)
    ]
    sinks = torch.randn(64, device="cuda", requires_grad=True)
    with torch.no_grad():
        rollout = sink_attention(q, k, v, sinks)
    replay = sink_attention(q, k, v, sinks)
    torch.testing.assert_close(rollout, replay, rtol=0, atol=0)
    replay.float().square().mean().backward()
    for x in (q, k, v, sinks):
        assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


def _check_grouped_gemm() -> None:
    """Exercise BF16 grouped matmuls with gaps in the offset vector."""
    torch.manual_seed(55)
    shapes = [(27, 512), (8, 256, 512), (8, 512, 128)]
    x, gate, down = [
        (torch.randn(s, device="cuda", dtype=torch.bfloat16) * 0.03).requires_grad_()
        for s in shapes
    ]
    ids = torch.randint(0, 4, (len(x),), device="cuda") * 2
    actual = _expert_forward(x, ids, gate_up=gate, down=down)
    expected = torch.stack([down[i] @ swiglu(gate[i] @ row) for row, i in zip(x, ids, strict=True)])
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.002)
    grad = torch.randn_like(x)
    for lhs, rhs in zip(
        *(torch.autograd.grad(y, (x, gate, down), grad) for y in (actual, expected)), strict=True
    ):
        torch.testing.assert_close(lhs, rhs, rtol=0.03, atol=0.015)


def _check_routing_profile(ep: ExpertParallel) -> None:
    """Route all rows to rank zero and verify that the profiler accounts for every slot."""
    from flow_factory.models.magi2.moe import MultiHeadExperts
    from tests.distributed.magi2_fixture import tiny_config
    from tests.gpu.benchmark_magi2_ep import profile_routing

    config = tiny_config().moe_config.model_copy(
        update=dict(num_experts=ep.size * 2, split_merge_intermediate_size=1024)
    )
    layer = MultiHeadExperts(config, ep).cuda().requires_grad_(False)
    for shard in layer.shards:
        shard.W_gate_up.zero_()
        shard.W_down.zero_()
    layer.router.expert_bias.view(config.num_heads, -1)[:, :2] = 2
    inputs = torch.randn(5, 1024, device="cuda", dtype=torch.bfloat16)
    routing = profile_routing(layer, inputs)
    assert layer.ep is ep
    assert routing["min_rank_rows"] == routing["padding"] == 0
    assert (
        routing["max_rank_rows"]
        == routing["assignments"]
        == 5 * ep.size * config.num_heads * config.top_k
    )
    assert routing["max_over_mean"] == ep.size


def check_kernels(*, deep_ep: bool) -> None:
    """Compare transport and kernel adjoints on the active single-node NCCL world."""
    _check_attention_replay()
    _check_grouped_gemm()
    for backend in (("torch", "deep_ep") if deep_ep else ("torch",)):
        ep = ExpertParallel(dist.get_world_size(), backend)
        for skewed in (False, True):
            _check_dispatch(ep, skewed)
        _check_routing_profile(ep)
        print(f"rank {ep.rank} {backend} passed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--deep-ep", action="store_true")
    modes.add_argument("--internode", action="store_true", help="Test native DeepEP RDMA.")
    modes.add_argument(
        "--hybrid",
        action="store_true",
        help="Exercise NCCL + node-local DeepEP across whole nodes.",
    )
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        if args.hybrid or args.internode:
            transport = "deep_ep_internode" if args.internode else "deep_ep_hybrid"
            ep = ExpertParallel(dist.get_world_size(), transport)
            for skewed in (False, True):
                _check_dispatch(ep, skewed)
            print(f"rank {ep.rank} {transport} passed", flush=True)
            return
        if dist.get_world_size() != 2:
            raise ValueError("Launch this check with two GPUs")
        check_kernels(deep_ep=args.deep_ep)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
