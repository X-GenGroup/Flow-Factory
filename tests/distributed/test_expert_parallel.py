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

"""Q0 tests for expert communication and dispatcher derivatives on CPU."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from flow_factory.hparams import ParallelismArguments
from flow_factory.loading.expert_shards import ExpertShard
from flow_factory.models.model_bundle import ModelBundle
from flow_factory.models.parallelism.deep_ep import _Combine, _Dispatch
from flow_factory.models.parallelism.expert import ExpertParallel, _weighted_experts


@pytest.mark.parametrize(
    "fields",
    [
        {"ep_size": True},
        {"ep_size": 0},
        {"ep_backend": "deep_ep"},
        {"ep_backend": "deep_ep_hybrid"},
        {"ep_backend": "deep_ep_internode"},
        {"ep_backend": "guess"},
    ],
)
def test_invalid_ep(fields):
    with pytest.raises(ValueError):
        ParallelismArguments.from_dict(fields)


def test_ep_keeps_distinct_samples():
    args = ParallelismArguments.from_dict({"ep_size": 4, "ep_backend": "deep_ep"})
    assert not args.is_configured  # No Accelerate model-parallel mesh requested.
    assert args.resolve_topology(8).data_parallel_size == 8
    assert ParallelismArguments.from_dict(args.to_dict()) == args
    with pytest.raises(ValueError, match="must divide"):
        args.resolve_topology(6)


class LocalModel(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(1.0 + rank))
        self.experts = ExpertShard()
        self.experts.register_buffer("weight", torch.tensor(2.0 + rank), persistent=False)
        self.register_buffer("common", torch.tensor(3.0 + rank))

    def forward(self, x):
        return self.gain * x * self.experts.weight


def _worker(rank, rendezvous, world_size):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=40),
    )
    try:
        ep = ExpertParallel(2)
        owner = rank % 2
        assert ep.rank == owner
        assert dist.get_process_group_ranks(ep.group) == [rank - owner, rank - owner + 1]
        assert ep.partition(4) == slice(2 * owner, 2 * owner + 2)
        for skewed in (False, True):
            inputs = torch.arange(15, dtype=torch.float32).view(5, 3) + 100 * (rank // 2)
            ids = (
                torch.tensor([[0, 2], [3, 1], [1, 0], [2, 0], [0, 1]])
                if not skewed
                else torch.tensor([[0, 1]] * 5)
            )
            weights = torch.linspace(0.1, 1.0, 10).view(5, 2)
            reference = inputs.requires_grad_()
            gains = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
            expected = (
                reference[:, None] * gains[ids][:, :, None] * weights.requires_grad_()[:, :, None]
            ).sum(1)
            expected.square().sum().backward()
            selection = slice(0, 2) if owner == 0 else slice(2, None)
            x = inputs.detach()[selection].requires_grad_()
            probs = weights.detach()[selection].requires_grad_()
            local = gains.detach()[ep.partition(4)].requires_grad_()
            result = ep(
                x, ids[selection], probs, 4, lambda rows, indices: rows * local[indices, None]
            )
            result.square().sum().backward()
            for value, oracle in [
                (result, expected[selection]),
                (x.grad, reference.grad[selection]),
                (probs.grad, weights.grad[selection]),
                (local.grad, gains.grad[ep.partition(4)]),
            ]:
                torch.testing.assert_close(value, oracle)
        module = LocalModel(rank)
        wrapped = DistributedDataParallel(ModelBundle({"transformer": module}))
        optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
        wrapped("transformer", torch.tensor(1.0)).backward()
        optimizer.step()
        assert module.experts.weight.item() == 2 + rank
        assert module.common.item() == 3
        # Dense gradients still use the entire DDP world across all EP groups.
        torch.testing.assert_close(
            module.gain, torch.tensor(1.0 - 0.1 * (2 + (world_size - 1) / 2))
        )
        assert "experts.weight" not in module.state_dict()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_dispatch_and_bundle(tmp_path, world_size):
    torch.multiprocessing.spawn(
        _worker, args=((tmp_path / "gloo").as_uri(), world_size), nprocs=world_size
    )


class BufferDouble:
    """One destination owns slots zero and two. The other destination masks slot one."""

    def get_dispatch_layout(self, ids, experts):
        return (None,) * 5

    def dispatch(self, x, handle=None, **kwargs):
        if handle is not None:
            return (x, None, None, None, handle, None)
        ids = kwargs["topk_idx"].clone()
        ids[:, 1] = -1
        return x, ids, kwargs["topk_weights"].clone(), [], ("handle",), None

    def combine(self, x, handle, topk_weights=None):
        assert handle == ("handle",)
        return x, topk_weights, None


def test_deep_ep_normal_mode_adjoint_and_mask():
    buffer = BufferDouble()
    x = torch.tensor([[2.0, 4.0]], requires_grad=True)
    p = torch.tensor([[0.25, 0.5, 0.25]], requires_grad=True)
    rows, ids, probs, handle = _Dispatch.apply(buffer, x, torch.tensor([[0, 1, 2]]), p, 3)
    local = _weighted_experts(rows, ids, probs, lambda a, i: a * (i[:, None] + 1))
    result = _Combine.apply(buffer, local, handle)
    result.sum().backward()
    torch.testing.assert_close(result, x)
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    torch.testing.assert_close(p.grad, torch.tensor([[6.0, 0.0, 18.0]]))


def test_deep_ep_does_not_silently_fall_back(monkeypatch):
    from flow_factory.models.parallelism.deep_ep import require_buffer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA and NCCL"):
        require_buffer()


def test_dispatch_rejects_invalid_world_or_expert_count(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(ValueError, match="initialized world"):
        ExpertParallel(2)
    ep = ExpertParallel()
    ep.size = 3
    with pytest.raises(ValueError, match="num_experts"):
        ep.partition(256)


def test_ep_overlay_preserves_logical_batch():
    args = ParallelismArguments.from_dict(
        dict(ep_size=8, dp_shard_size=2, tp_size=2, cp_size=2, sequence_parallel=True)
    )
    assert args.resolve_topology(8).data_parallel_size == 2


def _cp_worker(rank, path):
    from torch.distributed.device_mesh import DeviceMesh

    from flow_factory.models.magi2.parallel import PackedContext
    from flow_factory.models.magi2.transformer import sink_attention

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=path)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        torch.manual_seed(17)
        # Odd length, GQA, modality crossing the peer boundary, sink gradients and a
        # rank with no video rows. The reference has neither padding nor communication.
        for sizes in ((3, 6, 2), (1, 2, 8)):
            layout = PackedContext(mesh, sizes)
            n = sum(sizes)
            q, k, v = [torch.randn(n, heads, 16, requires_grad=True) for heads in (4, 2, 2)]
            sinks = torch.randn(4, requires_grad=True)
            reference = sink_attention(q, k, v, sinks)
            actual = layout.attention(
                layout.split(q), layout.split(k), layout.split(v), sinks, sink_attention
            )
            torch.testing.assert_close(actual, layout.split(reference))
            upstream = torch.randn_like(reference)
            for lhs, rhs in zip(
                torch.autograd.grad(actual, (q, k, v, sinks), layout.split(upstream)),
                torch.autograd.grad(reference, (q, k, v, sinks), upstream),
                strict=True,
            ):
                dist.all_reduce(lhs)
                torch.testing.assert_close(lhs, rhs)
            local = actual.detach().flatten(1).requires_grad_()
            video, audio, _ = local.split(layout.local_sizes)
            video, audio = layout.gather_outputs(video[:, :48], audio)
            torch.testing.assert_close(video, reference[: sizes[0]].flatten(1)[:, :48])
            torch.testing.assert_close(audio, reference[sizes[0] : sum(sizes[:2])].flatten(1))
            (video.sum() + audio.sum()).backward()
            expected = torch.zeros_like(reference.flatten(1))
            expected[: sizes[0], :48] = 1
            expected[sizes[0] : sum(sizes[:2])] = 1
            torch.testing.assert_close(local.grad, layout.split(expected))
    finally:
        dist.destroy_process_group()


def test_packed_magi2_ulysses_matches_unsharded_gradients(tmp_path):
    torch.multiprocessing.spawn(_cp_worker, args=((tmp_path / "cp").as_uri(),), nprocs=2)


def test_deep_ep_placement_errors_precede_collectives(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 16)
    monkeypatch.setattr("flow_factory.models.parallelism.deep_ep.require_buffer", lambda: None)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    with pytest.raises(ValueError, match="node-local"):
        ExpertParallel(16, "deep_ep")
    with pytest.raises(ValueError, match="complete"):
        ExpertParallel(8, "deep_ep_hybrid")
    with pytest.raises(ValueError, match="complete"):
        ExpertParallel(8, "deep_ep_internode")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "new_subgroups", lambda group_size: ("world", None))
    with pytest.raises(ValueError, match="eight ranks"):
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
        ExpertParallel(16, "deep_ep_internode")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    native = ExpertParallel(16, "deep_ep_internode")
    assert native.group == "world" and native.intra_node is None
