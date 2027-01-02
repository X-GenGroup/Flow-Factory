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

"""Synchronous DeepEP Buffer (normal mode) collectives and their adjoints."""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.distributed as dist


def require_buffer() -> type:
    """Verify the optional training API before materializing expert shards."""
    if not torch.cuda.is_available() or dist.get_backend() != "nccl":
        raise RuntimeError(
            "ep_backend=deep_ep requires CUDA and NCCL. Use ep_backend=torch for Gloo."
        )
    try:
        from deep_ep import Buffer
    except ImportError as error:
        raise ImportError(
            "Install DeepEP with the normal-mode Buffer API or select ep_backend=torch"
        ) from error
    for name in (
        "dispatch",
        "combine",
        "get_dispatch_layout",
        "get_dispatch_config",
        "get_combine_config",
    ):
        if not callable(getattr(Buffer, name, None)):
            raise ImportError(f"DeepEP Buffer.{name} is required for training")
    return Buffer


def create_buffer(group: dist.ProcessGroup, row_bytes: int) -> Any:
    """Size a single group-local buffer for both directions including backward."""
    buffer = require_buffer()
    size = group.size()
    configs = []
    for config in (buffer.get_dispatch_config, buffer.get_combine_config):
        kwargs = (
            {"real_hidden_bytes": row_bytes}
            if "real_hidden_bytes" in inspect.signature(config).parameters
            else {}
        )
        configs.append(config(size, **kwargs))
    nvl = max(c.get_nvl_buffer_size_hint(row_bytes, size) for c in configs)
    rdma = max(c.get_rdma_buffer_size_hint(row_bytes, size) for c in configs)
    if size > 8 and rdma <= 0:
        raise RuntimeError("DeepEP returned no RDMA workspace for multi-node dispatch")
    return buffer(group, nvl, rdma)


class _Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, x, ids, weights, experts):
        ranks, rdma, counts, mask, _ = buffer.get_dispatch_layout(ids, experts)
        rows, local, probs, _, handle, _ = buffer.dispatch(
            x.contiguous(),
            topk_idx=ids,
            topk_weights=weights,
            num_tokens_per_rank=ranks,
            num_tokens_per_rdma_rank=rdma,
            num_tokens_per_expert=counts,
            is_token_in_rank=mask,
        )
        ctx.buffer, ctx.handle = buffer, handle
        ctx.mark_non_differentiable(local)
        return rows, local, probs, handle

    @staticmethod
    def backward(ctx, grad_rows, _ids, grad_probs, _handle):
        # Every unselected slot must contribute zero to the source router.
        grad_x, grad_weights, _ = ctx.buffer.combine(
            grad_rows.contiguous(), handle=ctx.handle, topk_weights=grad_probs.float().contiguous()
        )
        return None, grad_x, None, grad_weights, None


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buffer, partial, handle):
        ctx.buffer, ctx.handle = buffer, handle
        return buffer.combine(partial.contiguous(), handle=handle)[0]

    @staticmethod
    def backward(ctx, grad):
        return None, ctx.buffer.dispatch(grad.contiguous(), handle=ctx.handle)[0], None


def dispatch(
    buffer: Any, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, experts: int
) -> tuple:
    """Send BF16 activations with FP32 router probabilities and keep a per-call handle."""
    import deep_ep

    indices = ids.to(getattr(deep_ep, "topk_idx_t", torch.int64)).contiguous()
    return _Dispatch.apply(buffer, x, indices, weights.float().contiguous(), experts)


def combine(buffer: Any, partial: torch.Tensor, handle: Any) -> torch.Tensor:
    """Sum destination-weighted rows back to their originating tokens."""
    return _Combine.apply(buffer, partial, handle)
