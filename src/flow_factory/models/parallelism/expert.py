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

"""Expert parallelism over data replicas with rank-local, contiguous expert IDs."""

from __future__ import annotations

import os
from collections.abc import Callable

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single

ExpertForward = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class ExpertParallel:
    """Share a process group and one optional communication buffer across the MoE layers.

    Each source owns its samples and router. The expert callback receives one
    row per assignment and a vector of local expert IDs. It returns unweighted
    outputs in assignment order. Communication never averages token gradients.
    """

    def __init__(self, size: int = 1, backend: str = "torch") -> None:
        if type(size) is not int or size < 1:
            raise ValueError(f"ep_size must be a positive integer, got {size!r}")
        self.size = size
        self.rank = 0
        self.group = None
        self.backend = backend
        self.buffer = None
        self.intra_node = None
        self.row_bytes = None
        if backend not in ("torch", "deep_ep", "deep_ep_hybrid", "deep_ep_internode") or (
            size == 1 and backend != "torch"
        ):
            raise ValueError(f"Invalid expert backend {backend!r} for ep_size={size}")
        if size == 1:
            return
        if not dist.is_initialized() or dist.get_world_size() % size:
            raise ValueError(f"ep_size={size} requires an initialized world divisible by ep_size")
        if backend == "deep_ep":
            local_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(dist.get_world_size())))
            if local_size < size or local_size % size:
                raise ValueError(
                    "deep_ep requires node-local expert groups. For inter-node EP use "
                    "deep_ep_internode (RDMA), deep_ep_hybrid, or torch."
                )
        if backend != "torch":
            from .deep_ep import require_buffer

            require_buffer()
        if backend in ("deep_ep_hybrid", "deep_ep_internode"):
            local_size = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
            if local_size < 2 or size <= local_size or size % local_size:
                raise ValueError(
                    f"{backend} requires at least two complete multi-GPU nodes per EP group"
                )
            if int(os.environ.get("LOCAL_RANK", "-1")) != dist.get_rank() % local_size:
                raise ValueError(f"{backend} requires contiguous, node-major ranks")
            if backend == "deep_ep_hybrid":
                self.intra_node = ExpertParallel(local_size, "deep_ep")
            elif local_size != 8:
                raise ValueError("deep_ep_internode normal mode requires eight ranks per node")
        # All world ranks must construct subgroups in the same order, even non-members.
        self.group, _ = dist.new_subgroups(group_size=size)
        self.rank = dist.get_rank(self.group)

    def __deepcopy__(self, memo: dict) -> ExpertParallel:
        """Model variants share the process group and its synchronous communication workspace."""
        return self

    def partition(self, experts: int) -> slice:
        """Return this rank's interval within one independently routed expert bank."""
        if experts <= 0 or experts % self.size:
            raise ValueError(
                f"num_experts={experts} must be positive and divisible by ep_size={self.size}"
            )
        local = experts // self.size
        return slice(self.rank * local, (self.rank + 1) * local)

    def __call__(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        experts: int,
        compute: ExpertForward,
    ) -> torch.Tensor:
        """Route [tokens, hidden] activations using [tokens, k] indices and probabilities."""
        self.partition(experts)
        if (
            x.ndim != 2
            or ids.ndim != 2
            or ids.shape != weights.shape
            or ids.shape[0] != x.shape[0]
            or ids.dtype != torch.int64
        ):
            raise ValueError(
                f"Expected activations [N,D], int64 ids and weights [N,K], received {x.shape}, {ids.shape}/{ids.dtype}, {weights.shape}"
            )
        if self.backend in ("deep_ep", "deep_ep_internode"):
            from .deep_ep import combine, create_buffer, dispatch

            if x.dtype != torch.bfloat16 or not x.is_cuda:
                raise ValueError("DeepEP normal dispatch requires CUDA BF16 activations")
            row_bytes = x.size(1) * x.element_size()
            if self.buffer is None:
                self.buffer = create_buffer(self.group, row_bytes)
                self.row_bytes = row_bytes
            elif row_bytes != self.row_bytes:
                raise ValueError(
                    f"DeepEP workspace expects {self.row_bytes} bytes per token, got {row_bytes}"
                )
            if self.backend == "deep_ep_internode":
                # A native multi-node combine can sum partial BF16 rows in a
                # different order on each replay. Send one row per assignment
                # and combine slots on the source in a fixed FP32 order. This
                # keeps the reference, rollout and trainable passes comparable.
                slots = x[:, None, :].expand(-1, ids.size(1), -1).reshape(-1, x.size(1))
                unit = weights.new_ones((len(slots), 1))
                rows, local_ids, _, handle = dispatch(
                    self.buffer, slots, ids.reshape(-1, 1), unit, experts
                )
                values = compute(rows, local_ids.flatten().long())
                returned = combine(self.buffer, values, handle)
                return _combine_slots(returned, weights)
            rows, local_ids, probs, handle = dispatch(self.buffer, x, ids, weights, experts)
            partial = _weighted_experts(rows, local_ids, probs, compute)
            return combine(self.buffer, partial, handle)
        # Preserve slot order in both reductions. Changing the summation order can
        # change a BF16 rounding decision and later top-k selections.
        expanded = x[:, None, :].expand(-1, ids.size(1), -1).reshape(-1, x.size(1))
        if self.size == 1:
            return _combine_slots(compute(expanded, ids.flatten()), weights)

        local = experts // self.size
        owners = ids.flatten() // local
        if self.intra_node is not None:
            # Send each assignment to the same local rank on its destination node.
            # The receiver uses node-relative expert IDs for the DeepEP leg.
            width = self.intra_node.size
            owners = (owners // width) * width + self.intra_node.rank
            local *= width
        order = owners.argsort(stable=True)
        send = torch.bincount(owners, minlength=self.size)
        receive = torch.empty_like(send)
        dist.all_to_all_single(receive, send, group=self.group)
        outgoing, incoming = send.tolist(), receive.tolist()
        indices = ids.flatten()[order] % local
        remote = indices.new_empty(sum(incoming))
        dist.all_to_all_single(remote, indices, incoming, outgoing, group=self.group)
        rows = all_to_all_single(
            x.new_empty((remote.numel(), x.size(1))),
            expanded[order],
            incoming,
            outgoing,
            self.group,
        )
        # Even an empty receiver must participate in both inverse collectives.
        if self.intra_node is None:
            output = compute(rows, remote)
        else:
            # The source combines slots in FP32, so each intra-node assignment has
            # a unit coefficient. Keep an empty source in the backward collectives.
            count = len(remote)
            if not count:
                rows = torch.nn.functional.pad(rows, (0, 0, 0, 1))
                remote = remote.new_zeros(1)
            unit = rows.new_ones((len(remote), 1), dtype=torch.float32)
            output = self.intra_node(rows, remote[:, None], unit, local, compute)[:count]
        returned = all_to_all_single(
            torch.empty_like(expanded), output.contiguous(), outgoing, incoming, self.group
        )
        return _combine_slots(torch.empty_like(returned).index_copy(0, order, returned), weights)


def _combine_slots(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    slots = values.view(*weights.shape, values.size(1))
    return (slots.float() * weights.float().unsqueeze(-1)).sum(dim=1).to(values.dtype)


def _weighted_experts(
    x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, compute: ExpertForward
) -> torch.Tensor:
    # DeepEP copies a row once per destination and masks other destinations with -1.
    tokens, slots = (ids >= 0).nonzero(as_tuple=True)
    output = compute(x[tokens], ids[tokens, slots])
    return _reduce(x, tokens, output, weights[tokens, slots])


def _reduce(
    x: torch.Tensor, tokens: torch.Tensor, values: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    products = values.float() * weights.float().unsqueeze(1)
    return torch.zeros_like(x, dtype=torch.float32).index_add(0, tokens, products).to(x.dtype)
