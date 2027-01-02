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

"""MAGI-2 head-local top-k routing and packed SwiGLU experts."""

from __future__ import annotations

from functools import partial

import torch
from pydantic import BaseModel, ConfigDict, PositiveInt
from torch import nn
from torch.distributed.tensor import DTensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...loading.expert_shards import ExpertShard
from ..parallelism.collectives import scale_backward_gradient
from ..parallelism.expert import ExpertParallel


class MoEConfig(BaseModel):
    """Dimensions and routing policy read from the released transformer config."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    num_heads: PositiveInt
    num_experts: PositiveInt
    top_k: PositiveInt
    route_scale: float
    moe_layers: tuple[int, ...]
    expert_intermediate_size: PositiveInt
    shared_expert_intermediate_size: PositiveInt
    modality_specific_expert_intermediate_size: PositiveInt
    split_merge_intermediate_size: PositiveInt


def swiglu(x: torch.Tensor) -> torch.Tensor:
    """Evaluate the checkpoint's clipped gate and shifted linear branch in float32."""
    gate, value = x.float().chunk(2, dim=-1)
    gate = gate.clamp(max=7)
    return (gate * torch.sigmoid(1.702 * gate) * (value.clamp(-7, 7) + 1)).to(x.dtype)


def _expert_forward(
    x: torch.Tensor, ids: torch.Tensor, *, gate_up: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:
    """Sort once for two grouped GEMMs and return rows in incoming order."""
    if not x.shape[0]:
        # Empty destinations still participate in every optimizer update.
        if gate_up.requires_grad or down.requires_grad:
            return x + (gate_up.flatten()[0] + down.flatten()[0]).to(x.dtype) * 0
        return x
    order = ids.argsort(stable=True)
    rows = x[order]
    counts = torch.bincount(ids, minlength=len(gate_up))
    if (
        rows.is_cuda
        and rows.dtype == torch.bfloat16
        and hasattr(F, "grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    ):
        # FSDP does not cast ignored parameters for us. Only cast the local
        # bank for the grouped GEMMs, preserving its FP32 optimizer state.
        gate_up, down = gate_up.to(rows.dtype), down.to(rows.dtype)
        offsets = counts.cumsum(0, dtype=torch.int32)
        hidden = F.grouped_mm(rows, gate_up.transpose(1, 2), offs=offsets)
        result = F.grouped_mm(swiglu(hidden), down.transpose(1, 2), offs=offsets)
    else:
        # Reference path uses views, never one full weight copy per token.
        output = []
        for expert, batch in enumerate(rows.split(counts.tolist())):
            if not len(batch):
                continue
            # The CPU BF16 GEMV and GEMM kernels can round the very same row
            # differently depending on whether a peer also chose this expert.
            # A fixed one-row reference keeps the next layer's top-k comparable.
            chunks = (
                batch.split(1) if x.device.type == "cpu" and x.dtype == torch.bfloat16 else (batch,)
            )
            up, projection = gate_up[expert].to(x.dtype), down[expert].to(x.dtype)
            for chunk in chunks:
                hidden = F.linear(chunk, up)
                output.append(F.linear(swiglu(hidden), projection))
        result = torch.cat(output)
    return torch.empty_like(result).index_copy(0, order, result)


def _local_weight(weight: torch.Tensor, shard: ExpertShard) -> torch.Tensor:
    """Use only the local interval, including during a frozen reference pass."""
    local = weight.to_local() if isinstance(weight, DTensor) else weight
    if local.requires_grad and shard.gradient_scale != 1:
        return scale_backward_gradient(local, shard.gradient_scale)
    return local


class HeadRouter(nn.Linear):
    """Run through the module boundary so TP installs the correct local parameter view."""

    def forward(self, rows, head, heads):
        return F.linear(rows.float(), self.weight.chunk(heads)[head].float())


class MultiHeadExperts(nn.Module):
    """Each head has a separate bank of E experts and an independent sigmoid router."""

    def __init__(self, config: MoEConfig, ep: ExpertParallel) -> None:
        super().__init__()
        self.config, self.ep = config, ep
        ep.partition(config.num_experts)
        heads, experts = config.num_heads, config.num_experts
        if config.split_merge_intermediate_size % heads or config.top_k > experts:
            raise ValueError(f"Invalid MoE head width or top_k in {config}")
        width = config.split_merge_intermediate_size // heads
        self.sequence_mesh = None
        self.checkpoint_experts = False
        self.router = HeadRouter(width, heads * experts, bias=False, dtype=torch.float32)
        self.router.register_buffer(
            "expert_bias", torch.zeros(heads * experts, dtype=torch.float32)
        )
        count = heads * experts if ep.size == 1 else experts // ep.size
        inner = config.expert_intermediate_size
        if ep.size > 1:
            # Each per-head interval is a contiguous safetensors view. Keeping them
            # separate avoids copying a full rank's expert bank into host RAM.
            self.shards = nn.ModuleList(ExpertShard() for _ in range(heads))
        for name, shape in (
            ("W_gate_up", (count, 2 * inner, width)),
            ("W_down", (count, width, inner)),
        ):
            if ep.size == 1:
                self.register_parameter(
                    name, nn.Parameter(torch.empty(shape, dtype=torch.bfloat16))
                )
            else:
                for shard in self.shards:
                    shard.register_buffer(
                        name, torch.empty(shape, dtype=torch.bfloat16), persistent=False
                    )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use the bias only for selection and normalize unbiased scores for combination."""
        heads = self.config.num_heads
        if self.ep.size == 1:
            gates, downs = self.W_gate_up.chunk(heads), self.W_down.chunk(heads)
        else:
            gates = [_local_weight(shard.W_gate_up, shard) for shard in self.shards]
            downs = [_local_weight(shard.W_down, shard) for shard in self.shards]
        biases = self.router.expert_bias.chunk(heads)
        outputs = []
        for h, rows in enumerate(x.chunk(heads, dim=-1)):
            scores = torch.sigmoid(self.router(rows, h, heads))
            ids = (scores + biases[h].float()).topk(self.config.top_k, dim=-1).indices
            probs = F.normalize(scores.gather(1, ids), p=1, dim=1) * self.config.route_scale
            compute = partial(_expert_forward, gate_up=gates[h], down=downs[h])
            if self.checkpoint_experts and torch.is_grad_enabled():
                # During block recomputation avoid retaining FP32 SwiGLU intermediates
                # for all heads at once. Only replay local math, never the transport.
                compute = partial(
                    checkpoint, compute, use_reentrant=False, preserve_rng_state=False
                )
            outputs.append(self.ep(rows, ids, probs, self.config.num_experts, compute))
        return torch.cat(outputs, dim=-1)
