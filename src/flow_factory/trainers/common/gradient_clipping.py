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

"""Global L2 clipping for optimizer groups containing rank-local expert weights."""

from collections.abc import Iterable

import torch
import torch.distributed as dist
from accelerate import Accelerator, DistributedType
from torch import nn

from ...loading.expert_shards import ExpertShard


def clip_grad_norm_(
    accelerator: Accelerator, model: nn.Module, parameters: Iterable[nn.Parameter], max_norm: float
) -> torch.Tensor | None:
    """Delegate to the backend unless local expert gradients need a separate reduction."""
    backend = getattr(accelerator, "distributed_type", None)
    ddp = backend == DistributedType.MULTI_GPU
    fsdp1 = backend == DistributedType.FSDP and not getattr(accelerator, "is_fsdp2", False)
    if (
        not (ddp or fsdp1)
        or getattr(getattr(model, "module", model), "has_trainable_experts", False) is not True
    ):
        return accelerator.clip_grad_norm_(parameters, max_norm)

    accelerator.unscale_gradients()
    expert_ids = {
        id(param)
        for layer in model.modules()
        if isinstance(layer, ExpertShard)
        for param in layer.parameters(recurse=False)
    }
    active = [p for p in parameters if p.grad is not None]
    # Under FULL_SHARD or SHARD_GRAD_OP every dense gradient is also local.
    # DDP has already averaged dense gradients, so add them only after SUM.
    local = [p.grad for p in active if fsdp1 or id(p) in expert_ids]
    squared = torch.zeros((), device=accelerator.device, dtype=torch.float32)
    if local:
        squared.add_(nn.utils.get_total_norm(local).float().square())
    dist.all_reduce(squared, op=dist.ReduceOp.SUM)
    if ddp:
        dense = [p.grad for p in active if id(p) not in expert_ids]
        if dense:
            squared.add_(nn.utils.get_total_norm(dense).float().square())
    norm = squared.sqrt()
    nn.utils.clip_grads_with_norm_(active, max_norm, norm)
    return norm
