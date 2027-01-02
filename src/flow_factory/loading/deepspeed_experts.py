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

"""DeepSpeed ZeRO-1/2 ownership for pre-routed, grouped expert banks.

Loaded only by a backend that uses DeepSpeed for trainable expert shards.
"""

from collections.abc import Iterator

from deepspeed.moe.layer import MoE
from torch import nn

from .expert_shards import ExpertShard


class DeepSpeedExpertBanks(MoE):
    """Register one grouped expert bank per destination with the native ZeRO engine.

    The layer has one local bank, containing this rank's contiguous expert
    intervals for every head. The caller already owns the router and computes
    destination scores. Only DeepSpeed's group initialization, parameter
    ownership and optimizer reductions are needed at this boundary.
    """

    def __init__(self, shards: nn.ModuleList, size: int) -> None:
        super().__init__(hidden_size=size, expert=shards, num_experts=size, ep_size=size)
        # The existing gate computes the routing probabilities and owns all
        # trainable gate weights. There is no second trainable projection.
        self.deepspeed_moe.gate.wg = nn.Identity()
        for shard in self:
            # ZeRO divides the bucket by the global DP degree before selecting
            # the expert's reduction group. No second average in backward.
            shard.gradient_scale = 1.0

    @property
    def local(self) -> nn.ModuleList:
        """Return the single bank assigned to this EP rank."""
        return self.deepspeed_moe.experts.deepspeed_experts[0]

    def __getitem__(self, head: int) -> ExpertShard:
        return self.local[head]

    def __len__(self) -> int:
        return len(self.local)

    def __iter__(self) -> Iterator[ExpertShard]:
        return iter(self.local)

    def bind_optimizer_parameters(self) -> None:
        """Restore DeepSpeed markers lost when a role deep-copies Parameter objects."""
        for p in self.local.parameters():
            p.allreduce = False
            p.group_name = self.expert_group_name
            p._flow_factory_expert_group = self.expert_group_name
