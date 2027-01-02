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

"""Local expert partitions loaded independently from the base checkpoint."""

from collections.abc import Iterator

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard


class ExpertShard(nn.Module):
    """Own the local expert matrices of one head.

    Frozen matrices are non-persistent buffers. Trainable intervals remain
    outside replica reduction. FSDP2 represents them as global DTensors.
    """

    def make_local_trainable(self, world_size: int) -> None:
        """Expose the local interval to a non-DTensor optimizer."""
        self.gradient_scale = 1 / world_size
        for name, value in list(self.named_buffers(recurse=False)):
            delattr(self, name)
            self.register_parameter(name, nn.Parameter(value.float()))

    def make_trainable(self, mesh: DeviceMesh, *, sequence_degree: int) -> None:
        """Expose the already partitioned slices as global optimizer parameters."""
        # The gathered output loss is scaled by CP. SP sends each row only
        # once across TP, ordinary TP sends the same rows from every peer.
        # EP sums all source gradients, so divide out the remaining replicas.
        self.gradient_scale = sequence_degree / mesh.size()
        for name, value in list(self.named_buffers(recurse=False)):
            delattr(self, name)
            # Set the master dtype before wrapping. Changing DTensor.data later
            # can leave local storage and optimizer moments in the old dtype.
            weight = DTensor.from_local(
                value.float(), mesh, [Shard(0)] * mesh.ndim, run_check=False
            )
            self.register_parameter(name, nn.Parameter(weight))


def local_expert_tensors(root: nn.Module) -> Iterator[str]:
    """Names to skip during replica initialization, including PEFT or role prefixes."""
    for prefix, module in root.named_modules():
        if isinstance(module, ExpertShard):
            for name, _ in (
                *module.named_buffers(recurse=False),
                *module.named_parameters(recurse=False),
            ):
                yield f"{prefix}.{name}" if prefix else name
