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

"""Frozen expert partitions loaded independently from the base checkpoint."""

from collections.abc import Iterator

from torch import nn


class ExpertShard(nn.Module):
    """Own local, immutable expert buffers that must follow module movement.

    These non-persistent buffers are restored from the pretrained checkpoint,
    independently on each rank. They are never replica initialization sources.
    """


def local_expert_buffers(root: nn.Module) -> Iterator[str]:
    """Find shard buffers by their prepared names, including any PEFT or role prefixes."""
    for prefix, module in root.named_modules():
        if isinstance(module, ExpertShard):
            for name, _ in module.named_buffers(recurse=False):
                yield f"{prefix}.{name}" if prefix else name
