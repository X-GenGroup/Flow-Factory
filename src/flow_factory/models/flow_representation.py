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

"""Model-owned declaration of intermediate flow representations."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FlowFeature:
    """Describe one feature entry on a joint-transformer block."""

    block: int
    sigma: float
    stream_index: int
    token_limit: int | None = None
    grid: int | None = None
    layer_norm: bool = False

    @property
    def name(self) -> str:
        return f"backbone/{self.stream_index}/{self.block}/{self.sigma}"

    def project(
        self, tokens: torch.Tensor, grid_shape: tuple[int, int] | None = None
    ) -> torch.Tensor:
        values = tokens.float()
        if self.token_limit is not None:
            values = values[:, : self.token_limit]
        if self.layer_norm:
            values = F.layer_norm(values, (values.shape[-1],))
        if self.grid is not None:
            if grid_shape is None:
                raise ValueError(f"Flow feature {self.name} requires image token grid dimensions")
            height, width = grid_shape
            length = height * width
            values = values[:, :length].transpose(1, 2).unflatten(2, grid_shape)
            values = F.adaptive_avg_pool2d(values, (min(height, self.grid), min(width, self.grid)))
        return values.flatten(1)
