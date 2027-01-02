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


"""MAGI-2 packed CP streams, grouped-query Ulysses and routed token sharding."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.nn.functional import all_to_all_single
from torch.nn import functional as F

from ..parallelism.collectives import gather_replicated_tokens
from ..parallelism.context import ContextParallelLayout
from ..parallelism.sequence import SequenceBroadcastParameter


class MagiLayout(ContextParallelLayout):
    PACKED = "magi2_video_audio_text"


class RoutedSequenceParallel(SequenceBroadcastParameter):
    """The split projection reduce-scatters rows; the merge projection consumes all rows."""

    def _apply(self, module, device_mesh):
        module.sequence_mesh = device_mesh
        return super()._apply(module, device_mesh)


def _exchange(x: torch.Tensor, mesh: DeviceMesh) -> torch.Tensor:
    rows = x.contiguous()
    return all_to_all_single(torch.empty_like(rows), rows, group=mesh.get_group())


@dataclass(frozen=True)
class PackedContext:
    """Immutable per-forward metadata also captured by activation checkpointing."""

    mesh: DeviceMesh
    sizes: tuple[int, int, int]

    @property
    def rows(self) -> int:
        return (sum(self.sizes) + self.mesh.size() - 1) // self.mesh.size()

    @property
    def start(self) -> int:
        return self.rows * self.mesh.get_local_rank()

    @property
    def local_sizes(self) -> tuple[int, int, int]:
        # All extra rows follow the text. They never enter attention as keys or values.
        v, a, _ = self.sizes
        video_end = min(self.rows, max(0, v - self.start))
        audio_end = min(self.rows, max(0, v + a - self.start))
        return video_end, audio_end - video_end, self.rows - audio_end

    def split(self, x: torch.Tensor) -> torch.Tensor:
        part = x[self.start : self.start + self.rows]
        return F.pad(part, (0, 0) * (x.ndim - 1) + (0, self.rows - len(part)))

    def gather_outputs(self, video: torch.Tensor, audio: torch.Tensor):
        # Both output heads must run before gather: only their local token gradients
        # are reduced over FSDP's DP x CP group by the full-output loss contract.
        width = max(video.size(1), audio.size(1))
        parts = [F.pad(x, (0, width - x.size(1))) for x in (video, audio)]
        packed = F.pad(torch.cat(parts), (0, 0, 0, self.local_sizes[2]))
        full = gather_replicated_tokens(packed, self.mesh, dim=0)
        v, a, _ = self.sizes
        return full[:v, : video.size(1)], full[v : v + a, : audio.size(1)]

    def attention(self, q, k, v, sinks, attend):
        """Exchange local rows for local GQA heads, preserving one sink per query head."""
        degree = self.mesh.size()
        nq, nk = q.size(1) // degree, k.size(1) // degree
        grouped = [t.unflatten(1, (degree, -1)) for t in (q, k, v)]
        send = torch.cat(grouped, dim=2).transpose(0, 1)
        valid = sum(self.sizes)
        full = _exchange(send, self.mesh).flatten(0, 1)[:valid]
        head_sinks = sinks.chunk(degree)[self.mesh.get_local_rank()]
        output = attend(*full.split((nq, nk, nk), dim=1), head_sinks)
        padded = F.pad(output, (0, 0, 0, 0, 0, degree * self.rows - valid))
        received = _exchange(padded.unflatten(0, (degree, self.rows)), self.mesh)
        return received.transpose(0, 1).flatten(1, 2)
