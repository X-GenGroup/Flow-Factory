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

"""Trainable MAGI-2 denoiser with the released packed parameter layout."""

from __future__ import annotations

from functools import partial

import torch
from pydantic import BaseModel, ConfigDict, PositiveInt
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from diffusers import ConfigMixin, ModelMixin

from ..parallelism.collectives import gather_replicated_tokens
from ..parallelism.expert import ExpertParallel
from .moe import MoEConfig, MultiHeadExperts, swiglu
from .parallel import PackedContext


class StreamConfig(BaseModel):
    num_stream: PositiveInt


class MagiConfig(BaseModel):
    """The architecture in base/config.json. Rows are always video, audio, then text."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    num_layers: PositiveInt
    hidden_size: PositiveInt
    head_dim: PositiveInt
    num_heads_q: PositiveInt
    num_heads_kv: PositiveInt
    video_in_channels: PositiveInt
    audio_in_channels: PositiveInt
    text_in_channels: PositiveInt
    intermediate_size: PositiveInt
    mm_layers: tuple[int, ...]
    use_multimodal_rope: bool
    mhc_config: StreamConfig
    moe_config: MoEConfig


Sizes = tuple[int, int, int]


def _linear(inputs: int, outputs: int, groups: int = 1, *, fp32: bool = False) -> nn.Linear:
    return nn.Linear(
        inputs, outputs * groups, bias=False, dtype=torch.float32 if fp32 else torch.bfloat16
    )


def _project(layer: nn.Linear, x: torch.Tensor, sizes: Sizes, groups: int) -> torch.Tensor:
    """Select packed modality rows while allowing PEFT to wrap the original projection."""
    x = x.to(layer.weight.dtype)
    if groups == 1:
        return layer(x)
    if type(layer) is nn.Linear and not isinstance(layer.weight, torch.distributed.tensor.DTensor):
        return torch.cat(
            [F.linear(part, w) for part, w in zip(x.split(sizes), layer.weight.chunk(groups))]
        )
    values = layer(x).unflatten(-1, (groups, -1))
    return torch.cat([part[:, i] for i, part in enumerate(values.split(sizes))])


def _rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.size(-1),), eps=1e-6)


class PackedNorm(nn.Module):
    def __init__(self, width: int, groups: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(groups * width))
        self.groups = groups

    def forward(self, x: torch.Tensor, sizes: Sizes) -> torch.Tensor:
        values = _rms(x)
        if self.groups == 1:
            return values * self.weight.float()
        return torch.cat(
            [part * w.float() for part, w in zip(values.split(sizes), self.weight.chunk(3))]
        )


def rotary_angles(
    config: MagiConfig, grid: tuple[int, int, int], sizes: Sizes, fps: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build text, time, row and column coordinates on the shared five-Hz timeline."""
    frames, height, width = grid
    video, audio, text = sizes
    duration = max((1 + (frames - 1) * 4) / fps, audio / 43.066)

    def axis(n: int) -> torch.Tensor:
        return torch.arange(n, device=device, dtype=torch.float32)

    times = axis(frames)
    if frames > 1:
        times[1:] = 5 * (1 / fps + (duration - 1 / fps) / (frames - 1) * (axis(frames - 1) + 0.5))
    positions = torch.zeros(sum(sizes), 4, device=device)
    positions[:video, 1:] = torch.cartesian_prod(
        times, axis(height) - (height - 1) / 2, axis(width) - (width - 1) / 2
    )
    positions[video : video + audio, 0] = 1
    positions[video : video + audio, 1] = (axis(audio) + 0.5) * (duration / audio) * 5
    positions[video + audio :, 0] = axis(text) + 2
    # The native frequency count uses hidden / query heads, not the wider QKV head size.
    bands = config.hidden_size // config.num_heads_q // 8
    phase = positions.unsqueeze(-1) * (1 / (10000 ** (axis(bands) / bands)))
    return phase.sin().flatten(1), phase.cos().flatten(1)


def _rotate(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    sin, cos = (part[:, None] for part in rope)
    first, second, tail = x.split(
        (sin.size(-1), sin.size(-1), x.size(-1) - 2 * sin.size(-1)), dim=-1
    )
    return torch.cat(
        (first * cos - second * sin, second * cos + first * sin, tail), dim=-1
    ).bfloat16()


def sink_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor
) -> torch.Tensor:
    """Give each head one zero-value key with its learned logit, including its gradient.

    An extra coordinate carries the sink logit. Padding to a multiple of eight
    keeps SDPA eligible for fused kernels without constructing a quadratic mask.
    """
    width = q.size(-1)
    q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))
    bias = sinks.reshape(1, -1, 1, 1).expand(1, -1, q.size(2), 1)
    q = F.pad(torch.cat((q, (bias.float() * width**0.5).to(q)), dim=-1), (0, 7))
    k = F.pad(k, (0, 8, 0, 1))
    k[..., -1, width] = 1
    v = F.pad(v, (0, 8, 0, 1))
    # Automatic SDPA selection can change with grad mode. Even one BF16 rounding
    # difference can select a different expert at the next top-k boundary.
    backend = (
        SDPBackend.FLASH_ATTENTION
        if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
        else SDPBackend.MATH
    )
    with sdpa_kernel(backend):
        out = F.scaled_dot_product_attention(q, k, v, scale=width**-0.5, enable_gqa=True)
    return out[0, :, :, :width].transpose(0, 1)


class Attention(nn.Module):
    def __init__(self, config: MagiConfig, groups: int):
        super().__init__()
        self.groups = groups
        self.width, self.heads, self.kv = config.head_dim, config.num_heads_q, config.num_heads_kv
        hidden = config.hidden_size
        self.pre_norm = PackedNorm(hidden, groups)
        self.linear_qkv = _linear(hidden, (self.heads + 2 * self.kv) * self.width, groups)
        self.linear_g = _linear(hidden, self.heads, groups, fp32=True)
        self.linear_proj = _linear(self.heads * self.width, hidden, groups)
        self.q_norm = PackedNorm(self.width, groups)
        self.k_norm = PackedNorm(self.width, groups)
        self.sinks = nn.Parameter(torch.zeros(self.heads))

    def forward(self, x: torch.Tensor, sizes: Sizes, rope: tuple) -> torch.Tensor:
        x = self.pre_norm(x, sizes).bfloat16()
        gate = _project(self.linear_g, x, sizes, self.groups).float().sigmoid()
        qkv = _project(self.linear_qkv, x, sizes, self.groups).unflatten(-1, (-1, self.width))
        q, k, v = qkv.split((self.heads, self.kv, self.kv), dim=1)
        q = _rotate(self.q_norm(q, sizes), rope[:2])
        k = _rotate(self.k_norm(k, sizes), rope[:2])
        context = rope[2] if len(rope) == 3 else None
        attended = (
            sink_attention(q, k, v.bfloat16(), self.sinks)
            if context is None
            else context.attention(q, k, v.bfloat16(), self.sinks, sink_attention)
        )
        gated = (attended.float() * gate.unsqueeze(-1)).flatten(1).bfloat16()
        return _project(self.linear_proj, gated, sizes, self.groups).bfloat16()


class FeedForward(nn.Module):
    def __init__(self, config: MagiConfig, groups: int, routed: bool, ep: ExpertParallel):
        super().__init__()
        width, inner, moe = config.hidden_size, config.intermediate_size, config.moe_config
        self.groups = 3 if routed else groups
        self.pre_norm = PackedNorm(width, self.groups)
        self.routed = routed
        if not routed:
            self.gate_up_proj = _linear(width, 2 * inner, groups)
            self.down_proj = _linear(inner, width, groups)
            return
        self.split_linear = _linear(width, moe.split_merge_intermediate_size)
        self.merge_linear = _linear(moe.split_merge_intermediate_size, width)
        self.moe_mlp = MultiHeadExperts(moe, ep)
        self.shared_gate_up_proj = _linear(width, 2 * moe.shared_expert_intermediate_size)
        self.shared_down_proj = _linear(moe.shared_expert_intermediate_size, width)
        self.modality_gate_up_proj = _linear(
            width, 2 * moe.modality_specific_expert_intermediate_size, 3
        )
        self.modality_down_proj = _linear(moe.modality_specific_expert_intermediate_size, width, 3)

    def forward(self, x: torch.Tensor, sizes: Sizes) -> torch.Tensor:
        x = self.pre_norm(x, sizes).bfloat16()
        if not self.routed:
            expanded = _project(self.gate_up_proj, x, sizes, self.groups)
            return _project(self.down_proj, swiglu(expanded), sizes, self.groups).bfloat16()
        mesh = self.moe_mlp.sequence_mesh
        padded = x if mesh is None else F.pad(x, (0, 0, 0, -len(x) % mesh.size()))
        split = _project(self.split_linear, padded, sizes, 1).bfloat16()
        routed = self.moe_mlp(split)
        if mesh is not None:
            routed = gather_replicated_tokens(routed, mesh, dim=0)[: len(x)]
        routed = _project(self.merge_linear, routed, sizes, 1)
        shared = swiglu(_project(self.shared_gate_up_proj, x, sizes, 1))
        shared = _project(self.shared_down_proj, shared, sizes, 1)
        specific = swiglu(_project(self.modality_gate_up_proj, x, sizes, 3))
        specific = _project(self.modality_down_proj, specific, sizes, 3)
        return (routed + (shared + specific)).bfloat16()


class StreamMixer(nn.Module):
    """Manifold-constrained hyper-connection around an attention or MLP branch."""

    def __init__(self, config: MagiConfig, groups: int):
        super().__init__()
        self.groups = groups
        n = config.mhc_config.num_stream
        self.proj = _linear(n * config.hidden_size, n * (n + 2), groups, fp32=True)
        self.bias = nn.Parameter(torch.zeros(n * (n + 2)))

    def forward(self, state: torch.Tensor, sizes: Sizes, branch: nn.Module, *args) -> torch.Tensor:
        n = state.size(1)
        logits = (
            _project(self.proj, _rms(state.flatten(1)), sizes, self.groups).float()
            + self.bias.float()
        )
        pre, post, matrix = logits.split((n, n, n * n), dim=-1)
        matrix = matrix.view(-1, n, n).softmax(-1) + 1e-12
        for _ in range(20):
            for dim in (1, 2):
                matrix = matrix / (matrix.sum(dim, keepdim=True) + 1e-12)
        inputs = torch.bmm(pre.sigmoid().to(state).float()[:, None], state.float()).squeeze(1)
        update = branch(inputs.to(state), sizes, *args)
        residual = torch.bmm(matrix.to(state).float(), state.float())
        return (
            residual + (2 * post.sigmoid()).to(state).float()[:, :, None] * update.float()[:, None]
        ).to(state)


class MagiBlock(nn.Module):
    def __init__(self, config: MagiConfig, index: int, ep: ExpertParallel):
        super().__init__()
        groups = 3 if index in config.mm_layers else 1
        self.mhc_attn = StreamMixer(config, groups)
        self.attention = Attention(config, groups)
        self.mhc_mlp = StreamMixer(config, groups)
        self.mlp = FeedForward(config, groups, index in config.moe_config.moe_layers, ep)

    def forward(self, state: torch.Tensor, sizes: Sizes, rope: tuple) -> torch.Tensor:
        state = self.mhc_attn(state, sizes, self.attention, rope)
        return self.mhc_mlp(state, sizes, self.mlp)


class MagiTransformer(ModelMixin, ConfigMixin):
    """Consume one AV sequence per replica. Only the routed MLP communicates across EP."""

    _no_split_modules = ["MagiBlock"]
    _keep_in_fp32_modules_strict = [
        "pre_adapter",
        "post_adapter",
        "mhc_attn",
        "mhc_mlp",
        "router",
        "sinks",
        "q_norm",
        "k_norm",
        "pre_norm",
        "linear_g",
    ]

    def __init__(self, arch: MagiConfig | dict, ep: ExpertParallel | None = None):
        super().__init__()
        arch = MagiConfig.model_validate(arch)
        ep = ep or ExpertParallel()
        width = arch.hidden_size * arch.mhc_config.num_stream
        bands = arch.hidden_size // arch.num_heads_q // 8
        if (
            not arch.use_multimodal_rope
            or arch.num_heads_q % arch.num_heads_kv
            or not 0 < 8 * bands <= arch.head_dim
            or width < 64
        ):
            raise ValueError(f"Invalid MAGI-2 attention layout {arch}")
        self.arch = arch
        self.register_to_config(arch=arch.model_dump())
        self.pre_adapter = nn.Module()
        self.post_adapter = nn.Module()
        for name in ("video", "audio", "text"):
            channels = getattr(arch, name + "_in_channels")
            setattr(
                self.pre_adapter,
                name + "_embedder",
                nn.Linear(channels, width, dtype=torch.float32),
            )
            if name != "text":
                setattr(
                    self.post_adapter, "final_linear_" + name, _linear(width, channels, fp32=True)
                )
        self.block = nn.Module()
        self.block.layers = nn.ModuleList(MagiBlock(arch, i, ep) for i in range(arch.num_layers))
        self.context_mesh = None
        self._checkpoint = None

    def set_attention_backend(self, backend):
        if backend != "native":
            raise ValueError(f"MAGI-2 attention sinks require native SDPA, received {backend!r}")

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        """Preserve FP32 updates when Diffusers reconstructs a full training checkpoint."""
        kwargs.setdefault("torch_dtype", torch.float32)
        return super().from_pretrained(*args, **kwargs)

    def enable_gradient_checkpointing(self, gradient_checkpointing_func=None) -> None:
        self._checkpoint = gradient_checkpointing_func or partial(checkpoint, use_reentrant=False)
        for module in self.modules():
            if isinstance(module, MultiHeadExperts) and module.ep.size > 1:
                module.checkpoint_experts = module.shards[0].W_down.requires_grad

    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        video_sigma: torch.Tensor,
        audio_sigma: torch.Tensor,
        fps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict noise-ward velocities on native video [C,T,H,W] and audio [A,C] grids."""
        grid = tuple(video.shape[1:])
        with torch.autocast(device_type=video.device.type, enabled=False):
            inputs = (video.flatten(1).T, audio, text)
            sizes = tuple(map(len, inputs))
            rope = rotary_angles(self.arch, grid, sizes, fps, video.device)
            hidden = []
            for name, rows in zip(("video", "audio", "text"), inputs):
                layer = getattr(self.pre_adapter, name + "_embedder")
                hidden.append(layer(rows.to(layer.weight.dtype)))
            times = torch.cat(
                (
                    video_sigma.expand(sizes[0]),
                    audio_sigma.expand(sizes[1]),
                    audio_sigma.new_zeros(sizes[2]),
                )
            ).float()
            frequencies = (
                -torch.log(torch.tensor(10000.0, device=video.device))
                * torch.arange(32, device=video.device)
                / 32
            ).exp()
            phase = times[:, None] * 1000 * frequencies
            x = torch.cat((phase.cos(), phase.sin(), torch.cat(hidden)[:, 64:]), dim=1).bfloat16()
            state = x.view(len(x), self.arch.mhc_config.num_stream, -1)
            context = None
            if self.context_mesh is not None:
                context = PackedContext(self.context_mesh, sizes)
                state = context.split(state)
                rope = (context.split(rope[0]), context.split(rope[1]), context)
                sizes = context.local_sizes
            for layer in self.block.layers:
                if self._checkpoint is not None and torch.is_grad_enabled():
                    state = self._checkpoint(layer, state, sizes, rope)
                else:
                    state = layer(state, sizes, rope)
            v, a, _ = state.flatten(1).split(sizes)
            v = self.post_adapter.final_linear_video(
                _rms(v).to(self.post_adapter.final_linear_video.weight.dtype)
            )
            a = self.post_adapter.final_linear_audio(
                _rms(a).to(self.post_adapter.final_linear_audio.weight.dtype)
            )
            if context is not None:
                v, a = context.gather_outputs(v, a)
            return v.T.reshape_as(video).float(), a.float()
