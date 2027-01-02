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

"""Frozen MAGI-2 components and the native video/audio grid for T2AV."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from ...contracts import MediaGeometry, MediaType
from ...samples import LatentState
from ...utils.audio import convert_audio, require_decoded_audio_waveform
from ...utils.media import unit_to_signed_unit_pixels
from ...utils.video import decoded_video_to_unit_float
from ..output_state import DecodedMediaBatch, EncodedOutputState, GeometrySignature

SAMPLE_RATE = 44100
HOP = 1024


@dataclass(frozen=True)
class Geometry:
    """The VAE emits one initial frame, four per remaining latent and a 25 FPS tail."""

    height: int
    width: int
    frames: int
    fps: float

    def __post_init__(self) -> None:
        if self.fps not in (12.5, 25.0):
            raise ValueError(f"MAGI-2 requires frame_rate 12.5 or 25, received {self.fps}")
        if any(type(n) is not int or n <= 0 or n % 16 for n in (self.height, self.width)):
            raise ValueError(
                f"MAGI-2 requires positive multiples of 16, received {self.height}x{self.width}"
            )
        if type(self.frames) is not int or self.decoded_frames < 1 or (self.decoded_frames - 1) % 4:
            raise ValueError(
                f"MAGI-2 requires num_frames = 4*k+{1+self.tail} at {self.fps} FPS, received {self.frames}"
            )

    @property
    def tail(self) -> int:
        return int(self.fps == 25)

    @property
    def decoded_frames(self) -> int:
        return self.frames - self.tail

    @property
    def samples(self) -> int:
        return round(self.frames * SAMPLE_RATE / self.fps)

    @property
    def audio_tokens(self) -> int:
        return math.ceil(self.samples / HOP)

    @property
    def latent_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "video": (
                1,
                48,
                1 + (self.decoded_frames - 1) // 4,
                self.height // 16,
                self.width // 16,
            ),
            "audio": (1, self.audio_tokens, 64),
        }

    @property
    def signature(self) -> GeometrySignature:
        return GeometrySignature(
            media=(
                MediaGeometry(
                    type=MediaType.VIDEO,
                    height=self.height,
                    width=self.width,
                    frames=self.frames,
                    fps=self.fps,
                ),
                MediaGeometry(type=MediaType.AUDIO, samples=self.samples, sample_rate=SAMPLE_RATE),
            )
        )

    @classmethod
    def from_args(cls, args: Any) -> Geometry:
        return cls(args.height, args.width, args.num_frames, args.frame_rate)


class TextEncoder(nn.Module):
    """Keep Qwen in the ordinary preprocessing lifecycle with the official prompt template."""

    def __init__(self, native: Any):
        super().__init__()
        self.native = native
        self.model = native.model

    def forward(self, prompt: str) -> torch.Tensor:
        self.native.device = next(self.model.parameters()).device
        # The native encoder returns an inference tensor. Copy outside inference mode
        # before it becomes an input to a differentiable DiT projection.
        return self.native.encode(prompt, []).clone()


class VideoEncoder(nn.Module):
    def __init__(self, native: Any):
        super().__init__()
        self.model = native.vae
        self.register_buffer("mean", native.mean)
        self.register_buffer("inv_std", native.std.reciprocal())

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        # A singleton spatial key in the native VAE has a unit sequence stride.
        # CUDA efficient SDPA rejects that layout even for a one-element attention.
        if pixels.is_cuda and pixels.shape[-2:] == (16, 16):
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.MATH):
                return self.model.encode(pixels.float(), [self.mean, self.inv_std]).float()
        return self.model.encode(pixels.float(), [self.mean, self.inv_std]).float()


class AudioCodec(nn.Module):
    def __init__(self, native: Any):
        super().__init__()
        self.model = native.vae
        self.register_buffer("mean", native.mean)
        self.register_buffer("std", native.std)

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        return ((self.model.encode(waveform.float()) - self.mean) / self.std).transpose(1, 2)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.model.decode(latent.transpose(1, 2).float() * self.std + self.mean)


def load_media(root: Path) -> dict[str, nn.Module]:
    """Use the SandAI checkout for the frozen components without importing its inference engine."""
    try:
        from inference.model.ear_vae import AudioVAE
        from inference.model.text_encoder import JointTextEncoder
        from inference.model.turbo_vaed import get_turbo_vaed
        from inference.model.vae2_2 import Wan2_2_VAE
    except ImportError as error:
        raise ImportError(
            "Add SandAI-org/MAGI-2 to PYTHONPATH and install the MAGI-2 media dependencies (including flash-attn)"
        ) from error

    cpu = torch.device("cpu")
    return {
        "text_encoder": TextEncoder(
            JointTextEncoder(str(root / "text_encoder"), cpu, offload=False)
        ),
        "vae": get_turbo_vaed(str(root / "turbo_vae"), cpu, torch.bfloat16),
        "video_encoder": VideoEncoder(
            Wan2_2_VAE(vae_pth=str(root / "vae/Wan2.2_VAE.pth"), device=cpu)
        ),
        "audio_vae": AudioCodec(
            AudioVAE(str(root / "ear_vae"), str(root / "base/audio_latent_stats.safetensors"), cpu)
        ),
    }


@dataclass(frozen=True)
class MagiOutputCodec:
    """Bind deterministic posterior means to one configured finite-data AV clip."""

    adapter: Any
    required_components: ClassVar[tuple[str, ...]] = ("video_encoder", "audio_vae")

    def encode_output_state(
        self, media_batch: DecodedMediaBatch, condition: dict, generator=None
    ) -> EncodedOutputState:
        geometry = Geometry.from_args(self.adapter.training_args)
        if len(media_batch) != 1:
            raise ValueError("MAGI-2 requires one audio-video pair per replica")
        video, audio = media_batch[0]
        frames = decoded_video_to_unit_float(video.payload, source="MAGI-2 video")
        if video.fps != geometry.fps or frames.shape != (
            geometry.frames,
            geometry.height,
            geometry.width,
            3,
        ):
            raise ValueError(
                f"MAGI-2 expected video {geometry}, received {frames.shape} at {video.fps} FPS"
            )
        # At 25 FPS the final frame is conventionally repeated after decoding.
        pixels = torch.from_numpy(frames[: geometry.decoded_frames]).permute(3, 0, 1, 2)[None]
        waveform = require_decoded_audio_waveform(audio.payload, source="MAGI-2 audio")
        if waveform.size(-1) < round(geometry.frames * audio.sample_rate / geometry.fps):
            raise ValueError("MAGI-2 target audio is shorter than the configured video")
        waveform = convert_audio(
            waveform, from_rate=audio.sample_rate, to_rate=SAMPLE_RATE, to_channels=2
        )
        waveform = F.pad(
            waveform[:, : geometry.samples], (0, geometry.audio_tokens * HOP - geometry.samples)
        )
        device = self.adapter.device
        with torch.autocast(device_type=device.type, enabled=False):
            video_latents = self.adapter._require_component("video_encoder")(
                unit_to_signed_unit_pixels(pixels.to(device))
            )
            audio_latents = self.adapter._require_component("audio_vae").encode(
                waveform[None].to(device)
            )
        return EncodedOutputState(
            clean_state=LatentState(
                {"video": video_latents.detach(), "audio": audio_latents.detach()}
            ),
            forward_context={"frame_rate": geometry.fps},
            decode_context={"frame_rate": geometry.fps},
            geometry_signatures=(geometry.signature,),
        )
