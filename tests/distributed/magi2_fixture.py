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

"""Two-block native MAGI-2 fixture with a differentiable video and audio codec."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

from flow_factory.hparams import Arguments
from flow_factory.models.magi2.transformer import MagiConfig, MagiTransformer
from flow_factory.models.parallelism.expert import ExpertParallel


def tiny_config():
    return MagiConfig(
        num_layers=2,
        hidden_size=32,
        head_dim=16,
        num_heads_q=2,
        num_heads_kv=1,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=16,
        intermediate_size=32,
        mm_layers=[0],
        use_multimodal_rope=True,
        mhc_config={"num_stream": 4},
        moe_config=dict(
            num_heads=2,
            num_experts=4,
            top_k=2,
            route_scale=5.16,
            moe_layers=[1],
            expert_intermediate_size=16,
            shared_expert_intermediate_size=16,
            modality_specific_expert_intermediate_size=16,
            split_merge_intermediate_size=32,
        ),
    )


def write_checkpoint(base: Path, config=None):
    torch.manual_seed(38)
    model = MagiTransformer(config or tiny_config(), ExpertParallel())
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "W_" in name:
                nn.init.normal_(p, std=0.05)
    base.mkdir()
    (base / "config.json").write_text(model.arch.model_dump_json())
    state = model.state_dict()
    save_file(state, base / "model.safetensors")
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in state}})
    )
    return model


class Text(nn.Module):
    def forward(self, prompt):
        return torch.ones(3, 16) * len(prompt)


class EncodeVideo(nn.Module):
    def forward(self, pixels):
        return pixels[:, :, ::4, ::16, ::16].repeat(1, 16, 1, 1, 1)


class DecodeVideo(nn.Module):
    def decode(self, latent):
        video = latent[:, :3].float()
        return torch.nn.functional.interpolate(video, size=(5, 16, 16))


class Audio(nn.Module):
    def encode(self, x):
        return x[:, :, ::1024].transpose(1, 2).repeat(1, 1, 32)

    def decode(self, x):
        return x[:, :, :2].transpose(1, 2).repeat_interleave(1024, dim=-1)


def media_components(root):
    return dict(
        vae=DecodeVideo(), audio_vae=Audio(), text_encoder=Text(), video_encoder=EncodeVideo()
    )


def build_fixture(root, tp_size):
    root.mkdir(parents=True, exist_ok=True)
    write_checkpoint(root / "base")


def make_config(root, output, options):
    return Arguments.from_dict(
        {
            "mixed_precision": "bf16",
            "model": {
                "model_type": "magi2",
                "model_name_or_path": str(root),
                "finetune_type": options["training_mode"],
                "target_modules": "all",
                "trainable_parameters_dtype": "fp32",
            },
            "data": {
                "datasets": [
                    {"name": "tiny", "dataset_dir": str(root / "tiny"), "train": {"weight": 1}}
                ],
                "cache_dir": str(root / "cache"),
                "dataloader_num_workers": 0,
                "preprocessing_batch_size": 1,
                "enable_preprocess": True,
            },
            "train": {
                "trainer_type": "grpo",
                "per_device_batch_size": 1,
                "num_inference_steps": 3,
                "guidance_scale": 1.0,
                "resolution": [16, 16],
                "num_frames": 6,
                "frame_rate": 25.0,
                "group_size": 2,
                "unique_sample_num_per_epoch": 2,
                "gradient_step_per_epoch": 1,
                "enable_gradient_checkpointing": True,
                "latent_storage_dtype": "fp32",
            },
            "eval": {"eval_freq": 0},
            "scheduler": {
                "dynamics_type": "CPS",
                "noise_level": 0.8,
                "num_sde_steps": 1,
                "sde_steps": [0],
            },
            "rewards": [
                {"name": "media", "reward_model": "refl_reward.MediaReward", "device": "cuda"}
            ],
            "log": {"logging_backend": "none", "save_dir": str(output)},
        }
    )
