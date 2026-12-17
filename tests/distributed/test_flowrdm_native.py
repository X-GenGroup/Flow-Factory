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

"""Native FlowRDM backbone, velocity replay and continuation under composed FSDP2."""

import json
import os
import subprocess
import sys
import traceback
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from conftest import run_gloo_ranks
from test_model_preparation import runtime_observation

MODELS = {
    "sd35": ("sd3-5", [64, 64], 1.0, "JointTransformerBlock"),
    "flux": ("flux1", [64, 96], 3.5, "FluxTransformerBlock,FluxSingleTransformerBlock"),
}

TAPS_BY_FAMILY = {
    "sd35": {
        "latent_weight": 1.0 / 3.0,
        "feature_normalization": "joint",
        "feature_batch_size": 2,
        "backbone_taps": [
            {
                "stream": "text",
                "layer": 0,
                "sigma": 0.5,
                "token_limit": 77,
                "layer_norm": True,
            }
        ],
    },
    "flux": {
        "latent_weight": 0.0,
        "feature_normalization": "per_tap",
        "feature_batch_size": 2,
        "backbone_taps": [
            {
                "stack": "double",
                "stream": "image",
                "layer": 0,
                "sigma": 0.5,
                "pool": "adaptive_grid",
                "grid": 16,
            }
        ],
    },
}


def _build_fixture(root, family):
    args = (
        ["sd35_cp_fixture.py", str(root), "medium"]
        if family == "sd35"
        else ["flux_sft_fixture.py", str(root)]
    )
    subprocess.run([sys.executable, str(Path(__file__).with_name(args[0])), *args[1:]], check=True)
    prompts = root / "prompts"
    prompts.mkdir()
    (prompts / "train.jsonl").write_text(
        "".join(json.dumps({"prompt": f"a red image {i}"}) + "\n" for i in range(8))
    )


def _config(root, output, family, size, resume):
    from flow_factory.hparams import Arguments

    model_type, resolution, guidance, _ = MODELS[family]
    return Arguments.from_dict(
        {
            "mixed_precision": "bf16",
            "parallelism": {
                "dp_shard_size": 2,
                "cp_size": size,
                "tp_size": size,
                "sequence_parallel": size > 1,
            },
            "model": {
                "model_type": model_type,
                "model_name_or_path": str(root / "model"),
                "target_components": ["transformer"],
                "finetune_type": "lora",
                "target_modules": "default",
                "component_load_dtypes": "float32",
                "lora_rank": 2,
                "lora_alpha": 2,
                **({"resume_type": "state", "resume_path": resume} if resume else {}),
            },
            "data": {
                "datasets": [
                    {"name": "tiny", "dataset_dir": str(root / "prompts"), "train": {"weight": 1}}
                ],
                "cache_dir": str(root / "cache"),
                "dataloader_num_workers": 0,
                "preprocessing_batch_size": 1,
                "sampler_type": "rank_local",
            },
            "train": {
                "trainer_type": "flowrdm",
                **TAPS_BY_FAMILY[family],
                "max_epochs": 2,
                "per_device_batch_size": 1,
                "resolution": resolution,
                "num_inference_steps": 3,
                "guidance_scale": guidance,
                "group_size": 2,
                "unique_sample_num_per_epoch": 4,
                "gradient_step_per_epoch": 2,
                "gradient_accumulation_steps": "auto",
                "num_inner_epochs": 1,
                "enable_gradient_checkpointing": True,
                "seed": 17,
                "shuffle_samples": False,
            },
            "scheduler": {
                "dynamics_type": "Flow-SDE",
                "sde_steps": [0, 1, 2],
                "num_sde_steps": None,
                "noise_level": 0.7,
                "replay_steps": "all",
                "seed": 17,
            },
            "rewards": [
                {
                    "name": "member",
                    "reward_model": "wan_online_reward.MemberReward",
                    "device": "cpu",
                    "batch_size": 2,
                }
            ],
            "acceleration": {
                "shared": [{"name": "attention_backend", "params": {"backend": "native"}}]
            },
            "optimizers": [{"name": "default", "learning_rate": 1e-3, "max_grad_norm": 1.0}],
            "log": {
                "save_model_only": False,
                "save_freq": 1,
                "save_dir": str(output),
                "run_name": "flowrdm",
                "logging_backend": "none",
                "verbose": False,
            },
            "eval": {"eval_freq": 0},
        }
    )


def _features(trainer, family):
    from flow_factory.models.flux.flux1 import Flux1Sample
    from flow_factory.models.stable_diffusion.sd3_5 import SD3_5Sample
    from flow_factory.samples import LatentState
    from flow_factory.trainers.rl.flowrdm.backbone import (
        collect_backbone_features,
        pull_back_backbone,
    )

    generator = torch.Generator().manual_seed(413)

    def rand(shape):
        return torch.randn(shape, generator=generator)

    if family == "sd35":
        latents = rand((2, 16, 8, 8))
        samples = [
            SD3_5Sample(prompt_embeds=rand((144, 32)), pooled_prompt_embeds=rand((16,)))
            for _ in range(2)
        ]
    else:
        latents = rand((2, 24, 16))
        rows, cols = torch.meshgrid(torch.arange(4), torch.arange(6), indexing="ij")
        ids = torch.stack((torch.zeros_like(rows), rows, cols), dim=-1).reshape(24, 3)
        samples = [
            Flux1Sample(
                prompt_embeds=rand((16, 16)),
                pooled_prompt_embeds=rand((8,)),
                img_ids=ids,
                height=64,
                width=96,
            )
            for _ in range(2)
        ]
    state = LatentState({"latent": latents})
    features = collect_backbone_features(trainer, samples, state)
    weights = {key: rand(value.shape) for key, value in features.items()}
    gradient = pull_back_backbone(trainer, samples, state, weights)["latent"]
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
    return {"features": features, "input_vjp": gradient}


def _worker(rank, store, directory, options):
    from wan_online_reward import MemberReward

    from flow_factory.trainers.loader import load_trainer

    family, size, train = options["family"], options["size"], options["train"]
    result = {"rank": rank}
    directory = Path(directory)
    world = 2 * size**2
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        ACCELERATE_USE_FSDP="true",
        ACCELERATE_MIXED_PRECISION="no",
        FSDP_VERSION="2",
        FSDP_AUTO_WRAP_POLICY="TRANSFORMER_BASED_WRAP",
        FSDP_TRANSFORMER_CLS_TO_WRAP=MODELS[family][3],
        FSDP_STATE_DICT_TYPE="FULL_STATE_DICT",
        FSDP_CPU_RAM_EFFICIENT_LOADING="false",
        FSDP_RESHARD_AFTER_FORWARD="true",
        FSDP_SYNC_MODULE_STATES="true",
        FSDP_ACTIVATION_CHECKPOINTING="false",
    )
    torch.cuda.set_device(rank)
    try:
        dist.init_process_group(
            "nccl",
            store=dist.FileStore(store, world),
            rank=rank,
            world_size=world,
            timeout=timedelta(seconds=180),
        )
        trainer = load_trainer(
            _config(Path(options["fixture"]), directory, family, size, options["resume"])
        )
        result["runtime"] = runtime_observation(trainer.accelerator)
        if not train:
            torch.save(_features(trainer, family), directory / f"features-{rank}.pt")
        if train:
            updates = []
            log_data = trainer.log_data

            def log(values, step=None):
                if "train/loss" in values:
                    updates.append(
                        {key: float(values[key]) for key in ("train/loss", "train/grad_norm")}
                    )
                return log_data(values, step=step)

            trainer.log_data = log
            trainer.start()
            assert trainer.progress.optimizer_step == 4
            assert len(updates) == (2 if options["resume"] else 4)
            for update in updates:
                assert torch.isfinite(torch.tensor(list(update.values()))).all()
                assert update["train/grad_norm"] > 0
            if trainer.accelerator.is_main_process:
                assert MemberReward.scored
            result.update(updates=updates, bandwidths=trainer._flowrdm_bandwidth.values)
        else:
            trainer.cleanup(wait=True)
        dist.barrier()
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        (directory / f"rank-{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(directory, fixture, family, size, *, train=False, resume=None):
    count = 2 * size**2
    records = run_gloo_ranks(
        _worker,
        directory,
        count,
        {
            "fixture": str(fixture),
            "size": size,
            "family": family,
            "train": train,
            "resume": str(resume) if resume else None,
        },
        timeout=240,
    )
    assert all("error" not in r for r in records), records
    for index, record in enumerate(records):
        assert record["runtime"]["world_size"] == count
        assert record["runtime"]["rank"] == index
        assert record["runtime"]["distributed_type"] == "FSDP"
        assert record["runtime"]["fsdp_version"] == 2
    return records


def _checkpoint(path, index):
    return path / "flowrdm" / "checkpoints" / f"checkpoint-{index}"


@pytest.mark.parametrize("family", ["sd35", "flux"])
def test_cuda_flowrdm_tp_sp_cp(tmp_path, family):
    if torch.cuda.device_count() < 8:
        pytest.skip("requires eight GPUs for FSDP2 DP2 TP2 CP2")
    fixture, control, parallel, composed, resumed = (
        tmp_path / name
        for name in ("fixture", "control", "parallel-features", "composed", "resumed")
    )
    _build_fixture(fixture, family)
    _run(control, fixture, family, 1)
    _run(parallel, fixture, family, 2)
    expected = torch.load(control / "features-0.pt", weights_only=True)
    leader = torch.load(parallel / "features-0.pt", weights_only=True)
    for rank in range(8):
        value = torch.load(parallel / f"features-{rank}.pt", weights_only=True)
        torch.testing.assert_close(value, leader, atol=0, rtol=0)
        torch.testing.assert_close(value["features"], expected["features"], atol=0.035, rtol=0.025)
        torch.testing.assert_close(value["input_vjp"], expected["input_vjp"], atol=0.06, rtol=0.035)
    relative_vjp = (leader["input_vjp"] - expected["input_vjp"]).norm() / expected[
        "input_vjp"
    ].norm()
    assert relative_vjp < 0.05
    print(
        f"FlowRDM {family}: eight prepared ranks, relative input VJP error {float(relative_vjp):.6g}"
    )
    native = _run(composed, fixture, family, 2, train=True)
    if family == "sd35":
        continued = _run(resumed, fixture, family, 2, train=True, resume=_checkpoint(composed, 1))
        for continuous, restart in zip(native, continued):
            assert continuous["updates"][2:] == restart["updates"]
            assert continuous["bandwidths"] == restart["bandwidths"]
        before, after = (_checkpoint(path, 2) for path in (composed, resumed))
        model = [
            torch.load(path / "pytorch_model_fsdp.bin", weights_only=True)
            for path in (before, after)
        ]
        moments = [
            torch.load(path / "optimizer.bin", weights_only=True) for path in (before, after)
        ]
        torch.testing.assert_close(*model, atol=0, rtol=0)
        torch.testing.assert_close(moments[0]["state"], moments[1]["state"], atol=0, rtol=0)
        assert json.dumps(moments[0]["param_groups"], sort_keys=True) == json.dumps(
            moments[1]["param_groups"], sort_keys=True
        )
        print(
            "FlowRDM SD3.5: model, Adam, calibrated bandwidth and remaining updates are exact after resume"
        )
