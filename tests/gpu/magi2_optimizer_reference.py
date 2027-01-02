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

"""Compare a rank-local MAGI-2 expert optimizer with a dense EP1 reference."""

from contextlib import nullcontext

import torch
import torch.distributed as dist
from accelerate import Accelerator
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from flow_factory.hparams.optimizer_args import AdamWOptimizerArguments
from flow_factory.models.magi2.moe import MultiHeadExperts
from flow_factory.models.model_bundle import ModelBundle
from flow_factory.models.parallelism.expert import ExpertParallel
from flow_factory.optimizer import build_optimizer
from flow_factory.trainers.common.gradient_clipping import clip_grad_norm_
from tests.distributed.magi2_fixture import tiny_config


def _optimizer(model, clip):
    # A visible epsilon makes the first AdamW update sensitive to gradient scaling.
    config = AdamWOptimizerArguments(
        name="default",
        learning_rate=0.013,
        weight_decay=0.0001,
        eps=0.001,
        foreach=False,
        max_grad_norm=clip,
    )
    return build_optimizer([config], {"default": list(model.parameters())})


def _prepare(local, backend, device, clip):
    if backend.startswith("zero"):
        import deepspeed

        from flow_factory.loading.deepspeed_experts import DeepSpeedExpertBanks

        local.shards = DeepSpeedExpertBanks(local.shards, dist.get_world_size())
        local.shards.bind_optimizer_parameters()
        bundle = ModelBundle({"moe": local})
        engine, optimizer, _, _ = deepspeed.initialize(
            model=bundle,
            optimizer=_optimizer(bundle, clip),
            config=dict(
                train_micro_batch_size_per_gpu=1,
                gradient_clipping=clip,
                zero_allow_untested_optimizer=True,
                zero_optimization=dict(
                    stage=int(backend[-1]), contiguous_gradients=True, reduce_scatter=True
                ),
            ),
        )
        assert engine.zero_optimization_stage() == int(backend[-1])
        return engine, optimizer
    bundle = ModelBundle({"moe": local})
    if backend == "fsdp1":
        wrapped = FSDP(
            bundle, ignored_modules=list(local.shards), device_id=device, use_orig_params=True
        )
    else:
        assert backend == "ddp"
        wrapped = torch.nn.parallel.DistributedDataParallel(bundle, device_ids=[device])
    return wrapped, _optimizer(wrapped, clip)


def check_optimizer(accelerator: Accelerator, backend: str) -> float:
    """Exercise clipping, an empty-destination step, and recovery of every local slice."""
    device = accelerator.device
    world, rank = dist.get_world_size(), dist.get_rank()
    torch.manual_seed(290)
    config = tiny_config().moe_config.model_copy(update=dict(num_experts=2 * world))
    reference = MultiHeadExperts(config, ExpertParallel()).float().to(device)
    local = MultiHeadExperts(config, ExpertParallel(world))
    bounds = local.ep.partition(config.num_experts)
    for shard in local.shards:
        shard.make_local_trainable(world)
    local.to(device)
    with torch.no_grad():
        for param in reference.parameters():
            param.normal_(0, 0.14)
        local.router.load_state_dict(reference.router.state_dict())
        for head, shard in enumerate(local.shards):
            for name, param in shard.named_parameters():
                param.copy_(getattr(reference, name).chunk(config.num_heads)[head][bounds])

    clip = 0.013
    dense = _optimizer(reference, clip)
    engine, optimizer = _prepare(local, backend, device, clip)
    largest_fraction = 0.0
    atol, rtol = 3e-6, 3e-5
    for step in range(3):
        torch.manual_seed(570 + rank + step * world)
        rows = torch.randn(
            7 + rank, config.split_merge_intermediate_size, device=device, requires_grad=True
        )
        inputs = rows.detach().clone().requires_grad_(True)
        for model in (reference, local):
            bias = model.router.expert_bias.view(config.num_heads, -1)
            # Force both selected experts onto rank zero only on step two.
            bias[:, :2] = 2 if step == 1 else 0
        baseline = reference(rows)
        result = engine("moe", inputs)
        torch.testing.assert_close(result, baseline, rtol=2e-5, atol=2e-6)
        baseline.square().mean().backward()
        loss = result.square().mean()
        if backend.startswith("zero"):
            engine.backward(loss)
        else:
            loss.backward()
        torch.testing.assert_close(inputs.grad, rows.grad, rtol=5e-5, atol=1e-6)
        for param in reference.parameters():
            dist.all_reduce(param.grad)
            param.grad.div_(world)
        norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), clip)
        assert norm > clip
        dense.step()
        dense.zero_grad()
        if backend.startswith("zero"):
            engine.step()
            observed = float(engine.get_global_grad_norm())
        else:
            observed = float(clip_grad_norm_(accelerator, engine, engine.parameters(), clip))
            optimizer.step()
            optimizer.zero_grad()
        torch.testing.assert_close(observed, float(norm), atol=atol, rtol=rtol)
        fraction = abs(observed - float(norm)) / (atol + rtol * float(norm))
        largest_fraction = max(largest_fraction, fraction)
        with (
            FSDP.summon_full_params(engine, writeback=False)
            if backend == "fsdp1"
            else nullcontext()
        ):
            torch.testing.assert_close(
                local.router.weight, reference.router.weight, rtol=2e-5, atol=1e-6
            )
            for head, shard in enumerate(local.shards):
                for name, param in shard.named_parameters():
                    target = getattr(reference, name).chunk(config.num_heads)[head][bounds]
                    torch.testing.assert_close(param, target, rtol=2e-5, atol=1e-6)
    return largest_fraction
