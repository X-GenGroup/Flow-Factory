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

"""Pull group directions through the frozen model representation in bounded chunks."""

from collections import defaultdict
from contextlib import ExitStack

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from ...models.model_bundle import composed_forward
from ...models.parallelism.collectives import gather_tokens
from ...models.parallelism.plan import sequence_parallel_enabled
from ...samples import LatentState
from ...utils.dist import parallel_topology
from .flowrdm_objective import normalize_direction


def _chunks(trainer, samples, state):
    size = trainer.training_args.flowrdm_feature_batch_size
    for start in range(0, len(samples), size):
        stop = start + size
        yield start, stop, samples[start:stop], state[start:stop].to(trainer.accelerator.device)


def _token_meshes(trainer):
    topology = parallel_topology(trainer.accelerator)
    mesh = trainer.accelerator.torch_device_mesh
    meshes = []
    if topology.tp_size > 1 and sequence_parallel_enabled(
        trainer.adapter, trainer.config.parallelism_args.sequence_parallel
    ):
        meshes.append(mesh["tp"])
    if topology.cp_size > 1:
        meshes.append(mesh["cp"])
    return meshes


def _feature_pass(trainer, samples, latent, entries, *, autocast_enabled):
    adapter = trainer.adapter
    component = adapter.get_component("transformer")
    root = adapter._unwrap(component)
    if hasattr(root, "get_base_model"):
        root = root.get_base_model()
    meshes = _token_meshes(trainer)
    policy = getattr(
        getattr(trainer.accelerator.state, "fsdp_plugin", None), "mixed_precision_policy", None
    )
    parameter_dtype = getattr(policy, "param_dtype", None) or next(root.parameters()).dtype
    compute_dtype = torch.bfloat16 if autocast_enabled else parameter_dtype
    features = {}
    grid_shape = (
        adapter.flow_feature_grid(samples) if any(entry.grid for entry in entries) else None
    )
    sigma = entries[0].sigma
    generator = torch.Generator(device=latent.device).manual_seed(20261105 + round(sigma * 100))
    noise = torch.randn((1, *latent.shape[1:]), device=latent.device, generator=generator)
    noised = (1 - sigma) * latent + sigma * noise

    def capture(entry):
        def hook(_module, _inputs, output):
            tokens = output[entry.stream_index]
            if tokens is None:
                raise ValueError(f"Missing transformer stream for {entry.name}")
            if isinstance(tokens, DTensor):
                tokens = tokens.full_tensor()
            else:
                for mesh in meshes:
                    tokens = gather_tokens(tokens, mesh, dim=1)
            features[entry.name] = entry.project(tokens, grid_shape)

        return hook

    # Keep prepared-root entry/exit hooks balanced, including FSDP parameter resharding.
    # Checkpoint recomputation would re-enter a tap after the feature session ends.
    with ExitStack() as stack:
        for module in root.modules():
            if getattr(module, "gradient_checkpointing", False):
                module.gradient_checkpointing = False
                stack.callback(setattr, module, "gradient_checkpointing", True)
        for entry in entries:
            if entry.block >= len(root.transformer_blocks):
                raise ValueError(f"Missing transformer block {entry.block} for {entry.name}")
            handle = root.transformer_blocks[entry.block].register_forward_hook(capture(entry))
            stack.callback(handle.remove)

        def predict():
            # Enter inside the prepared root so Accelerate's autocast cannot
            # override the feature or vector-Jacobian precision.
            with torch.autocast(
                latent.device.type,
                dtype=compute_dtype,
                enabled=compute_dtype in (torch.float16, torch.bfloat16),
            ):
                return adapter.forward_flow_features(
                    component, samples, noised, sigma, trainer.training_args.guidance_scale
                )

        composed_forward(trainer.model_bundle, predict)
    if set(features) != {entry.name for entry in entries}:
        raise RuntimeError("The prepared transformer did not execute all requested feature taps")
    return features


def _entries_by_sigma(adapter):
    entries = defaultdict(list)
    for entry in adapter.flow_feature_entries:
        entries[entry.sigma].append(entry)
    return entries.values()


@torch.no_grad()
def collect_backbone_features(
    trainer, samples: list, state: LatentState
) -> dict[str, torch.Tensor]:
    adapter = trainer.adapter
    latent = state.components[adapter.flow_feature_component]
    outputs = defaultdict(list)
    with adapter.use_ref_parameters():
        for _, _, members, chunk in _chunks(trainer, samples, latent):
            for entries in _entries_by_sigma(adapter):
                for name, feature in _feature_pass(
                    trainer, members, chunk.float(), entries, autocast_enabled=True
                ).items():
                    outputs[name].append(feature.float().cpu())
    return {name: torch.cat(parts) for name, parts in outputs.items()}


def pull_back_backbone(trainer, samples, state, directions):
    """Compute only input VJPs, with reference weights still installed at backward."""
    adapter = trainer.adapter
    component_name = adapter.flow_feature_component
    latent = state.components[component_name]
    mask = None if state.active_masks is None else state.active_masks[component_name]
    per_entry = defaultdict(list)
    combined = []
    peers = 1
    for mesh in _token_meshes(trainer):
        peers *= mesh.size()
    topology = parallel_topology(trainer.accelerator)
    cp_group = (
        trainer.accelerator.torch_device_mesh["cp"].get_group() if topology.cp_size > 1 else None
    )

    def replicated_input_gradient(value):
        value = value.detach()
        if cp_group is not None:
            # The native CP entry slices the replicated latent. Its backward
            # writes only this rank's token contribution into the input leaf.
            dist.all_reduce(value, group=cp_group)
        return value.cpu()

    separate = adapter.flow_feature_normalize_entries
    with adapter.use_ref_parameters(), trainer.accelerator.no_sync(trainer.model_bundle):
        with torch.enable_grad():
            for start, stop, members, chunk in _chunks(trainer, samples, latent):
                x = chunk.detach().float().requires_grad_(True)
                pulled = torch.zeros_like(x)
                for entries in _entries_by_sigma(adapter):
                    features = _feature_pass(trainer, members, x, entries, autocast_enabled=False)
                    terms = [
                        (
                            features[entry.name]
                            * directions[entry.name][start:stop].to(features[entry.name])
                        ).sum()
                        / peers
                        for entry in entries
                    ]
                    if separate:
                        for index, (entry, term) in enumerate(zip(entries, terms)):
                            (value,) = torch.autograd.grad(
                                term, x, retain_graph=index + 1 < len(terms)
                            )
                            per_entry[entry.name].append(replicated_input_gradient(value))
                    else:
                        (value,) = torch.autograd.grad(torch.stack(terms).sum(), x)
                        pulled.add_(value.detach())
                if not separate:
                    combined.append(replicated_input_gradient(pulled))
    if separate:
        combined = [
            sum(normalize_direction(torch.cat(parts), mask) for parts in per_entry.values())
        ]
    return {component_name: normalize_direction(torch.cat(combined), mask)}
