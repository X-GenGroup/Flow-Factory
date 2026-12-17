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

"""FlowRDM frozen-backbone representation collection and multi-component input VJP."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from typing import Any

import torch

from ....models.backbone_features import ResolvedBackboneTap, resolve_backbone_taps
from ....samples import BaseSample, LatentState
from ....utils.dist import parallel_topology
from ....utils.noise_schedule import TIMESTEP_MAX
from ...common.backbone_taps import (
    build_device_batch,
    capture_projected_backbone_features,
    move_latent_state,
    resolve_tap_compute_dtype,
    slice_latent_state,
)
from .objective import normalize_direction

_NOISE_BASE_SEED = 20261105


def _chunks(trainer: Any, samples: Sequence[BaseSample], state: LatentState):
    """Yield bounded micro-chunks obeying user, adapter, and CP batch ceilings."""
    configured = trainer.training_args.feature_batch_size
    size = (
        configured
        if configured is not None
        else getattr(trainer.training_args, "per_device_batch_size", 1)
    )
    surface = getattr(trainer.adapter, "backbone_feature_surface", None)
    if surface is not None and surface.max_forward_batch_size is not None:
        size = min(size, surface.max_forward_batch_size)
    if parallel_topology(trainer.accelerator).cp_size > 1:
        size = 1
    device = trainer.accelerator.device
    for start in range(0, len(samples), size):
        stop = min(start + size, len(samples))
        yield (
            start,
            stop,
            samples[start:stop],
            move_latent_state(slice_latent_state(state, start, stop), device),
        )


def _deterministic_noise(clean_state: LatentState, sigma: float) -> LatentState:
    """Draw cross-rank, cross-device identical group noise per component for ``sigma``."""
    sigma_tag = int(round(sigma * 1_000_000))
    noise: dict[str, torch.Tensor] = {}
    for comp_index, (name, tensor) in enumerate(clean_state.components.items()):
        generator = torch.Generator(device="cpu").manual_seed(
            _NOISE_BASE_SEED + sigma_tag * 31 + comp_index
        )
        one = torch.randn(
            (1, *tensor.shape[1:]), generator=generator, device="cpu", dtype=torch.float32
        )
        noise[name] = one.to(device=tensor.device, dtype=tensor.dtype).expand_as(tensor)
    return LatentState(noise, active_masks=clean_state.active_masks)


def _group_taps_by_sigma(
    taps: Sequence[ResolvedBackboneTap],
) -> list[tuple[float, list[ResolvedBackboneTap]]]:
    """Group taps sharing the same ``sigma`` so they execute in a single forward pass."""
    grouped: dict[float, list[ResolvedBackboneTap]] = defaultdict(list)
    for tap in taps:
        if tap.config.sigma is None:
            raise ValueError(f"FlowRDM tap {tap.name!r} requires an explicit sigma in (0, 1)")
        grouped[tap.config.sigma].append(tap)
    return list(grouped.items())


def _feature_pass(
    trainer: Any,
    samples: Sequence[BaseSample],
    clean_state: LatentState,
    sigma: float,
    taps: Sequence[ResolvedBackboneTap],
    *,
    autocast_enabled: bool,
) -> dict[str, torch.Tensor]:
    """Run one frozen ``forward_state`` pass at ``sigma`` and return all tapped projections."""
    adapter = trainer.adapter
    device = trainer.accelerator.device
    chunk_size = len(samples)
    compute_dtype = resolve_tap_compute_dtype(
        trainer, taps, autocast_enabled=autocast_enabled, probe_sigma=sigma
    )
    surface = getattr(adapter, "backbone_feature_surface", None)
    mixed_precision = getattr(trainer.accelerator, "mixed_precision", "no")
    use_autocast = autocast_enabled or (
        surface is not None
        and surface.vjp_requires_autocast
        and mixed_precision in ("bf16", "fp16")
    )
    # Only upcast fp16/bf16 cached embeddings to fp32 when running an fp32 VJP without autocast;
    # never downcast fp32/fp64 positional coordinates (e.g. MiniMax H3 position_ids).
    upcast_to_fp32 = (not use_autocast) and compute_dtype == torch.float32
    chunk_batch = build_device_batch(samples, device, upcast_to_fp32=upcast_to_fp32)

    working_state = move_latent_state(
        clean_state,
        device,
        dtype=compute_dtype if not autocast_enabled else torch.float32,
    )
    primary_timesteps = torch.full(
        (chunk_size,), sigma * TIMESTEP_MAX, device=device, dtype=torch.float32
    )
    times = adapter.build_training_component_times(primary_timesteps, batch=chunk_batch)
    noise = _deterministic_noise(working_state, sigma)
    noised = adapter.apply_forward_process_noise(working_state, times, noise)

    return capture_projected_backbone_features(
        trainer,
        chunk_batch,
        noised.state,
        times,
        taps,
        context_state=working_state,
        explicit_sigma=sigma,
        compute_dtype=compute_dtype,
        pause_gradient_checkpointing=True,
        upcast_sub_batch_to_fp32=upcast_to_fp32,
    )


@torch.no_grad()
def collect_backbone_features(
    trainer: Any,
    samples: Sequence[BaseSample],
    state: LatentState,
    resolved_taps: Sequence[ResolvedBackboneTap] | None = None,
) -> dict[str, torch.Tensor]:
    """Collect frozen backbone feature matrices ``(K, D_proj)`` for all configured taps."""
    taps = (
        tuple(resolved_taps)
        if resolved_taps is not None
        else resolve_backbone_taps(trainer.adapter, trainer.training_args.backbone_taps)
    )
    if not taps:
        return {}
    outputs: dict[str, list[torch.Tensor]] = defaultdict(list)
    with trainer.adapter.use_ref_parameters():
        for _, _, members, chunk_state in _chunks(trainer, samples, state):
            for sigma, group_taps in _group_taps_by_sigma(taps):
                for name, feature in _feature_pass(
                    trainer, members, chunk_state, sigma, group_taps, autocast_enabled=True
                ).items():
                    outputs[name].append(feature.detach().float().cpu())
    return {name: torch.cat(parts, dim=0) for name, parts in outputs.items()}


def pull_back_backbone(
    trainer: Any,
    samples: Sequence[BaseSample],
    state: LatentState,
    directions: Mapping[str, torch.Tensor],
    resolved_taps: Sequence[ResolvedBackboneTap] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute multi-component endpoint input VJPs with reference weights installed."""
    taps = (
        tuple(resolved_taps)
        if resolved_taps is not None
        else resolve_backbone_taps(trainer.adapter, trainer.training_args.backbone_taps)
    )
    if not taps:
        return {}
    adapter = trainer.adapter
    component_names = state.component_names
    masks = state.active_masks or {}

    separate = trainer.training_args.feature_normalization == "per_tap"
    per_tap_chunks: dict[str, dict[str, list[torch.Tensor]]] = {
        tap.name: {comp: [] for comp in component_names} for tap in taps
    }
    joint_chunks: dict[str, list[torch.Tensor]] = {comp: [] for comp in component_names}

    no_sync_ctx = (
        trainer.accelerator.no_sync(trainer.model_bundle)
        if trainer.model_bundle is not None
        else ExitStack()
    )

    with adapter.use_ref_parameters(), no_sync_ctx:
        with torch.enable_grad():
            for start, stop, members, chunk_state in _chunks(trainer, samples, state):
                leaves = {
                    comp: chunk_state.components[comp].detach().float().requires_grad_(True)
                    for comp in component_names
                }
                leaf_list = [leaves[comp] for comp in component_names]
                leaf_state = LatentState(leaves, active_masks=chunk_state.active_masks)
                pulled = {comp: torch.zeros_like(leaves[comp]) for comp in component_names}

                for sigma, group_taps in _group_taps_by_sigma(taps):
                    features = _feature_pass(
                        trainer, members, leaf_state, sigma, group_taps, autocast_enabled=False
                    )
                    terms = [
                        (
                            features[tap.name]
                            * directions[tap.name][start:stop].to(features[tap.name])
                        ).sum()
                        * (1.0 if separate else tap.config.weight)
                        for tap in group_taps
                    ]
                    if separate:
                        for index, (tap, term) in enumerate(zip(group_taps, terms)):
                            grads = torch.autograd.grad(
                                term,
                                leaf_list,
                                retain_graph=index + 1 < len(terms),
                                allow_unused=True,
                            )
                            for comp, leaf, grad in zip(component_names, leaf_list, grads):
                                zero_or_grad = torch.zeros_like(leaf) if grad is None else grad
                                per_tap_chunks[tap.name][comp].append(zero_or_grad.detach().cpu())
                    else:
                        grads = torch.autograd.grad(
                            torch.stack(terms).sum(),
                            leaf_list,
                            allow_unused=True,
                        )
                        for comp, grad in zip(component_names, grads):
                            if grad is not None:
                                pulled[comp].add_(grad.detach())

                if not separate:
                    for comp in component_names:
                        joint_chunks[comp].append(pulled[comp].detach().cpu())

    result: dict[str, torch.Tensor] = {}
    for comp in component_names:
        mask = masks.get(comp)
        if separate:
            summed = sum(
                tap.config.weight
                * normalize_direction(torch.cat(per_tap_chunks[tap.name][comp], dim=0), mask)
                for tap in taps
            )
            result[comp] = normalize_direction(summed, mask)
        else:
            result[comp] = normalize_direction(torch.cat(joint_chunks[comp], dim=0), mask)
    return result
