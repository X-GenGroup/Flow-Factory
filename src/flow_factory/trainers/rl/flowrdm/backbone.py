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

"""Model-agnostic backbone feature tapping and multi-component input VJP engine."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from ....models.backbone_features import (
    ResolvedBackboneTap,
    TapRuntimeContext,
    backbone_tap_context,
    current_backbone_tap_meta,
    is_backbone_taps_suspended,
    project_captured_tokens,
    resolve_backbone_taps,
    resume_backbone_taps,
    suspend_backbone_taps,
)
from ....models.model_bundle import composed_forward
from ....models.parallelism.collectives import gather_tokens
from ....models.parallelism.plan import sequence_parallel_enabled
from ....samples import BaseSample, LatentState, StackedSampleBatch
from ....utils.dist import parallel_topology
from ....utils.noise_schedule import TIMESTEP_MAX
from .objective import normalize_direction

_NOISE_BASE_SEED = 20261105


def _slice_latent_state(state: LatentState, start: int, stop: int) -> LatentState:
    """Slice every component and optional active mask along the batch dimension."""
    components = {name: value[start:stop] for name, value in state.components.items()}
    masks = (
        None
        if state.active_masks is None
        else {name: mask[start:stop] for name, mask in state.active_masks.items()}
    )
    return LatentState(components, active_masks=masks)


def _move_latent_state(
    state: LatentState,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
) -> LatentState:
    """Move all component tensors to ``device`` (and optional floating ``dtype``)."""
    components = {
        name: value.to(device=device, dtype=dtype if dtype is not None else value.dtype)
        for name, value in state.components.items()
    }
    masks = (
        None
        if state.active_masks is None
        else {name: mask.to(device=device) for name, mask in state.active_masks.items()}
    )
    return LatentState(components, active_masks=masks)


def _align_value(value: Any, device: torch.device, upcast_to_fp32: bool) -> Any:
    """Recursively move tensors to ``device`` and upcast low-precision floats for FP32 VJP."""
    if isinstance(value, torch.Tensor):
        if upcast_to_fp32 and value.dtype in (torch.float16, torch.bfloat16):
            return value.to(device=device, dtype=torch.float32)
        return value.to(device=device)
    if isinstance(value, dict):
        return {k: _align_value(v, device, upcast_to_fp32) for k, v in value.items()}
    if isinstance(value, list):
        return [_align_value(item, device, upcast_to_fp32) for item in value]
    if isinstance(value, tuple):
        return tuple(_align_value(item, device, upcast_to_fp32) for item in value)
    return value


def _build_device_batch(
    samples: Sequence[BaseSample],
    device: torch.device,
    *,
    upcast_to_fp32: bool,
) -> StackedSampleBatch:
    """Stack ``samples`` onto ``device`` without mutating the caller's CPU records."""
    batch = BaseSample.stack(list(samples))
    for key in list(batch.keys()):
        batch[key] = _align_value(batch[key], device, upcast_to_fp32)
    return batch


def _slice_batch(
    chunk_batch: StackedSampleBatch,
    sub_samples: Sequence[BaseSample],
    start: int,
    stop: int,
    device: torch.device,
    *,
    upcast_to_fp32: bool,
) -> StackedSampleBatch:
    """Return a sub-batch matching ``[start:stop]`` (zero-copy when the full chunk ran)."""
    if start == 0 and stop == len(chunk_batch.samples):
        return chunk_batch
    return _build_device_batch(sub_samples, device, upcast_to_fp32=upcast_to_fp32)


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
            _move_latent_state(_slice_latent_state(state, start, stop), device),
        )


def _active_token_meshes(trainer: Any) -> dict[str, Any]:
    """Return active sequence-sharding device meshes keyed by ``'tp'`` and ``'cp'``."""
    topology = parallel_topology(trainer.accelerator)
    mesh = getattr(trainer.accelerator, "torch_device_mesh", None)
    active: dict[str, Any] = {}
    if mesh is None:
        return active
    if topology.tp_size > 1 and sequence_parallel_enabled(
        trainer.adapter, trainer.config.parallelism_args.sequence_parallel
    ):
        active["tp"] = mesh["tp"]
    if topology.cp_size > 1:
        active["cp"] = mesh["cp"]
    return active


def _first_parameter_dtype(adapter: Any, taps: Sequence[ResolvedBackboneTap]) -> torch.dtype:
    """Resolve the active linear weight dtype from hooked blocks, avoiding fp32 norm tables."""
    for tap in taps:
        blocks = tap.stack_spec.resolve_blocks(adapter, tap.config.sigma)
        if blocks:
            block = blocks[tap.block_index]
            for module in block.modules():
                if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                    return module.weight.dtype
            for param in block.parameters():
                return param.dtype
    component = adapter.get_component("transformer")
    root = adapter._unwrap(component) if hasattr(adapter, "_unwrap") else component
    for module in root.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return module.weight.dtype
    for param in root.parameters():
        return param.dtype
    return torch.float32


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
        grouped[tap.config.sigma].append(tap)
    return list(grouped.items())


def _collect_checkpoint_modules(
    trainer: Any, adapter: Any, taps: Sequence[ResolvedBackboneTap]
) -> list[nn.Module]:
    """Return unique target roots whose gradient checkpointing must be paused during taps."""
    seen: set[int] = set()
    roots: list[nn.Module] = []

    def add(module: Any) -> None:
        if module is None:
            return
        candidate = getattr(module, "inner", module)
        if hasattr(adapter, "_unwrap"):
            candidate = adapter._unwrap(candidate)
        if hasattr(candidate, "get_base_model"):
            candidate = candidate.get_base_model()
        if isinstance(candidate, nn.Module) and id(candidate) not in seen:
            seen.add(id(candidate))
            roots.append(candidate)

    bundle = getattr(trainer, "model_bundle", None)
    if bundle is not None:
        inner_bundle = adapter._unwrap(bundle) if hasattr(adapter, "_unwrap") else bundle
        members = getattr(inner_bundle, "members", None)
        if members is not None and hasattr(members, "values"):
            for member in members.values():
                add(member)

    component_names: list[str] = []
    model_args = getattr(adapter, "model_args", None)
    raw_targets = getattr(model_args, "target_components", None) if model_args is not None else None
    if isinstance(raw_targets, str):
        component_names.append(raw_targets)
    elif raw_targets:
        component_names.extend(raw_targets)
    for attr in ("target_components", "trainable_component_names"):
        extra = getattr(adapter, attr, None)
        if isinstance(extra, str):
            component_names.append(extra)
        elif extra:
            component_names.extend(extra)
    for name in dict.fromkeys(component_names):
        if hasattr(adapter, "has_component") and not adapter.has_component(name):
            continue
        add(adapter.get_component(name))
    for tap in taps:
        for block in tap.stack_spec.resolve_blocks(adapter, tap.config.sigma):
            add(block)
    return roots


def _feature_forward_kwargs(adapter: Any) -> dict[str, Any]:
    """Return single-pass conditional forward overrides (CFG disabled) owned by the adapter."""
    overrides = getattr(adapter, "offline_training_forward_overrides", None)
    return dict(overrides) if overrides else {}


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
    policy = getattr(
        getattr(trainer.accelerator.state, "fsdp_plugin", None), "mixed_precision_policy", None
    )
    parameter_dtype = getattr(policy, "param_dtype", None) or _first_parameter_dtype(adapter, taps)
    surface = getattr(adapter, "backbone_feature_surface", None)
    use_autocast = autocast_enabled or (
        surface is not None
        and surface.vjp_requires_autocast
        and getattr(trainer.accelerator, "mixed_precision", "no") in ("bf16", "fp16")
    )
    mixed_dtype = (
        torch.float16
        if getattr(trainer.accelerator, "mixed_precision", "no") == "fp16"
        else torch.bfloat16
    )
    compute_dtype = mixed_dtype if use_autocast else parameter_dtype
    # Only upcast fp16/bf16 cached embeddings to fp32 when running an fp32 VJP without autocast;
    # never downcast fp32/fp64 positional coordinates (e.g. MiniMax H3 position_ids).
    upcast_to_fp32 = (not use_autocast) and compute_dtype == torch.float32
    chunk_batch = _build_device_batch(samples, device, upcast_to_fp32=upcast_to_fp32)

    working_state = _move_latent_state(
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

    active_meshes = _active_token_meshes(trainer)
    captured_chunks: dict[str, list[torch.Tensor]] = {tap.name: [] for tap in taps}
    seen_counts: dict[str, int] = {tap.name: 0 for tap in taps}

    def make_hook(tap: ResolvedBackboneTap):
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if is_backbone_taps_suspended():
                return
            raw = tap.stream_spec.select_raw(output)
            if isinstance(raw, DTensor):
                tokens = raw.full_tensor()
            else:
                tokens = raw
                for axis in tap.stream_spec.sharded_meshes:
                    axis_mesh = active_meshes.get(axis)
                    if axis_mesh is not None:
                        tokens = gather_tokens(tokens, axis_mesh, dim=tap.stream_spec.gather_dim)
            meta = current_backbone_tap_meta()
            seen = seen_counts[tap.name]
            if tap.stream_spec.gather_dim == 0:
                batch_step = int(meta.get("batch_size", chunk_size - seen))
            else:
                batch_step = int(tokens.shape[0])
            if batch_step < 1 or seen + batch_step > chunk_size:
                raise RuntimeError(
                    f"Backbone tap {tap.name!r} captured batch step {batch_step} at offset {seen}, "
                    f"exceeding chunk_size={chunk_size}; verify CFG is disabled and auxiliary "
                    "prefill passes use suspend_backbone_taps()"
                )
            sub_samples = samples[seen : seen + batch_step]
            sub_batch = _slice_batch(
                chunk_batch,
                sub_samples,
                seen,
                seen + batch_step,
                device,
                upcast_to_fp32=upcast_to_fp32,
            )
            sub_state = _slice_latent_state(working_state, seen, seen + batch_step)
            ctx = TapRuntimeContext(
                adapter=adapter,
                batch=sub_batch,
                samples=sub_samples,
                state=sub_state,
                sigma=sigma,
                call_meta=meta,
            )
            captured = tap.stream_spec.build(tokens, ctx)
            if captured.tokens.shape[0] != batch_step:
                raise RuntimeError(
                    f"Backbone tap {tap.name!r} built batch size {captured.tokens.shape[0]}, "
                    f"expected {batch_step}"
                )
            captured_chunks[tap.name].append(project_captured_tokens(captured, tap.config))
            seen_counts[tap.name] = seen + batch_step

        return hook

    forward_kwargs = _feature_forward_kwargs(adapter)

    # Keep prepared-root entry/exit hooks balanced, including FSDP parameter resharding.
    # Checkpoint recomputation would re-enter a tap after the feature session ends.
    entry_policy = surface.entry_policy if surface is not None else None
    entry_scope_stack: list[tuple[Any, Any]] = []

    with ExitStack() as stack:
        for root in _collect_checkpoint_modules(trainer, adapter, taps):
            for module in root.modules():
                if getattr(module, "gradient_checkpointing", False):
                    module.gradient_checkpointing = False
                    stack.callback(setattr, module, "gradient_checkpointing", True)
        if entry_policy is not None:
            if entry_policy.require_entry_scope:
                stack.enter_context(suspend_backbone_taps())
            entry_module = entry_policy.resolve_entry_module(adapter, sigma)

            def on_entry_pre(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
                meta = entry_policy.inspect_call(args, kwargs)
                if meta is None:
                    ctx_mgr = suspend_backbone_taps()
                    ctx_mgr.__enter__()
                    entry_scope_stack.append((ctx_mgr, None))
                else:
                    unsuspend = resume_backbone_taps()
                    unsuspend.__enter__()
                    meta_mgr = backbone_tap_context(**meta)
                    meta_mgr.__enter__()
                    entry_scope_stack.append((unsuspend, meta_mgr))

            def on_entry_post(_module: nn.Module, _args: Any, _output: Any):
                if entry_scope_stack:
                    first, second = entry_scope_stack.pop()
                    if second is not None:
                        second.__exit__(None, None, None)
                    first.__exit__(None, None, None)

            pre_handle = entry_module.register_forward_pre_hook(on_entry_pre, with_kwargs=True)
            post_handle = entry_module.register_forward_hook(on_entry_post)
            stack.callback(post_handle.remove)
            stack.callback(pre_handle.remove)
            stack.callback(
                lambda: [
                    (
                        second.__exit__(None, None, None) if second is not None else None,
                        first.__exit__(None, None, None),
                    )
                    for first, second in reversed(entry_scope_stack)
                ]
                or entry_scope_stack.clear()
            )
        for tap in taps:
            blocks = tap.stack_spec.resolve_blocks(adapter, sigma)
            if tap.block_index >= len(blocks):
                raise ValueError(
                    f"Missing block {tap.block_index} on stack {tap.stack_name!r} for {tap.name}"
                )
            handle = blocks[tap.block_index].register_forward_hook(make_hook(tap))
            stack.callback(handle.remove)

        def predict():
            # Enter inside the prepared root so Accelerate's autocast cannot
            # override the feature or vector-Jacobian precision.
            with torch.autocast(
                device.type,
                dtype=compute_dtype,
                enabled=compute_dtype in (torch.float16, torch.bfloat16),
            ):
                return adapter.forward_state(
                    batch=chunk_batch,
                    state=noised.state,
                    times=times,
                    next_state=None,
                    compute_log_prob=False,
                    return_fields=("velocity",),
                    noise_level=0.0,
                    **forward_kwargs,
                )

        if trainer.model_bundle is not None:
            composed_forward(trainer.model_bundle, predict)
        else:
            predict()

    features: dict[str, torch.Tensor] = {}
    for tap in taps:
        if seen_counts[tap.name] != chunk_size:
            raise RuntimeError(
                f"Backbone tap {tap.name!r} captured {seen_counts[tap.name]} samples, "
                f"expected {chunk_size}; verify the hooked block stack executed at sigma={sigma!r}"
            )
        parts = captured_chunks[tap.name]
        features[tap.name] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    return features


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

    active_meshes = _active_token_meshes(trainer)
    peers = 1
    for axis_mesh in active_meshes.values():
        peers *= axis_mesh.size()
    topology = parallel_topology(trainer.accelerator)
    cp_group = (
        trainer.accelerator.torch_device_mesh["cp"].get_group() if topology.cp_size > 1 else None
    )

    def replicated_input_gradient(value: torch.Tensor) -> torch.Tensor:
        value = value.detach()
        if cp_group is not None:
            # Native CP slices replicated latents; summing across CP restores the full grad.
            # CP-replicated streams divide by peers (including cp_size), so summing gives 1x.
            dist.all_reduce(value, group=cp_group)
        return value.cpu()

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
                        / peers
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
                                per_tap_chunks[tap.name][comp].append(
                                    replicated_input_gradient(zero_or_grad)
                                )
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
                        joint_chunks[comp].append(replicated_input_gradient(pulled[comp]))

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
