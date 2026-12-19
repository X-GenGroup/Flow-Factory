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

"""Model-agnostic differentiable backbone feature tapping shared across trainers.

This module owns the hook lifecycle, ``TapEntryPolicy`` scoping, TP/SP/CP token
gathering, gradient-checkpointing pause/restore, and ``seen == chunk_size``
invariants. Weight-role selection (``use_ref_parameters``, ``use_component_variant``,
or live student weights) and synchronization policy (``no_sync`` vs normal autograd)
are controlled by the calling algorithm.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.tensor import DTensor

from ...models.backbone_features import (
    CapturedTokens,
    ResolvedBackboneTap,
    TapRuntimeContext,
    backbone_tap_context,
    current_backbone_tap_meta,
    is_backbone_taps_suspended,
    project_captured_tokens,
    resume_backbone_taps,
    suspend_backbone_taps,
)
from ...models.model_bundle import _composed_bundle, composed_forward
from ...models.parallelism.collectives import (
    all_reduce_input_gradient,
    gather_replicated_tokens,
    scale_backward_gradient,
)
from ...models.parallelism.plan import sequence_parallel_enabled
from ...samples import BaseSample, ComponentTimes, LatentState, StackedSampleBatch
from ...utils.dist import parallel_topology


@dataclass(frozen=True)
class BackboneTapCapture:
    """Intermediate backbone token streams and ``forward_state`` output from one pass."""

    captured: dict[str, CapturedTokens]
    forward_output: Any


def slice_latent_state(state: LatentState, start: int, stop: int) -> LatentState:
    """Slice every component and optional active mask along the batch dimension."""
    components = {name: value[start:stop] for name, value in state.components.items()}
    masks = (
        None
        if state.active_masks is None
        else {name: mask[start:stop] for name, mask in state.active_masks.items()}
    )
    return LatentState(components, active_masks=masks)


def move_latent_state(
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


def align_batch_value(value: Any, device: torch.device, upcast_to_fp32: bool) -> Any:
    """Recursively move tensors to ``device`` and optionally upcast low-precision floats."""
    if isinstance(value, torch.Tensor):
        if upcast_to_fp32 and value.dtype in (torch.float16, torch.bfloat16):
            return value.to(device=device, dtype=torch.float32)
        return value.to(device=device)
    if isinstance(value, dict):
        return {k: align_batch_value(v, device, upcast_to_fp32) for k, v in value.items()}
    if isinstance(value, list):
        return [align_batch_value(item, device, upcast_to_fp32) for item in value]
    if isinstance(value, tuple):
        return tuple(align_batch_value(item, device, upcast_to_fp32) for item in value)
    return value


def build_device_batch(
    samples: Sequence[BaseSample],
    device: torch.device,
    *,
    upcast_to_fp32: bool = False,
) -> StackedSampleBatch:
    """Stack ``samples`` onto ``device`` without mutating the caller's CPU records."""
    batch = BaseSample.stack(list(samples))
    for key in list(batch.keys()):
        batch[key] = align_batch_value(batch[key], device, upcast_to_fp32)
    return batch


def _slice_stacked_batch(
    batch: StackedSampleBatch,
    start: int,
    stop: int,
    device: torch.device,
    *,
    upcast_to_fp32: bool,
) -> StackedSampleBatch:
    """Return a sub-batch matching ``[start:stop]`` (zero-copy when the full chunk ran)."""
    chunk_size = len(batch.samples)
    if start == 0 and stop == chunk_size:
        return batch
    sub_samples = list(batch.samples[start:stop])
    sub_batch = StackedSampleBatch(sub_samples)
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == chunk_size:
            sliced = value[start:stop]
        elif isinstance(value, list) and len(value) == chunk_size:
            sliced = value[start:stop]
        elif isinstance(value, tuple) and len(value) == chunk_size:
            sliced = value[start:stop]
        else:
            sliced = value
        sub_batch[key] = align_batch_value(sliced, device, upcast_to_fp32=upcast_to_fp32)
    return sub_batch


def active_token_meshes(trainer: Any) -> dict[str, Any]:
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


def _first_parameter_dtype(
    adapter: Any,
    taps: Sequence[ResolvedBackboneTap],
    probe_sigma: float,
) -> torch.dtype:
    """Resolve active linear weight dtype from hooked blocks, avoiding fp32 norm tables."""
    for tap in taps:
        blocks = tap.stack_spec.resolve_blocks(adapter, probe_sigma)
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


def resolve_tap_compute_dtype(
    trainer: Any,
    taps: Sequence[ResolvedBackboneTap],
    *,
    autocast_enabled: bool,
    probe_sigma: float = 1.0,
) -> torch.dtype:
    """Determine the compute dtype for a tapped ``forward_state`` pass."""
    adapter = trainer.adapter
    policy = getattr(
        getattr(trainer.accelerator.state, "fsdp_plugin", None), "mixed_precision_policy", None
    )
    parameter_dtype = getattr(policy, "param_dtype", None) or _first_parameter_dtype(
        adapter, taps, probe_sigma
    )
    surface = getattr(adapter, "backbone_feature_surface", None)
    mixed_precision = getattr(trainer.accelerator, "mixed_precision", "no")
    use_autocast = autocast_enabled or (
        surface is not None
        and surface.vjp_requires_autocast
        and mixed_precision in ("bf16", "fp16")
    )
    if use_autocast and mixed_precision in ("bf16", "fp16"):
        return torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    if use_autocast and autocast_enabled and parameter_dtype in (torch.float16, torch.bfloat16):
        return parameter_dtype
    return parameter_dtype


def _collect_checkpoint_modules(
    trainer: Any,
    adapter: Any,
    taps: Sequence[ResolvedBackboneTap],
    probe_sigmas: Sequence[float],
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
        for sigma in probe_sigmas:
            for block in tap.stack_spec.resolve_blocks(adapter, sigma):
                add(block)
    return roots


def _passthrough_checkpoint(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return fn(*args, **kwargs)


def _refresh_fsdp2_mp_dtypes(root: nn.Module) -> None:
    """Re-initialize FSDP2 mixed-precision dtypes if the first forward ran while frozen.

    PyTorch FSDP2 caches ``FSDPParamGroup._orig_dtype`` once during ``_lazy_init`` from
    parameters with ``requires_grad=True``. If the first forward executes under
    ``use_ref_parameters()`` (e.g. PEFT ``disable_adapter()``), every trainable adapter
    temporarily has ``requires_grad=False``, leaving ``_orig_dtype=None`` and causing the
    next BF16 backward to assign BF16 gradients to FP32 sharded master parameters.
    """
    for module in root.modules():
        get_state = getattr(module, "_get_fsdp_state", None)
        if not callable(get_state):
            continue
        state = get_state()
        param_group = getattr(state, "_fsdp_param_group", None)
        if param_group is None or getattr(param_group, "_orig_dtype", None) is not None:
            continue
        if any(p.sharded_param.requires_grad for p in param_group.fsdp_params):
            param_group._init_mp_dtypes()


@contextmanager
def pause_activation_checkpointing(roots: Sequence[nn.Module]) -> Iterator[None]:
    """Pause model-level, FSDP2 CheckpointWrapper, and H3 in-forward checkpointing cleanly.

    Side-effect forward hooks inside a checkpointed region execute under ``torch.no_grad``
    and cannot retain autograd links into captured intermediate tokens. Restores every
    modified attribute on exit, including on exceptions.
    """
    with ExitStack() as stack:
        seen_modules: set[int] = set()
        for root in roots:
            for module in root.modules():
                if id(module) in seen_modules:
                    continue
                seen_modules.add(id(module))
                if getattr(module, "gradient_checkpointing", False):
                    module.gradient_checkpointing = False
                    stack.callback(setattr, module, "gradient_checkpointing", True)
                if isinstance(module, CheckpointWrapper):
                    prev_fn = module.checkpoint_fn
                    module.checkpoint_fn = _passthrough_checkpoint
                    stack.callback(setattr, module, "checkpoint_fn", prev_fn)
                unckpt = module.__dict__.get("flow_factory_uncheckpointed_forward")
                if unckpt is not None and "forward" in module.__dict__:
                    prev_fwd = module.__dict__["forward"]
                    module.forward = MethodType(unckpt, module)
                    stack.callback(setattr, module, "forward", prev_fwd)
        yield


def _default_feature_forward_kwargs(adapter: Any) -> dict[str, Any]:
    """Return single-pass conditional forward overrides (CFG disabled) owned by the adapter."""
    overrides = getattr(adapter, "offline_training_forward_overrides", None)
    return dict(overrides) if overrides else {}


def _primary_sigma_tensor(adapter: Any, times: ComponentTimes) -> torch.Tensor:
    """Return the 1D primary component sigma tensor from ``ComponentTimes``."""
    order = getattr(adapter, "trajectory_component_order", ())
    for comp in order:
        if comp in times.sigma:
            return times.sigma[comp]
    if not times.sigma:
        raise ValueError("ComponentTimes.sigma must be non-empty when capturing backbone features")
    return next(iter(times.sigma.values()))


def _concat_captured_tokens(parts: Sequence[CapturedTokens]) -> CapturedTokens:
    """Concatenate sub-batch ``CapturedTokens`` along dim 0 without breaking autograd."""
    if not parts:
        raise ValueError("expected at least one CapturedTokens part to concatenate")
    if len(parts) == 1:
        return parts[0]

    seq_lens = [int(p.tokens.shape[1]) for p in parts]
    hidden_dims = {int(p.tokens.shape[2]) for p in parts}
    if len(hidden_dims) != 1:
        raise ValueError(
            f"cannot concatenate CapturedTokens with mismatched hidden dims: {sorted(hidden_dims)}"
        )

    if len(set(seq_lens)) == 1:
        tokens = torch.cat([p.tokens for p in parts], dim=0)
        if any(p.valid_mask is not None for p in parts):
            masks = [
                (
                    p.valid_mask.to(device=tokens.device, dtype=torch.bool)
                    if p.valid_mask is not None
                    else torch.ones(p.tokens.shape[:2], dtype=torch.bool, device=tokens.device)
                )
                for p in parts
            ]
            valid_mask: torch.Tensor | None = torch.cat(masks, dim=0)
        else:
            valid_mask = None
        spatial_shapes = {p.spatial_shape for p in parts}
        spatial_shape = parts[0].spatial_shape if len(spatial_shapes) == 1 else None
        return CapturedTokens(tokens=tokens, valid_mask=valid_mask, spatial_shape=spatial_shape)

    max_len = max(seq_lens)
    padded_tokens: list[torch.Tensor] = []
    padded_masks: list[torch.Tensor] = []
    for part in parts:
        length = int(part.tokens.shape[1])
        pad = max_len - length
        padded_tokens.append(F.pad(part.tokens, (0, 0, 0, pad)) if pad > 0 else part.tokens)
        base_mask = (
            part.valid_mask.to(device=part.tokens.device, dtype=torch.bool)
            if part.valid_mask is not None
            else torch.ones(part.tokens.shape[:2], dtype=torch.bool, device=part.tokens.device)
        )
        if pad > 0:
            base_mask = F.pad(base_mask, (0, pad), value=False)
        padded_masks.append(base_mask)
    return CapturedTokens(
        tokens=torch.cat(padded_tokens, dim=0),
        valid_mask=torch.cat(padded_masks, dim=0),
        spatial_shape=None,
    )


def _run_tap_session(
    trainer: Any,
    batch: StackedSampleBatch,
    state: LatentState,
    times: ComponentTimes,
    resolved_taps: Sequence[ResolvedBackboneTap],
    *,
    forward_kwargs: Mapping[str, Any] | None,
    compute_dtype: torch.dtype | None,
    pause_gradient_checkpointing: bool,
    return_fields: tuple[str, ...],
    noise_level: float,
    context_state: LatentState | None,
    explicit_sigma: float | None,
    upcast_sub_batch_to_fp32: bool,
    on_captured: Callable[[ResolvedBackboneTap, CapturedTokens], Any],
) -> tuple[dict[str, list[Any]], Any]:
    """Execute one hooked ``forward_state`` pass and collect transformed per-tap chunks."""
    if not resolved_taps:
        raise ValueError("capture_backbone_features requires at least one resolved tap")
    if not isinstance(batch, StackedSampleBatch):
        raise TypeError(f"expected StackedSampleBatch for batch, received {type(batch).__name__}")
    if not isinstance(state, LatentState):
        raise TypeError(f"expected LatentState for state, received {type(state).__name__}")
    if not isinstance(times, ComponentTimes):
        raise TypeError(f"expected ComponentTimes for times, received {type(times).__name__}")
    chunk_size = len(batch.samples)
    if chunk_size < 1:
        raise ValueError("capture_backbone_features requires a non-empty batch")

    adapter = trainer.adapter
    device = trainer.accelerator.device
    primary_sigmas = _primary_sigma_tensor(adapter, times)
    if explicit_sigma is not None:
        probe_sigmas: tuple[float, ...] = (float(explicit_sigma),)
    else:
        probe_sigmas = tuple(
            dict.fromkeys(float(v) for v in primary_sigmas.detach().reshape(-1).tolist())
        )
        if not probe_sigmas:
            raise ValueError("ComponentTimes primary sigma tensor must be non-empty")

    resolved_dtype = (
        compute_dtype
        if compute_dtype is not None
        else resolve_tap_compute_dtype(
            trainer, resolved_taps, autocast_enabled=True, probe_sigma=probe_sigmas[0]
        )
    )
    ctx_state = context_state if context_state is not None else state

    active_meshes = active_token_meshes(trainer)
    raw_captures: dict[str, list[tuple[Any, Mapping[str, Any]]]] = {
        tap.name: [] for tap in resolved_taps
    }
    outer_grad_enabled = torch.is_grad_enabled()
    state_requires_grad = any(t.requires_grad for t in state.components.values())

    def make_hook(tap: ResolvedBackboneTap):
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if is_backbone_taps_suspended():
                return
            if outer_grad_enabled and not torch.is_grad_enabled():
                raise RuntimeError(
                    f"Backbone tap {tap.name!r} executed under torch.no_grad() despite an active "
                    "autograd context (likely a reentrant activation-checkpoint wrapper such as "
                    "CheckpointImpl.REENTRANT or use_reentrant=True); use non-reentrant "
                    "checkpointing (use_reentrant=False) or pass pause_gradient_checkpointing=True."
                )
            # Capture only the raw block output and immutable metadata inside the hook so all
            # differentiable post-processing (gather, stream extraction, LayerNorm/projection)
            # executes strictly outside non-reentrant activation-checkpoint regions.
            raw_captures[tap.name].append(
                (tap.stream_spec.select_raw(output), dict(current_backbone_tap_meta()))
            )

        return hook

    merged_forward_kwargs = _default_feature_forward_kwargs(adapter)
    if forward_kwargs is not None:
        merged_forward_kwargs.update(forward_kwargs)

    surface = getattr(adapter, "backbone_feature_surface", None)
    entry_policy = surface.entry_policy if surface is not None else None
    entry_scope_stack: list[tuple[Any, Any]] = []

    with ExitStack() as stack:
        if pause_gradient_checkpointing:
            stack.enter_context(
                pause_activation_checkpointing(
                    _collect_checkpoint_modules(trainer, adapter, resolved_taps, probe_sigmas)
                )
            )

        if entry_policy is not None:
            if entry_policy.require_entry_scope:
                stack.enter_context(suspend_backbone_taps())
            entry_modules: dict[int, nn.Module] = {}
            for probe_sigma in probe_sigmas:
                mod = entry_policy.resolve_entry_module(adapter, probe_sigma)
                entry_modules[id(mod)] = mod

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

            for entry_module in entry_modules.values():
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

        for tap in resolved_taps:
            hooked_block_ids: set[int] = set()
            for probe_sigma in probe_sigmas:
                blocks = tap.stack_spec.resolve_blocks(adapter, probe_sigma)
                if tap.block_index >= len(blocks):
                    raise ValueError(
                        f"Missing block {tap.block_index} on stack {tap.stack_name!r} for {tap.name}"
                    )
                block = blocks[tap.block_index]
                if id(block) in hooked_block_ids:
                    continue
                hooked_block_ids.add(id(block))
                handle = block.register_forward_hook(make_hook(tap))
                stack.callback(handle.remove)

        def predict():
            # Enter inside the prepared root so Accelerate's autocast cannot
            # override the requested feature or VJP precision.
            if torch.is_grad_enabled() and trainer.model_bundle is not None:
                _refresh_fsdp2_mp_dtypes(trainer.model_bundle)
            cp_mesh = active_meshes.get("cp")
            forward_state = state
            if cp_mesh is not None and any(t.requires_grad for t in state.components.values()):
                forward_state = LatentState(
                    {
                        name: (
                            all_reduce_input_gradient(tensor, cp_mesh)
                            if tensor.requires_grad
                            else tensor
                        )
                        for name, tensor in state.components.items()
                    },
                    active_masks=state.active_masks,
                )
            with torch.autocast(
                device.type,
                dtype=resolved_dtype,
                enabled=resolved_dtype in (torch.float16, torch.bfloat16),
            ):
                return adapter.forward_state(
                    batch=batch,
                    state=forward_state,
                    times=times,
                    next_state=None,
                    compute_log_prob=False,
                    return_fields=return_fields,
                    noise_level=noise_level,
                    **merged_forward_kwargs,
                )

        if trainer.model_bundle is not None and _composed_bundle.get() is not trainer.model_bundle:
            forward_output = composed_forward(trainer.model_bundle, predict)
        else:
            forward_output = predict()

    captured_chunks: dict[str, list[Any]] = {tap.name: [] for tap in resolved_taps}
    seen_counts: dict[str, int] = {tap.name: 0 for tap in resolved_taps}
    for tap in resolved_taps:
        for raw, meta in raw_captures[tap.name]:
            if isinstance(raw, DTensor):
                tokens = raw.full_tensor()
            else:
                tokens = raw
                for axis in tap.stream_spec.sharded_meshes:
                    axis_mesh = active_meshes.get(axis)
                    if axis_mesh is not None:
                        tokens = gather_replicated_tokens(
                            tokens, axis_mesh, dim=tap.stream_spec.gather_dim
                        )
                cp_mesh = active_meshes.get("cp")
                if cp_mesh is not None and "cp" not in tap.stream_spec.sharded_meshes:
                    tokens = scale_backward_gradient(tokens, 1.0 / cp_mesh.size())
            if outer_grad_enabled and state_requires_grad and not tokens.requires_grad:
                raise RuntimeError(
                    f"Backbone tap {tap.name!r} captured detached tokens (requires_grad=False) "
                    "for an input state requiring gradients; verify activation checkpointing is "
                    "non-reentrant (use_reentrant=False) or pass pause_gradient_checkpointing=True."
                )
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
            sub_samples = batch.samples[seen : seen + batch_step]
            sub_batch = _slice_stacked_batch(
                batch,
                seen,
                seen + batch_step,
                device,
                upcast_to_fp32=upcast_sub_batch_to_fp32,
            )
            sub_state = slice_latent_state(ctx_state, seen, seen + batch_step)
            if explicit_sigma is not None:
                sub_sigma = float(explicit_sigma)
            elif primary_sigmas.ndim >= 1 and primary_sigmas.shape[0] == chunk_size:
                sub_sigma = float(primary_sigmas[seen : seen + batch_step].detach().mean().item())
            else:
                sub_sigma = float(primary_sigmas.detach().mean().item())

            ctx = TapRuntimeContext(
                adapter=adapter,
                batch=sub_batch,
                samples=sub_samples,
                state=sub_state,
                sigma=sub_sigma,
                call_meta=meta,
            )
            captured = tap.stream_spec.build(tokens, ctx)
            if captured.tokens.shape[0] != batch_step:
                raise RuntimeError(
                    f"Backbone tap {tap.name!r} built batch size {captured.tokens.shape[0]}, "
                    f"expected {batch_step}"
                )
            captured_chunks[tap.name].append(on_captured(tap, captured))
            seen_counts[tap.name] = seen + batch_step

        if seen_counts[tap.name] != chunk_size:
            raise RuntimeError(
                f"Backbone tap {tap.name!r} captured {seen_counts[tap.name]} samples, "
                f"expected {chunk_size}; verify the hooked block stack executed at "
                f"sigma={probe_sigmas!r}"
            )
    return captured_chunks, forward_output


def capture_backbone_features(
    trainer: Any,
    batch: StackedSampleBatch,
    state: LatentState,
    times: ComponentTimes,
    resolved_taps: Sequence[ResolvedBackboneTap],
    *,
    forward_kwargs: Mapping[str, Any] | None = None,
    compute_dtype: torch.dtype | None = None,
    pause_gradient_checkpointing: bool = False,
    return_fields: tuple[str, ...] = ("velocity",),
    noise_level: float = 0.0,
) -> BackboneTapCapture:
    """Run one ``forward_state`` pass under the caller's active weight role and capture streams.

    Preserves non-reentrant activation checkpointing (``use_reentrant=False`` /
    ``CheckpointImpl.NO_REENTRANT``) by default so video and high-resolution DiTs avoid
    full-activation memory blowups while retaining exact autograd links through captured
    ``CapturedTokens.tokens``. Pass ``pause_gradient_checkpointing=True`` only for legacy
    reentrant checkpoint wrappers that execute block forward hooks inside ``torch.no_grad``.
    """
    chunks, forward_output = _run_tap_session(
        trainer,
        batch,
        state,
        times,
        resolved_taps,
        forward_kwargs=forward_kwargs,
        compute_dtype=compute_dtype,
        pause_gradient_checkpointing=pause_gradient_checkpointing,
        return_fields=return_fields,
        noise_level=noise_level,
        context_state=state,
        explicit_sigma=None,
        upcast_sub_batch_to_fp32=False,
        on_captured=lambda _tap, captured: captured,
    )
    captured = {tap.name: _concat_captured_tokens(chunks[tap.name]) for tap in resolved_taps}
    return BackboneTapCapture(captured=captured, forward_output=forward_output)


def capture_projected_backbone_features(
    trainer: Any,
    batch: StackedSampleBatch,
    state: LatentState,
    times: ComponentTimes,
    resolved_taps: Sequence[ResolvedBackboneTap],
    *,
    context_state: LatentState | None = None,
    explicit_sigma: float | None = None,
    forward_kwargs: Mapping[str, Any] | None = None,
    compute_dtype: torch.dtype | None = None,
    pause_gradient_checkpointing: bool = False,
    upcast_sub_batch_to_fp32: bool = False,
    return_fields: tuple[str, ...] = ("velocity",),
    noise_level: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Capture and project each tap into a 2D feature tensor ``(B, D_proj)``."""
    chunks, _ = _run_tap_session(
        trainer,
        batch,
        state,
        times,
        resolved_taps,
        forward_kwargs=forward_kwargs,
        compute_dtype=compute_dtype,
        pause_gradient_checkpointing=pause_gradient_checkpointing,
        return_fields=return_fields,
        noise_level=noise_level,
        context_state=context_state,
        explicit_sigma=explicit_sigma,
        upcast_sub_batch_to_fp32=upcast_sub_batch_to_fp32,
        on_captured=lambda tap, captured: project_captured_tokens(captured, tap.config),
    )
    features: dict[str, torch.Tensor] = {}
    for tap in resolved_taps:
        parts = chunks[tap.name]
        features[tap.name] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    return features
