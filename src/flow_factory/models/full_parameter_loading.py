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

"""Sharded full-weight and merged-LoRA teacher snapshot loading for prepared models."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor

from ..loading.materialization import _local_region
from ..utils.checkpoint import infer_lora_config

if TYPE_CHECKING:
    from .abc import BaseAdapter

ParameterScope = Literal["trainable", "base", "all"]
TeacherCheckpointKind = Literal["lora", "full"]

EXTERNAL_TEACHER_FINGERPRINT_VERSION = 1

_WRAPPER_SEGMENTS = frozenset({"_checkpoint_wrapped_module", "_fsdp_wrapped_module", "_orig_mod"})
_PEFT_ADAPTER_SEGMENTS = frozenset(
    {
        "lora_A",
        "lora_B",
        "lora_magnitude_vector",
        "lora_embedding_A",
        "lora_embedding_B",
        "modules_to_save",
    }
)
_LORA_MARKER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "pytorch_lora_weights.safetensors",
    "pytorch_lora_weights.bin",
)
_FLOATING_SAFETENSORS_DTYPES = frozenset(
    {"F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2", "F8_E8M0"}
)
_LORA_KEY_PATTERN = re.compile(r"^(?P<module>.+?)\.(?P<side>lora_A|lora_B)(?:\.[^.]+)?\.weight$")
_LORA_DIFFUSERS_KEY_PATTERN = re.compile(r"^(?P<module>.+?)\.lora\.(?P<side>down|up)\.weight$")


@dataclass(frozen=True)
class ExternalTeacherSnapshot:
    """Validated sharded teacher snapshot built directly from external checkpoints."""

    tensors: Tuple[torch.Tensor, ...]
    components: Tuple[str, ...]
    parameter_scope: Literal["base", "all"]
    disable_adapters: bool
    resolved_checkpoint_type: TeacherCheckpointKind
    fingerprint: Dict[str, Any]


def _strip_wrapper_segments(name: str) -> str:
    """Remove transparent checkpoint, FSDP1, and compile wrapper segments."""
    return ".".join(part for part in name.split(".") if part not in _WRAPPER_SEGMENTS)


def canonicalize_component_parameter_name(
    raw_name: str,
    *,
    scope: ParameterScope,
) -> Optional[str]:
    """Normalize a module parameter name for ``scope``, or return ``None`` if excluded.

    Args:
        raw_name: Raw name from ``module.named_parameters()``.
        scope: Parameter selection scope: ``"trainable"``, ``"base"``, or ``"all"``.

    Returns:
        Canonical parameter name matching full checkpoint keys for ``"base"``/``"all"``,
        or the unwrapped name for ``"trainable"``. Returns ``None`` when ``raw_name`` is
        a PEFT adapter parameter excluded by ``scope="base"``.

    Raises:
        ValueError: If ``scope`` is invalid, ``modules_to_save`` is encountered on
            ``scope="base"``, or PEFT adapter weights appear on ``scope="all"``.
    """
    if scope not in ("trainable", "base", "all"):
        raise ValueError(
            f"expected parameter scope in ('trainable', 'base', 'all'), received {scope!r}"
        )
    unwrapped = _strip_wrapper_segments(raw_name)
    parts = unwrapped.split(".")
    if scope == "trainable":
        return unwrapped
    if scope == "all":
        adapter_segments = [part for part in parts if part in _PEFT_ADAPTER_SEGMENTS]
        if adapter_segments:
            raise ValueError(
                f"full-parameter scope='all' encountered PEFT adapter parameter {raw_name!r} "
                f"(segments={adapter_segments!r}); use scope='base' for LoRA-wrapped modules"
            )
        return unwrapped

    # scope == "base"
    if "modules_to_save" in parts:
        raise ValueError(
            f"base-parameter scope='base' does not support PEFT modules_to_save parameter "
            f"{raw_name!r}; disable modules_to_save to swap full base weights cleanly"
        )
    if any(part in _PEFT_ADAPTER_SEGMENTS for part in parts):
        return None
    if len(parts) >= 2 and parts[0] == "base_model" and parts[1] == "model":
        parts = parts[2:]
    parts = [part for part in parts if part != "base_layer"]
    return ".".join(parts)


def iter_scoped_component_parameters(
    module: torch.nn.Module,
    *,
    scope: ParameterScope = "trainable",
) -> List[Tuple[str, torch.nn.Parameter]]:
    """Return ``(canonical_name, parameter)`` pairs in deterministic module order.

    This helper is the single source of truth shared by ``BaseAdapter`` snapshot swaps
    and external teacher loading so live parameter ordering can never drift.

    Args:
        module: Unwrapped target component module.
        scope: Parameter scope (``"trainable"``, ``"base"``, or ``"all"``).

    Returns:
        Ordered list of unique ``(canonical_name, parameter)`` entries.
    """
    selected: List[Tuple[str, torch.nn.Parameter]] = []
    for raw_name, parameter in module.named_parameters():
        if scope == "trainable" and not parameter.requires_grad:
            continue
        canonical = canonicalize_component_parameter_name(raw_name, scope=scope)
        if canonical is None:
            continue
        selected.append((canonical, parameter))
    return selected


def _sha256_file(path: Path) -> str:
    """Compute the hex SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _describe_source_files(root: Path, files: Sequence[Path], *, role: str) -> List[Dict[str, Any]]:
    """Return deterministic size and SHA-256 metadata for external checkpoint files."""
    resolved_root = root.resolve()
    unique_files = sorted({path.resolve() for path in files})
    records: List[Dict[str, Any]] = []
    for file_path in unique_files:
        try:
            rel = file_path.relative_to(resolved_root).as_posix()
        except ValueError:
            rel = file_path.name
        records.append(
            {
                "role": role,
                "path": rel,
                "size": file_path.stat().st_size,
                "sha256": _sha256_file(file_path),
            }
        )
    return records


def _has_lora_keys_in_safetensors(file_path: Path) -> bool:
    """Inspect only safetensors header keys to detect LoRA weight tensors."""
    with safe_open(str(file_path), framework="pt") as handle:
        keys = list(handle.keys())
    if not keys:
        return False
    return all(
        any(
            token in key for token in (".lora_A.", ".lora_B.", ".lora.down.", ".lora.up.", ".alpha")
        )
        for key in keys
    )


def _component_candidate_dirs(
    adapter: "BaseAdapter",
    root_path: Path,
    components: Sequence[str],
) -> Dict[str, Path]:
    """Resolve the on-disk directory holding each requested component."""
    resolved: Dict[str, Path] = {}
    manifest = (
        adapter._read_checkpoint_manifest(str(root_path))
        if hasattr(adapter, "_read_checkpoint_manifest")
        else None
    )
    if manifest is not None:
        base_role = adapter._checkpoint_base_role()
        entries = adapter._checkpoint_entries(str(root_path))
        by_component = {
            entry.component: Path(entry.directory(str(root_path)))
            for entry in entries
            if entry.role == base_role
        }
        missing = [comp for comp in components if comp not in by_component]
        if missing:
            raise ValueError(
                f"checkpoint manifest at {str(root_path)!r} is missing base-role entries for "
                f"components {missing!r}; available={sorted(by_component)!r}"
            )
        return {comp: by_component[comp] for comp in components}

    is_diffusers_pipeline = (root_path / "model_index.json").is_file()
    for comp in components:
        subdir = root_path / comp
        if is_diffusers_pipeline or len(components) > 1:
            if not subdir.is_dir():
                raise FileNotFoundError(
                    f"expected component directory {str(subdir)!r} for component {comp!r} "
                    f"under checkpoint {str(root_path)!r}"
                )
            resolved[comp] = subdir
        else:
            # Single-component checkpoint: prefer <root>/<comp> when it holds weights,
            # otherwise treat <root> itself as the component directory.
            if subdir.is_dir() and _dir_has_any_weight_file(subdir):
                resolved[comp] = subdir
            else:
                resolved[comp] = root_path
    return resolved


def _dir_has_any_weight_file(directory: Path) -> bool:
    """Return whether ``directory`` contains a safetensors, index, bin, or adapter file."""
    if not directory.is_dir():
        return False
    for name in _LORA_MARKER_FILES:
        if (directory / name).is_file():
            return True
    return bool(
        list(directory.glob("*.safetensors"))
        or list(directory.glob("*.safetensors.index.json"))
        or list(directory.glob("*.bin"))
    )


def detect_teacher_checkpoint_type(
    adapter: "BaseAdapter",
    path: str,
    components: Sequence[str],
    requested: Literal["auto", "lora", "full"] = "auto",
) -> TeacherCheckpointKind:
    """Determine whether a teacher checkpoint stores LoRA weights or full model weights.

    Args:
        adapter: Active model adapter.
        path: Resolved local checkpoint root directory.
        components: Trainable component names expected from the teacher.
        requested: Explicit override (``"lora"`` or ``"full"``) or ``"auto"``.

    Returns:
        Resolved checkpoint kind: ``"lora"`` or ``"full"``.

    Raises:
        ValueError: If ``requested`` is invalid or format detection is ambiguous/unsupported.
        FileNotFoundError: If ``path`` or a required component directory does not exist.
    """
    if requested in ("lora", "full"):
        return requested
    if requested != "auto":
        raise ValueError(
            f"expected teacher checkpoint_type in ('auto', 'lora', 'full'), received {requested!r}"
        )
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"teacher checkpoint path does not exist: {path!r}")

    manifest = (
        adapter._read_checkpoint_manifest(str(root))
        if hasattr(adapter, "_read_checkpoint_manifest")
        else None
    )
    if manifest is not None and manifest.get("finetune_type") in ("lora", "full"):
        return manifest["finetune_type"]

    if (root / "model_index.json").is_file():
        return "full"

    comp_dirs = _component_candidate_dirs(adapter, root, components)
    detected_kinds: set[TeacherCheckpointKind] = set()
    for comp, comp_dir in comp_dirs.items():
        if any((comp_dir / marker).is_file() for marker in _LORA_MARKER_FILES):
            detected_kinds.add("lora")
            continue
        if (
            list(comp_dir.glob("diffusion_pytorch_model*.safetensors"))
            or list(comp_dir.glob("diffusion_pytorch_model*.safetensors.index.json"))
            or (comp_dir / "model.safetensors").is_file()
            or (comp_dir / "model.safetensors.index.json").is_file()
            or (comp_dir / "diffusion_pytorch_model.bin").is_file()
            or (comp_dir / "pytorch_model.bin").is_file()
        ):
            detected_kinds.add("full")
            continue
        safetensors_files = sorted(comp_dir.glob("*.safetensors"))
        if len(safetensors_files) == 1:
            detected_kinds.add(
                "lora" if _has_lora_keys_in_safetensors(safetensors_files[0]) else "full"
            )
            continue
        if len(safetensors_files) > 1 or list(comp_dir.glob("*.safetensors.index.json")):
            detected_kinds.add("full")
            continue
        bin_files = sorted(comp_dir.glob("*.bin"))
        if len(bin_files) == 1:
            state = torch.load(bin_files[0], map_location="cpu", weights_only=True)
            if (
                isinstance(state, Mapping)
                and state
                and all(
                    any(
                        tok in str(key)
                        for tok in (".lora_A.", ".lora_B.", ".lora.down.", ".lora.up.", ".alpha")
                    )
                    for key in state
                )
            ):
                detected_kinds.add("lora")
            else:
                detected_kinds.add("full")
            continue
        raise ValueError(
            f"could not determine checkpoint type for teacher component {comp!r} at "
            f"{str(comp_dir)!r}: no recognizable LoRA or full-weight checkpoint files found"
        )

    if len(detected_kinds) != 1:
        raise ValueError(
            f"teacher checkpoint at {path!r} mixes incompatible formats across components "
            f"{tuple(components)!r}: detected={sorted(detected_kinds)!r}"
        )
    return next(iter(detected_kinds))


class _FullWeightStore:
    """Lazy slice-capable reader over one component's full-weight checkpoint directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._handles: Dict[Path, Any] = {}
        self._key_to_file: Dict[str, Path] = {}
        self._eager_state: Optional[Dict[str, torch.Tensor]] = None
        self._source_files: List[Path] = []
        self._index_files(directory)

    def _index_files(self, directory: Path) -> None:
        index_candidates = [
            directory / "diffusion_pytorch_model.safetensors.index.json",
            *sorted(directory.glob("diffusion_pytorch_model.*.safetensors.index.json")),
            directory / "model.safetensors.index.json",
            *sorted(directory.glob("*.safetensors.index.json")),
        ]
        for index_file in index_candidates:
            if index_file.is_file():
                payload = json.loads(index_file.read_text(encoding="utf-8"))
                weight_map = payload.get("weight_map")
                if not isinstance(weight_map, dict) or not weight_map:
                    raise ValueError(
                        f"sharded weight index {str(index_file)!r} has an invalid weight_map"
                    )
                self._source_files.append(index_file)
                for key, filename in weight_map.items():
                    shard_path = directory / filename
                    if not shard_path.is_file():
                        raise FileNotFoundError(
                            f"sharded checkpoint index {str(index_file)!r} references missing "
                            f"shard file {str(shard_path)!r} for key {key!r}"
                        )
                    self._key_to_file[key] = shard_path
                self._source_files.extend(sorted(set(self._key_to_file.values())))
                return

        single_safetensors = [
            directory / "diffusion_pytorch_model.safetensors",
            *sorted(directory.glob("diffusion_pytorch_model.*.safetensors")),
            directory / "model.safetensors",
        ]
        excluded_lora = {"adapter_model.safetensors", "pytorch_lora_weights.safetensors"}
        remaining = [
            p for p in sorted(directory.glob("*.safetensors")) if p.name not in excluded_lora
        ]
        if len(remaining) == 1:
            single_safetensors.append(remaining[0])

        for candidate in single_safetensors:
            if candidate.is_file():
                with safe_open(str(candidate), framework="pt") as handle:
                    for key in handle.keys():
                        self._key_to_file[key] = candidate
                self._source_files.append(candidate)
                return

        bin_candidates = [
            directory / "diffusion_pytorch_model.bin",
            directory / "pytorch_model.bin",
        ]
        excluded_bin = {"adapter_model.bin", "pytorch_lora_weights.bin"}
        remaining_bins = [p for p in sorted(directory.glob("*.bin")) if p.name not in excluded_bin]
        if len(remaining_bins) == 1:
            bin_candidates.append(remaining_bins[0])

        for bin_file in bin_candidates:
            if bin_file.is_file():
                loaded = torch.load(bin_file, map_location="cpu", weights_only=True)
                if not isinstance(loaded, Mapping):
                    raise TypeError(
                        f"expected state_dict mapping in {str(bin_file)!r}, received "
                        f"{type(loaded).__name__}"
                    )
                self._eager_state = dict(loaded)
                self._source_files.append(bin_file)
                return

        raise FileNotFoundError(
            f"no full-weight safetensors or bin checkpoint found under {str(directory)!r}"
        )

    def _handle(self, key: str) -> Any:
        file_path = self._key_to_file[key]
        handle = self._handles.get(file_path)
        if handle is None:
            handle = self._handles[file_path] = safe_open(str(file_path), framework="pt")
        return handle

    def keys(self) -> Tuple[str, ...]:
        """Return every raw tensor key present in the store."""
        if self._eager_state is not None:
            return tuple(self._eager_state.keys())
        return tuple(self._key_to_file.keys())

    def shape(self, key: str) -> Tuple[int, ...]:
        """Return the global tensor shape of ``key`` without reading full tensor bytes."""
        if self._eager_state is not None:
            value = self._eager_state[key]
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"expected torch.Tensor for key {key!r}, received {type(value).__name__}"
                )
            return tuple(value.shape)
        return tuple(self._handle(key).get_slice(key).get_shape())

    def is_floating(self, key: str) -> bool:
        """Return whether ``key`` stores a floating-point tensor."""
        if self._eager_state is not None:
            value = self._eager_state[key]
            return isinstance(value, torch.Tensor) and value.is_floating_point()
        return self._handle(key).get_slice(key).get_dtype() in _FLOATING_SAFETENSORS_DTYPES

    def read_slice(
        self,
        key: str,
        offset: Sequence[int],
        shape: Sequence[int],
    ) -> torch.Tensor:
        """Read only the local slice ``[start : start + size]`` of ``key`` on CPU."""
        index = tuple(slice(start, start + size) for start, size in zip(offset, shape, strict=True))
        if self._eager_state is not None:
            return self._eager_state[key][index].detach().clone()
        return self._handle(key).get_slice(key)[index]

    @property
    def source_files(self) -> List[Path]:
        """Return all checkpoint files backing this component store."""
        files = list(self._source_files)
        config_json = self.directory / "config.json"
        if config_json.is_file():
            files.append(config_json)
        return files

    def close(self) -> None:
        """Release open safetensors file handles and any eager CPU buffer."""
        self._handles.clear()
        self._eager_state = None

    def __enter__(self) -> "_FullWeightStore":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _normalize_checkpoint_key(raw_key: str, component: str) -> str:
    """Normalize a full-weight checkpoint tensor key to match canonical module names."""
    key = _strip_wrapper_segments(raw_key)
    prefix = f"{component}."
    if key.startswith(prefix):
        key = key[len(prefix) :]
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    parts = [part for part in key.split(".") if part != "base_layer"]
    return ".".join(parts)


def _collect_expected_parameters(
    adapter: "BaseAdapter",
    components: Sequence[str],
    *,
    scope: Literal["base", "all"],
) -> Tuple[
    Dict[str, List[Tuple[str, torch.nn.Parameter]]],
    Dict[str, Dict[str, str]],
    List[Tuple[str, str, torch.nn.Parameter]],
]:
    """Collect ordered per-component canonical parameters and tied-weight aliases."""
    per_component: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {}
    tied_aliases: Dict[str, Dict[str, str]] = {}
    ordered_all: List[Tuple[str, str, torch.nn.Parameter]] = []

    for comp in components:
        module = adapter._unwrap(adapter._require_component(comp))
        scoped = iter_scoped_component_parameters(module, scope=scope)
        if not scoped:
            raise ValueError(f"component {comp!r} exposes no live parameters for scope={scope!r}")
        seen: Dict[str, torch.nn.Parameter] = {}
        primary_by_id: Dict[int, str] = {}
        for canonical, param in scoped:
            if canonical in seen:
                raise ValueError(
                    f"duplicate canonical prepared parameter key {comp}.{canonical} "
                    f"under scope={scope!r}"
                )
            seen[canonical] = param
            primary_by_id[id(param)] = canonical
            ordered_all.append((comp, canonical, param))

        aliases: Dict[str, str] = {}
        for raw_name, param in module.named_parameters(remove_duplicate=False):
            canonical = canonicalize_component_parameter_name(raw_name, scope=scope)
            if canonical is None:
                continue
            primary = primary_by_id.get(id(param))
            if primary is not None and canonical != primary:
                aliases[canonical] = primary

        per_component[comp] = scoped
        tied_aliases[comp] = aliases

    return per_component, tied_aliases, ordered_all


def _build_snapshot_tensor(
    local_slice: torch.Tensor,
    parameter: torch.nn.Parameter,
    *,
    snapshot_device: torch.device,
    label: str,
) -> torch.Tensor:
    """Wrap ``local_slice`` to match ``parameter``'s dtype, DTensor mesh, and placements."""
    if not bool(torch.isfinite(local_slice).all()):
        raise ValueError(
            f"teacher parameter {label!r} contains non-finite values in local slice "
            f"shape={tuple(local_slice.shape)}"
        )
    cast_slice = local_slice.to(dtype=parameter.dtype)
    if not bool(torch.isfinite(cast_slice).all()):
        raise ValueError(
            f"teacher parameter {label!r} overflows destination dtype={parameter.dtype}, "
            f"shape={tuple(parameter.shape)}"
        )
    if isinstance(parameter, DTensor):
        expected_local = parameter.to_local()
        if tuple(cast_slice.shape) != tuple(expected_local.shape):
            raise ValueError(
                f"teacher parameter {label!r} local slice shape {tuple(cast_slice.shape)} "
                f"does not match prepared DTensor local shape {tuple(expected_local.shape)} "
                f"(global shape={tuple(parameter.shape)}, placements={parameter.placements!r})"
            )
        dtensor = DTensor.from_local(
            cast_slice.contiguous().to(device=parameter.device),
            parameter.device_mesh,
            parameter.placements,
            shape=parameter.shape,
            stride=parameter.stride(),
        )
        if dtensor.device != snapshot_device:
            dtensor = dtensor.to(snapshot_device)
        return dtensor.detach()
    return cast_slice.contiguous().to(device=snapshot_device).detach()


def _parameter_schema_digest(
    ordered_parameters: Sequence[Tuple[str, str, torch.nn.Parameter]],
) -> str:
    """Hash canonical parameter names, global shapes, and dtypes deterministically."""
    schema = [
        {
            "component": comp,
            "name": name,
            "shape": list(param.shape),
            "dtype": str(param.dtype),
        }
        for comp, name, param in ordered_parameters
    ]
    payload = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_store_keys_and_shapes(
    comp: str,
    store: _FullWeightStore,
    scoped_params: Sequence[Tuple[str, torch.nn.Parameter]],
    tied_aliases: Mapping[str, str],
) -> Dict[str, str]:
    """Validate complete key/shape/dtype compatibility and map canonical -> raw key."""
    expected_by_name = dict(scoped_params)
    raw_by_canonical: Dict[str, str] = {}
    for raw_key in store.keys():
        canonical = _normalize_checkpoint_key(raw_key, comp)
        if canonical in tied_aliases and tied_aliases[canonical] in raw_by_canonical:
            continue
        if canonical in tied_aliases and canonical not in expected_by_name:
            canonical = tied_aliases[canonical]
        if canonical in raw_by_canonical:
            raise ValueError(
                f"duplicate canonical full-checkpoint key {comp}.{canonical} "
                f"(raw keys {raw_by_canonical[canonical]!r} and {raw_key!r})"
            )
        raw_by_canonical[canonical] = raw_key

    missing = sorted(set(expected_by_name) - set(raw_by_canonical))
    unexpected = sorted(set(raw_by_canonical) - set(expected_by_name))
    if missing or unexpected:
        raise ValueError(
            f"incompatible full-checkpoint keys for component {comp!r}: "
            f"missing={missing[:10]!r} ({len(missing)} total), "
            f"unexpected={unexpected[:10]!r} ({len(unexpected)} total)"
        )

    for canonical, parameter in scoped_params:
        raw_key = raw_by_canonical[canonical]
        if not store.is_floating(raw_key):
            raise TypeError(
                f"expected floating-point tensor for {comp}.{canonical} (raw key {raw_key!r})"
            )
        actual_shape = store.shape(raw_key)
        if tuple(actual_shape) != tuple(parameter.shape):
            raise ValueError(
                f"incompatible full-checkpoint shape for {comp}.{canonical}: "
                f"expected {tuple(parameter.shape)}, received {tuple(actual_shape)}"
            )
    return raw_by_canonical


def load_full_teacher_snapshot(
    adapter: "BaseAdapter",
    path: str,
    components: Sequence[str],
    *,
    snapshot_device: torch.device,
    parameter_scope: Literal["base", "all"],
) -> ExternalTeacherSnapshot:
    """Read a full-weight teacher checkpoint directly into sharded snapshot tensors.

    This reader validates all checkpoint keys, global shapes, and dtypes from header
    metadata before reading any tensor data, reads only each rank's local DTensor slice
    via :func:`_local_region`, and never mutates live student parameters.

    Args:
        adapter: Active model adapter with prepared live parameters.
        path: Resolved local directory of the full-weight teacher checkpoint.
        components: Ordered trainable component names to load.
        snapshot_device: Destination device (``cpu`` or accelerator device) for stored
            snapshot tensors.
        parameter_scope: ``"all"`` for a full-weight student or ``"base"`` for a
            LoRA-wrapped student.

    Returns:
        :class:`ExternalTeacherSnapshot` holding ordered snapshot tensors and a
        deterministic content fingerprint.
    """
    if parameter_scope not in ("base", "all"):
        raise ValueError(
            f"full teacher snapshot requires parameter_scope in ('base', 'all'), "
            f"received {parameter_scope!r}"
        )
    root_path = Path(path)
    comp_dirs = _component_candidate_dirs(adapter, root_path, components)
    per_component, tied_aliases, ordered_all = _collect_expected_parameters(
        adapter, components, scope=parameter_scope
    )

    stores: Dict[str, _FullWeightStore] = {}
    raw_maps: Dict[str, Dict[str, str]] = {}
    all_source_files: List[Path] = []
    try:
        # Phase 1: open every component store and validate all keys/shapes/dtypes up front.
        for comp in components:
            store = _FullWeightStore(comp_dirs[comp])
            stores[comp] = store
            raw_maps[comp] = _validate_store_keys_and_shapes(
                comp, store, per_component[comp], tied_aliases[comp]
            )
            all_source_files.extend(store.source_files)
        manifest_file = root_path / "manifest.json"
        if manifest_file.is_file():
            all_source_files.append(manifest_file)
        model_index = root_path / "model_index.json"
        if model_index.is_file():
            all_source_files.append(model_index)

        # Phase 2: stream each rank's local slice into a detached snapshot tensor.
        snapshot_tensors: List[torch.Tensor] = []
        for comp in components:
            store = stores[comp]
            raw_by_canonical = raw_maps[comp]
            for canonical, parameter in per_component[comp]:
                raw_key = raw_by_canonical[canonical]
                offset, shape = _local_region(f"{comp}.{canonical}", parameter)
                local_slice = store.read_slice(raw_key, offset, shape)
                snapshot_tensors.append(
                    _build_snapshot_tensor(
                        local_slice,
                        parameter,
                        snapshot_device=snapshot_device,
                        label=f"{comp}.{canonical}",
                    )
                )

        fingerprint = {
            "version": EXTERNAL_TEACHER_FINGERPRINT_VERSION,
            "resolved_checkpoint_type": "full",
            "parameter_scope": parameter_scope,
            "components": list(components),
            "parameter_schema_digest": _parameter_schema_digest(ordered_all),
            "files": _describe_source_files(root_path, all_source_files, role="teacher"),
        }
        return ExternalTeacherSnapshot(
            tensors=tuple(snapshot_tensors),
            components=tuple(components),
            parameter_scope=parameter_scope,
            disable_adapters=(parameter_scope == "base"),
            resolved_checkpoint_type="full",
            fingerprint=fingerprint,
        )
    finally:
        for store in stores.values():
            store.close()


def _read_lora_file(directory: Path) -> Tuple[Path, Dict[str, torch.Tensor]]:
    """Read one component's LoRA weight file and return ``(file_path, state_dict)``."""
    preferred = directory / "adapter_model.safetensors"
    if preferred.is_file():
        return preferred, load_file(str(preferred))
    preferred = directory / "adapter_model.bin"
    if preferred.is_file():
        return preferred, torch.load(preferred, map_location="cpu", weights_only=True)
    candidates = sorted(directory.glob("*.safetensors")) or sorted(directory.glob("*.bin"))
    if len(candidates) != 1:
        raise ValueError(
            f"expected exactly one LoRA tensor file under {str(directory)!r}, received "
            f"{[p.name for p in candidates]!r}"
        )
    chosen = candidates[0]
    state = (
        load_file(str(chosen))
        if chosen.suffix == ".safetensors"
        else torch.load(chosen, map_location="cpu", weights_only=True)
    )
    return chosen, state


def _resolve_pattern_value(
    module_path: str,
    pattern_map: Mapping[str, Any],
    default_value: Any,
) -> Any:
    """Resolve PEFT ``rank_pattern`` / ``alpha_pattern`` entry matching ``module_path``."""
    for key, value in pattern_map.items():
        if module_path == key or module_path.endswith(f".{key}") or re.fullmatch(key, module_path):
            return value
    return default_value


@dataclass(frozen=True)
class _ParsedLoraDelta:
    """Validated LoRA A/B factor pair for one target module's weight matrix."""

    module_path: str
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    scale: float
    fan_in_fan_out: bool


def _parse_component_lora_deltas(
    comp: str,
    lora_dir: Path,
    expected_params: Mapping[str, torch.nn.Parameter],
) -> Tuple[Dict[str, _ParsedLoraDelta], List[Path]]:
    """Parse and validate all LoRA A/B deltas for ``comp`` against full base weights."""
    weight_file, raw_state = _read_lora_file(lora_dir)
    source_files = [weight_file]
    config_file = lora_dir / "adapter_config.json"

    use_rslora = False
    fan_in_fan_out = False
    rank_pattern: Dict[str, Any] = {}
    alpha_pattern: Dict[str, Any] = {}
    if config_file.is_file():
        source_files.append(config_file)
        cfg = json.loads(config_file.read_text(encoding="utf-8"))
        if cfg.get("use_dora", False):
            raise ValueError(
                f"LoRA-to-full teacher merge for component {comp!r} does not support use_dora=True"
            )
        if cfg.get("modules_to_save"):
            raise ValueError(
                f"LoRA-to-full teacher merge for component {comp!r} does not support "
                f"modules_to_save={cfg['modules_to_save']!r}"
            )
        bias_mode = cfg.get("bias", "none")
        if bias_mode not in ("none", None):
            raise ValueError(
                f"LoRA-to-full teacher merge for component {comp!r} requires bias='none', "
                f"received bias={bias_mode!r}"
            )
        default_rank = int(cfg["r"])
        default_alpha = float(cfg["lora_alpha"])
        use_rslora = bool(cfg.get("use_rslora", False))
        fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
        rank_pattern = dict(cfg.get("rank_pattern") or {})
        alpha_pattern = dict(cfg.get("alpha_pattern") or {})
    else:
        default_rank, inferred_alpha = infer_lora_config(raw_state)
        default_alpha = float(inferred_alpha)

    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    per_module_alpha: Dict[str, float] = {}
    for raw_key, tensor in raw_state.items():
        key = _strip_wrapper_segments(raw_key)
        if key.startswith(f"{comp}."):
            key = key[len(comp) + 1 :]
        if key.startswith("base_model.model."):
            key = key[len("base_model.model.") :]
        if key.endswith(".alpha"):
            module_path = key[: -len(".alpha")]
            if isinstance(tensor, torch.Tensor) and tensor.numel() == 1:
                per_module_alpha[module_path] = float(tensor.item())
                continue
        match = _LORA_KEY_PATTERN.match(key)
        if match is not None:
            module_path = match.group("module")
            side = "A" if match.group("side") == "lora_A" else "B"
        else:
            diffusers_match = _LORA_DIFFUSERS_KEY_PATTERN.match(key)
            if diffusers_match is None:
                raise ValueError(
                    f"unsupported LoRA teacher key {raw_key!r} for component {comp!r}; "
                    "expected LoRA A/B (or lora.down/lora.up) weight tensors"
                )
            module_path = diffusers_match.group("module")
            side = "A" if diffusers_match.group("side") == "down" else "B"

        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise TypeError(
                f"expected floating-point LoRA tensor for {comp}.{raw_key}, "
                f"received {type(tensor).__name__}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"non-finite LoRA teacher value for {comp}.{raw_key}")
        entry = pairs.setdefault(module_path, {})
        if side in entry:
            raise ValueError(
                f"duplicate LoRA {side} weight for module {comp}.{module_path} (key {raw_key!r})"
            )
        entry[side] = tensor

    if not pairs:
        raise ValueError(f"LoRA teacher checkpoint at {str(lora_dir)!r} contains no LoRA weights")

    deltas: Dict[str, _ParsedLoraDelta] = {}
    for module_path, ab in pairs.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(
                f"incomplete LoRA pair for {comp}.{module_path}: received sides {sorted(ab)!r}"
            )
        weight_key = f"{module_path}.weight"
        if weight_key not in expected_params:
            raise ValueError(
                f"LoRA teacher targets {comp}.{weight_key!r}, which does not exist in the "
                "full-weight student model"
            )
        base_shape = tuple(expected_params[weight_key].shape)
        lora_a, lora_b = ab["A"], ab["B"]
        if lora_a.ndim != len(base_shape) or lora_b.ndim != len(base_shape):
            raise ValueError(
                f"LoRA rank/ndim mismatch for {comp}.{weight_key}: base_shape={base_shape}, "
                f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
            )
        rank = int(lora_a.shape[0])
        if rank <= 0 or int(lora_b.shape[1]) != rank:
            raise ValueError(
                f"LoRA rank mismatch for {comp}.{weight_key}: A={tuple(lora_a.shape)}, "
                f"B={tuple(lora_b.shape)}"
            )
        expected_rank = int(_resolve_pattern_value(module_path, rank_pattern, default_rank))
        if rank != expected_rank:
            raise ValueError(
                f"LoRA rank for {comp}.{weight_key} is {rank}, expected {expected_rank} from config"
            )
        if len(base_shape) == 2:
            out_f, in_f = base_shape
            expected_a = (rank, out_f) if fan_in_fan_out else (rank, in_f)
            expected_b = (in_f, rank) if fan_in_fan_out else (out_f, rank)
        elif len(base_shape) >= 3:
            if fan_in_fan_out:
                raise ValueError(
                    f"fan_in_fan_out=True is unsupported for non-2D parameter {comp}.{weight_key}"
                )
            out_c, in_c, *kernel = base_shape
            expected_a = (rank, in_c, *kernel)
            expected_b = (out_c, rank, *(1,) * len(kernel))
        else:
            raise ValueError(
                f"LoRA merge requires >=2D base weights, received {comp}.{weight_key} "
                f"shape={base_shape}"
            )
        if tuple(lora_a.shape) != expected_a or tuple(lora_b.shape) != expected_b:
            raise ValueError(
                f"incompatible LoRA shapes for {comp}.{weight_key} (base={base_shape}): "
                f"expected A={expected_a}/B={expected_b}, "
                f"received A={tuple(lora_a.shape)}/B={tuple(lora_b.shape)}"
            )

        alpha = per_module_alpha.get(
            module_path,
            float(_resolve_pattern_value(module_path, alpha_pattern, default_alpha)),
        )
        scale = alpha / math.sqrt(rank) if use_rslora else alpha / rank
        deltas[weight_key] = _ParsedLoraDelta(
            module_path=module_path,
            lora_a=lora_a,
            lora_b=lora_b,
            scale=float(scale),
            fan_in_fan_out=fan_in_fan_out,
        )
    return deltas, source_files


def _compute_local_lora_delta(
    delta: _ParsedLoraDelta,
    full_shape: Tuple[int, ...],
    offset: Sequence[int],
    shape: Sequence[int],
) -> torch.Tensor:
    """Compute the exact LoRA delta on local slice ``(offset, shape)`` in float32."""
    if len(full_shape) == 2:
        r0, c0 = offset
        dr, dc = shape
        if not delta.fan_in_fan_out:
            b_slice = delta.lora_b[r0 : r0 + dr, :].float()
            a_slice = delta.lora_a[:, c0 : c0 + dc].float()
            return delta.scale * (b_slice @ a_slice)
        a_slice = delta.lora_a[:, r0 : r0 + dr].float()
        b_slice = delta.lora_b[c0 : c0 + dc, :].float()
        return delta.scale * (a_slice.transpose(0, 1) @ b_slice.transpose(0, 1))

    # N-D convolution weights: (out_c, in_c, *kernel)
    out0 = offset[0]
    dout = shape[0]
    rank = delta.lora_a.shape[0]
    b_slice = delta.lora_b[out0 : out0 + dout].reshape(dout, rank).float()
    a_flat = delta.lora_a.reshape(rank, -1).float()
    merged_out = (b_slice @ a_flat).reshape((dout, *full_shape[1:]))
    rest_index = tuple(
        slice(start, start + size) for start, size in zip(offset[1:], shape[1:], strict=True)
    )
    return delta.scale * merged_out[(slice(None), *rest_index)]


def load_merged_lora_teacher_snapshot(
    adapter: "BaseAdapter",
    lora_path: str,
    base_model_path: str,
    components: Sequence[str],
    *,
    snapshot_device: torch.device,
) -> ExternalTeacherSnapshot:
    """Merge a LoRA teacher checkpoint onto a base checkpoint in local sharded slice space.

    Used when training a full-weight student (``finetune_type="full"``) against a LoRA
    teacher. Each rank reads only its local slice of ``base_model_path`` and computes
    only its local slice of ``scale * (B @ A)``, never materializing a full merged
    model or mutating live student parameters.

    Args:
        adapter: Active model adapter in full fine-tuning mode.
        lora_path: Resolved local directory of the teacher LoRA checkpoint.
        base_model_path: Resolved local directory of the base model weights the LoRA
            teacher was trained on.
        components: Ordered trainable component names to load.
        snapshot_device: Destination device for stored snapshot tensors.

    Returns:
        :class:`ExternalTeacherSnapshot` holding merged sharded snapshot tensors and a
        combined SHA-256 fingerprint over both ``base_model_path`` and ``lora_path``.
    """
    base_root = Path(base_model_path)
    lora_root = Path(lora_path)
    base_dirs = _component_candidate_dirs(adapter, base_root, components)
    lora_dirs = _component_candidate_dirs(adapter, lora_root, components)
    per_component, tied_aliases, ordered_all = _collect_expected_parameters(
        adapter, components, scope="all"
    )

    stores: Dict[str, _FullWeightStore] = {}
    raw_maps: Dict[str, Dict[str, str]] = {}
    lora_deltas: Dict[str, Dict[str, _ParsedLoraDelta]] = {}
    base_source_files: List[Path] = []
    lora_source_files: List[Path] = []
    try:
        # Phase 1: validate both base weights and LoRA deltas completely before slicing.
        for comp in components:
            store = _FullWeightStore(base_dirs[comp])
            stores[comp] = store
            raw_maps[comp] = _validate_store_keys_and_shapes(
                comp, store, per_component[comp], tied_aliases[comp]
            )
            base_source_files.extend(store.source_files)
            deltas, comp_lora_files = _parse_component_lora_deltas(
                comp, lora_dirs[comp], dict(per_component[comp])
            )
            lora_deltas[comp] = deltas
            lora_source_files.extend(comp_lora_files)

        for root_dir, bucket in ((base_root, base_source_files), (lora_root, lora_source_files)):
            for meta_name in ("manifest.json", "model_index.json"):
                meta_file = root_dir / meta_name
                if meta_file.is_file():
                    bucket.append(meta_file)

        # Phase 2: read each rank's local base slice and add the local LoRA delta.
        snapshot_tensors: List[torch.Tensor] = []
        for comp in components:
            store = stores[comp]
            raw_by_canonical = raw_maps[comp]
            comp_deltas = lora_deltas[comp]
            for canonical, parameter in per_component[comp]:
                raw_key = raw_by_canonical[canonical]
                offset, shape = _local_region(f"{comp}.{canonical}", parameter)
                local_slice = store.read_slice(raw_key, offset, shape)
                delta = comp_deltas.get(canonical)
                if delta is not None:
                    delta_local = _compute_local_lora_delta(
                        delta, tuple(parameter.shape), offset, shape
                    )
                    local_slice = local_slice.float() + delta_local
                snapshot_tensors.append(
                    _build_snapshot_tensor(
                        local_slice,
                        parameter,
                        snapshot_device=snapshot_device,
                        label=f"{comp}.{canonical}",
                    )
                )

        files = _describe_source_files(
            base_root, base_source_files, role="base_model"
        ) + _describe_source_files(lora_root, lora_source_files, role="teacher_lora")
        fingerprint = {
            "version": EXTERNAL_TEACHER_FINGERPRINT_VERSION,
            "resolved_checkpoint_type": "lora",
            "parameter_scope": "all",
            "components": list(components),
            "parameter_schema_digest": _parameter_schema_digest(ordered_all),
            "files": files,
        }
        return ExternalTeacherSnapshot(
            tensors=tuple(snapshot_tensors),
            components=tuple(components),
            parameter_scope="all",
            disable_adapters=False,
            resolved_checkpoint_type="lora",
            fingerprint=fingerprint,
        )
    finally:
        for store in stores.values():
            store.close()
