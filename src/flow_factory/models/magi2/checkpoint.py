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

"""Strict, metadata-first loading of native MAGI-2 safetensors."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from ...loading.checkpoint_slices import CheckpointParameter, CheckpointSlices, SliceReader
from ..parallelism.expert import ExpertParallel
from .transformer import MagiConfig, MagiTransformer


def load_transformer(
    base: Path, ep: ExpertParallel, *, metadata_only: bool = False, checkpoint_backed: bool = False
) -> MagiTransformer:
    """Check every source shape and dtype before mapping replicated or local weights.

    A native expert tensor flattens (head, expert). Each rank takes the same
    expert interval from *every* head, never a contiguous chunk of heads.
    """
    if checkpoint_backed and ep.size > 1:
        raise ValueError("Checkpoint-backed dense loading requires ep_size=1")
    arch = MagiConfig.model_validate_json((base / "config.json").read_text())
    with torch.device("meta"):
        model = MagiTransformer(arch, ep)
    moe = arch.moe_config
    local = ep.partition(moe.num_experts)
    targets = defaultdict(list)
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        prefix, separator, suffix = name.partition(".moe_mlp.shards.")
        if separator:
            head, attr = suffix.split(".")
            offset = int(head) * moe.num_experts
            key = f"{prefix}.moe_mlp.{attr}"
            targets[key].append((name, tensor, slice(offset + local.start, offset + local.stop)))
        else:
            targets[name].append((name, tensor, None))
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    if set(index) != set(targets):
        raise ValueError(
            f"MAGI-2 checkpoint index mismatch, missing={sorted(targets.keys()-index.keys())}, unexpected={sorted(index.keys()-targets.keys())}"
        )
    files = defaultdict(list)
    for key, filename in index.items():
        files[base / filename].append(key)
    for path, keys in files.items():
        with safe_open(path, framework="pt") as shard:
            for key in keys:
                _, target, selection = targets[key][0]
                shape = list(target.shape)
                if selection is not None:
                    shape[0] = moe.num_heads * moe.num_experts
                dtype = {torch.bfloat16: "BF16", torch.float32: "F32"}[target.dtype]
                source = shard.get_slice(key)
                if source.get_shape() != shape or source.get_dtype() != dtype:
                    raise ValueError(
                        f"{key} expected {shape} {dtype}, got {source.get_shape()} {source.get_dtype()} in {path}"
                    )
    if metadata_only:
        return model

    if checkpoint_backed:
        slices = CheckpointSlices(base, basename="model")
        for name, parameter in list(model.named_parameters()):
            owner, _, attr = name.rpartition(".")
            reader = SliceReader(slices, name, parameter.dtype)
            setattr(model.get_submodule(owner), attr, CheckpointParameter(parameter.shape, reader))
        for name, _ in list(model.named_buffers()):
            owner, _, attr = name.rpartition(".")
            setattr(model.get_submodule(owner), attr, slices.read_full(name))
        return model

    for path, keys in files.items():
        with safe_open(path, framework="pt") as shard:
            for key in keys:
                for name, target, selection in targets[key]:
                    owner, _, attr = name.rpartition(".")
                    values = (
                        shard.get_tensor(key)
                        if selection is None
                        else shard.get_slice(key)[selection]
                    )
                    if isinstance(target, torch.nn.Parameter):
                        values = torch.nn.Parameter(values)
                    setattr(model.get_submodule(owner), attr, values)
    return model
