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

# src/flow_factory/models/model_bundle.py
"""Single-root module bundle for distributed training.

`ModelBundle` wraps several trainable / frozen-shardable modules (e.g. one or
more transformers and algorithm-owned auxiliary heads) as ONE ``nn.Module`` so that
``accelerator.prepare`` wraps a single root. This is required by DeepSpeed (one
engine per ``prepare``) and FSDP2 (one root) — they cannot wrap multiple models.
It also lets a frozen member (e.g. Wan2.2's inactive transformer) be FSDP-sharded
for memory while only the ``requires_grad`` subset is trained.

`RoutedComponentProxy` is the transparent proxy installed as an adapter component
after ``prepare``: calling it routes the forward through the (wrapped) bundle
root — which is what drives DDP's gradient reducer / FSDP's param all-gather /
the DeepSpeed engine — while attribute access (``.config``, ``.dtype``,
``.parameters()``, ``cache_context``, ``disable_adapter`` ...) delegates to the
inner module so existing adapter code is unchanged.

`AuxiliaryModuleProxy` provides the same single-root routing for algorithm-owned
auxiliary submodules (such as a GAN discriminator head) registered via
``BaseTrainer._build_trainer_auxiliary_modules``.

``composed_forward`` groups a prediction's component calls under one prepared-root
invocation. The callable uses registered components, whose proxies stay inside
that root while guidance branches are evaluated.
"""

from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping

import torch.nn as nn

from ..loading.expert_shards import local_expert_tensors
from .variants import ComponentVariantRegistry

AUXILIARY_MEMBER_PREFIX = "__aux__"
_AUXILIARY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_composed_bundle: ContextVar[nn.Module | None] = ContextVar("composed_bundle", default=None)


def auxiliary_member_key(name: str) -> str:
    """Return the canonical ``ModelBundle`` member key for an auxiliary module name."""
    if not isinstance(name, str) or not _AUXILIARY_NAME_RE.match(name):
        raise ValueError(
            "expected auxiliary module name matching '[A-Za-z0-9][A-Za-z0-9_-]*' "
            f"(no dots or slashes), received {name!r}"
        )
    return f"{AUXILIARY_MEMBER_PREFIX}{name}"


def is_auxiliary_member_key(key: str) -> bool:
    """Return whether ``key`` names an algorithm-owned auxiliary member inside ``ModelBundle``."""
    return isinstance(key, str) and key.startswith(AUXILIARY_MEMBER_PREFIX)


@dataclass(frozen=True)
class AuxiliaryModuleSpec:
    """Declare one algorithm-owned trainable submodule bundled under the single root.

    Args:
        module: Trainable ``nn.Module`` (e.g. a feature discriminator head).
        role_name: Optimization role whose optimizer group owns this module's
            trainable parameters.
        sync_from_rank0: Whether to broadcast rank 0's initial parameters and
            buffers to all ranks before distributed wrapping.
    """

    module: nn.Module
    role_name: str
    sync_from_rank0: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.module, nn.Module):
            raise TypeError(
                "expected AuxiliaryModuleSpec.module to be torch.nn.Module, received "
                f"{type(self.module).__name__}: {self.module!r}"
            )
        if not isinstance(self.role_name, str) or not self.role_name.strip():
            raise ValueError(
                "expected AuxiliaryModuleSpec.role_name to be a non-empty string, "
                f"received {self.role_name!r}"
            )
        if type(self.sync_from_rank0) is not bool:
            raise TypeError(
                "expected AuxiliaryModuleSpec.sync_from_rank0 to be bool, received "
                f"{type(self.sync_from_rank0).__name__}: {self.sync_from_rank0!r}"
            )


def composed_forward(
    bundle: nn.Module, forward: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> Any:
    """Enter a prepared root once for a prediction with several component calls.

    Component proxies belonging to this root call their registered members inside
    its forward. Context restoration also covers exceptions and nested roots.
    """
    token = _composed_bundle.set(bundle)
    try:
        return bundle(forward, *args, **kwargs)
    finally:
        _composed_bundle.reset(token)


class ModelBundle(nn.Module):
    """Bundle of named submodules dispatched through a single ``forward``.

    The single ``nn.Module`` passed to ``accelerator.prepare`` so the whole
    distributed wrapper (DDP / FSDP / DeepSpeed) has exactly one root. Members
    may be trainable or frozen-but-sharded; only the ``requires_grad`` subset is
    optimized (the trainer builds optimizer groups from the variant registry's
    and auxiliary modules' parameters).

    Args:
        members: Mapping from component name (e.g. ``"transformer"``,
            ``"transformer_2"``, ``"__aux__discriminator"``) to its ``nn.Module``.
            Must be non-empty.
    """

    def __init__(self, members: Dict[str, nn.Module]):
        super().__init__()
        if not members:
            raise ValueError(
                "ModelBundle requires at least one member module, got an empty mapping."
            )
        for name, module in members.items():
            if not isinstance(module, nn.Module):
                raise TypeError(
                    f"ModelBundle member '{name}' must be an nn.Module, "
                    f"got {type(module).__name__}."
                )
        self.members = nn.ModuleDict(members)
        # DDP synchronizes buffers both during initialization and before each forward.
        if local_experts := set(local_expert_tensors(self)):
            self._ddp_params_and_buffers_to_ignore = local_experts
            self.has_trainable_experts = any(
                name in local_experts for name, _ in self.named_parameters()
            )

    def primary_members(self) -> Dict[str, nn.Module]:
        """Return non-auxiliary backbone component members keyed by logical member name."""
        return {
            name: module
            for name, module in self.members.items()
            if not is_auxiliary_member_key(name)
        }

    def auxiliary_members(self) -> Dict[str, nn.Module]:
        """Return algorithm-owned auxiliary members keyed by bundle member key."""
        return {
            name: module for name, module in self.members.items() if is_auxiliary_member_key(name)
        }

    @property
    def _no_split_modules(self):
        """Aggregate member block metadata for Accelerate's FSDP wrap policy.

        accelerate's ``set_auto_wrap_policy`` reads ``getattr(root, "_no_split_modules")``
        off the single root passed to ``prepare`` (this bundle). Without this the
        list is empty, ``transformer_layer_cls`` becomes an empty set, and the whole
        bundle is wrapped as ONE FSDP unit -> one monolithic flat param (the full
        unsharded model materialized on every rank) -> OOM at init for large models
        (e.g. Wan2.2 A14B: ~53GB flat param). We surface the block-class *names* that
        underlying model classes already declare. Older models use
        ``_no_split_modules`` (for example ``WanTransformerBlock``), while newer
        Diffusers models may expose only ``_repeated_blocks`` (for example
        ``LTX2VideoTransformerBlock``). Accelerate then resolves each name to its
        class over this root's submodule tree and wraps per block. Returns ``None``
        when no member declares either form of metadata.
        """
        names: list[str] = []
        # Walk members' submodule tree (NOT self, to avoid recursing on this property);
        # preserve the legacy no-split declaration when present and otherwise use
        # Diffusers' repeated-block declaration.
        for module in self.members.modules():
            nsm = getattr(module, "_no_split_modules", None)
            if not nsm:
                nsm = getattr(module, "_repeated_blocks", None)
            if nsm:
                names.extend(nsm)
        deduped = list(dict.fromkeys(names))
        return deduped or None

    def forward(self, component_name: str | Callable, /, *args, **kwargs):
        """Run a named component or one composed prediction.

        ``component_name`` is positional-only so it never collides with a
        member's own keyword arguments.

        Args:
            component_name: Member name or a composed prediction callable.
            *args: Positional args forwarded to the member.
            **kwargs: Keyword args forwarded to the member.

        Returns:
            The member's forward output.

        Raises:
            KeyError: If ``component_name`` is not a member of this bundle.
        """
        if callable(component_name):
            return component_name(*args, **kwargs)
        if component_name not in self.members:
            raise KeyError(
                f"ModelBundle has no member '{component_name}'. "
                f"Available members: {list(self.members.keys())}."
            )
        return self.members[component_name](*args, **kwargs)


class RoutedComponentProxy:
    """Callable proxy that routes a component's forward through a `ModelBundle`.

    Installed as an adapter component runtime override after ``prepare``. Calling it
    invokes the prepared bundle root (driving grad-sync / param-gather), while every
    attribute access falls through to the inner module, so adapter code that does
    ``self.transformer(...)`` / ``self.transformer.config`` keeps working unchanged.

    Not an ``nn.Module`` on purpose: it must not register the inner module as a
    submodule (that would double-count parameters under the bundle root). Use
    ``BaseAdapter._unwrap`` to recover the inner module.

    Args:
        bundle: Prepared single-root model bundle.
        canonical_name: Canonical adapter component name.
        variant_registry: Registry resolving active role routes. A legacy static inner
            module remains accepted for existing direct proxy construction.
        inner_members: Unwrapped bundle members keyed by route name.
    """

    def __init__(
        self,
        bundle: nn.Module,
        canonical_name: str,
        variant_registry: ComponentVariantRegistry | nn.Module,
        inner_members: Mapping[str, nn.Module] | None = None,
    ) -> None:
        # Bypass __setattr__/__getattr__ for the proxy's own fields.
        object.__setattr__(self, "_bundle", bundle)
        object.__setattr__(self, "_canonical_name", canonical_name)
        if isinstance(variant_registry, ComponentVariantRegistry):
            if inner_members is None:
                raise TypeError(
                    "expected inner_members mapping for role-aware RoutedComponentProxy "
                    f"component {canonical_name!r}, received None"
                )
            object.__setattr__(self, "_variant_registry", variant_registry)
            object.__setattr__(self, "_inner_members", dict(inner_members))
            return
        if not isinstance(variant_registry, nn.Module):
            raise TypeError(
                "expected ComponentVariantRegistry or legacy torch.nn.Module inner component for "
                f"RoutedComponentProxy component {canonical_name!r}, received "
                f"{type(variant_registry).__name__}: {variant_registry!r}"
            )
        if inner_members is not None:
            raise TypeError(
                "expected inner_members=None with legacy RoutedComponentProxy inner module "
                f"for component {canonical_name!r}, received {inner_members!r}"
            )
        object.__setattr__(self, "_variant_registry", None)
        object.__setattr__(self, "_inner_members", {canonical_name: variant_registry})

    def _active_route(self) -> str:
        """Resolve the active role's bundle route for this canonical component."""
        registry = object.__getattribute__(self, "_variant_registry")
        canonical_name = object.__getattribute__(self, "_canonical_name")
        if registry is None:
            return canonical_name
        active_variant = registry.active_variant
        variant_spec = registry.get_spec(active_variant)
        if canonical_name not in variant_spec.component_routes:
            return canonical_name
        return registry.resolve_route(active_variant, canonical_name)

    @property
    def inner(self) -> nn.Module:
        """Return the active role's unwrapped inner module."""
        route = self._active_route()
        inner_members = object.__getattribute__(self, "_inner_members")
        if route not in inner_members:
            raise KeyError(
                f"RoutedComponentProxy route {route!r} for canonical component "
                f"{object.__getattribute__(self, '_canonical_name')!r} is missing from "
                f"inner bundle members {tuple(inner_members)!r}"
            )
        return inner_members[route]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        bundle = object.__getattribute__(self, "_bundle")
        if _composed_bundle.get() is bundle:
            return self.inner(*args, **kwargs)
        return bundle(self._active_route(), *args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        # __getattr__ only fires when normal lookup misses, so the proxy's own
        # fields never reach here.
        return getattr(self.inner, attr)

    def __repr__(self) -> str:
        canonical_name = object.__getattribute__(self, "_canonical_name")
        return (
            f"RoutedComponentProxy(canonical_name={canonical_name!r}, "
            f"route={self._active_route()!r}, inner={type(self.inner).__name__})"
        )


class AuxiliaryModuleProxy:
    """Callable proxy that routes an algorithm-owned auxiliary submodule through `ModelBundle`.

    Not an ``nn.Module`` so trainers can store it on ``self`` without re-registering
    parameters outside the single prepared bundle root.
    """

    def __init__(self, bundle: nn.Module, route_name: str, inner: nn.Module) -> None:
        if not isinstance(inner, nn.Module):
            raise TypeError(
                f"expected torch.nn.Module for AuxiliaryModuleProxy({route_name!r}), "
                f"received {type(inner).__name__}"
            )
        object.__setattr__(self, "_bundle", bundle)
        object.__setattr__(self, "_route_name", route_name)
        object.__setattr__(self, "_inner", inner)

    @property
    def inner(self) -> nn.Module:
        """Return the prepared, unwrapped auxiliary submodule."""
        return object.__getattribute__(self, "_inner")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        bundle = object.__getattribute__(self, "_bundle")
        if _composed_bundle.get() is bundle:
            return self.inner(*args, **kwargs)
        return bundle(object.__getattribute__(self, "_route_name"), *args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self.inner, attr)

    def __repr__(self) -> str:
        route_name = object.__getattribute__(self, "_route_name")
        return f"AuxiliaryModuleProxy(route={route_name!r}, inner={type(self.inner).__name__})"
