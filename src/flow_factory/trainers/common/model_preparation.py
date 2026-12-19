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

"""One-shot preparation of every materialized variant and auxiliary head under one root."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
from torch import nn

from ...acceleration.attention_backend import AttentionBackendAccelerator
from ...hparams.parallelism_args import ParallelismArguments
from ...loading.coordinator import ModelLoadCoordinator
from ...models.model_bundle import (
    AuxiliaryModuleProxy,
    AuxiliaryModuleSpec,
    ModelBundle,
    RoutedComponentProxy,
    auxiliary_member_key,
)
from ...models.parallelism.autocast import install_native_cp_autocast_compat
from ...models.parallelism.context import PreparedContextParallel, context_parallel_mesh
from ...models.parallelism.guards import install_replicated_input_check
from ...models.parallelism.peft import peel_peft_wrapper
from ...models.parallelism.plan import resolve_parallel_plan, sequence_parallel_enabled
from ...models.parallelism.runtime import apply_tensor_parallel
from ...utils.dist import parallel_topology
from ...utils.logger_utils import setup_logger
from ..multirole.backend import resolve_target_materialization, tensor_parallel_size

logger = setup_logger(__name__)


class ModelPreparation:
    """Own destructive transforms and rebinding for one trainer's model root.

    The adapter materializes variants/LoRA and establishes precision first, and
    the trainer may optionally register algorithm-owned auxiliary modules (such
    as a GAN discriminator head). ModelPreparation then applies parallel
    transforms, exposes final parameters for optimizer construction, prepares one
    backend root, validates role ownership, and installs routes. When
    ``parallelism.target_materialization`` resolves to ``sharded``, every bundled
    parameter (including rank-0 synchronized auxiliary heads) moves to meta after
    initial-state synchronization, and the backend fills local shards during
    ``prepare``. Auxiliary heads are never tensor-parallel or context-parallel
    sharded; they remain replicated across TP x CP peers.

    A failed mutation leaves its phase in progress: retrying could transform a
    partially prepared module twice, so the caller must construct a fresh model.
    """

    def __init__(
        self, load_coordinator: ModelLoadCoordinator, parallelism: ParallelismArguments
    ) -> None:
        self.load_coordinator = load_coordinator
        self.adapter = load_coordinator.adapter
        self.accelerator = load_coordinator.accelerator
        self.parallelism = parallelism
        self._phase = "new"
        self._canonical_names: tuple[str, ...] = ()
        self._model_bundle: nn.Module | None = None
        self._inner_bundle: ModelBundle | None = None
        self._context_parallel: PreparedContextParallel | None = None
        self._auxiliary_specs: Dict[str, AuxiliaryModuleSpec] = {}
        self._auxiliary_routes: Dict[str, str] = {}
        self._auxiliary_proxies: Dict[str, AuxiliaryModuleProxy] = {}

    def _require_phase(self, expected: str, operation: str) -> None:
        if self._phase != expected:
            raise RuntimeError(
                f"cannot {operation}: model preparation phase is {self._phase!r}, "
                f"expected {expected!r}; do not prepare or transform a model twice"
            )

    def register_auxiliary_modules(self, specs: Mapping[str, AuxiliaryModuleSpec]) -> None:
        """Register algorithm-owned auxiliary trainable modules before ``parallelize``."""
        self._require_phase("new", "register auxiliary modules")
        if not isinstance(specs, Mapping):
            raise TypeError(
                "expected _build_trainer_auxiliary_modules() to return a Mapping, "
                f"received {type(specs).__name__}: {specs!r}"
            )
        registry = getattr(self.adapter, "component_variant_registry", None)
        if registry is None or not registry.is_frozen or not registry.variant_names:
            raise RuntimeError(
                "registering auxiliary modules requires materialized, frozen variant declarations"
            )
        existing_routes = set(registry.bundle_members())
        declared_roles = set(registry.variant_names)
        registered: Dict[str, AuxiliaryModuleSpec] = {}
        routes: Dict[str, str] = {}
        seen_module_ids: set[int] = set()
        for name, spec in specs.items():
            if not isinstance(spec, AuxiliaryModuleSpec):
                raise TypeError(
                    f"expected AuxiliaryModuleSpec for auxiliary module {name!r}, "
                    f"received {type(spec).__name__}: {spec!r}"
                )
            if spec.role_name not in declared_roles:
                raise ValueError(
                    f"auxiliary module {name!r} targets undeclared role {spec.role_name!r}; "
                    f"declared roles are {sorted(declared_roles)}"
                )
            route = auxiliary_member_key(name)
            if route in existing_routes:
                raise ValueError(
                    f"auxiliary module route {route!r} collides with an existing "
                    f"adapter bundle member"
                )
            if id(spec.module) in seen_module_ids:
                raise ValueError(
                    f"auxiliary module {name!r} shares an nn.Module instance with "
                    "another registered auxiliary module"
                )
            trainable = [p for p in spec.module.parameters() if p.requires_grad]
            if not trainable:
                raise ValueError(
                    f"auxiliary module {name!r} for role {spec.role_name!r} has no "
                    "trainable parameters (requires_grad=True)"
                )
            seen_module_ids.add(id(spec.module))
            registered[name] = spec
            routes[name] = route
        self._auxiliary_specs = registered
        self._auxiliary_routes = routes

    @property
    def auxiliary_specs(self) -> Mapping[str, AuxiliaryModuleSpec]:
        """Return registered auxiliary module specifications keyed by logical name."""
        return dict(self._auxiliary_specs)

    @property
    def auxiliary_proxies(self) -> Mapping[str, AuxiliaryModuleProxy]:
        """Return prepared routed proxies for all registered auxiliary modules."""
        return dict(self._auxiliary_proxies)

    def _auxiliary_bundle_members(self) -> Dict[str, nn.Module]:
        return {
            self._auxiliary_routes[name]: spec.module
            for name, spec in self._auxiliary_specs.items()
        }

    def auxiliary_parameters_for_role(self, role_name: str) -> tuple[nn.Parameter, ...]:
        """Return trainable parameters of every auxiliary module bound to ``role_name``."""
        params: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, spec in self._auxiliary_specs.items():
            if spec.role_name != role_name:
                continue
            route = self._auxiliary_routes[name]
            module = (
                self._inner_bundle.members[route]
                if self._inner_bundle is not None and route in self._inner_bundle.members
                else spec.module
            )
            for parameter in module.parameters():
                if parameter.requires_grad and id(parameter) not in seen:
                    seen.add(id(parameter))
                    params.append(parameter)
        return tuple(params)

    def parallelize(self, attention_backend: AttentionBackendAccelerator | None = None) -> None:
        """Transform all materialized variant routes before optimizer construction."""
        self._require_phase("new", "apply parallel transforms")
        registry = getattr(self.adapter, "component_variant_registry", None)
        if registry is None or not registry.is_frozen or not registry.variant_names:
            raise RuntimeError(
                "parallel transforms require materialized, frozen variant declarations"
            )
        self._phase = "parallelizing"
        aux_sync_modules = tuple(
            spec.module for spec in self._auxiliary_specs.values() if spec.sync_from_rank0
        )
        # Always enter synchronize_auxiliary_modules on every rank (including empty tuples) so
        # cross-rank count-mismatch validation collectives never deadlock; tolerate minimal
        # test-double coordinators only when aux_sync_modules is empty.
        sync_aux = getattr(self.load_coordinator, "synchronize_auxiliary_modules", None)
        if callable(sync_aux):
            sync_aux(aux_sync_modules)
        elif aux_sync_modules:
            raise AttributeError(
                f"{type(self.load_coordinator).__name__} must implement "
                "synchronize_auxiliary_modules when auxiliary modules require rank-0 sync"
            )
        self.load_coordinator.synchronize_initial_state(registry.bundle_members().values())
        all_members = {**registry.bundle_members(), **self._auxiliary_bundle_members()}
        resolve_target_materialization(self.accelerator, type(self.adapter), self.parallelism)
        if self.parallelism.materializes_targets_sharded:
            # The same member names that `prepare` bundles, so sources match prepared names.
            # Auxiliary heads carry non-checkpoint in-memory tensors; detach_parameters_to_meta
            # retains their synchronized values and materializes them cleanly under FSDP2.
            self.load_coordinator.detach_targets(
                ModelBundle(all_members),
                registry._canonical_prepared_parameter_name,
            )
            # Detaching replaces every target parameter; TP=1 would otherwise leave the
            # optimizer built from the pre-detach parameters.
            registry.rebind_parameters(registry.bundle_members())
        self._apply_tensor_parallel()
        self._apply_context_parallel(attention_backend)
        self._phase = "parallelized"

    def _apply_context_parallel(
        self, attention_backend: AttentionBackendAccelerator | None
    ) -> None:
        """Validate denoiser roots, then install each adapter's CP plan once before FSDP."""
        degree = self.parallelism.effective_context_parallel_size
        if degree == 1:
            return
        if parallel_topology(self.accelerator).cp_size != degree:
            raise ValueError("configured context parallelism differs from the preparation mesh")
        from diffusers.models._modeling_parallel import ContextParallelConfig

        capability = self.adapter.context_parallel_capability
        if capability is None:
            raise ValueError("context parallel preparation requires an adapter capability")
        if type(
            attention_backend
        ) is not AttentionBackendAccelerator or attention_backend.params != {
            "backend": capability.attention_backend
        }:
            raise ValueError(
                "context parallel preparation requires the native attention backend owner "
                f"with backend={capability.attention_backend!r} for {capability.transport}"
            )
        registry = self.adapter.component_variant_registry
        routes = registry.bundle_members()
        canonical = set(self.adapter.target_module_map)
        declared = set(self.adapter.context_parallel_component_names)
        if not canonical or not canonical <= declared:
            raise ValueError(
                "context parallel preparation requires declared canonical denoisers; "
                f"allowed {sorted(declared)}, received {sorted(canonical)}"
            )
        transformer_routes = set(canonical)
        for variant in registry.variant_names:
            spec = registry.get_spec(variant)
            if not set(spec.component_routes) <= canonical:
                raise ValueError(
                    f"context parallel variant {variant!r} contains undeclared denoisers"
                )
            transformer_routes.update(spec.component_routes.values())
        if set(routes) != transformer_routes:
            raise ValueError(
                "context parallel preparation requires only declared transformer variant routes; "
                f"expected {sorted(transformer_routes)}, received {tuple(routes)}"
            )
        modules = {}
        seen: set[int] = set()
        for route, wrapped in routes.items():
            module = peel_peft_wrapper(wrapped)
            if id(module) not in seen:
                seen.add(id(module))
                modules[route] = module
        tp_size = tensor_parallel_size(self.accelerator)
        if tp_size > 1 and not capability.tensor_parallel:
            raise ValueError("adapter context-parallel capability does not support TP composition")
        for module in modules.values():
            self.adapter.validate_context_parallel_module(module, degree, tp_size)
            if getattr(module, "_parallel_config", None) is not None:
                raise ValueError(
                    "context parallel hooks must be installed exactly once by ModelPreparation"
                )
        if capability.attention_backend == "native":
            install_native_cp_autocast_compat()
        mesh = context_parallel_mesh(self.accelerator, capability.transport)
        for module in modules.values():
            self.adapter.configure_context_parallel_module(module)
        attention_backend.setup_components(modules, log=self.accelerator.is_main_process)
        boundaries = []
        compose_sp = tp_size > 1 and sequence_parallel_enabled(
            self.adapter, self.parallelism.sequence_parallel
        )
        for module in modules.values():
            ring, ulysses = capability.transport_degrees(degree)
            self.adapter.install_context_parallel_module(
                module, ContextParallelConfig(ring_degree=ring, ulysses_degree=ulysses, mesh=mesh)
            )
            if compose_sp:
                boundaries.extend(self.adapter.compose_context_parallel_sequence_boundaries(module))
        self._context_parallel = PreparedContextParallel(
            capability, degree, tuple(modules.values()), tuple(boundaries)
        )

    def prepare(self, optimizer: torch.optim.Optimizer, *eval_dataloaders: Any) -> tuple[Any, ...]:
        """Prepare one bundle and rebind registry identities through the existing backend."""
        self._require_phase("parallelized", "prepare the backend root")
        registry = self.adapter.component_variant_registry
        expected = {
            id(parameter)
            for variant in registry.variant_names
            for parameter in registry.parameters(variant)
        }
        for spec in self._auxiliary_specs.values():
            for parameter in spec.module.parameters():
                if parameter.requires_grad:
                    expected.add(id(parameter))
        received = [
            id(parameter) for group in optimizer.param_groups for parameter in group["params"]
        ]
        if len(received) != len(set(received)) or set(received) != expected:
            raise ValueError(
                "optimizer must own each materialized variant and auxiliary parameter exactly "
                "once before prepare; "
                f"missing={len(expected - set(received))}, "
                f"unexpected={len(set(received) - expected)}, "
                f"duplicates={len(received) - len(set(received))}"
            )
        self._canonical_names = tuple(self.adapter.target_module_map)
        all_members = {**registry.bundle_members(), **self._auxiliary_bundle_members()}
        model_bundle = ModelBundle(all_members)
        if self._context_parallel is not None:
            model_bundle.context_parallel_contract = self._context_parallel
        self._phase = "preparing"
        prepared = self.load_coordinator.prepare(model_bundle, optimizer, *eval_dataloaders)
        self._model_bundle = prepared[0]
        self._inner_bundle = self.accelerator.unwrap_model(self._model_bundle)
        aux_route_set = set(self._auxiliary_routes.values())
        variant_members = {
            route: module
            for route, module in self._inner_bundle.members.items()
            if route not in aux_route_set
        }
        registry.rebind_parameters(variant_members)
        if getattr(self.accelerator, "is_fsdp2", False):
            registry.bind_parameter_write_preparation(self._prepare_parameter_write)
            # Eagerly initialize FSDP2 param-group mixed-precision dtypes while trainable
            # parameters still carry requires_grad=True so a first forward inside
            # use_ref_parameters() or freeze_role_parameters() never caches _orig_dtype=None.
            get_state = getattr(self._inner_bundle, "_get_fsdp_state", None)
            if callable(get_state):
                get_state()._lazy_init()
        self._phase = "prepared"
        return tuple(prepared)

    def _prepare_parameter_write(self) -> None:
        """Discard FSDP2 gathered views before snapshot installation/restoration.

        The FSDP2 root normally retains unsharded values between forwards. A write
        to its authoritative DTensor shards must invalidate those views, including
        when a policy graph is pending backward across a reference query.
        """
        from torch.distributed.fsdp import FSDPModule

        self.require_ready()
        groups = [
            (name, module, module._get_fsdp_state()._fsdp_param_group)
            for name, module in self._inner_bundle.named_modules()
            if isinstance(module, FSDPModule)
        ]
        # Snapshot scopes surround forwards; a mutation from inside a running
        # FSDP forward/backward is a different, unsupported ownership boundary.
        for name, _, group in groups:
            if group is not None and group._training_state.name != "IDLE":
                raise RuntimeError(
                    f"parameter write requires idle FSDP2 groups; module={name!r}, "
                    f"state={group._training_state}"
                )
        for name, module, group in groups:
            # A prefetched gather can still contain the old values while the
            # module is sharded. reshard() alone does not consume it; the next
            # forward would install that stale result. Inspect only this FSDP2
            # backend field, then settle through public APIs.
            if group is not None and group._all_gather_result is not None:
                module.unshard()
            module.reshard()
            if group is not None and not group.is_sharded:
                raise RuntimeError(f"FSDP2 parameter views remain unsharded for module={name!r}")

    def install_routes(self) -> None:
        """Install canonical proxies after the trainer validates prepared role ownership."""
        self._require_phase("prepared", "install prepared component routes")
        self._phase = "binding"
        registry = self.adapter.component_variant_registry
        for name in self._canonical_names:
            self.adapter.set_component(
                name,
                RoutedComponentProxy(
                    self._model_bundle, name, registry, self._inner_bundle.members
                ),
            )
        self._auxiliary_proxies = {
            name: AuxiliaryModuleProxy(
                self._model_bundle,
                route,
                self._inner_bundle.members[route],
            )
            for name, route in self._auxiliary_routes.items()
        }
        self._phase = "ready"

    def require_ready(self) -> None:
        """Require final parameter identities and routes before snapshots or resume."""
        self._require_phase("ready", "initialize model runtime state")

    def _shard_component(
        self,
        component: torch.nn.Module,
        tp_mesh: Any,
        tp_size: int,
        plan: Mapping[str, Any],
        label: str,
    ) -> None:
        """Apply the resolved plan to one bundled module and install its optional input check."""
        applied = apply_tensor_parallel(component, tp_mesh, plan)
        logger.info(
            "Tensor-parallel plan applied to %s over %d ranks (%d entries)",
            label,
            tp_size,
            len(applied),
        )
        if self.parallelism.verify_replicated_inputs:
            install_replicated_input_check(component, tp_mesh, label)

    def _apply_tensor_parallel(self) -> None:
        """Shard variant routes and compatible frozen members across the TP mesh.

        By this point the weights are loaded, LoRA is injected, component variants
        are materialized and their dtypes aligned. This transform still precedes
        optimizer construction, the ``ModelBundle``, and ``prepare``:

        * the optimizer must be built over the final (DTensor) parameters, or
          Accelerate's ``data_ptr`` remap fails with "a parameter in the
          optimizer couldn't be switched to its sharded version";
        * ``fully_shard`` must see DTensor parameters to compose the 2-D spec
          rather than sharding them a second time;
        * ``rebind_parameters`` runs afterwards and compares global shapes,
          which tensor parallelism leaves unchanged.

        Algorithm-owned auxiliary heads are intentionally excluded from TP
        sharding so they stay replicated across TP x CP peers.

        A runtime ``tp_size`` of 1 skips this transform.
        """
        tp_size = tensor_parallel_size(self.accelerator)
        if tp_size <= 1:
            return
        device_mesh = self.accelerator.torch_device_mesh
        if device_mesh is None:
            raise RuntimeError(
                f"tensor parallelism (tp_size={tp_size}) was configured but the "
                "accelerator built no device mesh to shard across."
            )
        parallelism = self.parallelism
        plan = resolve_parallel_plan(self.adapter, sequence_parallel=parallelism.sequence_parallel)
        # Cover every trainable variant route: full-weight variants own separate
        # modules, while named LoRA adapters may share one physical root. Shard
        # each root once; derive_lora_plan includes every injected adapter's
        # matrices. Leaving a full-weight variant replicated would mix parameter
        # layouts during prepared optimization and gradient clipping.
        registry = self.adapter.component_variant_registry
        routes = registry.bundle_members()
        seen: set[int] = set()
        sharded_architectures: set[type] = set()
        for component_name in self.adapter.trainable_component_names:
            for variant_name in registry.variant_names:
                # `resolve_route` is the authority on where a variant's copy of a
                # component lives; matching route names by prefix would guess.
                module = routes.get(registry.resolve_route(variant_name, component_name))
                if module is None:
                    continue
                # The plan names paths in the architecture's own tree, so a PEFT
                # wrapper has to be peeled first: its children sit under
                # `base_model.model.` and every pattern would match nothing.
                component = peel_peft_wrapper(module)
                if id(component) in seen:
                    continue
                seen.add(id(component))
                sharded_architectures.add(type(component))
                self._shard_component(
                    component, device_mesh["tp"], tp_size, plan, f"{variant_name}/{component_name}"
                )
        if not seen:
            raise RuntimeError(
                "tensor parallelism found no trainable component to shard; expected a route "
                f"for {sorted(self.adapter.trainable_component_names)} among {sorted(routes)}"
            )
        # A frozen member still goes through `fully_shard`; left plain, FSDP2
        # shards it over `dp_shard` alone and every rank holds `tp_size` times
        # its share -- Wan2.2's `transformer_2` when only `transformer` trains.
        # The plan names paths in the trained architecture, so only members of
        # that architecture can take it.
        for route, module in routes.items():
            component = peel_peft_wrapper(module)
            if id(component) in seen:
                continue
            seen.add(id(component))
            if type(component) not in sharded_architectures:
                logger.warning(
                    "Bundled member %r is a %s, not an architecture the tensor-parallel plan "
                    "was written for, so it stays unsharded and FSDP2 shards it over the "
                    "data-parallel dimension only.",
                    route,
                    type(component).__name__,
                )
                continue
            self._shard_component(component, device_mesh["tp"], tp_size, plan, f"frozen/{route}")

        # Refresh variant ownership after TP replaces parameters. Optimizer
        # construction and Accelerate's storage-address remap must see those
        # final identities. Rebinding compares global shapes, which TP preserves.
        registry = self.adapter.component_variant_registry
        registry.rebind_parameters(registry.bundle_members())
