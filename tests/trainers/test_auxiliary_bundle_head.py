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

"""Unit contracts for ModelBundle auxiliary heads, optimizer ownership, and GAN losses."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils import DistributedType

from flow_factory.hparams import (
    AdamWOptimizerArguments,
    MultiOptimizerArguments,
    MuonOptimizerArguments,
)
from flow_factory.hparams.parallelism_args import ParallelismArguments
from flow_factory.models.backbone_features import CapturedTokens
from flow_factory.models.model_bundle import (
    AuxiliaryModuleProxy,
    AuxiliaryModuleSpec,
    ModelBundle,
    auxiliary_member_key,
    composed_forward,
)
from flow_factory.models.variants import ComponentVariantRegistry, ComponentVariantSpec
from flow_factory.optimizer import CompositeOptimizer
from flow_factory.trainers.abc import BaseTrainer
from flow_factory.trainers.common.model_preparation import ModelPreparation
from flow_factory.trainers.distillation.gan_head import (
    FeatureDiscriminatorHead,
    adversarial_discriminator_loss,
    adversarial_generator_loss,
)
from flow_factory.trainers.role_optimization import RolePhase, RoleUpdatePlan


class _TinyBackbone(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _StubMultiRoleAdapter:
    trainable_component_names = ("transformer",)

    def __init__(self, dim: int = 8):
        self.model_args = SimpleNamespace(finetune_type="full", resume_path=None, resume_type=None)
        self.transformer = _TinyBackbone(dim)
        self._components = {"transformer": self.transformer}
        self.component_variant_registry = ComponentVariantRegistry(self)
        self.target_module_map = {"transformer": "all"}

    def get_component(self, name: str):
        return self._components[name]

    def set_component(self, name: str, value) -> None:
        self._components[name] = value
        setattr(self, name, value)

    def declare_component_variants(self, roles):
        base_variant = roles[0]
        for variant_name in roles:
            route = (
                "transformer" if variant_name == base_variant else f"{variant_name}__transformer"
            )
            self.component_variant_registry.declare(
                ComponentVariantSpec(
                    name=variant_name,
                    storage_mode="full",
                    component_routes={"transformer": route},
                )
            )
        self.component_variant_registry.materialize(roles)
        self.target_module_map = {"transformer": "all"}


class _IdentityLoadCoordinator:
    def __init__(self, adapter, accelerator):
        self.adapter = adapter
        self.accelerator = accelerator

    def synchronize_initial_state(self, modules):
        return None

    def synchronize_auxiliary_modules(self, modules):
        return None

    def detach_targets(self, bundle, canonical_name):
        return None

    def prepare(self, *objects):
        return objects


def _make_cpu_accelerator():
    return SimpleNamespace(
        device=torch.device("cpu"),
        num_processes=1,
        distributed_type=DistributedType.NO,
        is_fsdp2=False,
        is_main_process=True,
        torch_device_mesh=None,
        parallelism_config=None,
        sync_gradients=True,
        state=SimpleNamespace(fsdp_plugin=None, deepspeed_plugin=None),
        accumulate=lambda _m: nullcontext(),
        unwrap_model=lambda m: m,
        backward=lambda loss: loss.backward(),
        clip_grad_norm_=lambda params, max_norm: torch.nn.utils.clip_grad_norm_(
            list(params), max_norm
        ),
        _models=[],
        _optimizers=[],
    )


def _wire_trainer(
    *,
    backbone_roles: tuple[str, ...],
    trainable_roles: tuple[str, ...],
    optimizer_configs: list,
    aux_specs: dict[str, AuxiliaryModuleSpec],
):
    adapter = _StubMultiRoleAdapter(dim=8)
    accelerator = _make_cpu_accelerator()
    load_coordinator = _IdentityLoadCoordinator(adapter, accelerator)
    model_preparation = ModelPreparation(load_coordinator, ParallelismArguments())

    trainer = object.__new__(BaseTrainer)
    trainer.adapter = adapter
    trainer.accelerator = accelerator
    trainer.load_coordinator = load_coordinator
    trainer.model_preparation = model_preparation
    trainer.training_args = SimpleNamespace(
        trainer_type="stub_gan",
        required_backbone_roles=backbone_roles,
        required_trainable_roles=trainable_roles,
        role_update_plan=lambda freqs: RoleUpdatePlan(
            tuple(RolePhase(r, freqs[r]) for r in trainable_roles)
        ),
    )
    trainer.config = SimpleNamespace(
        optimizer_args=MultiOptimizerArguments(optimizer_configs=optimizer_configs),
        parallelism_args=ParallelismArguments(),
    )
    trainer._build_trainer_auxiliary_modules = lambda: aux_specs

    trainer._declare_model_variants()
    trainer._init_auxiliary_modules()
    model_preparation.parallelize()
    trainer.optimizer = trainer._init_optimizer()
    trainer._unprepared_optimizer_group_roles = tuple(
        group["role_name"] for group in trainer.optimizer.param_groups
    )
    prepared = model_preparation.prepare(trainer.optimizer)
    trainer.model_bundle = prepared[0]
    trainer.optimizer = prepared[1]
    accelerator._models = [trainer.model_bundle]
    accelerator._optimizers = [trainer.optimizer]
    BaseTrainer._init_prepared_role_optimization(trainer)
    model_preparation.install_routes()
    return trainer


def test_auxiliary_spec_and_member_key_validation():
    assert auxiliary_member_key("discriminator") == "__aux__discriminator"
    with pytest.raises(ValueError, match="auxiliary module name"):
        auxiliary_member_key("bad/name")
    with pytest.raises(ValueError, match="auxiliary module name"):
        auxiliary_member_key("bad.name")
    with pytest.raises(TypeError, match="torch.nn.Module"):
        AuxiliaryModuleSpec(module="not_a_module", role_name="fake")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty string"):
        AuxiliaryModuleSpec(module=nn.Linear(2, 1), role_name="  ")
    with pytest.raises(TypeError, match="bool"):
        AuxiliaryModuleSpec(module=nn.Linear(2, 1), role_name="fake", sync_from_rank0=1)  # type: ignore[arg-type]


def test_feature_discriminator_head_masking_multi_tap_bf16_and_gan_losses():
    head = FeatureDiscriminatorHead(in_dim=4, hidden_dim=16, num_layers=2)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    base = torch.tensor(
        [
            [[1.0, 2.0, -1.0, 0.5], [3.0, 0.0, 1.0, -0.5], [999.0, -999.0, 500.0, -500.0]],
            [[-1.0, 1.0, 2.0, 0.0], [-777.0, 888.0, -666.0, 555.0], [100.0, 200.0, 300.0, 400.0]],
        ]
    )
    perturbed = base.clone()
    perturbed[~mask] *= -10.0

    x1 = base.clone().requires_grad_(True)
    x2 = perturbed.clone().requires_grad_(True)
    y1 = head(CapturedTokens(x1, valid_mask=mask))
    y2 = head(CapturedTokens(x2, valid_mask=mask))
    assert y1.shape == (2, 1) and y1.dtype == torch.float32
    torch.testing.assert_close(y1, y2, atol=0, rtol=0)
    (g1,) = torch.autograd.grad(y1.sum(), x1)
    (g2,) = torch.autograd.grad(y2.sum(), x2)
    torch.testing.assert_close(g1, g2, atol=0, rtol=0)
    assert torch.count_nonzero(g1[~mask]) == 0
    assert torch.count_nonzero(g1[mask]) > 0

    # Multi-tap aggregation matches explicit averages.
    s1 = CapturedTokens(base, valid_mask=mask)
    s2 = CapturedTokens(base * 2.0, valid_mask=mask)
    torch.testing.assert_close(head([s1, s2]), 0.5 * (head(s1) + head(s2)))
    feat_head = FeatureDiscriminatorHead(
        in_dim=4, hidden_dim=16, num_layers=2, multi_tap_aggregation="mean_features"
    )
    torch.testing.assert_close(
        feat_head({"a": s1, "b": s2}),
        feat_head(CapturedTokens(1.5 * base, valid_mask=mask)),
    )

    # Parameter-dtype safety (simulates FSDP2/ZeRO-2 bf16 params with fp32 input features).
    bf16_head = FeatureDiscriminatorHead(in_dim=4, hidden_dim=8, num_layers=2).to(torch.bfloat16)
    bf16_logits = bf16_head(CapturedTokens(base))
    assert bf16_logits.dtype == torch.float32
    assert torch.isfinite(bf16_logits).all()

    # Exact softplus GAN loss values and gradients.
    real_logits = torch.tensor([[1.5], [-0.5]], requires_grad=True)
    fake_logits = torch.tensor([[-0.25], [0.75]], requires_grad=True)
    d_loss = adversarial_discriminator_loss(real_logits, fake_logits)
    g_loss = adversarial_generator_loss(fake_logits)
    torch.testing.assert_close(
        d_loss, 0.5 * (F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean())
    )
    torch.testing.assert_close(g_loss, F.softplus(-fake_logits).mean())
    g_real, g_fake = torch.autograd.grad(d_loss, (real_logits, fake_logits))
    assert torch.all(g_real < 0) and torch.all(g_fake > 0)

    # Fail-fast validations.
    with pytest.raises(ValueError, match="channel dim"):
        head(CapturedTokens(torch.zeros(2, 3, 5)))
    with pytest.raises(ValueError, match="at least one valid token"):
        head(CapturedTokens(torch.zeros(1, 2, 4), valid_mask=torch.zeros(1, 2, dtype=torch.bool)))
    with pytest.raises(ValueError, match="shape"):
        adversarial_discriminator_loss(torch.zeros(2, 1), torch.zeros(3, 1))


def test_auxiliary_head_attached_to_existing_role_and_gradient_isolation():
    disc = FeatureDiscriminatorHead(in_dim=8, hidden_dim=16, num_layers=2)
    trainer = _wire_trainer(
        backbone_roles=("generator", "fake"),
        trainable_roles=("generator", "fake"),
        optimizer_configs=[
            AdamWOptimizerArguments(name="generator", learning_rate=1e-2),
            AdamWOptimizerArguments(name="fake", learning_rate=1e-2),
        ],
        aux_specs={"discriminator": AuxiliaryModuleSpec(module=disc, role_name="fake")},
    )

    assert isinstance(trainer.model_bundle, ModelBundle)
    assert "__aux__discriminator" in trainer.model_bundle.members
    proxy = trainer.get_auxiliary_module("discriminator")
    assert isinstance(proxy, AuxiliaryModuleProxy)
    assert proxy.inner is disc

    # Role ownership: disc params belong exclusively to "fake", never to "generator".
    disc_param_ids = {id(p) for p in disc.parameters()}
    gen_param_ids = {id(p) for p in trainer.optimization_roles["generator"].parameters}
    fake_param_ids = {id(p) for p in trainer.optimization_roles["fake"].parameters}
    assert disc_param_ids.isdisjoint(gen_param_ids)
    assert disc_param_ids <= fake_param_ids

    # Export purity: adapter only knows canonical trainable components, never __aux__*.
    assert trainer.adapter.trainable_component_names == ("transformer",)
    assert "__aux__discriminator" not in trainer.adapter.component_variant_registry.bundle_members()

    x = torch.randn(2, 4, 8)
    gen_before = [p.detach().clone() for p in trainer.optimization_roles["generator"].parameters]
    disc_before = [p.detach().clone() for p in disc.parameters()]

    # Phase 1: update "fake" (backbone + discriminator head) via composed_forward.
    with trainer.role_optimization.phase("fake"):
        with trainer.role_optimization.microbatch():
            with trainer.adapter.component_variant_registry.use("fake"):
                logits = composed_forward(
                    trainer.model_bundle,
                    lambda: proxy(CapturedTokens(trainer.adapter.transformer(x))),
                )
                loss = adversarial_discriminator_loss(logits, logits.detach() - 1.0)
            trainer.role_optimization.backward(loss)
            assert trainer.role_optimization.finish_microbatch() is True

    # Discriminator updated; generator untouched.
    assert any(not torch.equal(a, b) for a, b in zip(disc_before, disc.parameters()))
    for before, after in zip(gen_before, trainer.optimization_roles["generator"].parameters):
        torch.testing.assert_close(before, after, atol=0, rtol=0)

    # Phase 2: update "generator" using frozen discriminator logits (no grad on disc params).
    disc_mid = [p.detach().clone() for p in disc.parameters()]
    with trainer.role_optimization.phase("generator"):
        with trainer.role_optimization.microbatch():
            with trainer.adapter.component_variant_registry.use("generator"):
                # Freeze discriminator params during generator step (as SwD/GAN does).
                for p in disc.parameters():
                    p.requires_grad_(False)
                try:
                    h = trainer.adapter.transformer(x)
                    fake_logits = proxy(CapturedTokens(h))
                    g_loss = adversarial_generator_loss(fake_logits)
                finally:
                    for p in disc.parameters():
                        p.requires_grad_(True)
            trainer.role_optimization.backward(g_loss)
            assert trainer.role_optimization.finish_microbatch() is True

    assert any(
        not torch.equal(a, b)
        for a, b in zip(gen_before, trainer.optimization_roles["generator"].parameters)
    )
    for before, after in zip(disc_mid, disc.parameters()):
        torch.testing.assert_close(before, after, atol=0, rtol=0)


def test_auxiliary_module_rejects_undeclared_role_and_validates_multirole_metadata():
    disc = FeatureDiscriminatorHead(in_dim=8, hidden_dim=16, num_layers=2)
    with pytest.raises(ValueError, match="targets undeclared role"):
        _wire_trainer(
            backbone_roles=("generator",),
            trainable_roles=("generator",),
            optimizer_configs=[AdamWOptimizerArguments(name="generator", learning_rate=1e-2)],
            aux_specs={"discriminator": AuxiliaryModuleSpec(module=disc, role_name="ghost")},
        )

    trainer = _wire_trainer(
        backbone_roles=("generator", "fake"),
        trainable_roles=("generator", "fake"),
        optimizer_configs=[
            AdamWOptimizerArguments(name="generator", learning_rate=1e-2),
            AdamWOptimizerArguments(name="fake", learning_rate=1e-2),
        ],
        aux_specs={"discriminator": AuxiliaryModuleSpec(module=disc, role_name="fake")},
    )
    metadata = trainer._multirole_metadata()
    assert metadata["auxiliary_modules"] == {"discriminator": "fake"}
    trainer._validate_multirole_metadata(metadata)
    with pytest.raises(ValueError, match="auxiliary_modules mismatch"):
        trainer._validate_multirole_metadata({**metadata, "auxiliary_modules": {"other": "fake"}})


def test_feature_discriminator_head_cp_gradient_scaling():
    torch.manual_seed(7)
    head_ref = FeatureDiscriminatorHead(in_dim=8, hidden_dim=12, num_layers=3)
    head_cp = FeatureDiscriminatorHead(in_dim=8, hidden_dim=12, num_layers=3)
    head_cp.load_state_dict(head_ref.state_dict())

    x_base = torch.randn(2, 6, 8)
    x_ref = x_base.clone().requires_grad_(True)
    x_cp = x_base.clone().requires_grad_(True)

    y_ref = head_ref(CapturedTokens(x_ref), cp_size=1)
    y_cp = head_cp(CapturedTokens(x_cp), cp_size=4)
    torch.testing.assert_close(y_cp, y_ref, atol=0, rtol=0)

    y_ref.sum().backward()
    y_cp.sum().backward()
    # Upstream input gradient into the CP-sharded backbone is 1.0x unchanged.
    torch.testing.assert_close(x_cp.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    # Replicated head parameter gradients are scaled by exactly 1 / cp_size.
    for (name, p_ref), (_, p_cp) in zip(head_ref.named_parameters(), head_cp.named_parameters()):
        torch.testing.assert_close(
            p_cp.grad, p_ref.grad / 4.0, atol=1e-6, rtol=1e-6, msg=f"mismatch on {name}"
        )

    with pytest.raises(ValueError, match="cp_size"):
        head_cp(CapturedTokens(x_base), cp_size=0)


def test_freeze_role_parameters_covers_zero2_live_backbone_and_aux_views():
    from flow_factory.trainers.distillation.gan_head import freeze_role_parameters

    disc = FeatureDiscriminatorHead(in_dim=8, hidden_dim=12, num_layers=2)
    trainer = _wire_trainer(
        backbone_roles=("generator", "fake"),
        trainable_roles=("generator", "fake"),
        optimizer_configs=[
            AdamWOptimizerArguments(name="generator", learning_rate=1e-2),
            AdamWOptimizerArguments(name="fake", learning_rate=1e-2),
        ],
        aux_specs={"discriminator": AuxiliaryModuleSpec(module=disc, role_name="fake")},
    )
    # Simulate DeepSpeed ZeRO-1/2 where optimization_roles["fake"].parameters holds separate
    # FP32 master tensors distinct from the live module parameters in component_variant_registry.
    fp32_master = nn.Parameter(torch.randn(8, 8))
    trainer.optimization_roles["fake"] = SimpleNamespace(
        config=trainer.optimization_roles["fake"].config,
        parameters=(fp32_master,),
        optimizer_group_ids=trainer.optimization_roles["fake"].optimizer_group_ids,
    )
    live_fake_params = [
        rec.parameter
        for rec in trainer.adapter.component_variant_registry.parameter_records("fake")
    ]
    assert live_fake_params and all(p.requires_grad for p in live_fake_params)
    assert fp32_master.requires_grad
    assert all(p.requires_grad for p in disc.parameters())

    with freeze_role_parameters(trainer, "fake"):
        assert not fp32_master.requires_grad
        assert all(not p.requires_grad for p in live_fake_params)
        assert all(not p.requires_grad for p in disc.parameters())

    assert fp32_master.requires_grad
    assert all(p.requires_grad for p in live_fake_params)
    assert all(p.requires_grad for p in disc.parameters())


def test_runtime_identity_tracks_auxiliary_parameters_and_detects_width_drift():
    from flow_factory.trainers.common.runtime_identity import _optimizer_schema, _parameter_schema

    disc_small = FeatureDiscriminatorHead(in_dim=8, hidden_dim=12, num_layers=2)
    trainer_small = _wire_trainer(
        backbone_roles=("generator", "fake"),
        trainable_roles=("generator", "fake"),
        optimizer_configs=[
            AdamWOptimizerArguments(name="generator", learning_rate=1e-2),
            AdamWOptimizerArguments(name="fake", learning_rate=1e-2),
        ],
        aux_specs={"discriminator": AuxiliaryModuleSpec(module=disc_small, role_name="fake")},
    )
    schema_s, pkeys_s = _parameter_schema(trainer_small)
    opt_s = _optimizer_schema(trainer_small, pkeys_s)
    aux_keys_s = [entry["key"] for entry in schema_s if "/__aux__/discriminator/" in entry["key"]]
    assert len(aux_keys_s) == len(list(disc_small.parameters()))
    assert any("/__aux__/discriminator/" in k for g in opt_s["groups"] for k in g["parameters"])

    disc_wide = FeatureDiscriminatorHead(in_dim=8, hidden_dim=24, num_layers=2)
    trainer_wide = _wire_trainer(
        backbone_roles=("generator", "fake"),
        trainable_roles=("generator", "fake"),
        optimizer_configs=[
            AdamWOptimizerArguments(name="generator", learning_rate=1e-2),
            AdamWOptimizerArguments(name="fake", learning_rate=1e-2),
        ],
        aux_specs={"discriminator": AuxiliaryModuleSpec(module=disc_wide, role_name="fake")},
    )
    schema_w, _ = _parameter_schema(trainer_wide)
    assert schema_s != schema_w


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="PyTorch build lacks torch.optim.Muon")
def test_muon_role_routes_auxiliary_head_to_adamw_fallback():
    disc = FeatureDiscriminatorHead(in_dim=8, hidden_dim=16, num_layers=2)
    trainer = _wire_trainer(
        backbone_roles=("base",),
        trainable_roles=("base",),
        optimizer_configs=[MuonOptimizerArguments(name="base", learning_rate=1e-2)],
        aux_specs={"discriminator": AuxiliaryModuleSpec(module=disc, role_name="base")},
    )
    assert isinstance(trainer.optimizer, CompositeOptimizer)
    muon_child, adamw_child = trainer.optimizer.optimizers
    assert isinstance(muon_child, torch.optim.Muon)
    assert isinstance(adamw_child, torch.optim.AdamW)

    muon_ids = {id(p) for g in muon_child.param_groups for p in g["params"]}
    adamw_ids = {id(p) for g in adamw_child.param_groups for p in g["params"]}
    disc_ids = {id(p) for p in disc.parameters()}
    assert disc_ids.isdisjoint(muon_ids)
    assert disc_ids <= adamw_ids
    assert id(trainer.adapter.transformer.inner.linear.weight) in muon_ids


def test_real_model_bundle_member_partition_empty_aux_sync_and_load_checkpoint_aux_restore(
    tmp_path,
):
    """Verify real ModelBundle primary/aux partitioning, empty-rank aux sync, and load_checkpoint."""
    from flow_factory.models.model_bundle import (
        ModelBundle,
        auxiliary_member_key,
        is_auxiliary_member_key,
    )

    tx = nn.Linear(4, 4)
    disc = FeatureDiscriminatorHead(in_dim=4, hidden_dim=8, num_layers=1)
    aux_key = auxiliary_member_key("discriminator")
    assert is_auxiliary_member_key(aux_key)
    assert not is_auxiliary_member_key("transformer")

    bundle = ModelBundle({"transformer": tx, aux_key: disc})
    assert list(bundle.primary_members().keys()) == ["transformer"]
    assert list(bundle.auxiliary_members().keys()) == [aux_key]

    # Empty-aux rank still enters synchronize_auxiliary_modules so collectives stay symmetric.
    seen_aux_sync: list[tuple[nn.Module, ...]] = []
    trainer_no_aux = _wire_trainer(
        backbone_roles=("base",),
        trainable_roles=("base",),
        optimizer_configs=[AdamWOptimizerArguments(name="base", learning_rate=1e-2)],
        aux_specs={},
    )
    assert trainer_no_aux.model_preparation is not None
    orig_sync = trainer_no_aux.model_preparation.load_coordinator.synchronize_auxiliary_modules
    trainer_no_aux.model_preparation.load_coordinator.synchronize_auxiliary_modules = lambda mods: (
        seen_aux_sync.append(tuple(mods)),
        orig_sync(mods),
    )
    trainer_no_aux.model_preparation._phase = "new"
    trainer_no_aux.model_preparation.parallelize()
    assert seen_aux_sync == [()]

    # BaseTrainer.load_checkpoint restores persisted auxiliary/<name>.pt symmetrically.
    trainer_aux = _wire_trainer(
        backbone_roles=("generator", "fake"),
        trainable_roles=("generator", "fake"),
        optimizer_configs=[
            AdamWOptimizerArguments(name="generator", learning_rate=1e-2),
            AdamWOptimizerArguments(name="fake", learning_rate=1e-2),
        ],
        aux_specs={"discriminator": AuxiliaryModuleSpec(module=disc, role_name="fake")},
    )
    with torch.no_grad():
        for p in disc.parameters():
            p.fill_(2.5)
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    trainer_aux.step = 1
    trainer_aux.log_args = SimpleNamespace(save_model_only=True)
    trainer_aux.accelerator.get_state_dict = lambda m: m.state_dict()
    trainer_aux.accelerator.wait_for_everyone = lambda: None
    trainer_aux.adapter.save_checkpoint = lambda **_kw: None
    trainer_aux.adapter.load_checkpoint = lambda **_kw: None
    trainer_aux.save_checkpoint(str(ckpt_dir))
    assert (ckpt_dir / "auxiliary" / "discriminator.pt").is_file()
    with torch.no_grad():
        for p in disc.parameters():
            p.zero_()
    trainer_aux.load_checkpoint(str(ckpt_dir), resume_type="lora")
    for p in disc.parameters():
        torch.testing.assert_close(p, torch.full_like(p, 2.5))
