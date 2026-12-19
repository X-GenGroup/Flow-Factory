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

"""Unit and autograd contracts for shared backbone tapping and patch MMD."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from flow_factory.hparams import BackboneTapConfig, FlowRDMTrainingArguments
from flow_factory.models.backbone_features import (
    BackboneFeatureSurface,
    BlockStackSpec,
    CapturedTokens,
    StreamSpec,
    resolve_backbone_taps,
    select_output_tensor,
)
from flow_factory.samples import BaseSample, ComponentTimes, LatentState, StackedSampleBatch
from flow_factory.trainers.common.backbone_taps import (
    BackboneTapCapture,
    capture_backbone_features,
)
from flow_factory.trainers.distillation.feature_matching import (
    multi_tap_patch_mmd_loss,
    patch_mmd_loss,
)


class _AffineBlock(nn.Module):
    def __init__(self, dim: int, scale: float):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(dim) * scale)
        self.gradient_checkpointing = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing:
            return torch.utils.checkpoint.checkpoint(self.proj, x, use_reentrant=False)
        return self.proj(x)


class _RoleAwareStubAdapter:
    trajectory_component_order = ("latent",)
    offline_training_forward_overrides = {"guidance_scale": 1.0}
    target_components = ("transformer",)

    backbone_feature_surface = BackboneFeatureSurface(
        stacks={
            "blocks": BlockStackSpec(
                resolve_blocks=lambda adapter, sigma: (
                    adapter.high_blocks if sigma >= 0.5 else adapter.low_blocks
                ),
                streams={
                    "image": StreamSpec(
                        spatial_rank=2,
                        select_raw=select_output_tensor(None),
                        build=lambda tokens, ctx: CapturedTokens(
                            tokens=tokens,
                            valid_mask=ctx.batch.get("token_mask"),
                            spatial_shape=(2, tokens.shape[1] // 2),
                        ),
                    )
                },
            )
        },
        default_stack="blocks",
    )

    def __init__(self, dim: int = 4):
        self.high_blocks = nn.ModuleList([_AffineBlock(dim, 2.0), _AffineBlock(dim, 3.0)])
        self.low_blocks = nn.ModuleList([_AffineBlock(dim, 5.0), _AffineBlock(dim, 7.0)])
        self.fake_high_blocks = nn.ModuleList([_AffineBlock(dim, 1.5), _AffineBlock(dim, 0.5)])
        self.active_role = "student"

    def has_component(self, name: str) -> bool:
        return name == "transformer"

    def get_component(self, name: str):
        return self.high_blocks

    def _unwrap(self, module):
        return module

    @contextmanager
    def use_component_variant(self, role: str):
        previous = self.active_role
        saved = self.high_blocks
        self.active_role = role
        if role == "fake":
            self.high_blocks = self.fake_high_blocks
        try:
            yield
        finally:
            self.active_role = previous
            self.high_blocks = saved

    def forward_state(self, *, batch, state, times, **kwargs):
        assert kwargs["guidance_scale"] == 1.0
        x = state.components["latent"]
        sigmas = times.sigma["latent"]
        if kwargs.get("raise_after_first"):
            raise RuntimeError("boom inside forward_state")
        outputs = []
        for idx in range(x.shape[0]):
            blocks = self.high_blocks if float(sigmas[idx]) >= 0.5 else self.low_blocks
            h = x[idx : idx + 1]
            for block in blocks:
                h = block(h)
            outputs.append(h)
        velocity = torch.cat(outputs, dim=0)
        return SimpleNamespace(velocity=LatentState({"latent": velocity}))


def _make_stub_trainer(adapter: _RoleAwareStubAdapter):
    accelerator = SimpleNamespace(
        device=torch.device("cpu"),
        num_processes=1,
        torch_device_mesh=None,
        parallelism_config=None,
        mixed_precision="no",
        state=SimpleNamespace(fsdp_plugin=None),
        no_sync=lambda _m: nullcontext(),
    )
    return SimpleNamespace(
        adapter=adapter,
        accelerator=accelerator,
        model_bundle=None,
        config=SimpleNamespace(parallelism_args=SimpleNamespace(sequence_parallel=False)),
    )


def _make_batch(batch_size: int = 2, token_mask: torch.Tensor | None = None) -> StackedSampleBatch:
    samples = [
        BaseSample(sampling_sample_id=i, sampling_group_id=0, sampling_group_member_id=i)
        for i in range(batch_size)
    ]
    batch = StackedSampleBatch(samples)
    if token_mask is not None:
        batch["token_mask"] = token_mask
    return batch


def test_capture_backbone_features_supports_roles_end_to_end_autograd_and_checkpoint_restore():
    adapter = _RoleAwareStubAdapter(dim=4)
    adapter.high_blocks[0].gradient_checkpointing = True
    trainer = _make_stub_trainer(adapter)

    taps = resolve_backbone_taps(
        adapter,
        (
            BackboneTapConfig(stream="image", layer=0),
            BackboneTapConfig(stream="image", layer=1),
        ),
    )
    assert taps[0].config.sigma is None
    assert "sigma_" not in taps[0].name

    x = torch.randn(2, 4, 4, requires_grad=True)
    state = LatentState({"latent": x})
    sigmas = torch.tensor([0.75, 0.75])
    times = ComponentTimes(
        timestep={"latent": sigmas * 1000.0},
        next_timestep={"latent": torch.zeros_like(sigmas)},
        sigma={"latent": sigmas},
        next_sigma={"latent": torch.zeros_like(sigmas)},
    )
    batch = _make_batch(2)

    # 1. Student live weights: autograd flows to both input state AND active block parameters.
    capture = capture_backbone_features(trainer, batch, state, times, taps)
    assert isinstance(capture, BackboneTapCapture)
    assert adapter.high_blocks[0].gradient_checkpointing is True
    assert set(capture.captured) == {taps[0].name, taps[1].name}
    torch.testing.assert_close(capture.captured[taps[0].name].tokens, x * 2.0)
    torch.testing.assert_close(capture.captured[taps[1].name].tokens, x * 6.0)
    torch.testing.assert_close(capture.forward_output.velocity.components["latent"], x * 6.0)

    loss = capture.captured[taps[0].name].tokens.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.count_nonzero(x.grad) == x.numel()
    assert adapter.high_blocks[0].proj.weight.grad is not None
    assert torch.count_nonzero(adapter.high_blocks[0].proj.weight.grad) > 0
    assert adapter.high_blocks[1].proj.weight.grad is None

    # 2. Switching to caller-controlled "fake" variant captures fake weights cleanly.
    x_fake = x.detach().clone().requires_grad_(True)
    with adapter.use_component_variant("fake"):
        fake_capture = capture_backbone_features(
            trainer, batch, LatentState({"latent": x_fake}), times, taps
        )
    torch.testing.assert_close(fake_capture.captured[taps[0].name].tokens, x_fake * 1.5)
    torch.testing.assert_close(fake_capture.captured[taps[1].name].tokens, x_fake * 0.75)

    # 3. Gradient checkpointing is restored even if forward_state raises.
    with pytest.raises(RuntimeError, match="boom inside forward_state"):
        capture_backbone_features(
            trainer,
            batch,
            LatentState({"latent": x.detach()}),
            times,
            taps,
            forward_kwargs={"raise_after_first": True},
        )
    assert adapter.high_blocks[0].gradient_checkpointing is True


def test_capture_backbone_features_routes_mixed_sigmas_across_dual_stacks():
    adapter = _RoleAwareStubAdapter(dim=4)
    trainer = _make_stub_trainer(adapter)
    taps = resolve_backbone_taps(adapter, (BackboneTapConfig(stream="image", layer=0),))

    x = torch.randn(2, 4, 4, requires_grad=True)
    sigmas = torch.tensor([0.8, 0.2])  # sample 0 -> high_blocks (2x), sample 1 -> low_blocks (5x)
    times = ComponentTimes(
        timestep={"latent": sigmas * 1000.0},
        next_timestep={"latent": torch.zeros_like(sigmas)},
        sigma={"latent": sigmas},
        next_sigma={"latent": torch.zeros_like(sigmas)},
    )
    capture = capture_backbone_features(
        trainer, _make_batch(2), LatentState({"latent": x}), times, taps
    )
    captured = capture.captured[taps[0].name].tokens
    torch.testing.assert_close(captured[0], x[0] * 2.0)
    torch.testing.assert_close(captured[1], x[1] * 5.0)


def test_flowrdm_still_rejects_missing_tap_sigma():
    with pytest.raises(ValueError, match="requires an explicit sigma"):
        FlowRDMTrainingArguments(
            backbone_taps=(BackboneTapConfig(stream="image", layer=0),),
        )


def test_patch_mmd_loss_linear_mse_huber_and_mask_isolation():
    real_base = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [999.0, -999.0]],
            [[2.0, 0.0], [4.0, 2.0], [-888.0, 777.0]],
        ]
    )
    fake_base = torch.tensor(
        [
            [[1.5, 2.5], [2.5, 3.5], [500.0, -500.0]],
            [[1.0, 1.0], [5.0, 3.0], [-300.0, 400.0]],
        ]
    )
    mask = torch.tensor([[True, True, False], [True, True, False]])

    # Perturbing masked tokens must not change value or gradient.
    real_perturbed = real_base.clone()
    fake_perturbed = fake_base.clone()
    real_perturbed[:, 2] *= -100.0
    fake_perturbed[:, 2] *= 100.0

    for huber_c in (None, 0.1):
        for batch_level in (False, True):
            f1 = fake_base.clone().requires_grad_(True)
            f2 = fake_perturbed.clone().requires_grad_(True)
            l1 = patch_mmd_loss(
                CapturedTokens(real_base, valid_mask=mask),
                CapturedTokens(f1, valid_mask=mask),
                kernel="linear",
                huber_c=huber_c,
                batch_level=batch_level,
            )
            l2 = patch_mmd_loss(
                CapturedTokens(real_perturbed, valid_mask=mask),
                CapturedTokens(f2, valid_mask=mask),
                kernel="linear",
                huber_c=huber_c,
                batch_level=batch_level,
            )
            (g1,) = torch.autograd.grad(l1, f1)
            (g2,) = torch.autograd.grad(l2, f2)
            torch.testing.assert_close(l1, l2, atol=0, rtol=0)
            torch.testing.assert_close(g1, g2, atol=0, rtol=0)
            assert torch.count_nonzero(g1[:, 2]) == 0

    # Exact closed-form verification on unmasked active subset.
    mu_r = real_base[:, :2].mean(dim=1)
    mu_f = fake_base[:, :2].mean(dim=1)
    sq_err = (mu_f - mu_r).pow(2).mean(dim=-1)
    expected_mse = sq_err.mean()
    expected_huber = (torch.sqrt(sq_err + 0.01) - 0.1).mean()
    torch.testing.assert_close(
        patch_mmd_loss(
            CapturedTokens(real_base, valid_mask=mask),
            CapturedTokens(fake_base, valid_mask=mask),
            kernel="linear",
            huber_c=None,
        ),
        expected_mse,
    )
    torch.testing.assert_close(
        patch_mmd_loss(
            CapturedTokens(real_base, valid_mask=mask),
            CapturedTokens(fake_base, valid_mask=mask),
            kernel="linear",
            huber_c=0.1,
        ),
        expected_huber,
    )


def _naive_rbf_mmd(x: torch.Tensor, y: torch.Tensor, sigma: float, unbiased: bool) -> torch.Tensor:
    inv = 1.0 / (2.0 * sigma * sigma)
    k_xx = torch.exp(-(x[:, None, :] - x[None, :, :]).pow(2).sum(-1) * inv)
    k_yy = torch.exp(-(y[:, None, :] - y[None, :, :]).pow(2).sum(-1) * inv)
    k_xy = torch.exp(-(x[:, None, :] - y[None, :, :]).pow(2).sum(-1) * inv)
    n_x, n_y = x.shape[0], y.shape[0]
    if unbiased:
        t_xx = (k_xx.sum() - k_xx.diag().sum()) / (n_x * (n_x - 1))
        t_yy = (k_yy.sum() - k_yy.diag().sum()) / (n_y * (n_y - 1))
    else:
        t_xx = k_xx.mean()
        t_yy = k_yy.mean()
    return t_xx + t_yy - 2.0 * k_xy.mean()


@pytest.mark.parametrize("unbiased", [True, False])
@pytest.mark.parametrize("batch_level", [False, True])
def test_patch_mmd_loss_rbf_matches_naive_formula_and_masks_zero_grad(unbiased, batch_level):
    torch.manual_seed(42)
    real = torch.randn(2, 5, 3) + 50.0  # large offset tests numerical centering
    fake = torch.randn(2, 6, 3) + 50.0
    real_mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])
    fake_mask = torch.tensor(
        [[True, True, True, True, False, False], [True, True, True, False, False, False]]
    )
    # Inject extreme values into masked positions.
    real_with_garbage = real.clone()
    fake_with_garbage = fake.clone()
    real_with_garbage[~real_mask] = 1e6
    fake_with_garbage[~fake_mask] = -1e6

    fake_var = fake_with_garbage.clone().requires_grad_(True)
    actual = patch_mmd_loss(
        CapturedTokens(real_with_garbage, valid_mask=real_mask),
        CapturedTokens(fake_var, valid_mask=fake_mask),
        kernel="rbf",
        rbf_sigma=1.5,
        batch_level=batch_level,
        unbiased=unbiased,
    )
    (grad,) = torch.autograd.grad(actual, fake_var)
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[~fake_mask]) == 0
    assert torch.count_nonzero(grad[fake_mask]) > 0

    if batch_level:
        expected = _naive_rbf_mmd(real[real_mask], fake[fake_mask], sigma=1.5, unbiased=unbiased)
    else:
        per_sample = [
            _naive_rbf_mmd(
                real[b][real_mask[b]], fake[b][fake_mask[b]], sigma=1.5, unbiased=unbiased
            )
            for b in range(2)
        ]
        expected = torch.stack(per_sample).mean()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_multi_tap_patch_mmd_loss_weights_and_fail_fast():
    adapter = _RoleAwareStubAdapter(dim=2)
    taps = resolve_backbone_taps(
        adapter,
        (
            BackboneTapConfig(stream="image", layer=0, weight=1.0),
            BackboneTapConfig(stream="image", layer=1, weight=3.0),
        ),
    )
    real_map = {
        taps[0].name: CapturedTokens(torch.zeros(2, 2, 2)),
        taps[1].name: CapturedTokens(torch.zeros(2, 2, 2)),
    }
    fake_map = {
        taps[0].name: CapturedTokens(torch.ones(2, 2, 2)),
        taps[1].name: CapturedTokens(torch.full((2, 2, 2), 2.0)),
    }
    loss = multi_tap_patch_mmd_loss(real_map, fake_map, taps, kernel="linear", huber_c=None)
    # Tap 0 MSE = 1.0 (weight 1), Tap 1 MSE = 4.0 (weight 3) => (1 + 12) / 4 = 3.25
    torch.testing.assert_close(loss, torch.tensor(3.25))

    with pytest.raises(ValueError, match="kernel"):
        patch_mmd_loss(real_map[taps[0].name], fake_map[taps[0].name], kernel="cosine")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="channel dimension mismatch"):
        patch_mmd_loss(
            CapturedTokens(torch.zeros(2, 2, 2)),
            CapturedTokens(torch.zeros(2, 2, 3)),
        )
    with pytest.raises(ValueError, match="at least one valid token"):
        patch_mmd_loss(
            CapturedTokens(torch.zeros(1, 2, 2), valid_mask=torch.zeros(1, 2, dtype=torch.bool)),
            CapturedTokens(torch.zeros(1, 2, 2)),
        )
    with pytest.raises(ValueError, match="requires >= 2 valid tokens"):
        patch_mmd_loss(
            CapturedTokens(torch.zeros(1, 1, 2)),
            CapturedTokens(torch.zeros(1, 2, 2)),
            kernel="rbf",
            unbiased=True,
        )


@pytest.mark.parametrize("unbiased", [True, False])
def test_patch_mmd_loss_rbf_tiled_matches_dense_value_and_gradient(unbiased):
    torch.manual_seed(99)
    real = torch.randn(2, 11, 5)
    fake_base = torch.randn(2, 13, 5)
    real_mask = torch.ones(2, 11, dtype=torch.bool)
    real_mask[0, -2:] = False
    fake_mask = torch.ones(2, 13, dtype=torch.bool)
    fake_mask[1, -3:] = False

    fake_dense = fake_base.clone().requires_grad_(True)
    loss_dense = patch_mmd_loss(
        CapturedTokens(real, valid_mask=real_mask),
        CapturedTokens(fake_dense, valid_mask=fake_mask),
        kernel="rbf",
        rbf_sigma=1.2,
        unbiased=unbiased,
        chunk_size=None,
    )
    (grad_dense,) = torch.autograd.grad(loss_dense, fake_dense)

    for chunk_size in (3, 4, 7):
        fake_tiled = fake_base.clone().requires_grad_(True)
        loss_tiled = patch_mmd_loss(
            CapturedTokens(real, valid_mask=real_mask),
            CapturedTokens(fake_tiled, valid_mask=fake_mask),
            kernel="rbf",
            rbf_sigma=1.2,
            unbiased=unbiased,
            chunk_size=chunk_size,
        )
        (grad_tiled,) = torch.autograd.grad(loss_tiled, fake_tiled)
        torch.testing.assert_close(loss_tiled, loss_dense, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(grad_tiled, grad_dense, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="chunk_size"):
        patch_mmd_loss(
            CapturedTokens(real),
            CapturedTokens(fake_base),
            kernel="rbf",
            chunk_size=0,
        )


def test_pause_activation_checkpointing_covers_all_three_mechanisms_and_restores_on_error():
    from types import MethodType

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    from flow_factory.trainers.common.backbone_taps import pause_activation_checkpointing

    # 1. Native gradient_checkpointing attribute + 2. PyTorch FSDP2 CheckpointWrapper
    class _TwoLayerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub = nn.Linear(4, 4, bias=False)
            self.out = nn.Linear(4, 4, bias=False)
            self.gradient_checkpointing = True

        def forward(self, x):
            return self.out(self.sub(x))

    inner_re = _TwoLayerBlock()
    wrapped_re = checkpoint_wrapper(inner_re, checkpoint_impl=CheckpointImpl.REENTRANT)
    orig_re_fn = wrapped_re.checkpoint_fn

    inner_nr = _TwoLayerBlock()
    wrapped_nr = checkpoint_wrapper(inner_nr, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
    orig_nr_fn = wrapped_nr.checkpoint_fn
    nr_calls = []

    def _counting_nr(fn, *args, **kwargs):
        nr_calls.append(True)
        return orig_nr_fn(fn, *args, **kwargs)

    wrapped_nr.checkpoint_fn = _counting_nr

    # 3. H3-style instance-local flow_factory_uncheckpointed_forward override
    class _H3Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.proj(x)

    h3_block = _H3Block()
    checkpoint_called = []

    def _fake_h3_ckpt_forward(self, x):
        checkpoint_called.append(True)
        return _H3Block.forward(self, x).detach()

    h3_block.__dict__["flow_factory_uncheckpointed_forward"] = _H3Block.forward
    h3_block.forward = MethodType(_fake_h3_ckpt_forward, h3_block)

    captured_re = []
    captured_nr = []
    h_re = inner_re.sub.register_forward_hook(lambda _m, _i, out: captured_re.append(out))
    h_nr = inner_nr.sub.register_forward_hook(lambda _m, _i, out: captured_nr.append(out))
    try:
        x = torch.randn(2, 4, requires_grad=True)
        # Without pause, reentrant CheckpointWrapper runs submodule hooks under no_grad,
        # and non-reentrant CheckpointWrapper routes through its checkpoint_fn.
        wrapped_re(x)
        assert not captured_re[-1].requires_grad
        wrapped_nr(x)
        assert len(nr_calls) == 1

        # With pause, all three mechanisms bypass checkpointing and retain autograd.
        with pause_activation_checkpointing([wrapped_re, wrapped_nr, h3_block]):
            assert inner_re.gradient_checkpointing is False
            assert wrapped_re.checkpoint_fn is not orig_re_fn
            assert wrapped_nr.checkpoint_fn is not _counting_nr
            y1 = wrapped_re(x)
            y2 = wrapped_nr(y1)
            assert len(nr_calls) == 1
            assert captured_re[-1].requires_grad
            assert captured_nr[-1].requires_grad
            z = h3_block(y2)
            assert z.requires_grad and len(checkpoint_called) == 0
            (gx,) = torch.autograd.grad((captured_re[-1] + captured_nr[-1] + z).sum(), x)
            assert torch.count_nonzero(gx) > 0

        # Restored cleanly on normal exit
        assert inner_re.gradient_checkpointing is True
        assert wrapped_re.checkpoint_fn is orig_re_fn
        assert wrapped_nr.checkpoint_fn is _counting_nr
        wrapped_nr(x)
        assert len(nr_calls) == 2
        h3_block(x)
        assert len(checkpoint_called) == 1

        # Also restored cleanly when an exception unwinds the context
        with pytest.raises(RuntimeError, match="boom"):
            with pause_activation_checkpointing([wrapped_re, wrapped_nr, h3_block]):
                assert inner_re.gradient_checkpointing is False
                assert wrapped_re.checkpoint_fn is not orig_re_fn
                assert wrapped_nr.checkpoint_fn is not _counting_nr
                raise RuntimeError("boom")
        assert inner_re.gradient_checkpointing is True
        assert wrapped_re.checkpoint_fn is orig_re_fn
        assert wrapped_nr.checkpoint_fn is _counting_nr
        h3_block(x)
        assert len(checkpoint_called) == 2
    finally:
        h_re.remove()
        h_nr.remove()


def test_capture_backbone_features_preserves_nonreentrant_checkpointing_and_fails_fast_on_reentrant():
    """Default capture keeps non-reentrant checkpointing active and fails fast on reentrant no_grad."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    from flow_factory.models.backbone_features import (
        BackboneFeatureSurface,
        BackboneTapConfig,
        BlockStackSpec,
        CapturedTokens,
        StreamSpec,
        resolve_backbone_taps,
    )
    from flow_factory.trainers.common.backbone_taps import capture_backbone_features

    class _InnerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sub = nn.Linear(8, 8, bias=False)
            self.out = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out(torch.relu(self.sub(x)))

    def _make_trainer(impl: CheckpointImpl):
        torch.manual_seed(11)
        inner = _InnerBlock()
        wrapped = checkpoint_wrapper(inner, checkpoint_impl=impl)
        # Hook the inner submodule to exercise hook execution inside CheckpointWrapper.
        surface = BackboneFeatureSurface(
            stacks={
                "blocks": BlockStackSpec(
                    resolve_blocks=lambda _adapter, _sigma: [inner.sub],
                    streams={
                        "image": StreamSpec(
                            spatial_rank=2,
                            select_raw=lambda out: out,
                            build=lambda tokens, _ctx: CapturedTokens(
                                tokens=tokens, spatial_shape=(2, 2)
                            ),
                        )
                    },
                )
            },
            default_stack="blocks",
        )

        class _Adapter:
            backbone_feature_surface = surface
            trajectory_component_order = ("latent",)

            def forward_state(self, *, state, **_kw):
                out = wrapped(state.components["latent"])
                return SimpleNamespace(velocity=LatentState({"latent": out}))

        adapter = _Adapter()
        trainer = SimpleNamespace(
            adapter=adapter,
            accelerator=SimpleNamespace(
                device=torch.device("cpu"),
                state=SimpleNamespace(fsdp_plugin=None),
                mixed_precision="no",
            ),
            model_bundle=None,
        )
        taps = resolve_backbone_taps(adapter, [BackboneTapConfig(stream="image", depth=0.0)])
        return trainer, wrapped, taps

    batch = StackedSampleBatch([BaseSample(height=16, width=16)])
    times = ComponentTimes(
        timestep={"latent": torch.tensor([500.0])},
        next_timestep={"latent": torch.tensor([0.0])},
        sigma={"latent": torch.tensor([0.5])},
        next_sigma={"latent": torch.tensor([0.0])},
    )
    x0 = torch.randn(1, 4, 8)

    # 1. Non-reentrant checkpointing stays enabled by default with exact gradients.
    trainer_nr, inner_nr, taps_nr = _make_trainer(CheckpointImpl.NO_REENTRANT)
    x_nr = x0.clone().detach().requires_grad_(True)
    cap_nr = capture_backbone_features(
        trainer_nr, batch, LatentState({"latent": x_nr}), times, taps_nr
    )
    assert cap_nr.captured[taps_nr[0].name].tokens.requires_grad
    (gx_nr,) = torch.autograd.grad(cap_nr.captured[taps_nr[0].name].tokens.sum(), x_nr)

    x_paused = x0.clone().detach().requires_grad_(True)
    cap_paused = capture_backbone_features(
        trainer_nr,
        batch,
        LatentState({"latent": x_paused}),
        times,
        taps_nr,
        pause_gradient_checkpointing=True,
    )
    (gx_paused,) = torch.autograd.grad(cap_paused.captured[taps_nr[0].name].tokens.sum(), x_paused)
    torch.testing.assert_close(gx_nr, gx_paused, atol=0.0, rtol=0.0)

    # 2. Reentrant CheckpointWrapper fails fast under default pause_gradient_checkpointing=False,
    #    and succeeds cleanly when opt-in pause_gradient_checkpointing=True is requested.
    trainer_re, wrapped_re, taps_re = _make_trainer(CheckpointImpl.REENTRANT)
    x_re = x0.clone().detach().requires_grad_(True)
    with pytest.raises(RuntimeError, match="torch\\.no_grad|reentrant"):
        capture_backbone_features(trainer_re, batch, LatentState({"latent": x_re}), times, taps_re)
    # Opt-in pause_activation_checkpointing wraps the CheckpointWrapper root cleanly.
    from flow_factory.trainers.common.backbone_taps import pause_activation_checkpointing

    with pause_activation_checkpointing([wrapped_re]):
        cap_re_ok = capture_backbone_features(
            trainer_re,
            batch,
            LatentState({"latent": x_re}),
            times,
            taps_re,
        )
    assert cap_re_ok.captured[taps_re[0].name].tokens.requires_grad
    (gx_re,) = torch.autograd.grad(cap_re_ok.captured[taps_re[0].name].tokens.sum(), x_re)
    torch.testing.assert_close(gx_re, gx_paused, atol=0.0, rtol=0.0)


def test_capture_backbone_features_post_predict_ops_avoid_nonreentrant_checkpoint_error():
    """Differentiable tap ops (index_select + layer_norm projection) run outside checkpoint regions."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        checkpoint_wrapper,
    )

    from flow_factory.models.backbone_features import (
        BackboneFeatureSurface,
        BackboneTapConfig,
        BlockStackSpec,
        CapturedTokens,
        StreamSpec,
        resolve_backbone_taps,
    )
    from flow_factory.trainers.common.backbone_taps import (
        capture_backbone_features,
        capture_projected_backbone_features,
    )

    class _InnerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sub = nn.Linear(8, 8, bias=False)
            self.out = nn.Linear(8, 8, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out(torch.relu(self.sub(x)))

    torch.manual_seed(23)
    inner = _InnerBlock()
    wrapped = checkpoint_wrapper(inner, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
    select_idx = torch.tensor([0, 2, 3], dtype=torch.long)
    surface = BackboneFeatureSurface(
        stacks={
            "blocks": BlockStackSpec(
                resolve_blocks=lambda _adapter, _sigma: [inner.sub],
                streams={
                    "image": StreamSpec(
                        spatial_rank=2,
                        select_raw=lambda out: out,
                        # index_select saves extra autograd tensors if executed inside the hook.
                        build=lambda tokens, _ctx: CapturedTokens(
                            tokens=tokens.index_select(1, select_idx),
                            spatial_shape=(1, 3),
                        ),
                    )
                },
            )
        },
        default_stack="blocks",
    )

    class _Adapter:
        backbone_feature_surface = surface
        trajectory_component_order = ("latent",)

        def forward_state(self, *, state, **_kw):
            return SimpleNamespace(
                velocity=LatentState({"latent": wrapped(state.components["latent"])})
            )

    adapter = _Adapter()
    trainer = SimpleNamespace(
        adapter=adapter,
        accelerator=SimpleNamespace(
            device=torch.device("cpu"),
            state=SimpleNamespace(fsdp_plugin=None),
            mixed_precision="no",
        ),
        model_bundle=None,
    )
    batch = StackedSampleBatch([BaseSample(height=16, width=16)])
    times = ComponentTimes(
        timestep={"latent": torch.tensor([500.0])},
        next_timestep={"latent": torch.tensor([0.0])},
        sigma={"latent": torch.tensor([0.5])},
        next_sigma={"latent": torch.tensor([0.0])},
    )
    x0 = torch.randn(1, 4, 8)
    taps = resolve_backbone_taps(
        adapter, [BackboneTapConfig(stream="image", depth=0.0, layer_norm=True, pool="mean")]
    )

    # 1. capture_projected_backbone_features with index_select + layer_norm=True (previously CheckpointError!)
    x_proj = x0.clone().detach().requires_grad_(True)
    feats = capture_projected_backbone_features(
        trainer, batch, LatentState({"latent": x_proj}), times, taps
    )
    (gx_proj,) = torch.autograd.grad(feats[taps[0].name].pow(2).sum(), x_proj)
    x_proj_ref = x0.clone().detach().requires_grad_(True)
    feats_ref = capture_projected_backbone_features(
        trainer,
        batch,
        LatentState({"latent": x_proj_ref}),
        times,
        taps,
        pause_gradient_checkpointing=True,
    )
    (gx_proj_ref,) = torch.autograd.grad(feats_ref[taps[0].name].pow(2).sum(), x_proj_ref)
    torch.testing.assert_close(gx_proj, gx_proj_ref, atol=0.0, rtol=0.0)

    # 2. capture_backbone_features with index_select also succeeds with bit-exact gradients.
    x_raw = x0.clone().detach().requires_grad_(True)
    cap_raw = capture_backbone_features(trainer, batch, LatentState({"latent": x_raw}), times, taps)
    (gx_raw,) = torch.autograd.grad(cap_raw.captured[taps[0].name].tokens.pow(2).sum(), x_raw)
    assert torch.count_nonzero(gx_raw) > 0


def test_tiled_rbf_mmd_has_exact_gradients_and_linear_saved_memory():
    """Chunked RBF MMD matches dense oracle on values/gradients while saving O(L*D) tensors."""
    from flow_factory.trainers.distillation.feature_matching import patch_mmd_loss

    torch.manual_seed(31)
    saved_elements_by_len: dict[int, int] = {}
    for seq_len in (64, 128):
        x = torch.randn(2, seq_len, 8)
        y_base = torch.randn(2, seq_len, 8)
        y_dense = y_base.clone().detach().requires_grad_(True)
        y_tiled = y_base.clone().detach().requires_grad_(True)

        from flow_factory.models.backbone_features import CapturedTokens

        loss_dense = patch_mmd_loss(
            CapturedTokens(tokens=x),
            CapturedTokens(tokens=y_dense),
            kernel="rbf",
            rbf_sigma=1.5,
            chunk_size=None,
        )
        (g_dense,) = torch.autograd.grad(loss_dense, y_dense)

        saved: list[int] = []

        def _pack(t: torch.Tensor):
            saved.append(t.numel())
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            loss_tiled = patch_mmd_loss(
                CapturedTokens(tokens=x),
                CapturedTokens(tokens=y_tiled),
                kernel="rbf",
                rbf_sigma=1.5,
                chunk_size=32,
            )
        (g_tiled,) = torch.autograd.grad(loss_tiled, y_tiled)

        torch.testing.assert_close(loss_tiled, loss_dense, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(g_tiled, g_dense, atol=1e-5, rtol=1e-5)
        saved_elements_by_len[seq_len] = sum(saved)

    # Doubling sequence length must grow saved elements linearly (~2x), not quadratically (~4x).
    ratio = saved_elements_by_len[128] / saved_elements_by_len[64]
    assert (
        ratio < 2.2
    ), f"expected linear O(L) saved memory, got ratio={ratio:.2f} ({saved_elements_by_len})"

    # BF16 autocast must not degrade tiled RBF gradients vs FP32 dense oracle.
    torch.manual_seed(11)
    x_ac = torch.randn(1, 8, 64)
    y_base = x_ac + 0.01 * torch.randn_like(x_ac)
    y_d = y_base.clone().requires_grad_(True)
    y_t = y_base.clone().requires_grad_(True)
    l_d = patch_mmd_loss(
        CapturedTokens(tokens=x_ac),
        CapturedTokens(tokens=y_d),
        kernel="rbf",
        rbf_sigma=1.0,
        chunk_size=None,
    )
    (g_d,) = torch.autograd.grad(l_d, y_d)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_d_bf = y_base.clone().requires_grad_(True)
        l_d_bf = patch_mmd_loss(
            CapturedTokens(tokens=x_ac),
            CapturedTokens(tokens=y_d_bf),
            kernel="rbf",
            rbf_sigma=1.0,
            chunk_size=None,
        )
        (g_d_bf,) = torch.autograd.grad(l_d_bf, y_d_bf)
        l_t = patch_mmd_loss(
            CapturedTokens(tokens=x_ac),
            CapturedTokens(tokens=y_t),
            kernel="rbf",
            rbf_sigma=1.0,
            chunk_size=4,
        )
        (g_t,) = torch.autograd.grad(l_t, y_t)
    torch.testing.assert_close(l_d_bf, l_d, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_d_bf, g_d, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(l_t, l_d, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_t, g_d, atol=1e-5, rtol=1e-5)

    # ResolvedBackboneTap.resolve_channel_dim resolves config.dim (e.g. ZImageTransformer2DModel).
    z_block = nn.Identity()

    class _ZAdapterStub:
        pipeline = SimpleNamespace(transformer=SimpleNamespace(config=SimpleNamespace(dim=32)))
        backbone_feature_surface = BackboneFeatureSurface(
            stacks={
                "layers": BlockStackSpec(
                    resolve_blocks=lambda _a, _s: (z_block,),
                    streams={
                        "image": StreamSpec(
                            spatial_rank=2,
                            select_raw=select_output_tensor(None),
                            build=lambda t, _c: CapturedTokens(tokens=t),
                        )
                    },
                )
            },
            default_stack="layers",
        )

    z_adapter = _ZAdapterStub()
    z_taps = resolve_backbone_taps(z_adapter, (BackboneTapConfig(stream="image", layer=0),))
    assert z_taps[0].resolve_channel_dim(z_adapter) == 32
