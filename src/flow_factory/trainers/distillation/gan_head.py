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

"""Generic backbone-feature GAN discriminator head and adversarial losses."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...models.backbone_features import CapturedTokens
from ...models.parallelism.collectives import scale_backward_gradient

MultiTapAggregation = Literal["mean_logits", "mean_features"]


def _masked_spatial_mean(captured: CapturedTokens, *, expected_dim: int) -> torch.Tensor:
    """Pool ``CapturedTokens`` ``(B, L, D)`` into ``(B, D)`` float32 respecting ``valid_mask``."""
    if not isinstance(captured, CapturedTokens):
        raise TypeError(f"expected CapturedTokens, received {type(captured).__name__}")
    tokens = captured.tokens.float()
    if tokens.shape[-1] != expected_dim:
        raise ValueError(
            f"FeatureDiscriminatorHead expected channel dim {expected_dim}, "
            f"received {tokens.shape[-1]} from shape {tuple(tokens.shape)}"
        )
    if captured.valid_mask is None:
        return tokens.mean(dim=1)
    bool_mask = captured.valid_mask.to(device=tokens.device, dtype=torch.bool)
    weights = bool_mask.to(dtype=torch.float32)
    counts = weights.sum(dim=1)
    if torch.any(counts <= 0.0):
        raise ValueError(
            "FeatureDiscriminatorHead requires at least one valid token per sample, "
            f"received valid token counts {counts.detach().cpu().tolist()}"
        )
    safe_tokens = torch.where(bool_mask.unsqueeze(-1), tokens, 0.0)
    return (safe_tokens * weights.unsqueeze(-1)).sum(dim=1) / counts.unsqueeze(-1)


class FeatureDiscriminatorHead(nn.Module):
    """Lightweight MLP discriminator over masked spatial means of backbone ``CapturedTokens``.

    Designed to live inside ``ModelBundle`` via ``BaseTrainer._build_trainer_auxiliary_modules``.
    Because token pooling and MLP inference are purely deterministic (no dropout or batch
    statistics) and operate on gathered full-sequence tokens, outputs match bit-for-bit
    across TP x CP peers.

    Args:
        in_dim: Hidden channel dimension of the tapped backbone token stream.
        hidden_dim: Hidden width of the discriminator MLP.
        num_layers: Number of linear layers (``>= 1``). ``num_layers=1`` produces
            ``LayerNorm(in_dim) -> Linear(in_dim, 1)``; ``num_layers >= 2`` inserts
            ``LayerNorm -> Linear -> GELU`` hidden blocks before the final projection.
        multi_tap_aggregation: How to combine multiple ``CapturedTokens`` streams
            when passed a sequence or mapping (``"mean_logits"`` averages per-tap
            logits; ``"mean_features"`` averages pooled features before the MLP).
    """

    def __init__(
        self,
        in_dim: int,
        *,
        hidden_dim: int = 1024,
        num_layers: int = 3,
        multi_tap_aggregation: MultiTapAggregation = "mean_logits",
    ) -> None:
        super().__init__()
        if type(in_dim) is not int or in_dim < 1:
            raise ValueError(f"expected positive int for in_dim, received {in_dim!r}")
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError(f"expected positive int for hidden_dim, received {hidden_dim!r}")
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError(f"expected positive int for num_layers, received {num_layers!r}")
        if multi_tap_aggregation not in ("mean_logits", "mean_features"):
            raise ValueError(
                f"invalid multi_tap_aggregation {multi_tap_aggregation!r}; "
                "expected 'mean_logits' or 'mean_features'"
            )

        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.multi_tap_aggregation = multi_tap_aggregation

        layers: list[nn.Module] = []
        current_dim = in_dim
        for _ in range(num_layers - 1):
            layers.append(nn.LayerNorm(current_dim))
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.GELU())
            current_dim = hidden_dim
        layers.append(nn.LayerNorm(current_dim))
        layers.append(nn.Linear(current_dim, 1))
        self.net = nn.Sequential(*layers)

    def _normalize_inputs(
        self,
        features: CapturedTokens | Sequence[CapturedTokens] | Mapping[str, CapturedTokens],
    ) -> tuple[CapturedTokens, ...]:
        if isinstance(features, CapturedTokens):
            return (features,)
        if isinstance(features, Mapping):
            items = tuple(features.values())
        elif isinstance(features, Sequence):
            items = tuple(features)
        else:
            raise TypeError(
                "expected CapturedTokens, sequence, or mapping of CapturedTokens, "
                f"received {type(features).__name__}"
            )
        if not items:
            raise ValueError("FeatureDiscriminatorHead received an empty feature collection")
        return items

    def _run_mlp(self, pooled: torch.Tensor, *, cp_size: int = 1) -> torch.Tensor:
        """Execute MLP in the active parameter dtype (FSDP2/ZeRO-2 safe) and return float32.

        When ``cp_size > 1`` and the caller backpropagates via ``_backward_full_output_loss``
        (which multiplies the loss by ``cp_size`` to compensate for CP-sharded backbone tokens),
        scaling only the replicated head's parameter gradients by ``1 / cp_size`` keeps both
        the upstream backbone input gradient (``1.0x``) and the head's parameter gradients
        (``1.0x``) aligned with dense DP parity.
        """
        param_dtype = next(self.net.parameters()).dtype
        x = pooled.to(dtype=param_dtype)
        if cp_size == 1:
            return self.net(x).float()
        inv_cp = 1.0 / cp_size
        for layer in self.net:
            if isinstance(layer, nn.LayerNorm):
                w = (
                    scale_backward_gradient(layer.weight, inv_cp)
                    if layer.weight is not None
                    else None
                )
                b = scale_backward_gradient(layer.bias, inv_cp) if layer.bias is not None else None
                x = F.layer_norm(x, layer.normalized_shape, w, b, layer.eps)
            elif isinstance(layer, nn.Linear):
                w = scale_backward_gradient(layer.weight, inv_cp)
                b = scale_backward_gradient(layer.bias, inv_cp) if layer.bias is not None else None
                x = F.linear(x, w, b)
            else:
                x = layer(x)
        return x.float()

    def forward(
        self,
        features: CapturedTokens | Sequence[CapturedTokens] | Mapping[str, CapturedTokens],
        *,
        cp_size: int = 1,
    ) -> torch.Tensor:
        """Score one or more tapped token streams and return ``(B, 1)`` float32 logits."""
        if type(cp_size) is not int or cp_size < 1:
            raise ValueError(f"expected positive int for cp_size, received {cp_size!r}")
        streams = self._normalize_inputs(features)
        pooled_list = [_masked_spatial_mean(stream, expected_dim=self.in_dim) for stream in streams]
        batch_sizes = {int(pooled.shape[0]) for pooled in pooled_list}
        if len(batch_sizes) != 1:
            raise ValueError(
                "FeatureDiscriminatorHead received streams with inconsistent batch sizes: "
                f"{sorted(batch_sizes)}"
            )
        if len(pooled_list) == 1:
            return self._run_mlp(pooled_list[0], cp_size=cp_size)
        if self.multi_tap_aggregation == "mean_features":
            return self._run_mlp(torch.stack(pooled_list, dim=0).mean(dim=0), cp_size=cp_size)
        logits = [self._run_mlp(pooled, cp_size=cp_size) for pooled in pooled_list]
        return torch.stack(logits, dim=0).mean(dim=0)


def _validate_logits(logits: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"expected torch.Tensor for {name}, received {type(logits).__name__}")
    if logits.numel() < 1:
        raise ValueError(
            f"expected non-empty logits tensor for {name}, received shape {logits.shape}"
        )
    return logits.float()


def adversarial_discriminator_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
) -> torch.Tensor:
    """Non-saturating logistic (softplus) discriminator loss matching DMD2/SwD.

    Returns ``0.5 * (E[softplus(-real_logits)] + E[softplus(fake_logits)])`` in float32.
    """
    real = _validate_logits(real_logits, "real_logits")
    fake = _validate_logits(fake_logits, "fake_logits")
    if real.shape != fake.shape:
        raise ValueError(
            f"real_logits shape {tuple(real.shape)} must match fake_logits shape "
            f"{tuple(fake.shape)}"
        )
    return 0.5 * (F.softplus(-real).mean() + F.softplus(fake).mean())


def adversarial_generator_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Non-saturating logistic (softplus) generator loss ``E[softplus(-fake_logits)]``."""
    fake = _validate_logits(fake_logits, "fake_logits")
    return F.softplus(-fake).mean()


@contextmanager
def freeze_parameters(parameters: Iterable[torch.nn.Parameter]) -> Iterator[None]:
    """Temporarily disable ``requires_grad`` on ``parameters`` and restore exact prior flags.

    Use inside a critic/discriminator variant context around both the forward pass
    and ``backward()`` during a generator step so gradients flow through inputs
    without populating inactive critic/discriminator ``.grad`` fields.
    """
    saved: list[tuple[torch.nn.Parameter, bool]] = []
    seen: set[int] = set()
    for param in parameters:
        if id(param) in seen:
            continue
        seen.add(id(param))
        saved.append((param, param.requires_grad))
        param.requires_grad_(False)
    try:
        yield
    finally:
        for param, previous in saved:
            param.requires_grad_(previous)


@contextmanager
def freeze_role_parameters(trainer: object, role_name: str) -> Iterator[None]:
    """Freeze authoritative optimizer, live backbone, and auxiliary parameters of ``role_name``.

    Covers all three distributed backends cleanly:
    - DDP: live module parameters and optimizer parameters are identical;
    - FSDP2: freezes both authoritative sharded DTensor parameters in ``optimization_roles``
      and any live auxiliary unsharded views;
    - DeepSpeed ZeRO-1/2: ``optimization_roles[role_name].parameters`` may hold FP32
      partitioned master parameters while the forward executes over live ``bit16_groups``
      module parameters in ``component_variant_registry``; freezing both stops gradients
      from populating the inactive role's parameters without blocking input gradients.
    """
    params: list[torch.nn.Parameter] = []
    roles = getattr(trainer, "optimization_roles", None)
    if roles is None or role_name not in roles:
        raise KeyError(
            f"unknown optimization role {role_name!r}; available roles are "
            f"{sorted(roles) if roles is not None else []}"
        )
    params.extend(roles[role_name].parameters)
    adapter = getattr(trainer, "adapter", None)
    registry = getattr(adapter, "component_variant_registry", None)
    if registry is not None and role_name in registry.variant_names:
        params.extend(record.parameter for record in registry.parameter_records(role_name))
    preparation = getattr(trainer, "model_preparation", None)
    if preparation is not None:
        for name, spec in preparation.auxiliary_specs.items():
            if spec.role_name == role_name and name in preparation.auxiliary_proxies:
                params.extend(preparation.auxiliary_proxies[name].inner.parameters())
    with freeze_parameters(params):
        yield
