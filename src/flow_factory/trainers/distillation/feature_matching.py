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

"""Differentiable patch-level feature distribution matching losses (SwD L_MMD)."""

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import torch

from ...models.backbone_features import CapturedTokens, ResolvedBackboneTap

MMDKernel = Literal["linear", "rbf"]


def _validate_captured_pair(real: CapturedTokens, fake: CapturedTokens) -> None:
    if not isinstance(real, CapturedTokens):
        raise TypeError(f"expected CapturedTokens for real, received {type(real).__name__}")
    if not isinstance(fake, CapturedTokens):
        raise TypeError(f"expected CapturedTokens for fake, received {type(fake).__name__}")
    if real.tokens.shape[0] != fake.tokens.shape[0]:
        raise ValueError(
            f"batch size mismatch between real {tuple(real.tokens.shape)} and "
            f"fake {tuple(fake.tokens.shape)}"
        )
    if real.tokens.shape[2] != fake.tokens.shape[2]:
        raise ValueError(
            f"channel dimension mismatch between real {tuple(real.tokens.shape)} and "
            f"fake {tuple(fake.tokens.shape)}"
        )
    if real.tokens.shape[0] < 1 or real.tokens.shape[1] < 1 or fake.tokens.shape[1] < 1:
        raise ValueError(
            f"patch_mmd_loss requires non-empty batch and token dimensions, received "
            f"real={tuple(real.tokens.shape)}, fake={tuple(fake.tokens.shape)}"
        )


def _prepare_masked_tokens(captured: CapturedTokens) -> tuple[torch.Tensor, torch.Tensor]:
    """Return float32 tokens with masked rows zeroed and a float32 ``(B, L)`` validity mask."""
    tokens = captured.tokens.float()
    if captured.valid_mask is None:
        mask = torch.ones(tokens.shape[:2], dtype=torch.float32, device=tokens.device)
        return tokens, mask
    bool_mask = captured.valid_mask.to(device=tokens.device, dtype=torch.bool)
    mask = bool_mask.to(dtype=torch.float32)
    # Zero out masked positions via torch.where so NaN/extreme masked values leak zero gradient.
    tokens = torch.where(bool_mask.unsqueeze(-1), tokens, 0.0)
    return tokens, mask


def _masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample masked token mean ``(B, D)`` and valid token counts ``(B,)``."""
    counts = mask.sum(dim=1)
    if torch.any(counts <= 0.0):
        raise ValueError(
            f"patch_mmd_loss requires at least one valid token per sample, "
            f"received valid token counts {counts.detach().cpu().tolist()}"
        )
    mean = (tokens * mask.unsqueeze(-1)).sum(dim=1) / counts.unsqueeze(-1)
    return mean, counts


def _pairwise_sq_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Differentiable pairwise squared L2 distances ``(B, L_a, L_b)`` with smooth zero diagonal."""
    a_sq = (a * a).sum(dim=-1, keepdim=True)
    b_sq = (b * b).sum(dim=-1).unsqueeze(1)
    return (a_sq + b_sq - 2.0 * torch.bmm(a, b.transpose(1, 2))).clamp_min(0.0)


class _TiledRbfKernelSumFn(torch.autograd.Function):
    """Exact O(B * (L_a + L_b) * D) saved-memory tiled RBF kernel sum with analytic backward."""

    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        m_a: torch.Tensor,
        b: torch.Tensor,
        m_b: torch.Tensor,
        inv_two_sigma_sq: float,
        chunk_size: int,
        exclude_diagonal: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(a, m_a, b, m_b)
        ctx.inv_two_sigma_sq = float(inv_two_sigma_sq)
        ctx.chunk_size = int(chunk_size)
        ctx.exclude_diagonal = bool(exclude_diagonal)

        l_a, l_b = a.shape[1], b.shape[1]
        total = a.new_zeros(a.shape[0], dtype=torch.float32)
        with torch.no_grad(), torch.amp.autocast(device_type=a.device.type, enabled=False):
            a_f = a.float()
            b_f = b.float()
            ma_f = m_a.float()
            mb_f = m_b.float()
            for i0 in range(0, l_a, chunk_size):
                i1 = min(i0 + chunk_size, l_a)
                a_blk, ma_blk = a_f[:, i0:i1], ma_f[:, i0:i1]
                for j0 in range(0, l_b, chunk_size):
                    j1 = min(j0 + chunk_size, l_b)
                    b_blk, mb_blk = b_f[:, j0:j1], mb_f[:, j0:j1]
                    k_blk = torch.exp(-_pairwise_sq_dist(a_blk, b_blk) * inv_two_sigma_sq)
                    mask_blk = ma_blk.unsqueeze(2) * mb_blk.unsqueeze(1)
                    if exclude_diagonal and i0 == j0:
                        eye = torch.eye(i1 - i0, dtype=torch.float32, device=a.device).unsqueeze(0)
                        mask_blk = mask_blk * (1.0 - eye)
                    total = total + (k_blk * mask_blk).sum(dim=(1, 2))
        return total

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a, m_a, b, m_b = ctx.saved_tensors
        inv_two_sigma_sq = ctx.inv_two_sigma_sq
        chunk_size = ctx.chunk_size
        exclude_diagonal = ctx.exclude_diagonal
        need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[2]

        grad_a = torch.zeros_like(a, dtype=torch.float32) if need_a else None
        grad_b = torch.zeros_like(b, dtype=torch.float32) if need_b else None
        if not (need_a or need_b):
            return grad_a, None, grad_b, None, None, None, None

        # d/da_i [sum_{i,j} w_{ij}] = -2 * inv_two_sigma_sq * sum_j w_{ij} (a_i - b_j)
        #                           = -2 * inv_two_sigma_sq * ((sum_j w_{ij}) a_i - (w @ b)_i)
        with torch.amp.autocast(device_type=a.device.type, enabled=False):
            a_f = a.float()
            b_f = b.float()
            ma_f = m_a.float()
            mb_f = m_b.float()
            scale = (-2.0 * inv_two_sigma_sq) * grad_output.float().view(-1, 1, 1)
            l_a, l_b = a_f.shape[1], b_f.shape[1]
            for i0 in range(0, l_a, chunk_size):
                i1 = min(i0 + chunk_size, l_a)
                a_blk, ma_blk = a_f[:, i0:i1], ma_f[:, i0:i1]
                for j0 in range(0, l_b, chunk_size):
                    j1 = min(j0 + chunk_size, l_b)
                    b_blk, mb_blk = b_f[:, j0:j1], mb_f[:, j0:j1]
                    k_blk = torch.exp(-_pairwise_sq_dist(a_blk, b_blk) * inv_two_sigma_sq)
                    mask_blk = ma_blk.unsqueeze(2) * mb_blk.unsqueeze(1)
                    if exclude_diagonal and i0 == j0:
                        eye = torch.eye(i1 - i0, dtype=torch.float32, device=a.device).unsqueeze(0)
                        mask_blk = mask_blk * (1.0 - eye)
                    w_blk = k_blk * mask_blk
                    if need_a:
                        row_sum = w_blk.sum(dim=2, keepdim=True)
                        grad_a[:, i0:i1] += scale * (row_sum * a_blk - torch.bmm(w_blk, b_blk))
                    if need_b:
                        col_sum = w_blk.sum(dim=1).unsqueeze(-1)
                        grad_b[:, j0:j1] += scale * (
                            col_sum * b_blk - torch.bmm(w_blk.transpose(1, 2), a_blk)
                        )
        return (
            grad_a.to(a.dtype) if grad_a is not None else None,
            None,
            grad_b.to(b.dtype) if grad_b is not None else None,
            None,
            None,
            None,
            None,
        )


def _tiled_rbf_kernel_sum(
    a: torch.Tensor,
    m_a: torch.Tensor,
    b: torch.Tensor,
    m_b: torch.Tensor,
    *,
    inv_two_sigma_sq: float,
    chunk_size: int | None,
    exclude_diagonal: bool,
) -> torch.Tensor:
    """Exact differentiable sum_{i,j} m_a[i] m_b[j] exp(-||a[i]-b[j]||^2 / (2 sigma^2)).

    Evaluates forward and analytic backward in ``(chunk_size, chunk_size)`` tiles whenever
    ``max(L_a, L_b) > chunk_size`` so long video token sequences stay bounded at
    ``O(B * (L_a + L_b) * D + B * chunk_size^2)`` memory with identical values and gradients.
    """
    l_a, l_b = a.shape[1], b.shape[1]
    if chunk_size is None or (l_a <= chunk_size and l_b <= chunk_size):
        k = torch.exp(-_pairwise_sq_dist(a, b) * inv_two_sigma_sq)
        mask = m_a.unsqueeze(2) * m_b.unsqueeze(1)
        if exclude_diagonal:
            eye = torch.eye(l_a, dtype=torch.float32, device=a.device).unsqueeze(0)
            mask = mask * (1.0 - eye)
        return (k * mask).sum(dim=(1, 2))

    return _TiledRbfKernelSumFn.apply(
        a, m_a, b, m_b, inv_two_sigma_sq, chunk_size, exclude_diagonal
    )


def _rbf_mmd_sq(
    x: torch.Tensor,
    m_x: torch.Tensor,
    y: torch.Tensor,
    m_y: torch.Tensor,
    *,
    rbf_sigma: float,
    unbiased: bool,
    chunk_size: int | None,
) -> torch.Tensor:
    """Compute per-batch RBF MMD^2 between masked token clouds ``x`` and ``y``."""
    n_x = m_x.sum(dim=1)
    n_y = m_y.sum(dim=1)
    min_tokens = 2.0 if unbiased else 1.0
    if torch.any(n_x < min_tokens) or torch.any(n_y < min_tokens):
        raise ValueError(
            f"RBF patch_mmd_loss (unbiased={unbiased}) requires >= {int(min_tokens)} valid tokens "
            f"per sample; received real={n_x.detach().cpu().tolist()}, "
            f"fake={n_y.detach().cpu().tolist()}"
        )

    # Shift both clouds by a detached shared midpoint to eliminate catastrophic cancellation
    # in ||a||^2 + ||b||^2 - 2 a^T b while leaving all pairwise differences and gradients exact.
    mean_x = (x * m_x.unsqueeze(-1)).sum(dim=1) / n_x.unsqueeze(-1)
    mean_y = (y * m_y.unsqueeze(-1)).sum(dim=1) / n_y.unsqueeze(-1)
    center = (0.5 * (mean_x + mean_y)).detach().unsqueeze(1)
    xc = torch.where(m_x.unsqueeze(-1) > 0.0, x - center, 0.0)
    yc = torch.where(m_y.unsqueeze(-1) > 0.0, y - center, 0.0)

    inv_two_sigma_sq = 1.0 / (2.0 * rbf_sigma * rbf_sigma)
    sum_xx = _tiled_rbf_kernel_sum(
        xc,
        m_x,
        xc,
        m_x,
        inv_two_sigma_sq=inv_two_sigma_sq,
        chunk_size=chunk_size,
        exclude_diagonal=unbiased,
    )
    sum_yy = _tiled_rbf_kernel_sum(
        yc,
        m_y,
        yc,
        m_y,
        inv_two_sigma_sq=inv_two_sigma_sq,
        chunk_size=chunk_size,
        exclude_diagonal=unbiased,
    )
    sum_xy = _tiled_rbf_kernel_sum(
        xc,
        m_x,
        yc,
        m_y,
        inv_two_sigma_sq=inv_two_sigma_sq,
        chunk_size=chunk_size,
        exclude_diagonal=False,
    )

    denom_xx = n_x * (n_x - 1.0) if unbiased else n_x * n_x
    denom_yy = n_y * (n_y - 1.0) if unbiased else n_y * n_y
    term_xx = sum_xx / denom_xx
    term_yy = sum_yy / denom_yy
    term_xy = sum_xy / (n_x * n_y)
    return term_xx + term_yy - 2.0 * term_xy


def patch_mmd_loss(
    real: CapturedTokens,
    fake: CapturedTokens,
    *,
    kernel: MMDKernel = "linear",
    huber_c: float | None = 1e-3,
    rbf_sigma: float = 1.0,
    batch_level: bool = False,
    unbiased: bool = True,
    chunk_size: int | None = 1024,
) -> torch.Tensor:
    """Compute differentiable patch-level MMD feature matching loss.

    Args:
        real: Reference ``CapturedTokens`` ``(B, L_r, D)``.
        fake: Generated ``CapturedTokens`` ``(B, L_f, D)``.
        kernel: ``"linear"`` (SwD channel-RMS pseudo-Huber / MSE over masked spatial
            means: ``sqrt(mean_d((mu_f - mu_r)^2) + c^2) - c`` when ``huber_c`` is set,
            or ``mean_d((mu_f - mu_r)^2)`` when ``huber_c=None``) or ``"rbf"``
            (Gaussian kernel patch-cloud MMD^2).
        huber_c: Positive pseudo-Huber smoothing constant for ``kernel="linear"``;
            ``None`` selects pure mean squared error.
        rbf_sigma: Positive Gaussian bandwidth for ``kernel="rbf"``.
        batch_level: If ``True``, pool tokens across the batch dimension before
            computing MMD; if ``False``, compute per-sample MMD and average over ``B``.
        unbiased: Whether to drop diagonal self-pairs when ``kernel="rbf"``.
        chunk_size: Tile size for ``kernel="rbf"`` pairwise sums; ``None`` disables tiling.

    Returns:
        Scalar float32 loss tensor.
    """
    _validate_captured_pair(real, fake)
    if kernel not in ("linear", "rbf"):
        raise ValueError(f"invalid patch_mmd_loss kernel {kernel!r}; expected 'linear' or 'rbf'")
    if type(batch_level) is not bool:
        raise TypeError(f"expected bool for batch_level, received {type(batch_level).__name__}")
    if type(unbiased) is not bool:
        raise TypeError(f"expected bool for unbiased, received {type(unbiased).__name__}")
    if chunk_size is not None:
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError(f"chunk_size must be a positive int or None, received {chunk_size!r}")
    if huber_c is not None:
        if isinstance(huber_c, bool) or not isinstance(huber_c, (int, float)):
            raise TypeError(
                f"expected float or None for huber_c, received {type(huber_c).__name__}"
            )
        huber_c = float(huber_c)
        if not math.isfinite(huber_c) or huber_c <= 0.0:
            raise ValueError(f"huber_c must be finite and > 0 (or None), received {huber_c!r}")
    if isinstance(rbf_sigma, bool) or not isinstance(rbf_sigma, (int, float)):
        raise TypeError(f"expected float for rbf_sigma, received {type(rbf_sigma).__name__}")
    rbf_sigma = float(rbf_sigma)
    if not math.isfinite(rbf_sigma) or rbf_sigma <= 0.0:
        raise ValueError(f"rbf_sigma must be finite and > 0, received {rbf_sigma!r}")

    real_tokens, real_mask = _prepare_masked_tokens(real)
    fake_tokens, fake_mask = _prepare_masked_tokens(fake)
    if batch_level:
        real_tokens = real_tokens.reshape(1, -1, real_tokens.shape[-1])
        real_mask = real_mask.reshape(1, -1)
        fake_tokens = fake_tokens.reshape(1, -1, fake_tokens.shape[-1])
        fake_mask = fake_mask.reshape(1, -1)

    if kernel == "linear":
        mu_real, _ = _masked_mean(real_tokens, real_mask)
        mu_fake, _ = _masked_mean(fake_tokens, fake_mask)
        sq_err = (mu_fake - mu_real).pow(2).mean(dim=-1)
        if huber_c is None:
            return sq_err.mean()
        return (torch.sqrt(sq_err + huber_c * huber_c) - huber_c).mean()

    return _rbf_mmd_sq(
        real_tokens,
        real_mask,
        fake_tokens,
        fake_mask,
        rbf_sigma=rbf_sigma,
        unbiased=unbiased,
        chunk_size=chunk_size,
    ).mean()


def multi_tap_patch_mmd_loss(
    real_by_tap: Mapping[str, CapturedTokens],
    fake_by_tap: Mapping[str, CapturedTokens],
    taps: Sequence[ResolvedBackboneTap],
    *,
    kernel: MMDKernel = "linear",
    huber_c: float | None = 1e-3,
    rbf_sigma: float = 1.0,
    batch_level: bool = False,
    unbiased: bool = True,
    chunk_size: int | None = 1024,
) -> torch.Tensor:
    """Compute the normalized weighted average of ``patch_mmd_loss`` across resolved taps."""
    if not taps:
        raise ValueError("multi_tap_patch_mmd_loss requires at least one resolved tap")
    total_weight = 0.0
    weighted_terms: list[torch.Tensor] = []
    for tap in taps:
        if tap.name not in real_by_tap or tap.name not in fake_by_tap:
            raise KeyError(
                f"missing captured features for tap {tap.name!r} "
                f"(real keys={sorted(real_by_tap)}, fake keys={sorted(fake_by_tap)})"
            )
        loss = patch_mmd_loss(
            real_by_tap[tap.name],
            fake_by_tap[tap.name],
            kernel=kernel,
            huber_c=huber_c,
            rbf_sigma=rbf_sigma,
            batch_level=batch_level,
            unbiased=unbiased,
            chunk_size=chunk_size,
        )
        weighted_terms.append(loss * tap.config.weight)
        total_weight += tap.config.weight
    return torch.stack(weighted_terms).sum() / total_weight
