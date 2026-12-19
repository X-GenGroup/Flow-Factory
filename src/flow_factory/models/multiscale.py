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

"""Model-agnostic multi-scale geometry, generalized separable jump operators, and adapter surface.

Implements three clean separation boundaries:
1. Pure-math cross-scale operators:
   - Generalized linear separable jump renoising (``SeparableJump``) supporting
     ``nearest``, exact fractional-overlap ``area``, polar-factor ``tight_frame``,
     and the continuous spectral-equalization family ``area_beta`` (Theorem 4.1
     and Propositions 5.1/5.3/5.5 in ``jump-renoise-general-ratio``), with an
     automatic O(HW) zero-``eigh`` fast path for exact integer scale ratios.
   - Clean ``x0_hat`` upsampling + fresh re-noising (``renoise_upscaled_clean``)
     for SwD-style progressive distillation across arbitrary scale ratios.
2. Immutable multi-scale schedule domain types (``ScaleGeometry``,
   ``JumpOperatorSpec``, ``ScaleStage``, ``ScaleSchedule``).
3. Pure-geometry ``MultiScaleSurface`` declared on ``BaseAdapter`` subclasses,
   separating model layout / dynamic RoPE reconstruction from algorithm-level
   probabilistic transition rules.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from ..hparams.training_args._multiscale import (
    VALID_CLEAN_UPSAMPLE_MODES,
    VALID_JUMP_UPSAMPLE_MODES,
    VALID_TRANSITION_MODES,
    CleanUpsampleMode,
    JumpOperatorSpec,
    JumpUpsampleMode,
    ScaleGeometry,
    ScaleSchedule,
    ScaleStage,
    TransitionMode,
)
from ..hparams.training_args._multiscale import require_finite_float as _require_finite_float
from ..hparams.training_args._multiscale import require_pos_int as _require_pos_int
from ..samples import LatentState, StackedSampleBatch
from .parallelism.plan import sequence_parallel_enabled

SpatialTransformFn = Callable[[torch.Tensor, Tuple[int, int]], torch.Tensor]


GeneratorLike = Optional[Union[torch.Generator, Sequence[torch.Generator]]]


def randn_for_generator(
    shape: Tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: GeneratorLike,
) -> torch.Tensor:
    """Draw standard normal noise safely for a single or per-sample sequence of generators."""
    if generator is None:
        return torch.randn(shape, device=device, dtype=dtype)
    if isinstance(generator, (list, tuple)):
        if not shape or len(generator) != shape[0]:
            raise ValueError(
                f"per-sample generator list length {len(generator)} must match batch size "
                f"shape[0]={shape[0] if shape else None}"
            )
        return torch.stack(
            [
                randn_for_generator(shape[1:], device=device, dtype=dtype, generator=row_gen)
                for row_gen in generator
            ],
            dim=0,
        )
    gen_device = getattr(generator, "device", None)
    if gen_device is not None and gen_device.type != device.type:
        return torch.randn(shape, generator=generator, device=gen_device, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
    return torch.randn(shape, generator=generator, device=device, dtype=torch.float32).to(
        dtype=dtype
    )


def batch_size_from_mapping(batch: Mapping[str, Any]) -> int:
    """Determine batch size ``B`` from a collated dataset mapping or ``StackedSampleBatch``."""
    samples = getattr(batch, "samples", None)
    if samples is not None:
        return len(samples)
    for value in batch.values():
        if isinstance(value, torch.Tensor) and value.ndim >= 1:
            return int(value.shape[0])
        if isinstance(value, (list, tuple)) and value:
            return len(value)
    raise ValueError("cannot infer batch size from empty batch mapping")


# ---------------------------------------------------------------------------
# Pure linear separable 1D / 2D resampling & generalized jump operators
# ---------------------------------------------------------------------------


def area_matrix_1d(source_len: int, target_len: int) -> torch.Tensor:
    """Exact fractional-overlap box-filter matrix ``[target_len, source_len]`` in float64.

    Every row sums to 1 (constant-preserving) and every column sums to
    ``target_len / source_len`` (mean-preserving). Works for both upsampling
    (``target_len >= source_len``) and downsampling (``target_len <= source_len``).
    """
    _require_pos_int(source_len, "source_len")
    _require_pos_int(target_len, "target_len")
    matrix = torch.zeros((target_len, source_len), dtype=torch.float64)
    scale = source_len / target_len
    for target_index in range(target_len):
        left = target_index * scale
        right = (target_index + 1) * scale
        first_src = max(0, int(math.floor(left)))
        last_src = min(source_len, int(math.ceil(right)))
        for source_index in range(first_src, last_src):
            overlap = max(0.0, min(right, source_index + 1.0) - max(left, float(source_index)))
            if overlap > 0.0:
                matrix[target_index, source_index] = overlap / scale
    return matrix


def nearest_matrix_1d(source_len: int, target_len: int) -> torch.Tensor:
    """Nearest-neighbour replication matrix ``[target_len, source_len]`` in float64."""
    _require_pos_int(source_len, "source_len")
    _require_pos_int(target_len, "target_len")
    if target_len < source_len:
        raise ValueError(
            f"nearest upsampling requires target_len >= source_len, got {source_len}->{target_len}"
        )
    matrix = torch.zeros((target_len, source_len), dtype=torch.float64)
    for target_index in range(target_len):
        matrix[target_index, (target_index * source_len) // target_len] = 1.0
    return matrix


def partial_equalize_area_matrix_1d(
    source_len: int,
    target_len: int,
    beta: float,
) -> torch.Tensor:
    """Construct ``U_beta = U_0 (G_0 / r)^(-beta / 2)`` in float64 (``beta in [0, 1]``).

    ``beta = 0`` yields exact area interpolation; ``beta = 1`` yields the Frobenius-nearest
    tight frame (polar factor of ``area_matrix_1d``) satisfying ``U^T U = (target/source) I``,
    ``U 1 = 1``, and ``1^T U = (target/source) 1^T``.
    """
    _require_pos_int(source_len, "source_len")
    _require_pos_int(target_len, "target_len")
    if target_len < source_len:
        raise ValueError(
            f"area spectral equalization requires target_len >= source_len, got {source_len}->{target_len}"
        )
    beta = _require_finite_float(beta, "beta")
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"expected beta in [0, 1], received {beta!r}")
    base = area_matrix_1d(source_len, target_len)
    if beta == 0.0 or target_len % source_len == 0:
        return base
    ratio = target_len / source_len
    gram = (base.T @ base) / ratio
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    if float(eigenvalues.min().item()) <= 1e-12:
        raise ValueError(
            f"area Gram matrix is singular for {source_len}->{target_len} "
            f"(min eigenvalue {float(eigenvalues.min().item()):.3e})"
        )
    inv_power = (eigenvectors * eigenvalues.pow(-0.5 * beta)) @ eigenvectors.T
    return base @ inv_power


def build_upsample_matrix_1d(
    source_len: int,
    target_len: int,
    spec: JumpOperatorSpec,
) -> torch.Tensor:
    """Build the 1D upsampling matrix ``[target_len, source_len]`` in float64."""
    if spec.upsample == "nearest":
        return nearest_matrix_1d(source_len, target_len)
    beta = spec.effective_beta
    assert beta is not None
    return partial_equalize_area_matrix_1d(source_len, target_len, beta)


class SeparableJump:
    """Exact separable 2D cross-scale jump operator ``U = U_h (x) U_w``.

    Implements Theorem 4.1 in Flow-Factory's sigma-is-noise convention:
    ``sigma_start*(sigma_exit) = rho * sigma_exit / (1 + (rho - 1) * sigma_exit)``,
    ``kappa = (1 - sigma_start) / (1 - sigma_exit)``, and corrective noise
    ``xi ~ N(0, sigma_start^2 I - kappa^2 sigma_exit^2 U U^T)``.

    For exact integer scale ratios (``H % h == 0`` and ``W % w == 0``), all four
    operator modes (``nearest``, ``area``, ``tight_frame``, ``area_beta``) are
    mathematically identical block copies and automatically take an O(HW)
    block-projection fast path without eigendecomposition.
    """

    def __init__(
        self,
        source_hw: Tuple[int, int],
        target_hw: Tuple[int, int],
        spec: JumpOperatorSpec = JumpOperatorSpec(),
    ) -> None:
        h, w = _require_pos_int(source_hw[0], "source_h"), _require_pos_int(
            source_hw[1], "source_w"
        )
        H, W = _require_pos_int(target_hw[0], "target_h"), _require_pos_int(
            target_hw[1], "target_w"
        )
        if H < h or W < w:
            raise ValueError(
                f"SeparableJump requires non-decreasing spatial grid, got {(h, w)} -> {(H, W)}"
            )
        if not isinstance(spec, JumpOperatorSpec):
            raise TypeError(f"expected JumpOperatorSpec, received {type(spec).__name__}")
        self.source_hw = (h, w)
        self.target_hw = (H, W)
        self.spec = spec
        self.is_exact_integer_block_copy = (H % h == 0) and (W % w == 0)
        self._block_h = H // h if self.is_exact_integer_block_copy else 0
        self._block_w = W // w if self.is_exact_integer_block_copy else 0

        if self.is_exact_integer_block_copy:
            self.lambda_max = float(self._block_h * self._block_w)
            self.rho = math.sqrt(self.lambda_max)
            self._up_h: Optional[torch.Tensor] = None
            self._up_w: Optional[torch.Tensor] = None
            self._down_h: Optional[torch.Tensor] = None
            self._down_w: Optional[torch.Tensor] = None
            self._eig_h: Optional[torch.Tensor] = None
            self._eig_w: Optional[torch.Tensor] = None
            self._basis_h: Optional[torch.Tensor] = None
            self._basis_w: Optional[torch.Tensor] = None
        else:
            up_h = build_upsample_matrix_1d(h, H, spec)
            up_w = build_upsample_matrix_1d(w, W, spec)
            down_h = area_matrix_1d(H, h)
            down_w = area_matrix_1d(W, w)
            eig_h, basis_h = torch.linalg.eigh(up_h @ up_h.T)
            eig_w, basis_w = torch.linalg.eigh(up_w @ up_w.T)
            eig_h = eig_h.clamp_min(0.0)
            eig_w = eig_w.clamp_min(0.0)
            self.lambda_max = float((eig_h.max() * eig_w.max()).item())
            self.rho = math.sqrt(self.lambda_max)
            self._up_h = up_h.float()
            self._up_w = up_w.float()
            self._down_h = down_h.float()
            self._down_w = down_w.float()
            self._eig_h = eig_h.float()
            self._eig_w = eig_w.float()
            self._basis_h = basis_h.float()
            self._basis_w = basis_w.float()

    def optimal_start_sigma(self, exit_sigma: float) -> float:
        """Minimum feasible fine-stage entry noise ``sigma_start*(exit_sigma)``."""
        e = _require_finite_float(exit_sigma, "exit_sigma")
        if not (0.0 < e < 1.0):
            raise ValueError(f"expected exit_sigma in (0, 1), received {e!r}")
        return (self.rho * e) / (1.0 + (self.rho - 1.0) * e)

    def coarse_exit_sigma(self, start_sigma: float) -> float:
        """Inverse relation: coarse exit noise corresponding to boundary ``start_sigma``."""
        s = _require_finite_float(start_sigma, "start_sigma")
        if not (0.0 < s < 1.0):
            raise ValueError(f"expected start_sigma in (0, 1), received {s!r}")
        return s / (self.rho - (self.rho - 1.0) * s)

    def up(self, latent: torch.Tensor) -> torch.Tensor:
        """Upsample ``(..., h, w) -> (..., H, W)`` with the configured linear operator ``U``."""
        if latent.ndim < 2 or tuple(latent.shape[-2:]) != self.source_hw:
            raise ValueError(
                f"SeparableJump.up expected trailing spatial shape {self.source_hw}, "
                f"received {tuple(latent.shape)}"
            )
        if self.is_exact_integer_block_copy:
            out = latent
            if self._block_h > 1:
                out = out.repeat_interleave(self._block_h, dim=-2)
            if self._block_w > 1:
                out = out.repeat_interleave(self._block_w, dim=-1)
            return out
        assert self._up_h is not None and self._up_w is not None
        with torch.amp.autocast(device_type=latent.device.type, enabled=False):
            up_h = self._up_h.to(device=latent.device, dtype=torch.float32)
            up_w = self._up_w.to(device=latent.device, dtype=torch.float32)
            return torch.einsum("Hh,...hw,Ww->...HW", up_h, latent.float(), up_w).to(latent.dtype)

    def down(self, latent: torch.Tensor) -> torch.Tensor:
        """Downsample ``(..., H, W) -> (..., h, w)`` using exact area box averaging."""
        if latent.ndim < 2 or tuple(latent.shape[-2:]) != self.target_hw:
            raise ValueError(
                f"SeparableJump.down expected trailing spatial shape {self.target_hw}, "
                f"received {tuple(latent.shape)}"
            )
        with torch.amp.autocast(device_type=latent.device.type, enabled=False):
            if self.is_exact_integer_block_copy:
                h, w = self.source_hw
                prefix = latent.shape[:-2]
                return (
                    latent.float()
                    .reshape(*prefix, h, self._block_h, w, self._block_w)
                    .mean(dim=(-3, -1))
                    .to(latent.dtype)
                )
            assert self._down_h is not None and self._down_w is not None
            down_h = self._down_h.to(device=latent.device, dtype=torch.float32)
            down_w = self._down_w.to(device=latent.device, dtype=torch.float32)
            return torch.einsum("hH,...HW,wW->...hw", down_h, latent.float(), down_w).to(
                latent.dtype
            )

    def corrective_noise(
        self,
        shape: Tuple[int, ...],
        *,
        start_sigma: float,
        exit_sigma: float,
        device: torch.device,
        dtype: torch.dtype,
        generator: GeneratorLike = None,
    ) -> torch.Tensor:
        """Sample corrective Gaussian ``xi`` matching Theorem 4.1(b)/(c) covariance."""
        if len(shape) < 2 or tuple(shape[-2:]) != self.target_hw:
            raise ValueError(
                f"corrective_noise expected trailing spatial shape {self.target_hw}, received {shape}"
            )
        s = _require_finite_float(start_sigma, "start_sigma")
        e = _require_finite_float(exit_sigma, "exit_sigma")
        if not (0.0 < s < 1.0) or not (0.0 < e < 1.0):
            raise ValueError(
                f"expected start_sigma and exit_sigma in (0, 1), received start={s!r}, exit={e!r}"
            )
        min_start = self.optimal_start_sigma(e)
        if s + 1e-9 * max(1.0, min_start) < min_start:
            raise ValueError(
                f"infeasible corrective noise: start_sigma={s:.6f} < optimal_start_sigma="
                f"{min_start:.6f} for exit_sigma={e:.6f} and rho={self.rho:.6f}"
            )
        kappa = (1.0 - s) / (1.0 - e)
        cov_ratio = (kappa * e / s) ** 2  # <= 1 / lambda_max

        raw = randn_for_generator(shape, device=device, dtype=torch.float32, generator=generator)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            if self.is_exact_integer_block_copy:
                block_mean = self.up(self.down(raw))
                detail = raw - block_mean
                mean_scale = math.sqrt(max(0.0, 1.0 - cov_ratio * self.lambda_max))
                return (s * (mean_scale * block_mean + detail)).to(dtype)

            assert (
                self._eig_h is not None
                and self._eig_w is not None
                and self._basis_h is not None
                and self._basis_w is not None
            )
            eig_outer = torch.outer(self._eig_h, self._eig_w) * cov_ratio
            noise_scale = (1.0 - eig_outer).clamp_min(0.0).sqrt().to(device=device)
            basis_h = self._basis_h.to(device=device, dtype=torch.float32)
            basis_w = self._basis_w.to(device=device, dtype=torch.float32)
            coeff = torch.einsum("Hi,...HW,Wj->...ij", basis_h, raw, basis_w) * noise_scale
            xi = s * torch.einsum("Hi,...ij,Wj->...HW", basis_h, coeff, basis_w)
            return xi.to(dtype)

    def jump(
        self,
        coarse_latent: torch.Tensor,
        *,
        exit_sigma: float,
        start_sigma: Optional[float] = None,
        generator: GeneratorLike = None,
    ) -> Tuple[torch.Tensor, float]:
        """Lift a coarse noisy state at ``exit_sigma`` to fine noisy state at ``start_sigma``."""
        resolved_start = (
            self.optimal_start_sigma(exit_sigma) if start_sigma is None else float(start_sigma)
        )
        kappa = (1.0 - resolved_start) / (1.0 - exit_sigma)
        with torch.amp.autocast(device_type=coarse_latent.device.type, enabled=False):
            upsampled = self.up(coarse_latent.float())
            xi = self.corrective_noise(
                tuple(upsampled.shape),
                start_sigma=resolved_start,
                exit_sigma=exit_sigma,
                device=upsampled.device,
                dtype=torch.float32,
                generator=generator,
            )
            return (kappa * upsampled + xi).to(coarse_latent.dtype), resolved_start


@functools.lru_cache(maxsize=256)
def get_separable_jump(
    source_hw: Tuple[int, int],
    target_hw: Tuple[int, int],
    spec: JumpOperatorSpec = JumpOperatorSpec(),
) -> SeparableJump:
    """Return a cached, deterministic ``SeparableJump`` for ``source_hw -> target_hw``."""
    return SeparableJump(source_hw, target_hw, spec)


def resample_spatial_grid(
    tensor: torch.Tensor,
    target_hw: Tuple[int, int],
    *,
    mode: CleanUpsampleMode = "area",
) -> torch.Tensor:
    """Resample trailing spatial dims ``(..., H, W) -> (..., target_h, target_w)``.

    ``mode='area'`` uses exact fractional-overlap box filtering (matching
    ``area_matrix_1d``) for arbitrary rational ratios in both directions.
    ``bicubic``/``bilinear``/``nearest`` delegate to ``F.interpolate`` on
    flattened leading dimensions so 4D images and 5D videos share one code path.
    """
    if tensor.ndim < 2:
        raise ValueError(f"expected tensor with ndim >= 2, received shape {tuple(tensor.shape)}")
    target_h = _require_pos_int(target_hw[0], "target_h")
    target_w = _require_pos_int(target_hw[1], "target_w")
    if mode not in VALID_CLEAN_UPSAMPLE_MODES:
        raise ValueError(
            f"invalid spatial resample mode {mode!r}; "
            f"expected one of {sorted(VALID_CLEAN_UPSAMPLE_MODES)}"
        )
    src_h, src_w = int(tensor.shape[-2]), int(tensor.shape[-1])
    if (src_h, src_w) == (target_h, target_w):
        return tensor
    if mode == "area":
        with torch.amp.autocast(device_type=tensor.device.type, enabled=False):
            mat_h = area_matrix_1d(src_h, target_h).to(device=tensor.device, dtype=torch.float32)
            mat_w = area_matrix_1d(src_w, target_w).to(device=tensor.device, dtype=torch.float32)
            return torch.einsum("Hh,...hw,Ww->...HW", mat_h, tensor.float(), mat_w).to(tensor.dtype)

    prefix = tensor.shape[:-2]
    flat = tensor.reshape(-1, 1, src_h, src_w)
    interp_dtype = flat.dtype if flat.dtype in (torch.float32, torch.float64) else torch.float32
    kwargs: dict[str, Any] = {"size": (target_h, target_w), "mode": mode}
    if mode in ("bilinear", "bicubic"):
        kwargs["align_corners"] = False
    with torch.amp.autocast(device_type=tensor.device.type, enabled=False):
        resized = F.interpolate(flat.to(interp_dtype), **kwargs)
    return resized.reshape(*prefix, target_h, target_w).to(tensor.dtype)


def resample_binary_mask(mask: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Resample trailing spatial dims of a binary/float mask using nearest-neighbour only."""
    if mask.ndim < 2 or tuple(mask.shape[-2:]) == target_hw:
        return mask
    is_bool = mask.dtype == torch.bool
    resized = resample_spatial_grid(mask.float(), target_hw, mode="nearest")
    return resized.to(torch.bool) if is_bool else resized.to(mask.dtype)


def renoise_upscaled_clean(
    x0_hat: torch.Tensor,
    target_hw: Tuple[int, int],
    *,
    sigma_next: float,
    mode: CleanUpsampleMode = "bicubic",
    generator: GeneratorLike = None,
) -> torch.Tensor:
    """SwD-style stage jump: upscale clean ``x0_hat`` and re-noise with fresh i.i.d. Gaussian."""
    sigma = _require_finite_float(sigma_next, "sigma_next")
    if not (0.0 <= sigma <= 1.0):
        raise ValueError(f"expected sigma_next in [0, 1], received {sigma!r}")
    upscaled = resample_spatial_grid(x0_hat, target_hw, mode=mode)
    if sigma == 0.0:
        return upscaled
    noise = randn_for_generator(
        tuple(upscaled.shape),
        device=upscaled.device,
        dtype=torch.float32,
        generator=generator,
    )
    return ((1.0 - sigma) * upscaled.float() + sigma * noise).to(x0_hat.dtype)


def default_restore_conditioned_state(
    _adapter: Any,
    state: LatentState,
    stage_batch: StackedSampleBatch,
    _geometry: ScaleGeometry,
    *,
    anchor_state: Optional[LatentState] = None,
) -> LatentState:
    """Restore fixed conditioned coordinates where ``active_masks == False``.

    Prefers explicit ``stage_batch['latent_condition']`` when present (supporting both
    full-shape and single-frame ``(B, C, 1, H, W)`` broadcast conditions), falling back to
    ``anchor_state`` (captured from the initial conditioned state and resampled to the
    current stage). Raises ``ValueError`` when a component has inactive coordinates without
    any matching condition or anchor tensor.
    """
    if state.active_masks is None:
        return state
    condition = stage_batch.get("latent_condition")
    new_components = dict(state.components)
    for comp, mask in state.active_masks.items():
        tensor = new_components[comp]
        bool_mask = mask.to(device=tensor.device, dtype=torch.bool)
        if bool(bool_mask.all().item()):
            continue
        cond_aligned: Optional[torch.Tensor] = None
        if isinstance(condition, torch.Tensor):
            if tuple(condition.shape) == tuple(tensor.shape):
                cond_aligned = condition
            elif (
                condition.ndim == 5
                and tensor.ndim == 5
                and condition.shape[0] == tensor.shape[0]
                and condition.shape[1] == tensor.shape[1]
                and condition.shape[2] == 1
                and condition.shape[3:] == tensor.shape[3:]
            ):
                cond_aligned = condition.expand_as(tensor)
        if cond_aligned is None and anchor_state is not None and comp in anchor_state.components:
            cand = anchor_state.components[comp]
            if tuple(cand.shape) == tuple(tensor.shape):
                cond_aligned = cand
        if cond_aligned is None:
            raise ValueError(
                f"component {comp!r} has inactive conditioned coordinates "
                f"(active_mask has False entries) but neither anchor_state nor "
                f"stage_batch['latent_condition'] matches shape {tuple(tensor.shape)}"
            )
        new_components[comp] = torch.where(
            bool_mask, tensor, cond_aligned.to(device=tensor.device, dtype=tensor.dtype)
        )
    return LatentState(new_components, active_masks=state.active_masks)


# ---------------------------------------------------------------------------
# Pure-geometry Adapter MultiScaleSurface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiScaleSurface:
    """Adapter-owned geometric layout codec, dynamic RoPE builder, and pre-load validator.

    Model adapters declare ONLY geometry and native latent packing/unpacking here;
    they never hardcode algorithm transition rules (``area`` / ``tight_frame`` / ``bicubic``).
    """

    spatial_components: Tuple[str, ...]
    apply_spatial_transform: Callable[
        [Any, LatentState, ScaleGeometry, ScaleGeometry, SpatialTransformFn],
        LatentState,
    ]
    build_scale_forward_context: Callable[
        [Any, StackedSampleBatch, ScaleGeometry],
        StackedSampleBatch,
    ]
    validate_scale_geometry: Callable[[type, ScaleGeometry, int, int], None]
    resolve_latent_grid: Callable[[Any, ScaleGeometry], Tuple[int, int]]
    non_spatial_components: Tuple[str, ...] = ()
    supports_independent_non_spatial_clock: bool = False
    restore_conditioned_state: Optional[
        Callable[[Any, LatentState, StackedSampleBatch, ScaleGeometry], LatentState]
    ] = None
    prepare_stage_condition: Optional[Callable[[Any, Any, ScaleGeometry, int], Any]] = None
    resolve_effective_schedule: Optional[
        Callable[[Any, ScaleSchedule, Mapping[str, Any]], ScaleSchedule]
    ] = None
    eval_init_at_target_geometry: bool = False

    def __post_init__(self) -> None:
        if not self.spatial_components:
            raise ValueError("MultiScaleSurface.spatial_components must be non-empty")
        overlap = set(self.spatial_components) & set(self.non_spatial_components)
        if overlap:
            raise ValueError(
                f"MultiScaleSurface components cannot be both spatial and non-spatial: {sorted(overlap)}"
            )


def validate_multiscale_schedule_for_adapter_class(
    adapter_cls: type,
    schedule: ScaleSchedule,
    *,
    tp_size: int = 1,
    cp_size: int = 1,
    sequence_parallel: Optional[bool] = None,
) -> None:
    """Validate every stage of ``schedule`` against an adapter class before loading weights."""
    surface = getattr(adapter_cls, "multiscale_surface", None)
    if not isinstance(surface, MultiScaleSurface):
        raise ValueError(
            f"{adapter_cls.__name__} does not declare a multiscale_surface and does not "
            "support multi-scale training or progressive sampling"
        )
    _require_pos_int(tp_size, "tp_size")
    _require_pos_int(cp_size, "cp_size")
    if sequence_parallel is not None and type(sequence_parallel) is not bool:
        raise TypeError(
            "expected bool or None for sequence_parallel, received "
            f"{type(sequence_parallel).__name__}"
        )
    # Only require token-axis divisibility by tp_size when sequence parallelism actually
    # shards tokens across TP ranks for this adapter (preserving None -> adapter default).
    token_tp_size = (
        tp_size if tp_size > 1 and sequence_parallel_enabled(adapter_cls, sequence_parallel) else 1
    )
    for index, stage in enumerate(schedule.stages):
        try:
            surface.validate_scale_geometry(adapter_cls, stage.geometry, token_tp_size, cp_size)
        except ValueError as exc:
            raise ValueError(
                f"scale_schedule[{index}] invalid for {adapter_cls.__name__}: {exc}"
            ) from exc


def _validate_loaded_adapter_parallel_tokens(
    adapter: Any,
    schedule: ScaleSchedule,
    latent_grids: Sequence[Tuple[int, int]],
) -> None:
    """Re-verify TP/CP token divisibility against loaded patch and temporal strides."""
    config = getattr(adapter, "config", None)
    par = getattr(config, "parallelism_args", None)
    if par is None:
        return
    tp_size = int(getattr(par, "effective_tensor_parallel_size", 1) or 1)
    cp_size = int(getattr(par, "effective_context_parallel_size", 1) or 1)
    sp = getattr(par, "sequence_parallel", None)
    token_tp = tp_size if (tp_size > 1 and sequence_parallel_enabled(adapter, sp)) else 1
    divisor = token_tp * cp_size
    if divisor <= 1:
        return
    pipeline = getattr(adapter, "pipeline", None)
    tx = getattr(pipeline, "transformer", None)
    patch = getattr(getattr(tx, "config", None), "patch_size", None)
    if isinstance(patch, int) and patch > 0:
        ph, pw, pt = patch, patch, 1
    elif isinstance(patch, (tuple, list)) and len(patch) >= 2:
        ph, pw = int(patch[-2]), int(patch[-1])
        pt = int(patch[-3]) if len(patch) >= 3 else 1
    else:
        return
    t_scale = getattr(pipeline, "vae_scale_factor_temporal", None)
    for idx, (stage, (h_lat, w_lat)) in enumerate(zip(schedule.stages, latent_grids)):
        if h_lat % ph != 0 or w_lat % pw != 0:
            raise ValueError(
                f"scale_schedule[{idx}] latent grid {(h_lat, w_lat)} not divisible by loaded "
                f"patch_size={(ph, pw)} for {type(adapter).__name__}"
            )
        h_tok, w_tok = h_lat // ph, w_lat // pw
        if stage.geometry.num_frames is not None and isinstance(t_scale, int) and t_scale > 0:
            f_lat = (stage.geometry.num_frames - 1) // t_scale + 1
            f_tok = max(1, f_lat // max(pt, 1))
        else:
            f_tok = 1
        total = f_tok * h_tok * w_tok
        if total % divisor != 0:
            raise ValueError(
                f"scale_schedule[{idx}] loaded token count {total} "
                f"(grid={(f_tok, h_tok, w_tok)}) is not divisible by "
                f"effective token parallel divisor {divisor} (tp={tp_size}, sp={sp!r}, "
                f"cp={cp_size}) for {type(adapter).__name__}"
            )


def resolve_schedule_for_adapter(adapter: Any, schedule: ScaleSchedule) -> ScaleSchedule:
    """Resolve ``'auto'`` stage sigmas using ``adapter.multiscale_surface.resolve_latent_grid``."""
    surface = getattr(adapter, "multiscale_surface", None)
    if not isinstance(surface, MultiScaleSurface):
        raise ValueError(f"{type(adapter).__name__} does not declare a multiscale_surface")
    latent_grids = [
        surface.resolve_latent_grid(adapter, stage.geometry) for stage in schedule.stages
    ]
    _validate_loaded_adapter_parallel_tokens(adapter, schedule, latent_grids)
    return schedule.resolve_for_latent_grids(latent_grids)


def resolve_effective_schedule_for_batch(
    adapter: Any,
    schedule: ScaleSchedule,
    batch: Mapping[str, Any],
) -> ScaleSchedule:
    """Resolve per-batch effective stage geometries when an adapter derives aspect ratio."""
    surface = getattr(adapter, "multiscale_surface", None)
    if isinstance(surface, MultiScaleSurface) and surface.resolve_effective_schedule is not None:
        effective = surface.resolve_effective_schedule(adapter, schedule, batch)
        return resolve_schedule_for_adapter(adapter, effective)
    return schedule


# ---------------------------------------------------------------------------
# Reusable MultiScaleSurface builders for common Flow-Factory layouts
# ---------------------------------------------------------------------------


def clone_batch_with_updates(
    batch: StackedSampleBatch,
    updates: Mapping[str, Any],
) -> StackedSampleBatch:
    """Return a shallow-copied ``StackedSampleBatch`` with updated scale-dependent fields."""
    new_samples = [
        (
            replace(
                sample,
                height=updates.get("height", sample.height),
                width=updates.get("width", sample.width),
            )
            if hasattr(sample, "height") and hasattr(sample, "width")
            else sample
        )
        for sample in batch.samples
    ]
    copied = StackedSampleBatch(new_samples)
    for key, value in batch.items():
        copied[key] = value
    for key, value in updates.items():
        copied[key] = value
    return copied


def make_divisibility_validator(
    *,
    spatial_multiple: int,
    token_stride: int,
    temporal_stride: Optional[int] = None,
) -> Callable[[type, ScaleGeometry, int, int], None]:
    """Build a static validator checking VAE/patch multiples and TP*CP divisibility."""

    def validate(adapter_cls: type, geometry: ScaleGeometry, tp_size: int, cp_size: int) -> None:
        if geometry.height % spatial_multiple != 0 or geometry.width % spatial_multiple != 0:
            raise ValueError(
                f"geometry {(geometry.height, geometry.width)} must be divisible by "
                f"spatial_multiple={spatial_multiple} for {adapter_cls.__name__}"
            )
        if temporal_stride is not None and geometry.num_frames is not None:
            if (geometry.num_frames - 1) % temporal_stride != 0:
                raise ValueError(
                    f"num_frames={geometry.num_frames} must satisfy "
                    f"(num_frames - 1) % {temporal_stride} == 0 for {adapter_cls.__name__}"
                )
        h_tok = geometry.height // token_stride
        w_tok = geometry.width // token_stride
        if h_tok < 1 or w_tok < 1:
            raise ValueError(
                f"geometry {(geometry.height, geometry.width)} yields empty token grid "
                f"({h_tok}, {w_tok}) at token_stride={token_stride}"
            )
        f_tok = (
            1
            if temporal_stride is None or geometry.num_frames is None
            else (geometry.num_frames - 1) // temporal_stride + 1
        )
        total_tokens = f_tok * h_tok * w_tok
        parallel_divisor = tp_size * cp_size
        if parallel_divisor > 1 and total_tokens % parallel_divisor != 0:
            raise ValueError(
                f"token count {total_tokens} (grid={(f_tok, h_tok, w_tok)}) is not divisible by "
                f"tp_size * cp_size = {parallel_divisor} for {adapter_cls.__name__}"
            )

    return validate


def make_grid_multiscale_surface(
    *,
    vae_scale_attr: str = "vae_scale_factor",
    spatial_multiple: int = 16,
    token_stride: int = 16,
    temporal_stride: Optional[int] = None,
    component_name: str = "latent",
    check_transformer_patch_size: bool = False,
) -> MultiScaleSurface:
    """Build a ``MultiScaleSurface`` for 4D ``(B, C, H, W)`` or 5D ``(B, C, F, H, W)`` grids."""

    def resolve_grid(adapter: Any, geometry: ScaleGeometry) -> Tuple[int, int]:
        scale = int(getattr(adapter.pipeline, vae_scale_attr))
        if geometry.height % scale != 0 or geometry.width % scale != 0:
            raise ValueError(
                f"geometry {(geometry.height, geometry.width)} not divisible by VAE scale {scale}"
            )
        h_lat, w_lat = geometry.height // scale, geometry.width // scale
        if check_transformer_patch_size:
            transformer = getattr(adapter.pipeline, "transformer", None)
            patch_size = getattr(getattr(transformer, "config", None), "patch_size", None)
            if isinstance(patch_size, (tuple, list)) and len(patch_size) >= 2:
                ph, pw = int(patch_size[-2]), int(patch_size[-1])
                if h_lat % ph != 0 or w_lat % pw != 0:
                    raise ValueError(
                        f"latent grid {(h_lat, w_lat)} for geometry "
                        f"{(geometry.height, geometry.width)} is not divisible by "
                        f"transformer patch_size={(ph, pw)} (required pixel multiple "
                        f"{(scale * ph, scale * pw)})"
                    )
        return h_lat, w_lat

    def apply_transform(
        adapter: Any,
        state: LatentState,
        source_geometry: ScaleGeometry,
        target_geometry: ScaleGeometry,
        transform_fn: SpatialTransformFn,
    ) -> LatentState:
        del source_geometry
        target_hw = resolve_grid(adapter, target_geometry)
        new_components = dict(state.components)
        new_components[component_name] = transform_fn(state.components[component_name], target_hw)
        new_masks = None
        if state.active_masks is not None:
            new_masks = {
                k: (resample_binary_mask(v, target_hw) if k == component_name else v)
                for k, v in state.active_masks.items()
            }
        return LatentState(new_components, active_masks=new_masks)

    def build_context(
        adapter: Any,
        batch: StackedSampleBatch,
        target_geometry: ScaleGeometry,
    ) -> StackedSampleBatch:
        del adapter
        updates: dict[str, Any] = {
            "height": target_geometry.height,
            "width": target_geometry.width,
        }
        if target_geometry.num_frames is not None:
            updates["num_frames"] = target_geometry.num_frames
        return clone_batch_with_updates(batch, updates)

    return MultiScaleSurface(
        spatial_components=(component_name,),
        apply_spatial_transform=apply_transform,
        build_scale_forward_context=build_context,
        validate_scale_geometry=make_divisibility_validator(
            spatial_multiple=spatial_multiple,
            token_stride=token_stride,
            temporal_stride=temporal_stride,
        ),
        resolve_latent_grid=resolve_grid,
    )
