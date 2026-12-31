# Pyramid-Flow (Offline Multi-Scale Flow Matching)

`PyramidFlowTrainer` implements piecewise cross-resolution flow matching over a
finite offline demonstration dataset (`OFFLINE_EXECUTION_CONTRACT`). Select
`train.trainer_type: pyramid-flow`.

Start with the [offline multi-scale recipes](../../examples/README.md#offline-multi-scale-training) and [V2 demonstration schema](datasets.md#offline-v2-records).

## Generalized Jump-Point Renoising (`SeparableJump`)

Instead of restricting stage ratios to integer 2x nearest upsampling, Flow-Factory
implements the general linear separable spectral theorem for arbitrary integer and
rational spatial scale ratios `(h, w) -> (H, W)` in Flow-Factory's `sigma`-is-noise
convention:

- Minimum feasible fine-stage entry noise:
  `sigma_start*(sigma_exit) = rho * sigma_exit / (1 + (rho - 1) * sigma_exit)`,
  where `rho = sqrt(lambda_max(U^T U))`.
- Mean scaling: `kappa = (1 - sigma_start) / (1 - sigma_exit)`.
- Corrective Gaussian covariance:
  `Cov(xi) = sigma_start^2 * I - kappa^2 * sigma_exit^2 * U U^T`, sampled in the
  per-axis eigenbasis of `U_h U_h^T` and `U_w U_w^T`.
- On exact integer scale ratios (`H % h == 0` and `W % w == 0`), `area`,
  `tight_frame`, `area_beta`, and `nearest` collapse to the identical block-copy
  operator and automatically execute the O(HW) block-mean projection fast path.

## Key Configuration Fields

- `train.scale_schedule`: ordered coarse-to-fine list of stages (`height`, `width`,
  optional `num_frames`, `sigma_start` or `"auto"`, `sigma_end`, `num_steps`).
  `"auto"` resolves `sigma_start*` automatically from each stage jump's `rho`;
  specifying `sigma_start < sigma_start*` fails fast before model weights load.
- `train.upsample_mode`:
  - `area` (default): exact fractional-overlap box filter. Non-negative, preserves
    constants and spatial mean, and attains the theoretical minimum rollback
    `rho = sqrt((H/h) * (W/w))` on every ratio.
  - `tight_frame`: polar factor `U_0 (G_0 / r)^(-1/2)` of `area`. Attains the same
    minimum rollback, preserves spatial variance (`std`), and minimizes injected
    corrective noise (at the cost of slight negative sidelobes on non-integer jumps).
  - `area_beta`: continuous spectral-equalization family `U_0 (G_0 / r)^(-beta / 2)`
    with `train.upsample_beta` strictly in `(0, 1)`.
  - `nearest`: replication baseline (useful for integer reproduction or ablations).
- `train.stage_encoding_mode`: `latent_resample` (default, encodes target media
  once at full resolution and applies exact area downsampling) or `pixel_encode`
  (recommended for non-scale-equivariant VAEs such as SD3.5 so every stage trains
  on crisp native VAE latents).
- `train.time_shift`: positive noise-odds multiplier (default `1.0`, linear).
  Warps both intra-stage training sampling and progressive Euler stepping within
  each stage's `[sigma_end, sigma_start]` while preserving both stage boundaries
  and exact straight-line ODE parity (e.g. `3.0` for SD3.5).
- `train.audio_clock`: `auto` (default), `independent`, or `shared` for multimodal
  audio-video adapters (`ltx2_t2av`, `ltx2_i2av`, `minimax-h3-*`).
- `train.condition_dropout`: reuses SFT condition dropout (`0.0..1.0` or `"native"`).

Every registered model adapter declares a pure-geometry `MultiScaleSurface`,
validated pre-load for VAE/patch divisibility and `tp_size * cp_size` compatibility.
Training and `sample_progressive()` share the exact same `SeparableJump` operator
and `scale_schedule` to maintain train-inference consistency.
