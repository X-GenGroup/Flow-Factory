# Scale-wise Distillation (SwD)

`SwDTrainer` implements [Scale-wise Distillation of Diffusion Models](https://arxiv.org/abs/2503.16397)
(ICLR 2026) over an offline finite teacher/real demonstration dataset
(`OFFLINE_EXECUTION_CONTRACT`). Select `train.trainer_type: swd`.

Start with the [offline multi-scale recipes](../../examples/README.md#offline-multi-scale-training) and [V2 demonstration schema](datasets.md#offline-v2-records).

## Composable Objectives (`L_MMD + L_DMD + L_GAN`)

All three objectives are independently toggleable and validated pre-load:

| Mode | Configuration | Active Roles |
|---|---|---|
| Pure Patch-MMD | `mmd_loss_weight > 0`, `dmd_loss_weight: 0`, `gan_loss_weight: 0`, `mmd_feature_role: real` | `generator` only (no `fake` backbone or discriminator head) |
| Offline DMD2 + GAN (single-scale) | 1-stage `scale_schedule`, `mmd_loss_weight: 0`, `dmd_loss_weight > 0`, `gan_loss_weight > 0` | `generator` + `fake` (with `FeatureDiscriminatorHead`) |
| Full Progressive SwD | Multi-stage `scale_schedule` (e.g. 4-step `512->640->768->1024`), `L_MMD + L_DMD + L_GAN` | `generator` + `fake` (with `FeatureDiscriminatorHead`) |

## Backbone Feature Extraction & GAN Head

- `train.mmd_taps` / `train.gan_taps`: reuse `BackboneTapConfig` over every
  registered adapter's `BackboneFeatureSurface` (zero edits to model `forward()`).
- `train.mmd_feature_role`: explicitly chooses `'real'` (frozen teacher, paper
  Eq. 2) or `'fake'` (mutable fake-score backbone, official script).
- `train.mmd_kernel`: `'linear'` (spatial-mean pseudo-Huber / MSE) or `'rbf'`
  (Gaussian kernel patch MMD^2), both respecting `valid_mask` with zero leakage.
- When `gan_loss_weight > 0`, `FeatureDiscriminatorHead` is mounted inside the
  single `ModelBundle` root (`__aux__discriminator`) bound to the `fake` role,
  replicated across TP/CP peers, included in `resume_type: state` and
  `save_model_only: true` training checkpoints (`auxiliary/discriminator.pt`),
  and excluded from `export_student_checkpoint()` inference-only student exports.

## Progressive Scale Schedule

- `train.scale_schedule`: ordered list of stages (`height`, `width`, optional
  `num_frames`, `sigma_start`, `sigma_end`, `num_steps: 1`), using `re_noise_x0`
  clean upsampling (`train.upsample_mode: bicubic` by default) across arbitrary
  scale ratios.
- `train.stage_encoding_mode`: `'pixel_encode'` (dual-scale VAE encoding matching
  the paper) or `'latent_resample'` (single full-res VAE encode + exact area
  downsampling).
- `sample_progressive()` runs the identical multi-scale schedule for 4-step / 6-step
  evaluation.
