# FlowRDM

[FlowRDM](https://arxiv.org/abs/2612.16508) matches a prompt group's terminal
samples to a reward-weighted version of the same group. The kernel assigns a
direction to each sample. The trainer then regresses against the cached rollout
velocity shifted by that direction.

Select `train.trainer_type: flowrdm`. By default (`latent_weight: 1.0`,
`backbone_taps: []`), FlowRDM uses each adapter's terminal latent
components with the Gaussian kernel. Setting `kernel: linear` recovers
the shared ART direction on latents.

## Composable Backbone Feature Taps

Every registered model adapter declares a `BackboneFeatureSurface` describing
its hookable block stacks, semantic streams, active/padding masks, spatial grid
geometry, and TP/SP/CP sharding. Users compose any mix of latent and frozen
backbone features directly in YAML:

- `train.latent_weight` (default `1.0`): relative weight of the terminal
  latent direction (`0.0` disables latent matching).
- `train.feature_normalization` (`joint` | `per_tap`, default `joint`):
  `joint` sums weighted tap VJPs before normalizing once (SD3.5 recipe);
  `per_tap` normalizes each tap's VJP independently before weighted summation
  (FLUX.1 recipe).
- `train.feature_batch_size` (default `null`): optional micro-batch cap for
  frozen feature/VJP passes; when omitted, follows `per_device_batch_size`
  (automatically bounded by adapter and CP limits).
- `train.endpoint_guidance_scale` (`1.0`), `train.kl_threshold` (`1e-5`),
  `train.reference_noise_level` (`0.8`), `train.bandwidth_multiplier` (`0.5`):
  velocity-replay guidance, virtual Flow-SDE trust-region controls, and
  Gaussian kernel bandwidth multiplier.
- `train.backbone_taps`: list of tap objects, each specifying:
  - `stream`: semantic stream (`image`, `text`, `video`, `audio`, `reference`, `joint`).
  - `layer` (exact integer index, negative allowed) **or** `depth` (relative
    fraction in `[0.0, 1.0]`, resolved to `round(depth * (num_layers - 1))`).
    Exactly one of `layer` or `depth` must be given.
  - `sigma`: re-noising level in `(0, 1)`. Taps sharing the same `sigma` reuse
    one frozen forward pass.
  - `stack` (optional): block stack name when a model exposes multiple stacks
    (e.g. `double`/`single` on FLUX, `layers`/`noise_refiner`/`context_refiner`
    on Z-Image). Defaults to the adapter's primary stack.
  - `pool` (`none` | `mean` | `adaptive_grid`, default `none`) and `grid`
    (required for `adaptive_grid`: int or `(H, W)` / `(T, H, W)` tuple).
  - `token_limit` (optional int, incompatible with `adaptive_grid`),
    `layer_norm` (bool, default `false`), `weight` (positive float, default `1.0`).

Invalid stack names, stream names, or spatial pooling configurations fail fast
before model weights load. The frozen reference forward runs through each
adapter's `forward_state` contract with `offline_training_forward_overrides`
(CFG disabled), respects `prompt_embeds_mask` and `active_masks` (e.g. Wan I2V
expanded-timestep first-frame mask and LTX-2 I2AV conditioning mask), and
backpropagates VJPs to every latent component (including joint video+audio on
LTX-2 and MiniMax H3).

### Supported Model Surfaces (All 19 Registered Models)

| Model family | Stacks (default first) | Streams |
|---|---|---|
| `sd3-5` | `blocks` | `text`, `image` |
| `flux1` | `double`, `single` | `text`, `image` |
| `flux1-kontext` | `double`, `single` | `text`, `image`, `reference` |
| `flux2`, `flux2-klein` | `double`, `single` | `text`, `image`, `reference` (+ `joint` on `single`) |
| `flux3` | `single`, `image_mode`, `text_mode` | `text`, `image`, `reference` (`single`); `image` (`image_mode`); `text` (`text_mode`) |
| `qwen-image` | `blocks` | `text` (masked), `image` |
| `qwen-image-edit-plus` | `blocks` | `text` (masked), `image` (target only), `reference` |
| `qwen-image-2.1` | `blocks` | `image` (target only, KV-cache safe), `joint` |
| `z-image` | `layers`, `noise_refiner`, `context_refiner` | `image`, `text`, `joint` |
| `wan2_t2v`, `wan2_i2v` | `blocks` (auto-routes `transformer` / `transformer_2` via `boundary_ratio`) | `video` (3D grid; `first_frame_mask` applied on expanded I2V) |
| `ltx2_t2av`, `ltx2_i2av` | `blocks` | `video` (3D grid + active mask), `audio` |
| `minimax-h3-t2va`, `fl2va`, `ref2va` | `blocks` | `video` (3D grid), `audio`, `text`, `reference`, `joint` |
| `bagel` | `layers` (prefill suspended automatically) | `image`, `joint` |
| `sensenova` | `layers` (prefill suspended automatically) | `image`, `joint` |

## Sampling & Replay Requirements

Use `data.sampler_type: rank_local` to keep each comparison group complete.
`scheduler.replay_steps` controls which rollout velocities enter the regression.
Use `all` for the published SD3.5 recipe, including the final transition.
Keep `train.gradient_accumulation_steps: auto` to derive the replay update window.
Gaussian bandwidths are calibrated on the first acquisition per logical data
replica and stored in exact-state checkpoints along with the resolved tap plan.

## Examples

- [SD3.5 GenEval](../../examples/flowrdm/lora/sd3_5/geneval.yaml) — official
  Table 1 budget (48 groups × 24 images, 2 updates/epoch) with 3 text-stream
  taps (`layer: 6/8/12`, `sigma: 0.65/0.50/0.80`) and `latent_weight: 1/3`.
- [FLUX.1](../../examples/flowrdm/lora/flux1/default.yaml) — official pooled
  image-stream recipe (`layer: 8/12`, `sigma: 0.50`, `adaptive_grid: 16`, `per_tap`).
- [Qwen-Image-Edit-Plus](../../examples/flowrdm/lora/qwen_image_edit_plus/default.yaml)
  — relative-depth (`depth: 0.25/0.45/0.35`) target image + masked text +
  latent recipe with optional `reference` stream ablation.
- [Wan2.2 I2V](../../examples/flowrdm/lora/wan2_i2v/default.yaml) — 3D
  spatiotemporal `adaptive_grid` with automatic `boundary_ratio` denoiser
  routing and first-frame masking.
- [LTX-2 T2AV](../../examples/flowrdm/lora/ltx2_t2av/default.yaml) — joint
  video + audio backbone taps with multi-component VJP.
