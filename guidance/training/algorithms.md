# Algorithm Guidance

## Table of Contents

- [Overview](#overview)
   - [Multi-role execution backends](#multi-role-execution-backends)
- [GRPO](#grpo)
   - [Background](#background)
   - [Dynamics Type](#dynamics-type)
   - [Efficiency Strategies](#efficiency-strategies)
     - [Mixing SDE and ODE](#mixing-sde-and-ode)
     - [Decoupled Training and Inference Resolution](#decoupled-training-and-inference-resolution)
   - [Regularization](#regularization)
     - [KL-Loss](#kl-loss)
     - [GRPO-Guard](#grpo-guard)
- [DPPO](#dppo)
- [SFT](#sft)
- [Pyramid-Flow](pyramid_flow.md)
- [SwD](swd.md)
- [Offline DPO](#offline-dpo)
- [DPO](#dpo)
   - [Core Parameters](#core-parameters)
   - [Pair Formation & Advantage](#pair-formation--advantage)
   - [Training Timestep Distribution](#training-timestep-distribution)
- [DGPO](#dgpo)
   - [Core Loss Coefficients](#core-loss-coefficients)
   - [Guidance on Hyper-parameter tuning](#guidance-on-hyper-parameter-tuning)
   - [Shared RNG across Groups](#shared-rng-across-groups)
   - [PPO-style Clipping and EMA reference model](#ppo-style-clipping-and-ema-reference-model)
   - [Sampling Policy Switch](#sampling-policy-switch)
   - [Training Timestep Distribution](#training-timestep-distribution-1)
   - [Group Completeness](#group-completeness)
- [DMD2](#dmd2)
   - [Reward monitoring](#reward-monitoring)
- [TDM](#tdm)
- [TDM-R1](#tdm-r1)
- [iTDM](#itdm)
- [ReFL](#refl)
- [DRaFT-K](#draft-k)
- [DRTune](#drtune)
- [DiffusionART](#diffusionart)
- [FlowRDM](flowrdm.md)
- [DiffusionNFT](#diffusionnft)
   - [Old Policy via EMA](#old-policy-via-ema)
- [AWM: Advantage Weighted Matching](#awm-advantage-weighted-matching)
   - [Training Stability](#training-stability)
   - [AWM Weighting](#awm-weighting)
- [CRD: Centered Reward Distillation](#crd-centered-reward-distillation)
   - [Key Hyperparameters](#key-hyperparameters)
   - [Centering Modes (`weight_temp`)](#centering-modes-weight_temp)
- [DiffusionOPD: On-Policy Distillation](#diffusionopd-on-policy-distillation)
   - [How it works (2-pass per epoch)](#how-it-works-2-pass-per-epoch)
   - [Teacher loading](#teacher-loading)
- [References](#references)

## Overview

Flow-Factory provides unified online RL, distillation, and offline objectives for flow-matching
models. Algorithms share model and dataset contracts while keeping objective-specific policy
updates independent.

Two execution dimensions are separate from the mathematical paradigm:

| Dimension | Values | Meaning |
|---|---|---|
| Acquisition | `generation`, `dataset` | Generate a rollout collection or fetch every batch from a finite dataloader. |
| Feedback | `runtime_reward`, `differentiable_reward`, `none` | Runtime reward/advantage, optimization-stage input gradients, or reward-free optimization. |

GRPO and online DPO use `generation + runtime_reward`. Generation-based distillation uses
`generation + none`. SFT and offline DPO use `dataset + none`: their sampling stage is the dataset
acquisition driver, so `adapter.inference()` and `sample()` are not called for training. This keeps
online/offline selection out of model adapters and loss functions.

At a high level, the supported algorithms fall into three paradigms:

- **Coupled paradigm (GRPO and variants)**: Training timesteps are coupled with the SDE-based sampling dynamics, requiring tractable log-probability computation for policy gradient optimization.
- **Decoupled paradigm (SFT, offline DPO, online DPO, DiffusionNFT, AWM, DGPO, CRD, TDM-R1, iTDM)**: Training timesteps are decoupled from the actual sampling dynamics, allowing objective-specific timestep sampling. ART uses the same non-likelihood execution category but replays actual Euler ODE trajectories; it is not solver-agnostic.
- **Distillation paradigm (DiffusionOPD, DMD2, TDM)**: Students match flow-matching targets. DiffusionOPD uses a teacher; DMD2 and TDM keep a fake score on one model bundle and update it before the generator.

DMD2, TDM, and TDM-R1 update fake first. TDM-R1 then updates the surrogate
before the generator.

> **Config keys**: an unknown key in any config section is not an error. It is collected into
> `extra_kwargs` with a warning, so a misspelled key silently has no effect; check the startup log.

### Multi-role execution backends

DMD2, TDM, and TDM-R1 keep one prepared model root and one optimizer root. Roles update in
exclusive sequential phases (`fake` × `R`, optional `surrogate`, then `generator`). DDP, FSDP2,
and DeepSpeed ZeRO-1/2 support that program; ZeRO-3 remains unsupported.

## GRPO

### Background

GRPO has achieved significant success in Flow Matching models. In contrast to the standard deterministic ODE-style update rule:

$$
x_{t+\mathrm{d}t} = x_{t} + v_{\theta}(x_t, t) \mathrm{d}t
$$

References [[1]](#ref1) and [[2]](#ref2) incorporate noise to facilitate RL exploration, proposing the following SDE-based update rule:

$$
x_{t+\mathrm{d}t} = x_{t} + [v_{\theta}(x_t, t) + \frac{\sigma_{t}^{2}}{2t}(x_t + (1-t)v_{\theta}(x_t, t))]\mathrm{d}t + \sigma_{t} \sqrt{\mathrm{d}t} \epsilon
$$

where $\epsilon \sim \mathcal{N}(0, I)$ and $\sigma_t$ denotes the noise schedule. This SDE formulation enables the log-probability computation required for policy gradient optimization.

The formulation of $\sigma_t$ differs between methods: it is defined as $\eta\sqrt{\frac{t}{1-t}}$ in Flow-GRPO [[1]](#ref1) and as $\eta$ in DanceGRPO [[2]](#ref2), where $\eta \in [0,1]$ is a hyperparameter controlling the noise level. See the [Dynamics Type](#dynamics-type) section for a complete summary.

This algorithm is implemented as `grpo`. To use this algorithm, set config with:

```yaml
train:
    trainer_type: grpo
```

### Dynamics Type

Flow-Factory implements multiple SDE dynamics through a unified `SDESchedulerMixin` interface. Users can switch between formulations via a single configuration parameter, facilitating systematic comparison of their effects on training stability and sample quality.

| Dynamics   | Noise Schedule $\sigma_t$              | Reference                    |
|------------|----------------------------------------|------------------------------|
| `Flow-SDE` | $\eta\sqrt{t/(1-t)}$                 | Flow-GRPO [[1]](#ref1)       |
| `Dance-SDE`| $\eta$ (constant)                     | DanceGRPO [[2]](#ref2)       |
| `CPS`      | $\sigma_{t-1}\sin(\eta\pi/2)$        | FlowCPS [[9]](#ref9)         |
| `ODE`      | $0$ (deterministic)                   | For NFT [[7]](#ref7) / DGPO [[8]](#ref8) / AWM [[10]](#ref10) |

To switch between these formulations, set:

```yaml
scheduler:
    dynamics_type: 'Flow-SDE' # Options are ['Flow-SDE', 'Dance-SDE', 'CPS', 'ODE'].
```

> **Note**: `ODE` dynamics produce deterministic trajectories without a transition density, so the coupled algorithms (`grpo`, `grpo-guard`, `dppo`) reject them at initialization. Every other algorithm accepts `ODE`; see the [DiffusionNFT](#diffusionnft), [AWM](#awm-advantage-weighted-matching), and [DGPO](#dgpo) sections.


### Efficiency Strategies


#### Mixing SDE and ODE

Training with the original Flow-GRPO and DanceGRPO methods is computationally expensive, as they require computing log probabilities and optimizing across all denoising steps.

Subsequent works, such as MixGRPO [[3]](#ref3) and TempFlow-GRPO [[4]](#ref4), investigated the effects of mixing ODE and SDE denoising rules. They found that applying SDE updates for only $1\sim 2$ steps—and optimizing only those corresponding steps—is sufficient. This approach significantly reduces the cost of the optimization stage and results in faster performance improvements.

To control this behavior, you can configure `sde_steps` and `num_sde_steps` as follows:

```yaml
scheduler:
    # Candidate steps for SDE noise (early steps typically provide more sample diversity)
    sde_steps: [1, 2, 3]

    # Randomly select `1` step from the specified `sde_steps` list (e.g., step 2)
    # to use SDE denoising. All other steps will use the standard ODE solver.
    num_sde_steps: 1
```

`sde_steps` lists distinct transition indices in `[0, num_inference_steps - 1]`, and `num_sde_steps` must be a positive integer no larger than that list; any other value is rejected when the config loads, so lower `sde_steps` whenever you lower `num_inference_steps`. `sde_steps: null` selects every transition except the last (`0 .. num_inference_steps - 2`), and `num_sde_steps: null` uses the whole list. Omitting `num_sde_steps` keeps its default of `1`.

`scheduler.replay_steps` independently selects which actual transitions are retained and
optimized. Its default `auto` preserves the selected noisy steps. For example,
`sde_steps: [0, 1, 2]`, `num_sde_steps: null`, `replay_steps: [0, 2]` explores at three
steps and trains at two. See [sampling, replay and re-noising](sampling.md) for the
selection values, ODE use and the separate NFT/AWM/DGPO time-sampling controls.

#### Decoupled Training and Inference Resolution

Flow-GRPO demonstrates that *lower-quality images, generated via fewer denoising steps, are often sufficient for reward computation and GRPO optimization*. PaCo-RL[[6]](#ref6) validates this insight from the perspective of **resolution**.

Research indicates that training on moderately low-resolution images yields sufficient reward signals to guide optimization effectively. Furthermore, *performance gains achieved at lower resolutions successfully transfer to high-resolution outputs*. Given that the computational complexity of modern Diffusion Transformers grows quadratically with image resolution, this decoupling significantly reduces training costs.

You can configure a smaller resolution for the sampling and optimization loop while maintaining the target resolution for inference and evaluation:

```yaml
train:
    resolution: 256  # Reduced resolution (int or [height, width]) for faster RL loops
eval:
    resolution: 1024 # Full resolution for validation and inference
```

For video models, `eval.num_frames` and `eval.frame_rate` default to the training values unless `eval` sets them.

### Regularization

#### KL-Loss

To tame the policy model's behavior and maintain proximity to the original reference model, two types of KL loss are available:

```yaml
train:
    kl_type: 'v-based' # Options: 'x-based' (GRPO default), 'v-based'
    kl_beta: 0.04 # KL divergence beta
    ref_param_device: 'cuda' # Options: cpu, cuda (default)
```

Here, `x-based` calculates the KL loss in the **latent space**,
while v-based calculates it in the **predicted velocity space**.
The `kl_beta` parameter controls the coefficient of the KL divergence term.

**Memory Considerations**: Since calculating KL loss requires maintaining a copy of the original model, *VRAM usage scales with the number of trainable parameters*.
- **LoRA Training**: The overhead is minimal and efficient.
- **Full-Parameter Fine-Tuning**: The overhead is significant. You may want to set `ref_param_device` to `cpu` to save memory.
- **No KL-Loss**: Setting `kl_beta` to `0` automatically disables this term and eliminates extra memory usage.

**Pack-composition-dependent adapters (e.g. Bagel, FLUX.3)**: GRPO's on-policy step assumes `forward()` is bit-identical between rollout and training. Adapters whose batched forward depends on which samples share a batch (NaViT sequence packing, or FLUX.3 batching only prompts that share an 80-token window count) are not batch-invariant. They declare `requires_preserved_replay_batch_composition`, and `train.shuffle_samples` then shuffles whole rollout packs instead of individual samples, so the on-policy `ratio == 1` holds under the default shuffle. See [Workflow Stage 6](workflow.md#stage-6-policy-optimization) and the train-inference consistency topic doc.


#### GRPO-Guard

The SDE formulation used in Flow-GRPO[[1]](#ref1) and DanceGRPO[[2]](#ref2) inherently results in a *negatively biased ratio distribution* during GRPO optimization. GRPO-Guard [[5]](#ref5) analyzes this phenomenon and proposes a normalization technique to mitigate reward hacking.

This normalization aligns with the time-step-dependent (and noise-level-dependent) loss re-weighting strategy introduced in TempFlow-GRPO[[4]](#ref4). By rebalancing the gradient contributions across different time steps, this strategy stabilizes training and effectively reduces reward hacking.

To enable this reweighting strategy, switch the `trainer_type` to `grpo-guard`:
```yaml
train:
    trainer_type: 'grpo-guard'
scheduler:
    dynamics_type: 'Flow-SDE'
```
> **Note**: GRPO-Guard's reweighting was derived for Flow-GRPO dynamics. The implementation scales each component by its transition standard deviation and supports `Flow-SDE`, `Dance-SDE`, and `CPS`.

### Shared initial noise (`init_same_noise`)

Flow-GRPO, GRPO-Guard, and Flow-DPPO can start every member of a sampling group from the same initial latent. This is UniRL's `init_same_noise`: the key `(train.seed, epoch, group_id, source_id)` seeds `x_T`, so the same group matches across ranks and micro-batches. The default is `false`. Then the key is `(train.seed, epoch, group_id, sampling_sample_id, source_id)`, so members of one group draw different initial noise and a rerun still matches. Neither key depends on rank or on how much process RNG was consumed. The per-step SDE noise stays per-sample, so a shared `x_T` still explores different trajectories. Evaluation keeps its own prompt-seeded generator and does not use this flag.

```yaml
train:
    trainer_type: 'grpo'   # also 'grpo-guard' and 'dppo'
    init_same_noise: true
```

The request `generator` seeds only `x_T` (constraint #12b). Each SDE step is seeded from `(train.seed, step, source_id, sampling_sample_id)`, so a rerun matches, group members do not share transition noise, and two datasets that reuse a sample id stay apart.

## DPPO

Flow-DPPO (Divergence Proximal Policy Optimization) [[15]](#ref15) is a strict Flow-GRPO variant that keeps GRPO's group advantages and the optional KL-vs-reference penalty, but **replaces the PPO ratio-clip with a divergence proximal constraint**. The argument is that the single-sample probability ratio is a noisy estimate of the true policy divergence, so ratio clipping over-constrains some steps and under-constrains others. Because the per-step policy in a flow model is Gaussian, the KL between the old and new policies is exact and cheap to compute. DPPO uses this in an **asymmetric divergence mask**: it zeroes the gradient for any sample whose per-step KL(current ‖ rollout-old) exceeds `kl_mask_threshold` *and* whose update would push the action further in the wrong direction (`ratio > 1 & adv > 0`, or `ratio < 1 & adv < 0`).

The two KL computations are **decoupled**: `kl_mask_type` selects the space of the trust-region mask's KL(current ‖ old), while `kl_type` selects the space of the optional KL(current ‖ reference) penalty.

```yaml
train:
    trainer_type: 'dppo'
    kl_mask_type: 'x-based'    # Trust-region mask KL(current||old) space: 'x-based' (next_latents_mean) or 'v-based' (velocity)
    kl_mask_threshold: 1.0e-6  # Per-step KL trust-region; larger keeps more samples
    kl_type: 'x-based'         # KL(current||reference) penalty space: 'x-based' or 'v-based'
    kl_beta: 1.0e-3            # Optional KL(current||reference) penalty (0 disables)
    kl_guidance_scale: 4.5     # CFG for the KL-vs-reference forward (Null = training guidance_scale)
```

Like GRPO, DPPO is **coupled** and must use SDE dynamics (`Flow-SDE`, `Dance-SDE`, `CPS`). `DPPOTrainingArguments` does not inherit `GRPOTrainingArguments` (no `clip_range`) — its field set is intentionally minimal. When `kl_beta > 0`, the KL-vs-reference term is evaluated at `kl_guidance_scale`; this is reflected in `DPPOTrainingArguments.get_preprocess_guidance_scale()` so negative prompts are encoded at preprocessing whenever `kl_guidance_scale > 1.0`. Example configs: `examples/dppo/lora/{flux2_klein_base,sd3_5}/geneval2_{single,multi}.yaml`.

## SFT

SFT trains directly from V2 `demonstration` records. The target media is decoded from its source
file and encoded to the model's clean output state on every microbatch. At each independently
sampled flow time, the trainer noises that clean state, predicts velocity through the ordinary
adapter `forward()` contract, and minimizes the per-sample flow-matching error. Several
`num_train_timesteps` terms are averaged inside the microbatch before one backward pass.

```yaml
train:
  trainer_type: sft
  max_epochs: 4
  per_device_batch_size: 1
  gradient_accumulation_steps: 4
  weighting_scheme: logit_normal  # logit_normal or uniform
  num_train_timesteps: 1
  timestep_range: 0.99            # scalar -> (0, scalar), or [lower, upper]
  time_shift: 1.0
  logit_mean: 0.0
  logit_std: 1.0
```

`max_epochs` counts complete dataloader traversals. `num_train_timesteps` is a Monte Carlo axis,
not a hidden gradient-accumulation multiplier. SFT has no reference model and rejects training
`rewards`; `eval_rewards` remain available for generation-based evaluation.

See the [SFT configuration](../../examples/sft/lora/sd3_5/default.yaml) and the
[V2 demonstration schema](datasets.md#demonstration-supervision).

## Offline DPO

Offline DPO applies the Diffusion-DPO objective [[11]](#ref11) to V2 `preference` records rather
than generating and reward-ranking samples.
Chosen and rejected media are encoded on the fly under the same input condition. For each loss
term they share the primary timestep, exact component-time mapping, and diffusion noise. The
current policy and a frozen reference each produce chosen/rejected flow-matching errors; the
shared DPO objective applies `beta` to the policy-versus-reference error delta.

```yaml
train:
  trainer_type: offline-dpo
  max_epochs: 1
  per_device_batch_size: 1
  gradient_accumulation_steps: 1
  beta: 2000.0
  weighting_scheme: logit_normal
  num_train_timesteps: 1
  timestep_range: 0.99
  time_shift: 1.0
  logit_mean: 0.0
  logit_std: 1.0
  ref_param_device: cpu
```

The reference is mandatory; `reference_free` is not implemented. LoRA runs use the base model by
disabling trainable adapters inside the reference scope. Full-parameter runs keep the frozen
reference snapshot on `ref_param_device`. Training rewards and online pair formation are not part
of this path.

See the [offline-DPO configuration](../../examples/offline_dpo/lora/sd3_5/default.yaml), the
[V2 preference schema](datasets.md#preference-supervision), and the current
[offline model matrix](datasets.md#offline-model-support).

## DPO

The existing `dpo` trainer is **online DPO** [[11]](#ref11). It is a decoupled algorithm that generates samples,
scores them with runtime rewards, and forms chosen/rejected pairs within each prompt group from
the resulting advantages. It then minimizes a Bradley-Terry preference loss over the DSM errors
of the current and frozen-reference policies. Use `offline-dpo` instead when the dataset already
contains preference pairs. To select online DPO, set:

```yaml
train:
    trainer_type: 'dpo'
```

### Core Parameters

```yaml
train:
    beta: 2000.0              # DPO temperature; larger ⇒ sharper preference contrast.
    ref_param_device: 'cuda'  # Device to store frozen reference parameters ('cpu' or 'cuda').
```

### Pair Formation & Advantage

DPO forms chosen/rejected pairs at the **start** of `optimize()` after `prepare_feedback()` has stored per-sample advantages. The `advantage_aggregation` controls how multi-reward advantages are combined:

```yaml
train:
    advantage_aggregation: 'gdpo'  # Options: 'sum', 'gdpo'. 'gdpo' normalizes each reward independently.
    global_std: true               # Apply acquisition-wide std after group-relative aggregation.
```

### Training Timestep Distribution

```yaml
train:
    num_train_timesteps: 1              # Number of freshly sampled training timesteps per pair.
    weighting_scheme: 'logit_normal'    # Options: 'logit_normal', 'uniform'.
    logit_mean: 0.0                     # Mean for logit-normal sampling.
    logit_std: 1.0                      # Std for logit-normal sampling.
    time_shift: 1.0                     # Shift parameter (1.0 = no shift).
    timestep_range: 0.99               # Float ⇒ (0, x); tuple ⇒ (lo, hi).
```

## DGPO

DGPO (Direct Group Preference Optimization) [[8]](#ref8) is a **decoupled** algorithm that optimises a group-level preference loss on flow-matching targets. In particular, DGPO optimizes group-level preferences directly, extending the Direct Preference Optimization (DPO) framework to handle pairwise groups instead of pairwise samples. In concrete coding practice, DGPO implements a gradient-equivalent loss which aggregates each group's advantage-weighted DSM delta (current vs. reference) through a sigmoid and reweights every sample's DSM loss by the resulting per-group scalar. Training samples use `trajectory_indices=[-1]` and `compute_log_prob=False`; fresh timesteps are drawn from `TimeSampler` at each optimisation step. To use this algorithm, set:

```yaml
train:
    trainer_type: 'dgpo'
```

Because the objective contrasts the current policy against a reference model, DGPO **always requires** a reference model (`requires_ref_model = True`).

### Core Loss Coefficients

```yaml
train:
    dpo_beta: 100.0           # DPO beta scaling for group preference; larger ⇒ sharper sigmoid weighting.
    kl_type: 'v-based'        # DGPO supports v-based KL only; other values fail during config parsing.
    kl_beta: 0.0              # KL penalty weight. 0 disables the KL term entirely.
    kl_cfg: 1.0               # CFG scale applied to the frozen reference. >1 enables CFG on the KL reference branch.
    guidance_scale: 4.5       # CFG during rollout process.
```

### Guidance on Hyper-parameter tuning

DGPO supports two modes: 1) rollout with CFG, training without CFG; 2) CFG-free in both rollout and training.

For the "rollout with CFG, training without CFG" mode, DGPO can achieve relatively fast training convergence and better OOD performance. As for the key hyperparameters, the reference model is typically frozen without CFG, the dpo_beta is generally set to 10 ~ 100 and clip_range is generally set to 1e-3 ~ 1e-2.

```yaml
# rollout with CFG, training without CFG
train:
    dpo_beta: 100.0           # DPO beta scaling for group preference; larger ⇒ sharper sigmoid weighting.
    kl_type: 'v-based'        # DGPO supports v-based KL only; other values fail during config parsing.
    kl_beta: 0.001            # KL penalty weight. 0 disables the KL term entirely.
    kl_cfg: 1.0               # CFG scale applied to the frozen reference. >1 enables CFG on the KL reference branch.
    guidance_scale: 4.5       # CFG during rollout process.
    clip_range: 1.0e-3        # PPO clip range (scalar is expanded to (-c, c)).
```

For the "CFG-free" mode, DGPO can achieve significantly faster convergence, but generally at the cost of some OOD performance. In this mode, it is recommended to use a small PPO-style clipping range by default: 1e-5 ~ 1e-4 for stable training. There are two settings for the reference model: one is to use a frozen reference model w/ CFG, in which case dpo_beta is typically set within the range of 10 ~ 100:

```yaml
#  CFG-free in both rollout and training. With frozen reference model.
train:
    dpo_beta: 100.0           # DPO beta scaling for group preference; larger ⇒ sharper sigmoid weighting.
    kl_type: 'v-based'        # DGPO supports v-based KL only; other values fail during config parsing.
    kl_beta: 0.001            # KL penalty weight. 0 disables the KL term entirely.
    kl_cfg: 4.5               # CFG scale applied to the frozen reference. >1 enables CFG on the KL reference branch.
    guidance_scale: 1.0       # CFG during rollout process.
    clip_range: 1.0e-5        # PPO clip range (scalar is expanded to (-c, c)).
```

Another DGPO choice for the loss reference is a dynamic EMA model.

```yaml
#  CFG-free in both rollout and training. With dynamic reference model.
train:
    dpo_beta: 2000.0           # DPO beta scaling for group preference; larger ⇒ sharper sigmoid weighting.
    kl_type: 'v-based'        # DGPO supports v-based KL only; other values fail during config parsing.
    kl_beta: 0.001            # KL penalty weight. 0 disables the KL term entirely.
    kl_cfg: 1.0               # CFG scale applied to the reference. >1 enables CFG on the KL reference branch.
    guidance_scale: 1.0       # CFG during rollout process.
    clip_range: 1.0e-5        # PPO clip range (scalar is expanded to (-c, c)).
```


### Shared RNG across Groups

Cross-rank-deterministic sampling of both the training timesteps and the per-group noise (seeded
from `(seed, epoch, inner_epoch, timestep_index, source_id, unique_id)` for source-tagged samples).
Each training timestep draws a new group noise, matching official DGPO. Ranks that share the
integer key draw that tensor locally; there is no `dist.broadcast`:

```yaml
train:
    use_shared_noise: true    # Same noise for every sample within a group at each step.
```

### PPO-style Clipping and EMA reference model

A fast-tracking EMA copy of the trainable parameters (`ema_ref`, distinct from the slow sampling EMA) acts as the "old policy" for PPO-style clipping on the DSM / KL losses:

```yaml
train:
    clip_dsm: true            # Clip the DSM loss when the ratio exits clip_range.
    clip_kl: false            # Optionally clip the KL loss using the same ratio mask.
    clip_range: 1.0e-2        # PPO clip range (scalar is expanded to (-c, c)).
    adv_clip_range: 5.0       # Advantage clipping range.
    use_ema_ref: false        # If true, use ema_ref instead of the frozen DGPO loss reference.

    ema_ref_max_decay: 0.3    # Cap of the adaptive decay.
    ema_ref_ramp_rate: 1.0e-3 # Adaptive decay = min(ema_ref_max_decay, ema_ref_ramp_rate * step).
    ema_ref_device: 'cuda'    # Where ema_ref parameters live.
```

`clip_dsm`, `clip_kl`, or `use_ema_ref` being enabled triggers the creation and per-step update of `ema_ref`; otherwise no fast EMA is maintained.

### Sampling Policy Switch

```yaml
train:
    off_policy: false         # If true, use the slow sampling EMA for trajectory generation from step 0.
    switch_ema_ref: 200       # After this many optimizer steps, swap to ema_ref (fast EMA) for sampling.
```

### Training Timestep Distribution

```yaml
train:
    num_train_timesteps: 0    # 0 ⇒ int(num_inference_steps * (timestep_range[1] - timestep_range[0])).
    time_sampling_strategy: 'discrete'  # Options: discrete, discrete_with_init, discrete_wo_init, uniform, logit_normal.
    time_shift: 3.0           # For logit_normal / uniform, larger values favor higher noise.
    timestep_range: 0.6       # Float ⇒ (0, x); tuple ⇒ (lo, hi) along the 1000→0 denoise axis.
```

`discrete` stratifies `num_train_timesteps` draws over the scheduler steps whose timesteps fall
inside `timestep_range`; every such step, including the last one, can be drawn.
`discrete_with_init` always includes the first in-range step, and `discrete_wo_init` excludes it.

> **Note**: DGPO feeds scheduler-scale timesteps (`[0, 1000]`) into `flow_match_sigma` before constructing `x_t = (1 - σ) x_0 + σ ε`. Training directly on unscaled timesteps would drive reward downward — the σ-scaling is mandatory for correct flow-matching behaviour.

### Group Completeness

DGPO's group-level sigmoid reweighting is only meaningful if every optimizer step sees a
**complete group** (all `K = group_size` copies of each prompt). Its sampler selection contract
therefore accepts only `GroupDistributedSampler`; `sampler_type: auto` resolves to that layout,
while an incompatible explicit choice fails instead of being silently rewritten.

**How it works**: `GroupDistributedSampler` packs complete groups into every global microbatch.
When K is divisible by W, every rank sees the same ordered groups and can derive dense IDs locally.
For packed layouts with groups smaller than the world size, Flow-Factory gathers only exact int64
`(source_id, unique_id)` rows once to derive the shared dense group-id space. The single
`accelerator.reduce` inside `_compute_group_dgpo_loss` sums partial per-rank contributions to
recover the full-group sigmoid weight.

**Geometric constraint**: `(num_replicas × per_device_batch_size) % group_size == 0` and
`group_size <= num_replicas × per_device_batch_size` must hold so every global microbatch packs an
integer number of complete groups. Flow-Factory never changes the configured group size;
incompatible geometry fails early, while `unique_sample_num_per_epoch` is aligned to complete
epochs.

DGPO rejects `kl_type` values other than `v-based` during argument parsing, including when
`kl_beta: 0`. Older versions warned and silently replaced `x-based`; migrate such configurations
by setting `kl_type: v-based` explicitly. The recorded configuration then agrees with the objective
actually executed and with its exact-resume identity.

DGPO explicitly declares the shared full-output CP gradient and drained-acquisition checkpoint
contract. Its group preference sums over logical DP replicas before the detached sigmoid; TP/CP
peers do not contribute duplicate members. The fast `ema_ref` remains algorithm-owned, is saved
as a runtime child, and advances once per optimizer step independently of the slow sampling EMA.

The selected native validation recipe combines Wan full tuning, FSDP2/BF16, TP2 + SP + CP2 x DP2,
`global_batch` groups, shared replay noise, nonzero frozen-reference KL and active `ema_ref`.
Ordered reward overlap uses tile-local statistics (`global_std: false`), one inner epoch, no
shuffle and complete accumulation windows. Independent CPU checks cover clipping and reference
branches; the native observer verifies logical-group sums, actual snapshot selection, pending
rewards during updates, drained evaluation and fresh-process continuation. See the selected
`dgpo-objective-contracts`, `dgpo-logical-group-contracts` and `wan-dgpo-overlap-native` cases in
[the validation catalog](../../config/validation/catalog.yaml). This leaf does not broaden an
adapter's declared CP/TP/SP layout or introduce a cross-machine acceptance requirement.

For a complete runnable setup, see `examples/dgpo/lora/sd3_5/default.yaml`.

## DMD2

`dmd2` [[16]](#ref16) is a data-free distribution-matching core on one prepared model bundle
and one optimizer root. Trainable roles are `generator` and `fake`. A rollout set is
`gradient_accumulation_steps` distinct dataloader batches (default auto GAS=1).
Distillation does **not** auto-align `unique_sample_num_per_epoch` to group-size
geometry; set GAS manually for a larger effective batch.

Each outer iteration runs `R` fake steps (the `fake` entry's `update_frequency`,
default 5), each on its own fresh rollout set, then one generator step on the last
set. The fake score thus sees `R` times as many generated samples as a single shared
set would give it, and the generator queries a fake score that has just fit the
current generator's samples. One iteration consumes `R × gradient_accumulation_steps`
dataloader batches. Same-role accumulation only: each phase is one optimizer step
over its set's GAS replay units.

Flow conversions:

```text
x_t = (1 - σ) x0 + σ ε
v = ε - x0
x0̂ = x_t - σ v
```

Each deterministic rollout stores all `num_inference_steps + 1` boundaries. A
replay unit draws one boundary, then samples `σ` uniformly from
`perturbation_timestep_range` (default `(0.02, 0.98)`). Fake minimizes velocity
MSE on detached generated `x0`; generator uses the stop-grad x0 DMD direction
against the frozen reference and `fake` scores.

The reference score is not a third role. It is the pre-finetune teacher, i.e. the
same components at an earlier point in time, so it is reached through
`adapter.use_ref_parameters()` rather than a declared component variant: it holds
no gradients and no optimizer state and must not cost a bundle member.

```yaml
train:
    trainer_type: 'dmd2'
    perturbation_timestep_range: [0.02, 0.98]
optimizers:
  - name: generator
    learning_rate: 1.0e-5
  - name: fake
    learning_rate: 1.0e-5
    update_frequency: 5   # fake (TTUR) steps per generator step
```

Optimizer hyperparameters come from the top-level `optimizers` list, one entry per
role. Omitting it uses the algorithm's published defaults. A role may select `muon`
there without the algorithm knowing the optimizer exists.

The same entries set the role cadence. The algorithm fixes the phase order (fake
first) and which roles may repeat; `update_frequency` on the `fake` entry sets the
TTUR repeats for DMD2, TDM, and TDM-R1. For DMD2 it is also the number of fresh
rollout sets per generator step. An entry that leaves `update_frequency`
unset keeps the algorithm default (five fake steps), and roles that step once per
cycle (`generator`, and TDM-R1's `surrogate`) reject values above 1 when the config
is parsed. The former `train.ttur_fake_updates` field fails with a migration error.

### Reward monitoring

The distillation loss is reward-free, but image quality is still worth watching.
Configure `eval_rewards` against an eval dataset and the shared epoch loop scores
samples on `eval.eval_freq`, exactly as it does for GRPO:

```yaml
eval:
  eval_freq: 50

eval_rewards:
  - name: quality
    reward_model: pickscore
```

Training rewards remain rejected for `dmd2` and `tdm`: an eval-only signal must not
become a training signal by accident. `tdm-r1` is the exception, since its generator
objective is reward-driven and it requires training rewards.

See [`examples/dmd2/lora/sd3_5/ocr.yaml`](../../examples/dmd2/lora/sd3_5/ocr.yaml)
for a validated four-step SD3.5 setup.

## TDM

`tdm` [[17]](#ref17) extends Diff-Instruct (https://arxiv.org/abs/2305.18455) to a few-step deterministic trajectory by aligning student trajectory and teacher trajectory at the distribution level. Each outer iteration consumes
`gradient_accumulation_steps / K` distinct dataloader batches, with K generated
boundaries per batch. Flattening them produces exactly `gradient_accumulation_steps`
role microsteps; K must divide the configured accumulation. Chronology is still fake
first: `R` fake phases (the `fake` entry's `update_frequency`), then one generator
phase. Interval validation keeps
interior `σ > 0`. Fake may use importance-weighted x0 MSE (`tdm_snr_gamma`);
generator uses Huber or the same stop-grad x0 surrogate. TDM explicitly declares
the bounded [CP trajectory lifecycle](../../docs/reference/parallelism/context-parallel.md#tdm-trajectory-lifecycle);
its strict subclass TDM-R1 must declare and qualify its own reward/surrogate semantics.

```yaml
train:
    trainer_type: 'tdm'
    num_inference_steps: 4
    use_huber: true
    huber_c: 1.0e-3
    tdm_snr_gamma: 5.0
optimizers:
  - name: fake
    update_frequency: 5
```

Score-query intervals are selected independently of the sampling distribution:

- `train.tdm_query_interval: trajectory` (compatibility default): query scores in the
  generated interval `(a, b)`.
- `train.tdm_query_interval: reverse`: query scores in `(a, tdm_query_max_sigma)`.
  `tdm_query_max_sigma` is in the primary component's actual sigma space, defaults to
  **1.0**, and must be above every lower boundary. An empty interval fails before loss
  computation. The upper endpoint remains open, so a value of 1.0 never samples sigma 1.

For K=4 and shift=3, the intervals are:

| Generated sigma interval | Trajectory queries | Reverse queries (`tdm_query_max_sigma=1.0`) |
|---|---|---|
| `[0.9, 1]` | `(0.9, 1)` | `(0.9, 1)` |
| `[0.75, 0.9]` | `(0.75, 0.9)` | `(0.75, 1)` |
| `[0.5, 0.75]` | `(0.5, 0.75)` | `(0.5, 1)` |
| `[0, 0.5]` | `(0, 0.5)` | `(0, 1)` |

Only the loss query interval changes. Generated trajectories and replay endpoints retain
stored coordinates. Multimodal adapters map the primary upper limit to their own component
coordinates; `tdm_query_max_sigma` is not an independent numeric cap on every modality.

Score-query times use `train.tdm_query_distribution` (also inherited by TDM-R1):

- `actual_uniform` (compatibility default): preserve the released TDM behavior by sampling
  uniformly in the actual scheduler interval with the coordinate's native dtype.
- `conditional_logit_normal`: for each selected query interval `(a, b)` in noise
  sigma space, draw `sigma = F^-1(F(a) + r * (F(b) - F(a)))`, with `r ~ U(0,1)`.
  `F` is the CDF of
  `sigmoid(N(tdm_query_logit_mean, tdm_query_logit_std^2))`; defaults are 0 and 1.
  The conditional density is `p(sigma) / (F(b) - F(a))` inside the interval and zero
  outside. There is no subsequent shift, sample clipping from the original distribution,
  or stretching of a sigmoid draw into each interval.
- `source_uniform`: invert the generation shift at both actual interval endpoints,
  sample uniformly between those pre-shift endpoints, and apply the same shift again.
  For `S(u) = gamma*u / (1 + (gamma-1)*u)`, the inverse is
  `S^-1(sigma) = sigma / (gamma - (gamma-1)*sigma)`.

There is no independent `tdm_time_shift` parameter. Generation captures the effective
scheduler shift on each rollout batch, including dynamic exponential (`gamma=exp(mu)`)
and linear (`gamma=mu`) shifts. TDM captures the primary scheduler's `set_timesteps()`
arguments during generation and snapshots the effective shift per sample before another batch or evaluation can change it.
The temporary wrapper preserves the method signature and is restored even on failure.
`source_uniform` requires a pure flow-shift schedule plus authoritative, mutually
consistent stored timestep/sigma coordinates. FlowMatchEuler and MiniMax H3 satisfy this
contract. A scheduler path that stores an integerized timestep beside a fractional sigma
must first publish the authoritative sigma rather than claiming exact source-coordinate
support. Missing schedule calls or different effective shifts within one rollout raise an
error. Additional terminal stretching, sigma inversion, or Karras/exponential/beta grid
conversions are rejected because they are not a pure flow shift.

The captured shift is private trainer runtime provenance. It is registered before any async
reward submission and never enters sample `extra_kwargs`, reward payloads, model kwargs,
serialization, or distributed gathers. All K boundaries in one replay microbatch share one
immutable query context and one mapped reverse cap.

For K=4 and shift=3, the actual boundaries are `1000 -> 900 -> 750 -> 500 -> 0`.
Each example and boundary draws independently; fake and generator phases redraw.
All K boundaries remain equally weighted: this is an equal mixture of interval
conditionals, not the global untruncated logit-normal distribution. Existing fake-score
importance weighting is unchanged.

Probability calculations use float64, with tail reflection for numerical stability.
Unrepresentable conditional probability intervals raise an error. Output rounding protects
strictly interior primary times; mapped component endpoint collisions still trigger a redraw.
Exact-state resume identity includes only active query fields: the reverse cap only for
`reverse`, logit parameters only for `conditional_logit_normal`, and effective static shifts
only for `source_uniform`. The compatibility defaults retain the released trajectory-uniform
objective; selecting another policy intentionally changes the objective.

```yaml
train:
    tdm_query_interval: reverse  # Or: trajectory
    tdm_query_max_sigma: 1.0  # Actual primary sigma; reverse only
    tdm_query_distribution: conditional_logit_normal
    tdm_query_logit_mean: 0.0
    tdm_query_logit_std: 1.0
```

See [`examples/tdm/lora/sd3_5/ocr.yaml`](../../examples/tdm/lora/sd3_5/ocr.yaml)
and [`examples/tdm/lora/minimax_h3_t2va/default.yaml`](../../examples/tdm/lora/minimax_h3_t2va/default.yaml).

## TDM-R1

`tdm-r1` focuses on reinforcing the few-step generator via universal reward. It adds a learned `surrogate` role on top of TDM's `generator` and `fake`,
and queries the same frozen pretrained reference through `use_ref_parameters()`.
Each `optimize()` call is sequential: fake × `R`, one surrogate step, then one
generator step. With `group_contiguous`, each rank holds complete groups and
preference reductions stay rank-local. With `group_distributed`, every group is
split evenly across ranks and preference statistics are reduced globally. Startup
validation enforces the selected sampler's group geometry.
The surrogate scores a detached stored boundary using the same perturbation for
its live, frozen-reference and slow-copy queries, then applies `group_preference_loss`
to endpoint advantages. The generator replays one live transition and follows
detached clean-state directions; it does not backpropagate surrogate preference scores.
Generator loss keeps the TDM distribution anchor and mixes two reward directions as
`tdm_weight * cfg_reward + (1 - tdm_weight) * surrogate_reward`.
The published recipe explicitly selects `reverse + source_uniform + max_sigma=1.0`;
the shared argument defaults remain the backward-compatible trajectory-uniform policy.
See [TDM-R1 context parallelism](../../docs/reference/parallelism/algorithms/tdm-r1.md) for the three-role CP
contract, acquisition-wide reward overlap, guidance semantics and focused evidence.

DeepSpeed ZeRO-1/2 is allowed under sequential phases, the same as DMD2/TDM.
ZeRO-3 remains globally unsupported. DDP, FSDP1, FSDP2, and ZeRO-2 have real
SD3.5 backward/checkpoint coverage; the published OCR recipe additionally validates
the official TDM initialization and all three role updates on 16-GPU FSDP2, while
its production LoRA launch uses DeepSpeed ZeRO-2.

```yaml
train:
    trainer_type: 'tdm-r1'
    tdm_weight: 0.3
    surrogate_preference_beta: 10.0
    advantage_aggregation: 'gdpo'
    advantage_clip_range: 5.0
optimizers:
  - name: fake
    update_frequency: 1
```

See [`examples/tdm_r1/lora/sd3_5/ocr.yaml`](../../examples/tdm_r1/lora/sd3_5/ocr.yaml)
for the official-aligned SD3.5 OCR setup: rank-32 LoRA, G24, 48 prompt groups,
`surrogate_preference_beta=10`, `tdm_weight=0.3`, and one fake/surrogate/generator update per epoch.
Related work: [[12]](#ref12).

## DiffusionART

Use `train.trainer_type: art` for reward-guided regression on saved Euler ODE trajectories.
It forms one endpoint/reward covariance direction per complete prompt group, freezes the
rollout velocities, then replays them under the configured optimizer schedule. The default
recipe uses **two sequential parameter updates on disjoint sample halves**.
A directional trust mask permits corrective moves while limiting outward movement.

ART requires `rank_local` (`group_contiguous`) groups. Update counts, inner epochs and
advantage reduction follow the shared configuration; FP32 trajectory storage is the default. Single-latent and structured audio/video trajectories use component-aware
objectives. Async scoring and ordered/ready complete-group overlap are supported. See the [ART guide](art.md) for the
objective, configuration, sampler arithmetic, precision and selected evidence.

## DiffusionNFT

This algorithm is introduced in [[7]](#ref7). Unlike GRPO, which couples sampling dynamics with training timesteps, **DiffusionNFT** decouples them entirely by optimizing a contrastive objective directly on the forward flow-matching process.

Concretely, DiffusionNFT contrasts implicit positive and negative policies ($v_\theta^+$ and $v_\theta^-$), weighted by a normalized reward $r \in [0, 1]$, to identify a policy improvement direction *without* requiring tractable likelihood estimation or SDE-based sampling. This makes the algorithm inherently solver-agnostic.

To use this algorithm, set:

```yaml
train:
    trainer_type: 'nft'
```

Since DiffusionNFT decouples training from sampling dynamics, you can freely choose the sampling solver. Using the `ODE` solver during sampling typically yields higher image quality:

```yaml
train:
  num_train_timesteps: 2 # Timesteps to train on. 0 or `null` derives it as
                         # int(num_inference_steps * timestep_range span).
  time_sampling_strategy: discrete_with_init # Options: uniform, logit_normal, discrete, discrete_with_init, discrete_wo_init
  time_shift: 3.0
  timestep_range: 0.3 # Train using only the first 30% of timesteps.

scheduler:
    dynamics_type: 'ODE' # Other options are also available.
```

> **Note**: Since Reinforcement Learning typically requires exploration, it is often beneficial to experiment with SDE-based `dynamics_type` settings as well. Using `CPS`[[9]](#ref9) for NFT sampling is also a good choice.

### Shared replay noise (`use_shared_noise`)

`train.use_shared_noise` (default `false`) makes samples in one group share one forward-process noise tensor at each training timestep. The next timestep draws again, the same rule as [DGPO](#shared-rng-across-groups). It does not change the rollout's initial latent; that is `init_same_noise` on the coupled algorithms. Turning it on requires `sampling_group_id` on every sample.

Training coordinates are seeded from `(seed, epoch, inner_epoch, batch_index)` and passed to `TimeSampler`. One microbatch's `num_train_timesteps` draws stay spread out, and the next microbatch draws a different set. AWM uses the same generator. With `use_shared_noise` left off, each sample still gets its own forward-process noise, now seeded by `(seed, epoch, sample id, timestep_index)`.

SFT and offline DPO seed their per-sample time matrix and noise from the offline record ids. Online DPO and CRD do the same from `sampling_sample_id`. TDM seeds each query-time draw and each conditional fresh-noise draw on its own counter, so repeated Monte Carlo draws stay distinct and a rerun repeats them.

```yaml
train:
    trainer_type: 'nft'
    use_shared_noise: true
```

### Old Policy via EMA

The original DiffusionNFT implementation maintains two separate EMA copies of the model: one for general EMA smoothing and one as the "old policy" used for off-policy sampling. Flow-Factory simplifies this design by retaining only a single EMA copy that serves as the old policy. This reduces memory overhead while preserving the core stabilization mechanism.

When `off_policy` is enabled, the EMA model is used to generate trajectories during sampling, while the current policy is optimized against these trajectories. This off-policy setup stabilizes training by preventing the sampling distribution from shifting too rapidly.

```yaml
train:
  off_policy: true  # Use EMA parameters for off-policy sampling
  ema_decay_schedule: "piecewise_linear"  # Options: constant, power, linear, piecewise_linear, cosine, warmup_cosine
  ema_decay: 0.5        # EMA decay rate (0 to disable)
  ema_update_interval: 1  # EMA update interval (in epochs)
  ema_device: "cuda"      # Device to store EMA model (options: cpu, cuda)
```

> **Tip**: The `piecewise_linear` schedule is recommended for DiffusionNFT. It starts with a lower decay rate to allow faster initial policy divergence and gradually increases the decay to stabilize later training. You can fine-tune this behavior with `train.flat_steps` and `train.ramp_rate`; they are forwarded to the EMA decay schedule without validation, so a misspelled key has no effect.

## AWM: Advantage Weighted Matching

This algorithm is introduced in [[10]](#ref10). **Advantage Weighted Matching** further aligns RL optimization with the flow-matching pretraining objective by weighting the standard velocity matching loss with per-sample advantages. This formulation incorporates reward-based guidance directly into the velocity matching loss, effectively aligning the optimization target with the original flow-matching objective.

Like DiffusionNFT, AWM decouples training from sampling dynamics and is therefore solver-agnostic. To use this algorithm, set:

```yaml
train:
    trainer_type: 'awm'
```

The relevant sampling and timestep configuration parameters are the same as those described in the [DiffusionNFT](#diffusionnft) section, including `use_shared_noise` for group-shared replay re-noising.

### Training Stability

AWM typically converges faster than other algorithms due to its direct advantage weighting on the velocity matching loss. However, this rapid update dynamic also makes it more prone to training instability — the policy can diverge quickly if left unconstrained, leading to reward hacking or training collapse.

To stabilize AWM training, it is strongly recommended to combine **EMA-based KL regularization** with **PPO-style clipping**:

```yaml
train:
  trainer_type: 'awm'
  # EMA KL regularization: penalizes deviation from the EMA-smoothed policy
  ema_kl_beta: 0.1        # Coefficient of KL loss between current policy and EMA policy
  ema_decay: 0.9           # EMA decay rate
  ema_decay_schedule: 'power'  # Options: constant, power, linear, piecewise_linear, cosine, warmup_cosine
  ema_update_interval: 1   # EMA update interval (in epochs)
  ema_device: "cuda"
  # PPO-style clipping: prevents excessively large policy updates
  clip_range: 1.0e-5       # Clipping range for the policy ratio
  adv_clip_range: 5.0      # Advantage clipping range
```

> **Important**: Removing both constraints, `ema_kl_beta: 0` together with a `clip_range` so wide that it never binds, is **not recommended** for AWM: the unconstrained advantage weighting can easily collapse training. `ema_kl_beta` is a soft constraint that keeps the current policy close to a moving average, while the always-applied `clip_range` clamp is a hard constraint on per-step policy updates.

### AWM Weighting

AWM scores each sample with a weighted matching log-probability. With the per-sample mean squared
error $\ell = \mathrm{mean}\big((v_\theta(x_t, t) - (\epsilon - x_0))^2\big)$ and the noise level
$\sigma = t / 1000 \in [0, 1]$, the log-probability is $-\ell$ reweighted as below. The trainer then
forms the ratio $r = \exp(\log p_\theta - \log p_{\text{old}})$ and minimizes the PPO-style clipped
surrogate $-A \cdot r$, so the weighting shapes the ratio rather than multiplying the advantage directly.

```yaml
train:
  awm_weighting: 'ghuber'  # Options: Uniform, t, t**2, huber, ghuber
  ghuber_power: 0.25        # Power parameter for generalized Huber weighting (only used with 'ghuber')
```

| Weighting  | Weighted log-probability                                                        | Description                                                                                           |
|------------|---------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|
| `Uniform`  | $-\ell$                                                                         | No reweighting. All timesteps contribute equally.                                                     |
| `t`        | $-\sigma \ell$                                                                  | Linear noise-level weighting. Upweights noisier timesteps.                                            |
| `t**2`     | $-\sigma^2 \ell$                                                                | Quadratic noise-level weighting. More aggressively upweights noisier timesteps.                       |
| `huber`    | $-\sigma \, (\sqrt{\ell + 10^{-10}} - 10^{-5})$                                   | Huber-style matching that suppresses large errors, weighted by $\sigma$.                              |
| `ghuber`   | $-\frac{\sigma}{p} \, \big((\ell + \varepsilon)^{p} - \varepsilon^{p}\big)$          | Generalized Huber with power $p$ (`ghuber_power`, default `0.25`) and $\varepsilon = 10^{-10}$. Tunable robustness against outliers. |

> **Tip**: `ghuber` with a small power (e.g., `0.25`) provides a good balance between robustness and gradient signal strength. `Uniform` is the simplest baseline and works well when reward signals are clean and low-variance.

> **Note**: DPO, DGPO, DiffusionNFT, and AWM are forward-diffusion-based RL algorithms: they decouple training from the sampling dynamics and are solver-agnostic, so any ODE/SDE solver can generate the trajectories.


## CRD: Centered Reward Distillation

This algorithm is introduced in [[13]](#ref13). **Centered Reward Distillation (CRD)** is a forward-process RL method that matches implicit model rewards (estimated from prediction error in velocity space) with centered external rewards. The key insight is that the unknown prompt-dependent normalizer cancels under *within-prompt centering*, yielding a well-posed reward-matching objective.

CRD maintains two named parameter snapshots alongside the current model:
- **Old model** (`_crd_old`): used to estimate implicit rewards via prediction error difference.
- **Sampling model** (`_crd_sampling`): used for off-policy rollout generation, blended toward the current model over time.

To use this algorithm, set:

```yaml
train:
    trainer_type: 'crd'
```

### Key Hyperparameters

```yaml
train:
  trainer_type: 'crd'

  # CRD loss
  crd_beta: 1.0           # Scaling factor for reward-matching loss
  crd_loss_type: 'mse'    # Options: mse, bce
  use_old_for_loss: true  # Use old model snapshot for implicit reward (recommended)
  adaptive_logp: true     # Adaptive per-sample weighting of implicit reward terms
  weight_temp: -1.0       # Softmax temperature τ for centering (-1 = uniform/τ→∞)

  # Model snapshot decay schedules
  # Format: "start_step-start_value-slope-end_value" or int preset key
  old_model_decay: "0-0.25-0.005-0.999"      # Paper (OCR): min(0.25 + 0.005t, 0.999)
  sampling_model_decay: "75-0.0-0.0075-0.999" # Paper (OCR): delayed start at step 75

  # KL regularization anchored to CFG-guided pretrained reference
  kl_beta: 0.1            # KL coefficient
  kl_cfg: 4.5             # CFG scale for teacher reference model
  reward_adaptive_kl: true  # Scale KL by reward to accelerate early learning
  ref_param_device: 'cuda'

  # Timestep sampling
  timestep_range: 0.99    # Top 99% of denoising steps (original CRD default)
  num_train_timesteps: 20   # recipe value; the default 0 derives int(num_inference_steps * timestep_range span)
  time_sampling_strategy: discrete
  time_shift: 3.0

  # Advantage clipping
  adv_clip_range: 5.0
```

### Centering Modes (`weight_temp`)

| `weight_temp` | Mode | Description |
|---|---|---|
| `< 0` | Uniform (τ→∞) | Simple mean centering; recommended default |
| `== 0` | Hard selection | Positive pool (adv > 0) vs negative pool (adv < 0) |
| `> 0` | Softmax temperature | Dual-direction: `softmax(adv/τ)` and `softmax(-adv/τ)` |

The optimization path clips advantages and maps them into `[0, 1]` before these
centers. Consequently, hard weighting's negative pool is empty in normal training
and uses its uniform fallback; signed helper inputs exercise additional branches
but do not describe the production normalized input. This behavior is preserved.
Centers gather distinct logical DP replicas at a fixed TP/CP coordinate; model
peers are not additional samples. Uniform duplication would leave ideal weighted
means unchanged, so the logical gather establishes ownership and cardinality.

CRD prepares every acquisition batch's old-policy query before the first update.
Its times, noise, conditioning and old outputs remain device resident through pass
two. Ordered reward overlap validates frozen source/sample identities and all
advantages before attaching feedback to any prepared batch. Both named snapshots
advance only at acquisition boundaries, using their separate schedules evaluated
at the completed optimizer step. See the bounded [CRD CP evidence](../../docs/reference/parallelism/algorithms/crd.md).



## DiffusionOPD: On-Policy Distillation

This algorithm is introduced in [[14]](#ref14). **DiffusionOPD** is a multi-task distillation method: instead of jointly optimizing several rewards from scratch, it first trains one task-specialized **teacher** per task (e.g. GenEval, OCR, aesthetics) and then distills their capabilities into a single unified **student** along the student's own rollout trajectories. This reduces reward conflict and catastrophic forgetting relative to multi-reward RL.

Unlike the policy-gradient algorithms above, DiffusionOPD directly matches teacher and student predictions at each student-visited state. For ODE dynamics, let `x_t` be the shared current state, `v` the predicted velocity, `dt` the scheduler step, and `sigma = flow_match_sigma(t)`. The configured target `y` is:

```
loss_target = "xt": y = mu = x_t + v * dt
loss_target = "v":  y = v
loss_target = "x0": y = x_t - sigma * v
```

Here `xt` means the **one-step transition mean** `mu`, not the shared current input `x_t`. Because teacher and student receive the same `x_t`, the ODE target differences obey:

```
MSE(xt) = dt^2 * MSE(v)
MSE(x0) = sigma^2 * MSE(v)
```

For target error `d = y_S - y_T`, the per-sample spatial loss is:

```
self_normalize = false: mean(d^2)
self_normalize = true:  mean(d^2) / (stop_gradient(mean(abs(d))) + 1e-8)
```

`loss_target` and `self_normalize` are independent, producing six combinations: `xt`, `xt_norm`, `v`, `v_norm`, `x0`, and `x0_norm`. The detached denominator follows DiffusionNFT-style self-normalization: it rescales each realized student-teacher gap without allowing gradients through the scale.

The dynamics support matrix is:

| `loss_target` | ODE | SDE | Additional denominator |
|---|---|---|---|
| `xt` | Yes | Yes | SDE transition variance from `scheduler.get_kl_divergence_denominator()` |
| `v` | Yes | No | None |
| `x0` | Yes | No | None |

`v` and `x0` fail fast under non-ODE dynamics because the target conversion assumes the ODE relation `mu = x_t + v * dt`. The `xt` target remains valid for Flow-SDE, Dance-SDE, and CPS; after optional self-normalization it is divided by the scheduler transition variance. No target uses the historical `0.5` multiplier. DiffusionOPD rejects training `rewards` because its execution contract has no feedback stage. Configure periodic monitoring only under `eval_rewards`; those scores are used by `evaluate()` and never enter the distillation loss.

### How it works (2-pass per epoch)

Built directly on the multi-dataset infrastructure (`data.datasets`, per-source `source`/`source_id`, `train_dataloaders_by_source`), so each teacher is routed to one or more training datasets:

1. **`sample()`** — the student rolls out on-policy trajectories over the multi-source dataloader (each sample tagged with its `source`), reusing the standard sampling pipeline.
2. **`optimize()` PASS 1** (`no_grad`) — for each teacher (exactly **one** weight swap, via the named-parameter snapshot), forward over its routed samples' stored states `x_j`, project into the configured target space, and cache the detached teacher target on each sample.
3. **`optimize()` PASS 2** (student params only) — a standard gradient loop forwards the student at the same `x_j`, applies the same projection, and matches each sample to its own cached teacher target. A micro-batch may mix teachers.

Teacher swaps are thus **M-per-epoch** (one per teacher), the gradient loop runs with student params only (no autocast-cache toggling, no DDP bypass), and metrics are logged as `train/distill_loss` and `train/distill_loss_<teacher_name>`.

Which denoising steps are distilled is set by `train.timestep_range` (default `0.99`), the same fraction idiom NFT uses: a float `f` selects the band `[0, f]` of the trajectory's step indices (the first `f`-fraction of denoising steps, skipping the near-clean tail), and a tuple is an explicit `[lo, hi]` band. This reproduces upstream DiffusionOPD's `timestep_fraction` and is **dynamics-agnostic** — it selects by trajectory step index rather than the SDE-only stochastic-step set, so it works identically under ODE and SDE.

### Teacher loading

DiffusionOPD supports all four **`student × teacher`** combinations (`lora+lora`, `full+full`,
`lora+full`, and `full+lora`), and a single run may mix LoRA and full-weight teachers across
datasets. Each teacher specifies `path`, optional `checkpoint_type` (`"auto"`, `"lora"`, or
`"full"`), and optional `base_model_path` (used only when merging a LoRA teacher into a
full-weight student; defaults to `model.model_name_or_path`). Local paths and Hugging Face Hub
repo ids are both accepted.

- **`lora` student + `lora` teacher**: strict LoRA value import copies teacher LoRA weights into
  the student's prepared adapter slot (preserving wrapped module identities and distributed
  DTensor placements), captures the `trainable`-scope named snapshot, and restores the student.
  Flow-Factory/PEFT exports and component-prefixed Diffusers LoRA exports are supported.
- **`full` student + `full` teacher** and **`lora` student + `full` teacher**: sharded slice
  loading reads only each rank's local DTensor slice directly from disk (`safetensors`, sharded
  `*.safetensors.index.json`, Diffusers `model_index.json` component directories, or `.bin`
  fallback) without mutating live student parameters. Under `lora` student + `full` teacher,
  PASS 1 automatically disables the student's LoRA adapters and swaps only base weights
  (`parameter_scope="base"`). Under `full` student + `full` teacher, all component parameters
  (`parameter_scope="all"`) are swapped so frozen layers in partial full-FT match the teacher.
- **`full` student + `lora` teacher**: reads each rank's local slice of `base_model_path` and
  merges the teacher's LoRA delta in local slice space (`W_local + scale * (B_slice @ A_slice)`)
  into an `all`-scope snapshot without materializing a full merged model.

Complete parameter names, global shapes, floating-point dtypes, finite values, and destination
dtype bounds are validated before constructing snapshots or mutating any weights.

DiffusionOPD explicitly admits the bounded [context-parallel training contract](../../docs/reference/parallelism/context-parallel.md#diffusionopd-teacher-lifecycle).
For `lora+lora` teachers, snapshots are serialized into exact-state checkpoints and restored
without needing the external teacher files on resume. For external `full` or merged `full+lora`
teachers, exact-state checkpoints record a lightweight SHA-256 file and parameter-schema
fingerprint (`ExternalSnapshotIdentityChild` + `external_teacher_fingerprints` in runtime
identity) instead of duplicating multi-gigabyte teacher weights into every checkpoint; resume
reloads the external slices and fails fast before mutating student or optimizer state if any
external teacher file is missing or modified. Teacher targets remain acquisition-local caches
and are regenerated at the next rollout. CP does not add a training reward or overlap stage.

To use this algorithm, set:

```yaml
train:
  trainer_type: 'diffusion-opd'

  teachers:
    - name: "geneval-teacher"                            # unique id (named snapshot + log keys)
      path: "quanhaol/DiffusionOPD/GenEvalTeacher/lora"  # local path or HF spec owner/repo[/subfolder][@rev]
      applicable_datasets: [geneval]                     # distill on geneval rollouts
      # checkpoint_type: "auto"                          # (optional) auto | lora | full
      # base_model_path: null                            # (optional) base checkpoint when merging a LoRA teacher into a full student
      # guidance_scale: 4.5                              # (optional) per-teacher CFG override (null = student CFG)
    - name: "ocr-teacher"
      path: "quanhaol/DiffusionOPD/OCRTeacher/lora"
      applicable_datasets: [ocr]

  teacher_param_device: 'cuda'  # teacher snapshot device: 'cuda' (fast swaps) / 'cpu' (low VRAM)
  guidance_scale: 1.0           # student CFG for rollout + forward
  timestep_range: 0.99          # distill the first 99% of denoising steps (upstream timestep_fraction)
  loss_target: "xt"             # Options: xt, v, x0 (v/x0 require ODE)
  self_normalize: false         # Independent detached error normalization

scheduler:
  dynamics_type: "ODE"  # mean matching; switch to Flow-SDE + noise_level>0 for SDE distillation
  noise_level: 0.0
```

Each teacher's `applicable_datasets` must reference declared `data.datasets[*].name` entries (validated at config load). The config schema allows several teachers to share a dataset for a future multi-teacher/ensemble trainer, but the current `DiffusionOPDTrainer` requires exactly one teacher per dataset and raises otherwise. See [`examples/opd/lora/sd3_5/`](../../examples/opd/lora/sd3_5) for three complete configs; `DiffusionOPD_aligned.yaml` reproduces the official setup.

## iTDM

**Instantaneous Trajectory Distribution Matching (`itdm`)** [[18]](#ref18) is a **decoupled** online RL algorithm (`generation + runtime_reward`) that takes the infinitesimal step-size limit ($\delta \downarrow 0$) of [TDM](#tdm) [[17]](#ref17) on the local one-step transport map $T_\theta(x_t) = x_t - \delta v_\theta(x_t, t)$ toward the time-local reward-guided target $\pi_t^R(x) \propto q_t(x)\exp(m_t(x))$ with $m_t(x) = \mathbb{E}[R \mid x_t = x]$, whose score differs from the rollout behavior marginal $q_t$ purely by the reward-driven score correction $s_{\pi_t^R}(x_t) - s_{q_t}(x_t) = \nabla_x m_t(x_t)$. Via the Gaussian posterior-score identity in the instantaneous limit, $\nabla_x m_t(x_t)$ collapses into an **exact sample-level gradient anchored at the behavior marginal velocity** $v_q(x_t, t) = \mathbb{E}[\epsilon - x_0 \mid x_t]$—requiring neither trajectory backpropagation, multi-step boundary storage (`trajectory_indices=[-1]`, `compute_log_prob=False`), nor a separate reward-tilted surrogate score network, and supporting deterministic high-order ODE solvers such as `dpmpp_2m`.

Existing forward-diffusion RL methods rely on signed reward-weighted regression (RWR) centered at $v_\theta$, $\mathcal{L}_{\mathrm{RWR}}^A(\theta) = \mathbb{E}\big[A\,\|(\epsilon - x_0) - v_\theta(x_t, t)\|_2^2\big]$, whose population gradient decomposes into the `itdm` gradient plus two extraneous drift terms whenever behavior–policy mismatch ($v_\theta \neq v_q$) arises under CFG rollouts, off-policy updates, or finite-step discretization: (1) **baseline-induced drift**, where subtracting a prompt baseline $b(c) > 0$ breaks baseline invariance and pushes $v_\theta$ away from $v_q$, and (2) **coarse rollout-artifact drift**, which pulls $v_\theta$ toward the coarse few-step ODE marginal $q_t$. `itdm` eliminates both drift terms at the auxiliary optimum by tracking $v_q$ online with an auxiliary `fake` (DSM) LoRA denoiser and anchoring $v_\theta$ to the frozen pretrained reference $v_{\text{ref}}$ across two sequential role phases per inner epoch:

1. **Online DSM (`fake` role)**: Updated every epoch at `guidance_scale=1.0` on forward-noised states $x_t = (1 - \sigma_t) x_0 + \sigma_t \epsilon$ with target velocity $u_t = \epsilon - x_0$:
   $$
   \mathcal{L}_{\text{fake}}(\phi) = \mathbb{E}_{x_0, t, \epsilon}\!\left[\big\| v_\phi^{\text{fake}}(x_t, t) - (\epsilon - x_0) \big\|_2^2\right]
   $$
   At optimum, $v_\phi^{\text{fake}}(x_t, t) \approx v_q(x_t, t) = \mathbb{E}[\epsilon - x_0 \mid x_t]$ estimates the instantaneous behavior marginal velocity of the current generator's terminal distribution.
2. **Advantage-revised policy (`generator` role)**: Updated every `train.ttur` acquisition cycles (`(epoch + 1) % ttur == 0`) after all `fake` updates, revisiting the **same** $(x_t, t, \epsilon)$ perturbations. Given group-normalized advantages $A(x_0)$ (`advantage_aggregation`, default `'gdpo'`) scaled and clipped as $w = \mathrm{clip}(A(x_0), -c, c) / 5$ (`c = advantage_clip_range`, default `5.0`), `itdm` forms a detached revised velocity target:
   $$
   \hat{v}_{\text{rev}} = \mathrm{sg}\!\Big(v_\theta(x_t, t) + w \cdot \big((\epsilon - x_0) - v_\phi^{\text{fake}}(x_t, t)\big)\Big)
   $$
   and minimizes the revision MSE together with optional velocity-space regularization (`kl_beta`, default `0.001`; `0` disables the reference forward) against the adapter-disabled frozen base model $v_{\text{ref}}$ queried via `use_ref_parameters()` at `train.guidance_scale`:
   $$
   \mathcal{L}_{\text{gen}}(\theta) = \big\| v_\theta(x_t, t) - \hat{v}_{\text{rev}} \big\|_2^2 + \beta_{\text{kl}} \big\| v_\theta(x_t, t) - v_{\text{ref}}(x_t, t) \big\|_2^2
   $$

Because $\hat{v}_{\text{rev}}$ is stop-gradient detached, minimizing $\|v_\theta - \hat{v}_{\text{rev}}\|_2^2$ yields the straight-through gradient $2 w \big(v_\phi^{\text{fake}}(x_t, t) - (\epsilon - x_0)\big) \nabla_\theta v_\theta(x_t, t)$, preserving **exact baseline invariance** for any centered advantage $A = R - b(c)$ even when $v_\theta \neq v_q$ while keeping negative-advantage updates ($w < 0$) bounded against a detached residual.

```yaml
train:
    trainer_type: 'itdm'
    num_inference_steps: 10
    num_train_timesteps: 4
    max_timestep_index: 8
    gradient_step_per_epoch: 1
    gradient_accumulation_steps: auto
    ttur: 1
    kl_beta: 0.001
    advantage_aggregation: 'gdpo'
    advantage_clip_range: 5.0
scheduler:
    dynamics_type: 'ODE'
    solver: 'dpmpp_2m'   # Or 'pipeline' for native SD3.5 Euler
optimizers:
  - name: generator
    learning_rate: 1.0e-4
  - name: fake
    learning_rate: 3.0e-4
```

**Cadence and shared perturbations**: Unlike `dmd2`, `tdm`, and `tdm-r1` (which repeat `fake` within one cycle via `optimizers[*].update_frequency`), `itdm` requires `update_frequency: 1` on both optimizer entries and controls cross-epoch policy cadence with `train.ttur`. Each inner epoch draws `num_train_timesteps` distinct rollout step indices without replacement from `0` through `max_timestep_index` using a rank-synchronized generator (`1 <= num_train_timesteps <= max_timestep_index + 1 <= num_inference_steps`; e.g., four indices from `0..8` on a ten-step rollout, skipping the near-clean final step). Forward-process noise is keyed by `(seed, epoch, inner_epoch, batch_offset, timestep_index, data_parallel_rank)`. Both roles and all TP/CP peers in one data replica reuse the same perturbations without storing them. By default, optimization retains rollout order. Set `train.shuffle_samples: true` to shuffle after advantage computation and reuse the same order across both roles.

Keep `gradient_accumulation_steps: auto` as in the shipped recipes. After sampler alignment,
the framework derives the number of local batches per update from the logical DP size and
`gradient_step_per_epoch`, then multiplies by `num_train_timesteps`. Fake and generator use
separate accumulation windows, so the number of roles does not multiply GAS. See the
[parallelism guide](../parallelism/configuration.md) for the applicable SD3.5 TP/SP/CP settings.

**Model, variants, multi-modal reduction, and solver**: `itdm` is model-agnostic and supports any registered image, video, or joint audio-video adapter (including 3D packed tokens, 4D image latents, 5D video latents, `StructuredTrajectory`, `active_masks`, and canonical boundary-normalized velocities across all 19 models including MiniMax-H3) in both `lora` and `full` fine-tuning modes, under `ODE` or stochastic SDE rollouts (`training rewards` and `group_size >= 2` are required). Both roles share the multi-role optimizer and checkpoint runtime (default AdamW uses `learning_rate=3.0e-4` with `betas=(0.9, 0.999)` for `generator` and `betas=(0.0, 0.999)` for `fake`). In LoRA mode the `fake` adapter starts as a copy of the `generator` LoRA; in full-weight mode the variant registry clones the base module lazily without breaking FSDP2 sharded materialization. For the `fake` DSM role, forward kwargs apply the adapter's `offline_training_forward_overrides` (neutral guidance) while `generator` and reference queries keep rollout guidance; multi-modal losses average active elements per component with equal modality weights (matching DiffusionART). When `train.max_timestep_index` is omitted (`null`), it defaults to `max(0, num_inference_steps - 2)` so shorter schedules work out of the box. The shipped SD3.5 recipes generate 24 images for each of 24 prompts (576 images per rollout), update the policy once per epoch, and set `scheduler.solver: dpmpp_2m` (deterministic DPM-Solver++ 2M, inheriting each model's pipeline `shift` and dynamic shifting) for 10-step rollouts and 40-step evaluation; any registered model may use either `scheduler.solver: pipeline` or `scheduler.solver: dpmpp_2m`. See the [SD3.5 configurations](../../examples/itdm/lora/sd3_5).

## ReFL

ReFL uses `generation + differentiable_reward`. A selected saved-state prediction is
projected to clean data, decoded and scored with input gradients through frozen auxiliary
networks. Its training rewards declare gradient capabilities. Read the
[ReFL guide](refl.md) for objective, late-step selection, recipe and supported layouts.

## DRaFT-K

DRaFT-K evaluates a differentiable reward on the decoded sampling endpoint across
all registered image, video, and joint audio-video adapters (`lora` and `full`,
`DDP`/`FSDP2`/`DeepSpeed ZeRO-1/2`, and shared `TP`/`SP`/`CP`). The first
`T - K` Euler ODE steps run without gradients and the last `K` steps
differentiate through each successive latent. See the [DRaFT-K guide](draft.md)
for the recipe and validation scope.

## DRTune

DRTune evaluates a differentiable reward on the native Euler endpoint or a
clean estimate projected from an earlier stop across all registered image, video,
and joint audio-video adapters (`lora` and `full`, `DDP`/`FSDP2`/`DeepSpeed ZeRO-1/2`,
and shared `TP`/`SP`/`CP`). It retains parameter gradients for equally spaced
denoiser predictions with detached inputs, while Euler updates carry the live
state across every visited step. See the [DRTune guide](drtune.md) for the
recipe and validation scope.

## References

* <a name="ref1"></a>[1] [**Flow-GRPO:** Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470)
* <a name="ref2"></a>[2] [**DanceGRPO:** Unleashing GRPO on Visual Generation](https://arxiv.org/abs/2505.07818)
* <a name="ref3"></a>[3] [**MixGRPO:** Unlocking Flow-based GRPO Efficiency with Mixed ODE-SDE](https://arxiv.org/abs/2507.21802)
* <a name="ref4"></a>[4] [**TempFlow-GRPO:** When Timing Matters for GRPO in Flow Models](https://arxiv.org/abs/2508.04324)
* <a name="ref5"></a>[5] [**GRPO-Guard:** Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping](https://arxiv.org/abs/2510.22319)
* <a name="ref6"></a>[6] [**PaCo-RL**: Advancing Reinforcement Learning for Consistent Image Generation with Pairwise Reward Modeling](https://arxiv.org/abs/2512.04784)
* <a name="ref7"></a>[7] [**DiffusionNFT**: Online Diffusion Reinforcement with Forward Process](https://arxiv.org/abs/2509.16117)
* <a name="ref8"></a>[8] [**DGPO**: Reinforcing Diffusion Models by Direct Group Preference Optimization](https://arxiv.org/abs/2510.08425)
* <a name="ref9"></a>[9] [**<u>C</u>oefficients-<u>P</u>reserving <u>S</u>ampling** for Reinforcement Learning with Flow Matching](https://arxiv.org/abs/2509.05952)
* <a name="ref10"></a>[10] [**<u>A</u>dvantage <u>W</u>eighted <u>M</u>atching**: Aligning RL with Pretraining in Diffusion Models](https://arxiv.org/abs/2509.25050)
* <a name="ref11"></a>[11] [**Diffusion-DPO**: Diffusion Model Alignment Using Direct Preference Optimization](https://arxiv.org/abs/2311.12908)
* <a name="ref12"></a>[12] [**TDM-R1**: Reinforcing Few-Step Diffusion Models with Non-Differentiable Reward](https://arxiv.org/abs/2603.07700)
* <a name="ref13"></a>[13] [**CRD**: Diffusion Reinforcement Learning via Centered Reward Distillation](https://arxiv.org/abs/2603.14128)
* <a name="ref14"></a>[14] [**DiffusionOPD**: A Unified Perspective of On-Policy Distillation in Diffusion Models](https://arxiv.org/abs/2605.15055)
* <a name="ref15"></a>[15] [**Flow-DPPO**: Divergence Proximal Policy Optimization for Flow Matching Models](https://arxiv.org/abs/2606.11025) ([Code](https://github.com/Tencent-Hunyuan/UniRL/tree/main/FlowDPPO#readme))
* <a name="ref16"></a>[16] [**DMD2**: Improved Distribution Matching Distillation for Fast Image Synthesis](https://arxiv.org/abs/2405.14867)
* <a name="ref17"></a>[17] [**TDM**: Learning Few-Step Diffusion Models by Trajectory Distribution Matching](https://arxiv.org/abs/2503.06674)
* <a name="ref18"></a>[18] [**iTDM**: Reinforcing Diffusion Models by Instantaneous Trajectory Distribution Matching](https://arxiv.org/abs/2611.30986) ([Code](https://github.com/Luo-Yihong/iTDM))
