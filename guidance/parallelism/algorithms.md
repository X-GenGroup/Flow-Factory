# Algorithm coverage

The table covers all **22 registered trainers**. Trainers that declare the shared CP
training contract compute objectives from the adapter's complete prediction. The common
backward boundary applies the CP normalization. TP/SP remain model-owned. The combination still
has to satisfy the [model layout](models.md), [backend configuration](configuration.md), tuning
mode and algorithm's sampling rules.

This admission is broader than the set of measured recipes. A model numerical test establishes
its tensor operations; an algorithm lifecycle test also exercises acquisition, feedback, roles,
updates and continuation. Neither alone proves every algorithm × model combination.

## Choose the training path

The registry keys below are the values of `train.trainer_type`.

| Trainer | Training input and feedback | What parallel execution must preserve |
|---|---|---|
| `grpo` | Generated samples and runtime rewards | Stored stochastic transitions, policy/reference predictions and complete reward groups |
| `grpo-guard` | Generated samples and runtime rewards | GRPO semantics plus the guard's additional derivative path |
| `dppo` | Generated samples and runtime rewards | Coupled transition and policy-ratio semantics |
| `refl` | Generated samples and differentiable rewards | Gradient through a saved-state prediction, clean projection, decoder and reward |
| `draft` | Generated samples and differentiable rewards | Contiguous backpropagation through the final Euler steps across all models and TP/SP/CP |
| `drtune` | Generated samples and differentiable rewards | Sparse backpropagation through selected Euler steps across all models and TP/SP/CP |
| `art` | Generated ODE trajectories and runtime rewards | Complete rank-local endpoint groups, frozen rollout velocities and configurable replay updates; component-aware image/video and audio/video losses |
| `flowrdm` | Generated trajectories and runtime rewards | Complete rank-local endpoint groups, reward-weighted kernel directions and cached-velocity replay |
| `nft` | Generated samples and runtime rewards | Stored old-policy state, shared replay noise and sample-level matching |
| `awm` | Generated samples and runtime rewards | Weighted matching, old/current queries and optional reference/EMA penalties |
| `dgpo` | Generated samples and runtime rewards | Complete groups in each global optimizer microbatch |
| `dpo` | Generated samples and runtime rewards | Source-aware best/worst pairs; both arms and reference share noise and time |
| `crd` | Generated samples and runtime rewards | Acquisition-wide first pass, detached centers and old/sampling snapshots |
| `diffusion-opd` | Generated samples, no training rewards | Source-routed teacher snapshots, cached detached targets and student-only updates |
| `dmd2` | Generated samples, no training rewards | Separate fake and generator roles; fake updates precede the generator |
| `itdm` | Generated terminal latents and runtime rewards | Fake and generator phases replay the same time and noise within each logical data replica |
| `tdm` | Generated trajectories, no training rewards | Stored trajectory boundaries, conditional noise and fake-before-generator updates |
| `tdm-r1` | Generated trajectories and runtime rewards | Fake, surrogate and generator phases with complete reward-group identity |
| `sft` | Finite dataset, no training rewards | Target encoding, finite data partitioning and complete accumulation windows |
| `pyramid-flow` | Finite demonstrations, no training rewards | Stage geometry, jump noise and conditioning across scales |
| `swd` | Finite demonstrations, no training rewards | Feature masks, stage schedule and optional fake role and discriminator state |
| `offline-dpo` | Finite preference dataset, no training rewards | Chosen/rejected arms, a frozen reference and shared forward-process noise/time |

Offline training does not generate a training rollout. Reward-free distillation can use evaluation
rewards without adding them to the training objective. See the
[algorithm guide](../training/algorithms.md) for losses, tuning modes and recipe settings.

DMD2, TDM, TDM-R1, iTDM and multi-role SwD keep their roles in one prepared model/optimizer bundle and update them in
separate phases. Frozen references, EMA and teacher snapshots retain their own ownership.
Adding TP or CP does not turn these into independent data replicas or change role cadence.

iTDM is model-agnostic across image, video, and joint audio-video adapters (LoRA and full
fine-tuning, ODE or SDE rollouts) and uses each adapter's declared TP/SP/CP layout. With CP
enabled, use the shared FSDP2, BF16, native attention and per-device batch-size requirements in the
[configuration guide](configuration.md). The measured evidence covers SD3.5 LoRA CP1 vs CP2 at TP1
and TP2 with drained checkpoint continuation (`algorithm.itdm.cp`) as well as multi-modal AV
(LTX-2 I2AV LoRA, MiniMax-H3 T2VA full), FLUX.1 CPS LoRA, and Wan2.1 full FSDP2 CP2
(`algorithm.itdm.models`).

## Sampling and feedback count logical replicas

A TP2 × CP2 group processes one logical sample, even though four ranks participate. Reward-group
statistics, source identities, preference pairs and sampling counts operate over logical DP.
Do not multiply group size or reward count by TP or CP.

Packed models can depend on which samples share a forward call. Bagel and Flux3 preserve rollout
pack composition during replay. Shuffling individual records out of those packs would change
model computation even with the same weights and noise.

Check the [overlap support table](../training/workflow/reward_optimization_overlap.md#supported-trainers)
for the sampler layouts each trainer can consume.

These paths require asynchronous CPU rewards, tile-local statistics (`global_std: false`), one
inner epoch, no sample shuffling, and the algorithm's complete group/accumulation windows.
Both ordered and ready scheduling are available. Async groupwise rewards require `rank_local`;
cross-rank layouts use pointwise rewards. SFT, offline DPO and reward-free distillation have no
training reward stage to overlap. ART and FlowRDM consume complete-group ordered or ready
tiles, with gradient accumulation spanning tiles. The common single-inner-epoch overlap constraint applies.

## Read recipe evidence at its stated scope

The detailed references distinguish capability declarations from selected native recipes. For
example, Qwen AWM/CRD recipes use TP1 × CP2 × DP2; they are not TP+CP lifecycle evidence. A Flux
CP-only DPO recipe likewise does not establish its TP composition. Model-level TP+CP controls
remain useful evidence for the unchanged model owner, with that narrower scope.

| Recipe family | Detailed evidence and limits |
|---|---|
| ART | [ART algorithm and evidence](../training/art.md) |
| FlowRDM | [FlowRDM configuration and representation presets](../training/flowrdm.md) |
| SFT, GRPO, DMD2, NFT, DGPO, DiffusionOPD and TDM | [Shared CP reference](../../docs/reference/parallelism/context-parallel.md) and [training algorithms](../training/algorithms.md) |
| Flux GRPO-Guard / DPPO | [Flux contract](../../docs/reference/parallelism/models/flux.md) |
| AWM / CRD | [AWM](../../docs/reference/parallelism/algorithms/awm.md) · [CRD](../../docs/reference/parallelism/algorithms/crd.md) |
| Online / offline preference learning | [Online DPO](../../docs/reference/parallelism/algorithms/online-dpo.md) · [Offline DPO](../../docs/reference/parallelism/algorithms/offline-dpo.md) |
| Reward-driven trajectory training | [TDM-R1](../../docs/reference/parallelism/algorithms/tdm-r1.md) |

Exact continuation uses the recorded runtime identity and a drained acquisition or finite-data
epoch boundary. It does not promise recovery of arbitrary in-flight reward work or continuation
under a changed TP/CP topology. The [configuration guide](configuration.md) explains the boundary.

## Differentiable reward-gradient training (ReFL, DRaFT-K, DRTune)

ReFL, DRaFT-K, and DRTune use optimization-stage differentiable feedback across all
19 registered image, video and audiovisual adapters. The policy retains each model's
existing parallel layouts (TP/SP/CP and DDP/FSDP2/DeepSpeed ZeRO-1/2). Reward and
decoder components are frozen and retain input gradients. Replication is the default.
[Sharded auxiliary placement](../configuration/loading-and-resume.md#auxiliary-component-execution)
requires data-only FSDP2 and explicit component support.
Selected evidence includes native SD3.5 DDP/FSDP2 continuation, FLUX.1 ZeRO-2 LoRA,
FLUX.1 TP/SP/CP gradient controls, Wan2 T2V and MiniMax-H3 T2VA DDP Full, and
eight-GPU LTX2 I2AV FSDP2 TP2/SP/CP2/DP2 joint video/audio training.
See [ReFL](../training/refl.md), [DRaFT-K](../training/draft.md), and
[DRTune](../training/drtune.md) for model and reward modality coverage.
