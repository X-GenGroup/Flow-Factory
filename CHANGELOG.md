# Changelog

## 0.6.1

- Achieve zero-exception four-axis orthogonality across all 19 registered algorithms, 19 model
  adapters, both `lora` and `full` fine-tuning, standard distributed backends (`DDP`, `FSDP2`,
  `DeepSpeed ZeRO-1/2`), and shared `TP`/`SP`/`CP` parallelism, enforced by the agent harness and
  cross-registry contract tests (`tests/hparams/test_execution_contracts.py`).
- Add `iTDM` (`itdm`) with DPM++ 2M rollouts and generalize it across all 19 image, video, and
  joint audio-video adapters (`lora` and `full`, `ODE` and `SDE`, and `TP`/`SP`/`CP`).
- Generalize `DRaFT-K` (`draft`) and `DRTune` (`drtune`) across all 19 adapters,
  `StructuredTrajectory` and `active_masks`, `FlowMatchEulerDiscrete`/`UniPCMultistep`/`MiniMaxH3`
  ODE schedulers, `DDP`/`FSDP2`/`DeepSpeed ZeRO-2`, and `TP`/`SP`/`CP`; extend `ReFL` and
  `DiffusionART` ODE validation to `UniPCMultistepSDEScheduler`.
- Support full-weight teachers, LoRA teachers, and mixed multi-teacher distillation across all four
  `student × teacher` combinations (`lora+lora`, `full+full`, `lora+full`, `full+lora`) in
  `DiffusionOPD` (`diffusion-opd`) via sharded DTensor slice loading, local-slice LoRA merge, and
  lightweight SHA-256 fingerprint exact-state resume.
- Add model-specific SFT conditioning dropout across image, video, audio-video, and packed
  (BAGEL/SenseNova) adapters, plus on-demand offline DPO condition encoding.
- Continuous training `time_shift` now multiplies noise odds. Larger values favor higher noise.
  See the [migration guidance](guidance/training/sampling.md#shift-continuous-training-timesteps).
- Accept bounded contributor PR validation evidence comments and maintainer-merged fork PRs in CI.

## 0.6.0

See the [release notes](docs/release/v0.6-notes.md) for recipes, upgrade instructions and evidence.

- Add DiffusionART with shared trajectory retention and configurable sequential updates.
- Add differentiable reward capabilities and ReFL clean-state decoding across all 19 adapters.
- Support opt-in FSDP2 placement for SD3.5 ReFL text encoders, the frozen VAE and PickScore,
  with cache-aware preprocessing and fixed-topology continuation.
- Add SD3.5 Euler ODE DRaFT-K and DRTune, including early stopping and data-only DDP/FSDP2.
- Route training sample media through shared logging and `max_logged_train_samples`.
- Raise the PyTorch floor to 2.11. The CUDA image and package checks share the release dependency
  lock. Targeted tests cover Torch 2.11.0, 2.12.1, 2.13.0 and 2.14.1.

## 0.5.0 — release preparation

The declared TP/SP/Ulysses-CP implementation is integrated across 19 model adapters and 14
trainers. This entry prepares the stable package; publication remains a maintainer action after
review and merge. See [release notes](docs/release/v0.5-notes.md),
[acceptance](docs/release/v0.5.md) and [publishing](docs/release/publishing.md).

- Require Python >=3.11 and released Diffusers >=0.42.1; qualify CP with Torch 2.10.x,
  Accelerate 1.15.x and Diffusers 0.42.x. Remove Flux3/Bagel revision pins.
- Complete model-owned TP/SP/CP regions and use default sharded FSDP2 target materialization,
  with checkpoint-backed slices for supported Diffusers/modular loaders.
- Carry accepted source-equivalent PR evidence through merges with fresh CPU checks.
- Include model notice/configuration resources in distributions; verify clean wheel/sdist
  installation and install a wheel in the CUDA image.
- Add immutable-source image previews and guarded stable-release publication with durable
  package, environment, image and checksum assets. No tag is created automatically.

The alpha/beta entries below preserve the development sequence and original limits; they do not
imply that prerelease tags were published. Current guidance supersedes historical installation
instructions without relabeling their receipts.

## 0.5.0-beta.1 (unreleased)

- MiniMax H3 sequence parallelism without CP no longer requires the prompt-dependent packed
  text/video/audio length to divide `tp_size`. The SP plan pads the packed rows to TP and masks
  the padded keys, as CP already did for TP × CP; outputs and every gradient match the unpadded
  model. `SequencePadding` styles install after the SP scatters and divisibility guards they precede.
- Load an adapter's `preprocessing_modules` only when some rank misses a merged preprocessing cache.
  A fully cached run no longer loads text, image or VAE encoders before building its dataloaders;
  for MiniMax H3 that skips its 33.4B BF16 text encoder on every rank. Ranks agree on the decision
  with one gather per split, and dataset cache behavior is unchanged.
- Add `parallelism.target_materialization` for FSDP2 target roots (P12j). Unset, the default,
  prefers `sharded` and falls back to `replicated` outside the qualified boundary, with a warning
  under FSDP2. `sharded` makes such a run an error, and `replicated` keeps the previous path. After
  initial-state synchronization, target parameters move to meta while their loaded values are
  retained. TP/SP and Accelerate's FSDP2 preparation run on meta, then each rank fills only its
  local shards from the retained values and optimizer groups are rebuilt by canonical name.
  Local values equal the replicated path bitwise. TP no longer broadcasts loaded weights. TP may
  combine with `fsdp_cpu_ram_efficient_loading`, which broadcasts rank 0's source per parameter.
  Every registry identifier opts in after gloo shard parity, so an unset value uses `sharded` for
  all of them under FSDP2, with or without context parallelism: each adapter's CP hooks install
  on the meta targets between TP and FSDP2, with replicated-identical shards, buffers, CP configs
  and CP forward/backward on gloo for every CP-capable layout. FSDP2 CPU offload falls back to
  `replicated`, or fails with an explicit `sharded`.
- Under `sharded`, adapters loading through `_load_diffusers_pipeline` or `ModularPipelineRuntime`
  (including MiniMax H3 and Flux3) keep their target weights in the checkpoint. Each rank reads only its own blocks, using dtypes that mirror the native
  loader, and LoRA draws the same RNG values. Wan2.1-T2V-14B in BF16 drops from 80.53 GiB to
  0.84 GiB peak host RSS per process. Reading a target value before materialization raises.
  Checkpoints that need native transforms, and resumes that write base weights, keep native
  loading.

- Release the CUDA allocator cache once after FSDP2 preparation. Accelerate's preparation
  peak otherwise stays reserved, and cuBLAS/NCCL allocations on the first step can fail.
  Released MiniMax-H3 Ref2VA LoRA now completes one step at DP4×TP2/CP1 on eight 80 GB GPUs.
  On that replicated-loading path, the 77.26 GiB initialization peak is unchanged and
  DP2×TP2 still exhausts memory. P12j sharded loading removes that initialization limit.

- Present omitted DP shard size as the default in CP examples, document strict explicit
  dimensions, and report resolved geometry and complete FSDP shard-minimum diagnostics.

- Require Wan's explicit cross-attention FP32 policy for CP-only as well as TP+CP.
  Qualify SFT LoRA cross-CP updates through strict gradients and independent Adam/error
  propagation checks, retaining the original global update-cap failures as diagnostics.
  Full-weight SFT, exact-state continuation and GRPO acceptance remain unchanged.

- Map subgroup reward collectives through logical DP coordinates under TP and CP.

- Add logical-DP CP evaluation with padding-free reward statistics, EMA cleanup and explicit evaluation seeds.

- Qualify Wan SFT, GRPO and DMD2 under CP and TP+CP, with explicit trainer loss
  capabilities, single-owner model-parallel rewards and fixed-topology state continuation.
  GRPO retains exact same-policy replay; DMD2 generator cross-trajectory BF16 instability
  is documented separately from its local derivative and optimizer correctness evidence.

- Align late and restored role weights with the same FSDP2 original-dtype policy as initial
  and lazy components, before tensor-parallel metadata is created.

- Refresh FSDP2 retained and prefetched parameter views around temporal snapshots;
  rejected reentrant writes leave snapshot state untouched.

- Skip trainer checkpoints before the first completed optimizer update for every backend and
  checkpoint kind. Initial evaluation is unchanged; checkpoint names still use acquisition
  counters. Custom trainer save overrides must return whether they saved.

## 0.5.0-alpha.2 (unreleased)

- Add explicit model-declared operation precision policies, with Wan cross-attention FP32
  SDPA required by the TP+CP capability. Preserve BF16 boundaries and lock resolved rules
  into runtime identity without changing parameter storage or optimizer ownership.

- Derive elementwise BF16 Adam update checks from accepted gradient differences, with
  independent state equations and localized corruption controls.

- Compose Wan SFT tensor/sequence parallelism with native Ulysses CP under an explicit
  FSDP2 BF16 capability. Preserve independent mesh peers and CP-before-SP token boundaries,
  with full/LoRA and recomputation evidence on eight ranks.

- Preserve FP16/BF16 cancellation in sharded across-head RMSNorm backward by accumulating
  both derivative branches in FP32 before one cast, including paired q/k norms.

## 0.5.0-alpha.1 (unreleased)

- Add experimental Wan T2V context-parallel SFT with native Ulysses, FSDP2, BF16, full/LoRA
  updates and backend activation checkpointing. Declare and enforce the bounded
  [capability](docs/reference/parallelism/context-parallel.md), with model-only export and explicit loss scaling.
- Synchronize replicated FSDP2 initial parameters and buffers before TP/FSDP sharding so random
  adapter weights are independent of the physical topology.

## 0.4.0 (release preparation)

The P02-P08 stack is merged; this version remains release preparation. The proposed v0.4 target
is P08 integration commit `fbb038e3`, with fresh
[merged-baseline qualification](docs/development/validation/integration-qualification.md). Tags and package publication
remain separate delivery actions with exact-target evidence.

- Give physical topology and logical samples one typed authority. Preserve existing CP=1
  configuration and checkpoint identities while keeping public CP disabled.
- Give model preparation one owner for parallel transforms, exact optimizer membership,
  backend wrapping, parameter rebinding and route installation. The bounded Wan DP2 x CP2
  probe supports retaining Accelerate FSDP2 with Diffusers CP hooks and explicit full-output
  loss normalization; it does not implement a public CP backend.
- Persist EMA, fixed references and named snapshots with FSDP2/TP at the same physical topology.
  Validate rank-local tensor layouts and all checkpoint files before backend load; preserve
  CPU-offloaded storage and compare the resumed next update with continuous execution.
  Existing replicated v1 checkpoints remain readable; new FSDP2 auxiliary storage uses a v2
  envelope that older v1-only readers cannot load.
- Reuse async reward workers across acquisition cycles and drain or cancel their owned work at
  explicit lifecycle boundaries. Optional `max_pending_requests` bounds unfinished requests;
  the default preserves admission throughput and old reward configuration identities. Full
  rollout still precedes optimization, and cleanup errors retain the original training failure.
- Validate ordered/ready tiles, source-aware statistics, role cadence, backpressure and repeated
  resource bounds. These checks prove functional overlap, not fully hidden reward latency.
- The primary single-node runtime tuple is Python 3.10.22, PyTorch 2.10.0+cu129, Accelerate 1.15.0,
  Diffusers 0.41.0, Transformers 5.20.2, PEFT 0.21.2 and DeepSpeed 0.19.8. Bagel/Flux3 parity
  uses the separate environment recorded in [the TP/SP guide](docs/reference/parallelism/tensor-parallel.md).
  Focused two-node qualification now covers NCCL scopes, Wan TP/SP, variant preparation,
  fixed-topology FSDP2/TP resume and the bounded CP probe. Production CP/TP+CP, EP,
  cross-node pretrained-weight training, Qwen-Image-2.1 numerical qualification, H3 loading capacity
  and topology-changing exact resume remain outside the qualified scope.

See [the v0.4 milestone](roadmap/milestones/v0.4.md) for implementation guides, PR coordination
and tag boundaries. The historical `v0.2.0` source/container release retained package version
`0.1.0`; no existing release is retagged or relabeled.

## 0.3.0 (release preparation)

This version is prepared for integration and review. Publish `v0.3.0` only after the milestone's
PRs are merged and its selected validation evidence is accepted.

- Add isolated pre-commit tooling, matching CPU CI, repository consistency checks, an executable
  validation catalog, and explainable diff-based selection with an exact-source evidence gate.
- Qualify the existing TP/SP paths with model-specific gradient and update oracles, backend
  composition fixtures, and an explicit support table in `docs/reference/parallelism/tensor-parallel.md`.
- Keep unknown coverage, skipped tests, unavailable resources, and stale results visible rather
  than accepting them as successful validation. Two-rank tests remain the default where valid;
  FSDP2 plus TP uses the necessary four ranks.
- The validation environment uses Python 3.10.22, PyTorch 2.10.0+cu129, Accelerate 1.15.0,
  Diffusers 0.41.0, Transformers 5.20.2, PEFT 0.21.2, and DeepSpeed 0.19.8. This tested tuple does
  not certify every version permitted by the package dependency ranges.
- Align package metadata with the upcoming tag. The historical `v0.2.0` source and container
  release intentionally still reported package version `0.1.0`; that published tag is unchanged.

## Unreleased — `feat/group-shared-noise`

- Flow-GRPO, GRPO-Guard, and Flow-DPPO accept `train.init_same_noise` (default `false`).
  Rollout `x_T` always comes from an explicit per-row generator. The flag shares one key,
  `(train.seed, epoch, group_id, source_id)`, inside a group. With the flag off the key adds
  `sampling_sample_id`, so members stay diverse and a rerun still matches without using the
  process RNG. Per-step SDE noise stays per-sample. Evaluation passes its own generator and
  is unchanged.
- Constraint #12b: the `generator` passed to `inference`, rollout, and `sample` seeds only
  `x_T`. Every SDE transition is seeded from `(seed, step, sampling_sample_id)`, so group
  members do not share transition noise and a rerun matches.   Eval batches without a planned
  sample id use a stable hash of the prompt. The SDE key also includes `source_id`, so
  two datasets that reuse a sample id do not share transition noise. MiniMax H3 no longer
  forwards the request generator into denoising steps.
- DiffusionNFT and AWM accept `train.use_shared_noise` (default `false`). When set, members of
  one group share one forward-process noise tensor while the clean rollout is re-noised. The
  tensor at that training timestep, then draws again at the next timestep, matching official
  DGPO. It does not change the
  rollout's initial latent. Samples without `sampling_group_id` raise. Their training
  timesteps come from a generator keyed by `(seed, epoch, inner_epoch, batch_index)`, so a
  rerun selects the same coordinates and the next microbatch selects a different set.
- SFT, offline DPO, online DPO, CRD, and the independent NFT/AWM re-noise path seed training
  coordinates and forward-process noise from the sample or record identity. Different samples
  and the next timestep still draw new tensors. Online DPO still applies one noise tensor to
  both preference arms. TDM query times and conditional fresh noise use a per-stream counter, so
  a repeated draw stays new and a rerun repeats the sequence.

### Behavior changes

- DGPO's shared-noise helpers now live in `trainers/common/group_noise.py`. The seed tuples are
  unchanged, and `DGPOTrainer._shared_group_noise` still draws through
  `DGPOTrainer._draw_group_component_noise`.

## Unreleased — `fix/fsdp2-lora-save-wrapped-names`

- LoRA checkpoints saved under a collective state-dict gather (FSDP2, FSDP1, ZeRO-3) keep their
  weights when the model carries wrapper modules. With activation checkpointing, PEFT >= 0.21 selects
  adapter entries from module paths containing `_checkpoint_wrapped_module`, while
  `torch.distributed.checkpoint` gathers wrapper-free names; nothing matched, and every such
  checkpoint was a 40-byte `adapter_model.safetensors` with no tensors and no error.
  `BaseAdapter._save_lora` now re-keys the gathered tensors onto the model's own names for PEFT and
  writes the weights back without wrapper segments, so they load into an unwrapped model.

### Behavior changes

- A collective LoRA save raises `RuntimeError` when an adapter would be written without tensors, and
  `KeyError` when a gathered key names no parameter of the component.

## Unreleased — `fix/qwen21-rgba-klein-replay-one-step`

- Qwen-Image 2.1 SFT and offline DPO encode RGBA targets. The configured image codec required three
  pixel channels and rejected the four-channel tensor the Qwen-Image 2.1 image processor produces
  for its RGBA VAE. Adapters now declare `output_pixel_channels` (3 by default, 4 for Qwen-Image
  2.1), checked when the codec is built and validated against `MODEL_RGBA_IMAGE_REPRESENTATION`.
- Every adapter receives per-sample times from `forward_state`. Distillation replays (for example
  TDM and DiffusionOPD) can share one time across the batch as a 0-dim tensor, while rollout replays
  pass one time per sample; per-sample I2I loops in FLUX.2 and FLUX.2 klein indexed the 0-dim tensor and
  raised `IndexError`. `BaseAdapter.forward_state` now expands shared times with
  `ComponentTimes.per_sample`, and the two FLUX.2 loops also accept a shared time from direct calls.
- One-step schedules on a scheduler with `shift_terminal` (Qwen-Image 2.1, LTX-2, or UniPC with flow
  sigmas) step from sigma 1 to 0. The Diffusers terminal stretch divided by zero there and returned
  NaN timesteps with only a NumPy warning. Schedules with two or more steps are bit-identical to
  Diffusers.

### Behavior changes

- `forward_state` hands adapters times shaped `(B,)` even when the trainer passes one shared time;
  a time whose shape is neither shared nor `(B,)` raises `ValueError`.
- The flow-matching and UniPC SDE schedulers, and `set_scheduler_timesteps`, raise `ValueError` when
  a schedule contains non-finite timesteps or sigmas instead of returning them to the rollout.

---

## Unreleased — `fix/config-validation-and-empty-shards`

- `scheduler.sde_steps` and `num_sde_steps` are validated against `train.num_inference_steps`
  when the config loads. An index the rollout never reaches previously failed only at replay.
- `eval.num_frames` and `eval.frame_rate` default to the training values. An unset value previously
  reached test-split preprocessing and evaluation as `None`, breaking every video adapter; the
  MiniMax-H3 examples also set them explicitly.
- Distributed preprocessing of a dataset with fewer rows than ranks writes empty Arrow parts for
  row-less ranks instead of failing consolidation.

### Behavior changes

- Configs with out-of-range, repeated, or non-integer `sde_steps`, or `num_sde_steps` larger than
  the list, now raise at load time.

### Documentation

- Async rewards and reward/optimization overlap get their own guides,
  `guidance/training/workflow/async_reward.md` and `guidance/training/workflow/reward_optimization_overlap.md`,
  replacing the copies that were split between the workflow and rewards guides.
  `guidance/training/workflow.md` keeps its path and six-stage cycle and links both from a new Execution
  Modes section. The three SenseNova curve images move from the `docs/` directory, which held
  nothing else, to the root `assets/`.
- The README keeps an overview and links to single sources: MiniMax H3 constraints live in
  `guidance/training/datasets.md#minimax-h3` and reward dependencies (including ImageBind) in
  `guidance/training/rewards.md`. The guidance index lists every user guide.
- The GPU validation matrix is developer and agent documentation, so it moves from `guidance/` to
  `.agents/knowledge/topics/gpu_validation.md`, the leaf under `constraints.md` #30. Validation
  results no longer appear in user-facing docs; MiniMax H3 results stay in
  `.agents/knowledge/topics/minimax_h3.md`, and the README points contributors to `AGENTS.md`.
- Guides were checked against the code. Corrected statements include the `gdpo` default
  aggregation, the `force_reprocess: true` default, the AWM weighting formulas, the remote
  reward-server signature, the multi-node `num_processes` priority, the sampler and preprocessing
  cache layout, and Bagel's component runtime.
- LTX-2.3 references use `diffusers/LTX-2.3-Diffusers`, which serves the same weights as the
  previous `dg845/LTX-2.3-Diffusers`.
- Long guides have tables of contents, and doc tests check that cross-document anchors resolve.

---

## Unreleased — `fix/media-uint8-range-detection`

- Sample media follow one explicit pixel contract: `BaseSample` canonicalizes `image`, `video`,
  `condition_images`, and `condition_videos` to floating `[0, 1]` tensors, and pixel conversions
  take their range from dtype (integer is bytes, floating is `[0, 1]`) or an explicit `PixelRange`
  instead of min/max detection. One pixel drifting just outside `[0, 1]` no longer turns reward or
  logged media near-black or washed out, and near-black `uint8` input is no longer rescaled.
- Wan2 I2V and LTX2 I2AV cache `[0, 1]` condition pixels and derive the `[-1, 1]` VAE input
  internally, bit-identical to Diffusers preprocessing. LTX2 I2AV condition images reach rewards,
  logs, and sample identity with their real colors. Both preprocess caches rebuild once.

### Behavior changes

- Floating sample media more than 1/64 outside `[0, 1]` raise `ValueError` naming the sample field;
  smaller edge drift is clamped.
- `normalize_to_uint8` / `normalize_video_to_uint8` and the PIL/NumPy conversions built on them
  read floating input as `[0, 1]`; pass `value_range=PixelRange.SIGNED_UNIT` or `PixelRange.BYTE`
  for other intervals. Non-finite pixels and integer pixels outside `[0, 255]` raise.
- `hash_tensor` quantizes floats at byte resolution instead of detecting their range.

---

## Unreleased — SenseNova-U1

- Added SenseNova-U1 1.0/1.5 T2I and ordered variable-count multi-reference
  I2I support through the unified NEO-Unify adapter.
- Added GRPO recipes for OCR T2I and PickScore multi-reference I2I.
- See [PR #217](https://github.com/X-GenGroup/Flow-Factory/pull/217).

---

## Unreleased — `feature/structured-trajectory-runtime`

- Added structured multi-component trajectories, ordered heterogeneous references,
  component variants, named snapshots, and role-aware checkpoints.
- Added explicit per-variant optimizer configuration, including AdamW and Muon.
- Split shared trainer, coupled replay, decoupled replay, and multi-role backend
  responsibilities into focused runtime modules.
- Added packed distributed metric/sample collectives with benchmark-gated fallbacks.
- Added scalar or selector-based `frozen_parameters_dtype` policies.
- Added adapter defaults and scalar/selector overrides for load-time component dtypes.
- Added physical-root load planning and backend-owned target/auxiliary/reward lifecycles.

### Breaking changes

- Multi-role configurations use top-level `optimizers:` entries keyed by variant name.
- ZeRO-3 is unsupported; use DDP, ZeRO-1/2, FSDP1, or FSDP2 as documented.
- Structured trajectories replace single-tensor trajectory assumptions in adapter hooks.

---

## Unreleased — `feature/opd-loss-targets`

- Added `train.loss_target` with `xt`, `v`, and `x0` target spaces for
  DiffusionOPD. The `v` and `x0` targets are restricted to ODE dynamics;
  `xt` continues to support ODE and SDE.
- Added independent `train.self_normalize`. When enabled, each sample's
  target-space MSE is divided by its detached mean absolute student-teacher
  error plus `1e-8`, enabling `xt_norm`, `v_norm`, and `x0_norm`.
- Generalized the teacher cache from transition means to projected teacher
  targets. No adapter, scheduler-output, or base-trainer interface changed.

### Breaking changes

- Removed the historical `0.5` multiplier from the DiffusionOPD objective.
  Existing YAML remains valid and defaults to `loss_target: xt` with
  `self_normalize: false`, but its loss and gradients are now 2x their
  previous values.
- Renamed DiffusionOPD training metrics from `train/kl_div` and
  `train/kl_div_<teacher_name>` to `train/distill_loss` and
  `train/distill_loss_<teacher_name>`, because the configurable targets and
  objective scale are not generally a Gaussian KL.

---

## Unreleased — `feat/diffusion-opd` (merge to `main`)

**Full range:** `652f7315..e4496c6` (2026-05-26 … 2026-06-02)
**Repo:** [X-GenGroup/Flow-Factory](https://github.com/X-GenGroup/Flow-Factory)
**Branch:** `feat/diffusion-opd`

This branch stacks two features onto `main` (at `652f7315`):

| Part | Range on branch | PR / feature |
|------|-----------------|--------------|
| A — Multi-dataset training & eval | `652f7315..02c581a` | [#168](https://github.com/X-GenGroup/Flow-Factory/pull/168) (squash commit `02c581a`) |
| B — DiffusionOPD | `02c581a..e4496c6` | On-policy multi-teacher distillation (this branch) |

Part B requires Part A (`data.datasets`, multi-source train loaders, per-dataset eval).

---

## Part A — Multi-dataset training & eval (#168)

**Range:** `652f7315..02c581a` (2026-05-26 … 2026-05-31)
**Squash commit on branch:** `02c581a`
**PR:** [#168](https://github.com/X-GenGroup/Flow-Factory/pull/168)

Unified configuration and runtime support for **multiple named datasets** in one
training run: weighted multi-source training, per-dataset eval with independent
reward routing, and source-aware reward gating with NaN-padded cross-rank transport.

> The commit table below documents **PR #168 development history** (individual
> commits before squash). On `feat/diffusion-opd` the entire feature lands as a
> single squash commit `02c581a`. A post-merge review round (still within `02c581a`)
> removed legacy `data.dataset_dir` canonicalization, renamed reward routing fields,
> and migrated all example YAMLs — see [Post-review hardening](#post-review-hardening-after-15c3943-included-in-squash-02c581a).

### Commit ranges by phase (PR #168 development)

| Phase | Range | Date | What |
|-------|-------|------|------|
| Pre-existing multi-eval foundation | `8e573cc..33d678b` | 2026-05-26 | Initial multi-eval + per-dataset reward routing + per-dataset eval overrides |
| Plan steps 1–12 (multi-training-dataset infra) | `f2b2100..cf3a3f7` | 2026-05-30 | Unified `data.datasets` schema, exact partitioning, source-aware gate, NaN-pad transport, `multi_source.yaml` |
| Review items 1–9 | `56c1b67..3d1d098` | 2026-05-30 | Naming, typed `source`/`source_id`, integer weights, eager reward resolution, cleanup |
| Eval-path unification | `5a00d9b..15c3943` | 2026-05-30 | Single `evaluate()`; `get_dataloader` → `get_train_dataloader` + `get_eval_dataloaders` |

### Commit list (PR #168 development)

| Hash | Date | Subject |
|------|------|---------|
| `15c3943` | 2026-05-30 | `[review,merge-6]` CHANGELOG.md: document eval-merge breaking changes |
| `9e38246` | 2026-05-30 | `[review,merge-5]` drop `self.test_dataloader` and `self.eval_reward_buffer` |
| `b4717f4` | 2026-05-30 | `[review,merge-4]` delete `_evaluate_single_dataset`; unify into `evaluate()` |
| `b360984` | 2026-05-30 | `[review,merge-3]` route legacy test through `get_eval_dataloaders`; drop `_build_legacy_test_dataloader` |
| `5a00d9b` | 2026-05-30 | `[review,merge-1]` rename: `get_dataloader` → `get_train_dataloader`; train-only return |
| `3d1d098` | 2026-05-30 | `[review,item-8]` cleanups: explicit batch_size, deepcopy shim, inverse routing check |
| `94f28ba` | 2026-05-30 | `[review,items-2+3]` feat: per-source spec fields + unified single/multi path |
| `933beae` | 2026-05-30 | `[review,item-7]` feat: integer weights + exact-divisibility partition |
| `0a612bb` | 2026-05-30 | `[review,item-6]` feat: promote `source`/`source_id` to first-class `BaseSample` fields |
| `6be080f` | 2026-05-30 | `[review,item-9]` feat: eager `RewardArguments.applicable_datasets` resolution |
| `fd2e2bd` | 2026-05-30 | `[review,item-4]` reorder: training-before-eval parameters and accessors |
| `521a9bb` | 2026-05-30 | `[review,item-1]` rename: `dl` → `loader` |
| `56c1b67` | 2026-05-30 | `[review,item-5]` cleanup: drop `object.__getattribute__` paranoia in gate/aggregation |
| `cf3a3f7` | 2026-05-30 | `[examples]` feat: `multi_source.yaml` smoke config |
| `610a80f` | 2026-05-30 | `[trainers]` feat: `BaseTrainer` `__source__` injection + `set_epoch` propagation |
| `da62f47` | 2026-05-30 | `[advantage]` feat: applicability-aware aggregation |
| `993d144` | 2026-05-30 | `[rewards,samples]` feat: source-aware reward gate with NaN-padded transport |
| `de40eec` | 2026-05-30 | `[rewards,trainers]` feat: `MultiRewardLoader` `training_dataset_names` plumbing |
| `b3e74c7` | 2026-05-30 | `[data_utils,trainers]` feat: multi-source train dataloader infra |
| `4662279` | 2026-05-30 | `[data_utils]` feat: `get_data_sampler` `unique_sample_num` override (later removed) |
| `e072d1c` | 2026-05-30 | `[hparams]` feat: shared `_align_unique_sample_num` + multi-source partition |
| `33a9349` | 2026-05-30 | `[hparams,trainers,data_utils]` feat: switch eval consumers to `data.datasets` |
| `5f84e05` | 2026-05-30 | `[hparams]` feat: top-level `eval_datasets` deprecation shim |
| `c01909e` | 2026-05-30 | `[hparams]` feat: `data.datasets` field + per-split properties + validators |
| `f2b2100` | 2026-05-30 | `[hparams]` feat: unified `DatasetArguments` schema |
| `33d678b` | 2026-05-26 | refactor: simplify multi-eval implementation after code review |
| `cb3c434` | 2026-05-26 | feat: add per-dataset eval generation overrides |
| `8e573cc` | 2026-05-26 | feat: support multiple eval datasets with per-dataset reward routing |
| `02c581a` | 2026-05-31 | **Squash merge** of #168 onto branch (includes post-review hardening) |

### Breaking changes (#168)

#### Eval metric key rename

All eval flows through the unified per-dataset `evaluate()`. Configs declare
datasets via `data.datasets` (each entry has a `name`, e.g. `default`); eval
metric keys are namespaced by that name.

Keys move from:

```
eval/reward_<name>_mean
eval/reward_<name>_std
eval_samples
```

to:

```
eval/<dataset_name>/reward_<name>_mean
eval/<dataset_name>/reward_<name>_std
eval/<dataset_name>/samples
```

W&B / TensorBoard dashboards must update (e.g. `eval/reward_` →
`eval/default/reward_`; `eval_samples` → `eval/default/samples`).

Landed in: `b4717f4` (eval merge).

#### Eval cache one-time reprocess

The unified eval path adds an `eval_<name>` token to the preprocessing-cache
fingerprint. Existing `~/.cache/flow_factory/datasets/...` entries from the old
path do not match, so the test split is reprocessed once on the next run.
Training caches are unaffected.

Landed in: `b360984` (eval merge).

#### Removed `BaseTrainer` attributes

Used only by the deleted legacy single-eval path:

- `self.test_dataloader` → `self.eval_dataloaders` (`Dict[str, DataLoader]`).
- `self.eval_reward_buffer` → `self.eval_dataset_reward_buffers[name]`.
- `self.eval_reward_processor` → `self.eval_dataset_reward_processors[name]`.
- `_evaluate_single_dataset` / `_evaluate_multi_dataset` removed; `evaluate()`
  is the single entry point.

Landed in: `9e38246` (eval merge).

#### Renamed `data_utils.get_dataloader` → `get_train_dataloader`

Returns `(train_loader, train_loaders_by_source)`; eval is owned by
`get_eval_dataloaders`.

```python
# Before
from flow_factory.data_utils.loader import get_dataloader
train, test, by_source = get_dataloader(config, accelerator, ...)

# After
from flow_factory.data_utils.loader import get_train_dataloader, get_eval_dataloaders
train, by_source = get_train_dataloader(config, accelerator, ...)
eval_dict = get_eval_dataloaders(config.data_args.eval_datasets, config, accelerator, ...)
```

Landed in: `5a00d9b` (eval merge).

#### Top-level `eval_datasets:` YAML key deprecated

YAMLs using the brief-lived top-level `eval_datasets:` field are auto-migrated
to `data.datasets[*].eval` with a `DeprecationWarning` per config load. Scheduled
for removal one release after #168 ships.

Landed in: `5f84e05` (plan step 3); migration shim: `_migrate_legacy_eval_datasets`.

#### `RewardArguments.applicable_datasets` semantic change

The routing field (named `datasets` when first introduced, renamed to
`applicable_datasets` in post-review hardening) is eagerly resolved at config
load: `None` becomes the explicit list of applicable dataset names. Empty list
`[]` is honored as "never fires" with a warning.

Landed in: `6be080f` (review item 9); rename in post-review hardening.

#### Integer `train.weight` required

`DatasetTrainSpec.weight` must be a positive integer (integer-valued floats like
`1.0` are coerced; non-integer floats raise). With `num_batches_per_epoch %
sum(weights) == 0`, every batch is guaranteed to come from a single source.

Landed in: `933beae` (review item 7).

#### Legacy `data.dataset_dir` rejected (post-review)

After post-review hardening, **bare `data.dataset_dir` without `data.datasets` is
rejected** (mutual exclusion when both are set). All example YAMLs use
`data.datasets` with per-entry `dataset_dir`. The earlier
`_canonicalize_legacy_dataset_dir` shim was removed.

### Added (#168)

- **Unified `data.datasets:` schema** — each entry has `name`, `dataset_dir`,
  optional media roots, and optional `train:` / `eval:` sub-blocks.
- **Multi-source training** — integer `train.weight`, exact batch partitioning,
  `WeightedSourceBatchScheduler`, per-source DataLoaders, homogeneous batches.
- **Per-dataset eval** — `get_eval_dataloaders`, `DatasetEvalSpec` overrides
  (`resolution`, `num_inference_steps`, `guidance_scale`), namespaced metrics.
- **Source-aware reward routing** — `RewardArguments.applicable_datasets` on
  training and eval rewards; `_datasets_resolved: frozenset[int]` for hot-path gate.
- **Sample bookkeeping** — `BaseSample.source` / `BaseSample.source_id`;
  `MultiSourceTrainDataLoader` injects `__source__` / `__source_id__`.
- **NaN-padded reward transport** — full-length tensors with NaN at non-applicable
  positions for deadlock-free `accelerator.gather`.
- **Applicability-aware aggregation** — `AdvantageProcessor` uses
  `sample.applicable_rewards`; `_validate_every_source_has_a_reward` at config load.
- **`train_dataloaders_by_source`** — exposed on every trainer (consumed by
  DiffusionOPD for per-teacher rollout routing).

### Notable internal refactors (#168)

- Single `evaluate()` implementation; legacy eval helpers deleted (`b4717f4`).
- `get_train_dataloader` + `get_eval_dataloaders`; legacy test loader deleted
  (`b360984`).
- Config validation in `Arguments.__post_init__` (`_validate_dataset_routing` +
  resolvers).
- **Latent bug fix:** `_evaluate_multi_dataset` called `get_merged_eval_kwargs` on
  the parent `DatasetArguments` instead of `DatasetEvalSpec`; fixed in eval merge
  (`b4717f4`). (A related eval-preprocess gap — per-dataset `guidance_scale` not
  merged at dataset-cache time — was fixed on the OPD branch; see Part B.)

### Post-review hardening (after `15c3943`, included in squash `02c581a`)

- **`_canonicalize_legacy_dataset_dir` removed** — bare `data.dataset_dir` rejected;
  all example YAMLs migrated to `data.datasets`.
- **`RewardArguments.datasets` → `applicable_datasets`** — renamed across gate,
  loader, and advantage routing.
- **Per-dataset reward weights** — `RewardArguments.weight` as scalar or
  `{dataset: weight}` dict, expanded at config load.
- **Metadata transport** — per-sample JSONL metadata as `sample.metadata` (JSON
  string); GenEval `required_fields` updated to `("image", "prompt", "metadata")`.
- **Communication optimizations** — merged advantage-stage gathers; packed M
  groupwise reductions; vectorized group normalization.
- **Dead code removed** — `eval_dataset_args.py`, `_partition_unique_sample_num`,
  `_per_source_unique_sample_num`, `_encode_prompts`.
- **Eval-only guard** — `generate_samples()` raises if no training dataloader.

---

## Part B — DiffusionOPD

**Range:** `02c581a..e4496c6` (2026-05-31 … 2026-06-02)
**Builds on:** Part A (#168)
**Paper:** [On-Policy Distillation of Diffusion Models](https://arxiv.org/abs/2605.15055)

Multi-teacher on-policy distillation: each **training dataset** is distilled by
**exactly one** LoRA teacher; a single teacher may cover **multiple** datasets
(teachers must not overlap on the same dataset). Distillation runs along the
student's rollout trajectories via per-step mean-matching KL, supporting **ODE
and SDE** dynamics.

### Commit list (Part B)

| Hash | Date | Subject |
|------|------|---------|
| `aa9b639` | 2026-05-31 | `[trainer,hparams,scheduler]` feat: add DiffusionOPD on-policy distillation trainer |
| `34a043f` | 2026-05-31 | `[examples]` feat: add DiffusionOPD SD3.5 example configs |
| `51ec3c4` | 2026-06-01 | Update teacher path to HF |
| `fc97e83` | 2026-06-01 | `[examples,docs]` fix: point teachers at `quanhaol/DiffusionOPD` subfolders |
| `0fbbc59` | 2026-06-01 | `[trainer,hparams,examples]` fix: distillation steps via `timestep_range` |
| `a6f8dab` | 2026-06-01 | `[trainer,hparams,examples]` feat: per-teacher KL logging + gradient accumulation fix |
| `33519e6` | 2026-06-01 | `[hparams]` fix: gate `_validate_teacher_sources` on `isinstance` (PR #170) |
| `425b443` | 2026-06-01 | Refactor `data_utils` |
| `e7544fc` | 2026-06-01 | Fix eval preprocessing kwargs (per-dataset `guidance_scale`) |
| `28afc90` | 2026-06-01 | `[data,hparams]` chore: black/isort on new OPD files |
| `ed91b21` | 2026-06-02 | Update readme |
| `e4496c6` | 2026-06-02 | Teacher coverage validation in `Arguments._validate_teacher_sources` |

### Added (Part B)

- **`trainer_type: diffusion-opd`** — `DiffusionOPDTrainer`
  (`trainers/distillation/opd/trainer.py`), registered in `trainers/registry.py`. Two-pass
  `optimize()`: PASS 1 (`no_grad`) caches each teacher's `mu_T` with one weight
  swap per teacher; PASS 2 student-only gradient loop matching `mu_S` to cached
  `mu_T`. Rewards used only for eval monitoring. Logs `train/kl_div_{teacher_name}`
  and overall `train/kl_div`.
- **`DiffusionOPDTrainingArguments` + `TeacherConfig`**
  (`hparams/training_args/opd.py`): `teachers` (`path`, `name`,
  `applicable_datasets`, `guidance_scale`), `teacher_param_device`, `timestep_range`.
  Overrides `get_preprocess_guidance_scale()` (max of student and per-teacher CFG)
  and `get_num_train_timesteps()` (one backward per distilled step). Routing:
  one teacher may list several datasets; `DiffusionOPDTrainer` rejects overlap.
- **`SDESchedulerMixin.get_kl_divergence_denominator(std_dev_t, dt)`**
  (`scheduler/abc.py`): dynamics-agnostic transition variance for the KL denominator.
- **`trainers/distillation/opd/common.py`** — `load_teachers`: named-parameter snapshots for
  teacher LoRAs (architecture must match student LoRA slot).
- **`Arguments._validate_teacher_sources`** (`hparams/args.py`, OPD-only):
  (1) every teacher `applicable_datasets` entry is a declared training dataset;
  (2) every active training dataset appears in some teacher's `applicable_datasets`.
  Overlap enforcement stays in `DiffusionOPDTrainer`.
- **Examples** — `examples/opd/lora/sd3_5/DiffusionOPD_aligned.yaml` (HF teachers,
  upstream `mopd` recipe) and `geneval_pickscore_ocr.yaml` (GenEval/PickScore/OCR
  with eval-only `*_no-cfg` ablation tracks).

### Fixed (Part B)

- **Eval CFG preprocessing** (`data_utils/loader.py`): `get_eval_dataloaders`
  merges per-dataset eval overrides via `DatasetEvalSpec.get_merged_eval_kwargs`,
  matching `BaseTrainer.evaluate`. Fixes silent CFG disable when per-dataset
  `guidance_scale > 1.0` but shared `eval.guidance_scale` was used at preprocess time.
- **Distillation step selection** — steps from `train.timestep_range`, not
  SDE-only `scheduler.train_timesteps` (empty under ODE). `resolve_distill_step_band()`
  shared by `sample()`, `optimize()`, and `get_num_train_timesteps()`.
- **Gradient accumulation** — `get_num_train_timesteps()` returns distilled step
  count so `gradient_step_per_epoch` math is correct.
- **Teacher validation gate** — `_validate_teacher_sources` gated on
  `isinstance(DiffusionOPDTrainingArguments)`.

### Docs (Part B)

- `guidance/training/algorithms.md`: "DiffusionOPD: On-Policy Distillation" + reference [14].
- `README.md` / `examples/README.md`: `diffusion-opd` trainer and `opd` examples.
