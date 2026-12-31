# Context parallelism

Context parallelism (CP) partitions one logical sample's context across model peers. Adapters
own native token/position/mask layouts and complete-output reconstruction; trainers consume those
outputs through the shared gradient and lifecycle contract. Use the
[human model guide](../../../guidance/parallelism/models.md) for the registry-wide layout index
and the [algorithm guide](../../../guidance/parallelism/algorithms.md) for concrete trainer admission.
Their linked technical model pages define native packing, caches, SP boundaries and evidence.

All currently registered models declare Ulysses, optionally composed with their TP/SP plans.
Generic Ring transport machinery does not constitute a registered model Ring capability.

Configure CP explicitly:

```yaml
parallelism:
  cp_size: 2
mixed_precision: bf16
```

On a four-rank launch, the omitted `dp_shard_size` resolves to two logical data replicas.
Use the [shared configuration rules](topology.md#configuration-and-runtime) to infer from
the launched world, or set an explicit shard degree to reject a mismatched launch.
CP peers receive the same record,
conditions, noise and timestep; each logical replica receives a different sample. Omitting
`cp_size` preserves CP=1. See the [SFT example](../../../examples/sft/lora/wan2_t2v/wan21_cp.yaml).

## Model-owned installation

`BaseAdapter.context_parallel_component_names` declares canonical denoisers (default:
`("transformer",)`). `ModelPreparation` validates every canonical root and named variant,
including frozen generation roots, before configuring any of them. It calls
`configure_context_parallel_module`, selects the declared transport's attention backend, and
calls `install_context_parallel_module` exactly once per physical root. Defaults preserve native
Diffusers installation. A leaf adapter may supply a native plan or stateless processor while
retaining `_parallel_config`, the prepared bundle contract, and model-owned SP composition.

The shared capability type can select Ulysses (`native`) or Ring (`_native_flash`); transport
selection does not add a rank axis or logical samples. Every current registered model selects
Ulysses. Ring remains shared transport machinery without model admission. Optional development Diffusers dependencies require
an adapter-local exact version and Git revision declaration; ordinary adapters require Diffusers >=0.42.1.
Newer release lines outside the measured 0.42 series emit a warning. Neither extension implicitly admits another model or topology.

## Experimental capability

The concrete trainer must declare the full-output training contract itself; subclasses do not
inherit admission. The [algorithm index](../../../guidance/parallelism/algorithms.md) lists the
registered declarations and their representative recipes. Model layout/version metadata and
execution-evidence capability IDs are separate identities.

The Wan SFT evidence retains `wan-sft-ulysses-bf16-v1` and
`wan-sft-tp-ulysses-bf16-fp32-sdpa-v1` as stable execution-capability IDs. The baseline Wan native
cases below cover SFT/GRPO/DMD2; the [Flux guide](models/flux.md) records Guard/DPPO intersections,
and [Offline DPO](algorithms/offline-dpo.md) records preference evidence. The following bounds
belong to the baseline Wan T2V recipe; other model layouts use their own linked contracts:

- `wan2_t2v`, one `WanTransformer3DModel`, dense fixed-size video, scalar sample timesteps,
  equal input/output channels, text conditioning without added image KV projections.
- Algorithm admission follows the concrete trainer declaration; native intersections are recorded
  by each algorithm guide and validation case, not a full algorithm-by-model matrix.
  The Wan layout permits full or LoRA tuning for both single-policy trainers and DiffusionOPD
  student/teacher compositions. All require one `transformer` target, one example per device,
  BF16 mixed precision and AdamW. Backend activation checkpointing may be enabled.
  SFT/Offline DPO/DMD2/TDM/TDM-R1 use explicit gradient accumulation; online reward algorithms
  may derive it from logical sampling geometry.
- FSDP2 on CUDA/NCCL, replicated-DP=1 and sharded-DP at least two. CP-only uses TP=1;
  the composed capability uses TP>=2 with Wan's training-aware TP plan and optional SP.
  Attention heads must divide by TP × CP. Video tokens must divide by CP, and additionally
  by TP when SP is enabled; latent dimensions must divide by patches.
- One shared `attention_backend` accelerator with `params: {backend: native}`. No other shared
  or rollout accelerators. GRPO/NFT can compose with the bounded reward/optimization overlap contract
  below. Evaluation uses the shared
  generation path with logical-DP ownership.
- Model-only weight export or fixed-topology state continuation at a drained acquisition or
  finite-data-epoch boundary. EMA, frozen references and DMD2 named variant snapshots retain
  their existing owners and checkpoint formats.
- CP API minima (the package requires PyTorch >=2.11): PyTorch >=2.10, Accelerate >=1.15 and Diffusers >=0.42.1. Measured lines
  are Torch 2.10/2.11, Accelerate 1.15 and Diffusers 0.42. Newer/development versions
  above those floors warn and continue; runtime errors propagate for community reports.
  The original tested tuple uses PyTorch 2.10.0+cu129, Accelerate 1.15.0,
  Diffusers 0.42.1 and PEFT 0.21.2.

Wan2.2's expanded per-token timestep layout and two-transformer schedules use the separate
[remaining Wan variant contracts](models/wan-remaining.md).
The T2V capability excludes I2V; see the separate [first-frame contract](models/wan-i2v.md).
Also excluded are custom masks, prefix caches, uneven tokens, native Ring, undeclared algorithms,
in-flight recovery, or topology-changing exact continuation. A public capability is a bounded experimental path, not a guarantee
for every checkpoint in the model family.

## DiffusionOPD teacher lifecycle

DiffusionOPD keeps `generation + none`: training constructs no reward buffer or advantage processor,
and reward/optimization overlap is inapplicable. Its two-pass objective queries fixed named LoRA
or full-weight teachers on source-routed stored states, caches detached projected targets, then
updates only the student through the shared full-output CP backward boundary. Metrics count logical
DP replicas. The existing `xt` ODE/SDE and ODE-only `v`/`x0` target contracts remain unchanged.

For `lora+lora`, teacher import validates the complete checkpoint before copying into existing
prepared LoRA parameters; it preserves activation-checkpoint wrappers, registered parameter
identities and live DTensor mesh/placements, and restores the student. For `full+full`,
`lora+full`, and `full+lora`, sharded slice loading reads only each rank's local DTensor slice
directly from disk (merging LoRA deltas in local slice space for `full+lora`) without mutating live
student parameters, and exact-state checkpoints record a lightweight SHA-256 external fingerprint
validated before mutating prepared state on resume.
[Teacher loading formats and compatibility](../../../guidance/training/algorithms.md#teacher-loading) apply here too.

The native witnesses cover:
- Wan LoRA + LoRA teachers with DP2 × TP2/SP × CP2 (`tests/distributed/test_opd_context_parallel.py::test_cuda_wan_opd_lora_tp_cp_lifecycle`), verifying exact resume after external LoRA files become unavailable;
- Wan full+full and lora+full teachers with DP2 × TP2/SP × CP2 (`tests/distributed/test_opd_full_teacher.py::test_cuda_wan_opd_full_teacher_tp_cp_lifecycle`), verifying sharded CPU snapshots, exact fingerprint-verified continuation, and fail-fast rejection on mutated external teacher files;
- Multi-backend DDP and DeepSpeed ZeRO-2 `2×2` combinations (`full+full`, `lora+full`, `full+lora`, and mixed teachers) in `tests/distributed/test_opd_full_teacher.py::test_cuda_opd_full_teacher_backends_and_matrix`.

CPU projection/gradient, cache-corruption, strict-import, and local-merge controls, plus four-rank
CPU/Gloo strided-placement checks, complement these GPU compositions; the unchanged Wan model,
optimizer and checkpoint owners retain their separate native evidence.
This does not qualify mixed scheduler dynamics, in-flight target-cache recovery or
topology-changing continuation.

TDM-R1 adds reward-driven three-role trajectory training on the same model layouts. See
[TDM-R1 context parallelism](algorithms/tdm-r1.md) for group identity, acquisition-wide
surrogate overlap, guidance and slow-copy ownership.

## TDM trajectory lifecycle

TDM keeps the existing `generation + none` contract. It stores every deterministic rollout
boundary and replays only the preceding transition with a live generator graph. Frozen reference
and fake-score queries share the same conditional noise and component times. K trajectory
boundaries per rollout batch produce exactly the configured GAS microsteps; fake updates run
at their configured frequency before one generator update. CP normalization remains solely in
the shared full-output backward owner and role updates remain in the shared role coordinator.

The selected native case is `test_tdm_context_parallel.py::test_cuda_wan_tdm_full_tp_cp_lifecycle`:
full-weight Wan, FSDP2/BF16, DP2 × TP2/SP × CP2, K=2/GAS=4, two fake updates and one generator
update per acquisition. It exercises reverse/source-uniform query coordinates, stronger frozen
reference guidance, strict stored-boundary replay, evaluation and fresh-process continuation.
Independent observers check raw velocity/clean-state projection, RNG-owned conditional renoising,
importance and actual objective derivatives, then active/inactive role state, clipping/Adam and EMA.
CPU controls cover masked unequal component sizes, Huber/squared directions, CP/GAS factors,
query policies, provenance cleanup and concrete subclass admission. These are recipe bounds;
other model layouts and in-flight recovery remain separate capabilities.

## Logical reward subgroups

`data.sampler_type: subgroup_tile` and `data.sampler_subgroup_size: R` partition logical DP
replicas, independently of TP/CP degrees. `R` must divide the logical DP size. For DP4 × CP2,
`R=2` maps logical subgroups `{0,1}` and `{2,3}` to physical groups `{0,2}`, `{4,6}` at CP coordinate
zero, and `{1,3}`, `{5,7}` at CP coordinate one. TP adds another fixed peer coordinate.

Every physical rank creates these groups in the same order. Group-relative feedback uses only
its subgroup; optimizer synchronization retains the backend's original scope. `R=1` performs no
group collective, and `R=DP` reuses the existing data group. No additional sampler or model-peer
process group is introduced. Reward/optimization overlap retains these group scopes while its
readiness agreement remains global.

The required subgroup evidence combines the following cases, each on the reviewed source. CUDA
cases run sequentially and need at most eight devices; reducing DP alone would lose the
multiple-subgroup proof.

| Evidence | Topology and scope |
| --- | --- |
| Native full/LoRA GRPO with two R2 subgroups | TP1 × CP2 × DP4, compared with CP1 at fixed DP4 |
| Native full/LoRA GRPO with all three axes | TP2 × CP2 × DP2, compared with CP1 at fixed TP2/DP2; R2 equals the full DP group |
| Actual NCCL subgroup isolation | TP2 × CP1 × DP4 and TP1 × CP2 × DP4; separate R2 groups, R1 bypass and R4 reuse |
| Complete logical membership and reward ownership | Gloo TP2 × CP2 × DP4, plus each independent model-peer axis and replicated/sharded DP |

Both native cases retain exact same-policy velocity/transition-mean/log-prob replay, independent
Adam/clipping and elementwise update checks, varying feedback, EMA and fresh-process continuation.
The NCCL probes check CUDA sample transport, peer-specific payloads, group creation order and
isolated reductions, while full-DP reductions still span every logical replica. They make no model
update claim. The 16-process Gloo case checks the full three-axis DP4 membership and single-owner
groupwise rewards; it makes no NCCL claim.

This decomposition covers three-axis native training and multiple nontrivial subgroup isolation
through separate required cases. It does not qualify native TP2 × CP2 × DP4 training on 16 GPUs,
its capacity or throughput, or cross-node execution. Those remain additional, unqualified layouts
until their own native evidence is selected and run.

## Reward and optimization overlap

Enable `train.reward_optimization_overlap: true` on a concretely admitted reward-based trainer.
The existing [overlap contract](../../../guidance/training/workflow/reward_optimization_overlap.md) still requires async CPU
reward clients, a bounded group-complete sampler, group-local advantage statistics, one inner
epoch, no sample shuffle and complete optimizer accumulation windows. CP introduces no alternate
reward, loss or checkpoint owner. A local future failure is synchronized before TP/CP peers enter
reward-share collectives, and later storage/statistics failures retain their own ordered guards.

The native Wan selectors are deliberately three different scenarios:

| Selector | Composition and evidence |
| --- | --- |
| `wan-overlap-native-a` | DP2 × CP2, full GRPO, ordered tiles; two acquisitions, real updates, EMA evaluation and fresh-process continuation |
| `wan-overlap-native-b` | DP2 × TP2 × CP2, LoRA GRPO, ready tiles; continuation plus a late future failure after one completed update, common error and queued cancellation |
| `wan-overlap-native-c` | DP4 × CP2, full GRPO, ready tiles; two nontrivial R2 subgroups, both signed-weight sources and complete global update windows |

Each selector holds real decoded-media reward futures pending during optimization, audits every
stored transition against the unchanged sampling policy before the first update, and checks
sample/group/transition/GAS membership exactly. Independent loss/upstream, clipping, Adam and EMA
equations validate each run. Evaluation uses original odd-sized dataset rows; exact resume loads
the actual drained checkpoint before another valid acquisition. A failed acquisition cannot save
or advance EMA, and its completed optimizer update is retained rather than rolled back.
Ordered overlap continuation keeps work identity, RNG and progress exact. Its first resumed
update starts from identical parameters and retains the existing BF16 gradient/update bounds.
Every later actual update retains independent objective, clipping, Adam and EMA checks; later
cross-run differences are explicitly diagnostic, as described below.

Ready order may differ between executions. Reordering additions within one optimizer step keeps
the same samples, weights and parameter state but may change floating-point rounding. Moving
work across optimizer-step boundaries changes the subsequent policy and may change its trajectory.
Neither case relaxes same-policy replay or the exact loaded checkpoint identity. These controlled
events establish functional overlap and cleanup, not production latency hiding or a Cartesian
qualification of every model, objective and topology.

## Evaluation

SFT, GRPO and DMD2 can evaluate with CP and TP+CP using the existing `data.datasets[*].eval`
entries and `eval.eval_freq`. Offline training still evaluates by generation. Dataset overrides
for resolution, guidance and inference steps apply to preprocessing and generation; `eval.seed`
uses the training seed only when unset (zero is a valid explicit seed).

The [GRPO TP+CP example](../../../examples/grpo/lora/wan21/t2v_tp_cp.yaml) keeps evaluation disabled
and requires no evaluation dataset by default. To opt in, uncomment its `evaluation` source
and sampling settings, create `dataset/evaluation/test.jsonl`, and set `eval.eval_freq: 1`.
Evaluation reuses the configured reward models unless `eval_rewards` is supplied separately.

Accelerate shards sequential evaluation batches across logical DP replicas. TP/CP peers see
identical inputs, including padded tail batches needed for symmetric FSDP collectives. The trainer
removes padded outputs before reward submission or media logging, so each real row is scored once
across its model peers. A replica with no real rows contributes zero count. Configured reward
columns remain present on empty async buffers, allowing every DP rank to join the same summary.

Only five FP64 values per reward and logical replica are gathered: count, mean, centered squared
sum, minimum and maximum. Fixed-rank Welford merging produces global population statistics without
collecting reward vectors or generated media. `reward_<name>_count` records the real dataset size;
empty datasets have undefined mean/std/min/max. Existing main-rank media logging remains local.
An entirely empty prompt source can use an empty `test.txt`. Its preprocessing cache preserves
the zero-row input schema and never calls an encoder; no output columns are invented. This differs
from an empty rank partition of a nonempty dataset, which uses the processed schema inferred
from the complete source before sharding.

The shared evaluation scope installs EMA and restores live parameters even on exceptions. Each
dataset reward buffer is cleared on entry and exit. Unsupported custom sharding (random, split or
uneven batches) is rejected before that dataset's generation. Active evaluation now records
`sample_ownership: logical_dp_unpadded_v1` in exact-state identity: older checkpoints with replayed
evaluation are rejected because padding and seed changes alter execution. Disabled or absent
evaluation keeps its previous identity. Arbitrary in-flight recovery remains outside this scope.

## TP/SP composition

The [eight-rank example](../../../examples/sft/lora/wan2_t2v/wan21_tp_cp.yaml) declares
`tp_size: 2`, `cp_size: 2` and `sequence_parallel: true`; `dp_shard_size` is inferred as two
from its eight-process launch. Those ranks represent two logical data replicas. TP peers own different heads/weights;
CP peers own different token intervals. Disabling SP preserves the TP+CP composition while
keeping the residual token stream replicated across TP peers.

Wan CP-only and TP+CP require `model.compute_precision_policy: cross_attention_fp32_v1`.
This [model-declared operation policy](../../../guidance/configuration/compute-precision.md) keeps cross-attention SDPA in
FP32 with BF16 boundaries. It is applied equally to CP-off and CP-on comparisons, including
CP-only. Precision and its operator cost are explicit. Native BF16 CP-only SFT LoRA failed a
retained four-update fixture at step two (3.22098% update error against a 3.125% cap). The parent
and evaluation candidate reproduced identical tensors. On those exact inputs, this existing
policy passed every original bound (maximum update error 1.66779%); no tolerance changed.
GRPO and DMD2 already used this policy in their CP qualification. The adapter declares the
requirement once, and shared preflight checks it before loading any model. Older CP exact
states have a different capability identity and must start a new run from model-only weights.

The Diffusers mesh retains an independent TP dimension and must reproduce the existing FF
TP and CP peer lists exactly. At the first Wan block, CP splits tokens before SP scatters them
across TP peers. At `proj_out`, SP gathers before CP restores the full canonical sequence.
Diffusers wraps `forward`, whereas TP/SP uses PyTorch module hooks; naïvely stacking them
reverses those boundaries and misaligns tokens with rotary positions. The preparation owner
moves only the existing native split/gather callbacks to the outer module-hook boundaries,
retains their handles in the prepared contract and rejects removed/replaced hooks. Native
Diffusers attention, rotary slicing and gather autograd remain authoritative.

The backward scaling remains CP, not TP × CP: FF's TP styles already reduce their partial
activation/parameter gradients. The strict FP32 scale control and complete SFT comparisons
verify this with SP off/on and backend recomputation.

## Preparation and reduction ownership

`ModelPreparation` runs after all model variants exist. FSDP2 replicated loading synchronizes
initial parameters and buffers before sharding, including randomly initialized LoRA weights.
The existing attention accelerator selects native attention exactly once on every distinct
transformer route, before Diffusers installs its Ulysses hooks. Full DMD2 has separate generator
and fake roots; LoRA variants share one physical root and install its hooks once. The optional
SP boundary bridge is installed after native hooks. All hooks precede optimizer construction and FSDP2
preparation. Accelerate builds the mesh and owns FSDP2; its CP preparation bridge only accepts
one FF bundle carrying the installed-hook contract. It cannot independently replace the hooks.

The adapter returns the full denoiser output in canonical order. Diffusers' output gather sends
only each rank's local output slice through backward. FSDP2 averages over DP × CP, so
`BaseTrainer._backward_full_output_loss` applies the CP factor exactly once before dispatching
to the accelerator or active role coordinator. All registered objectives, including TDM-R1's
streamed surrogate, use this boundary. Logical-sample means, gradient accumulation and reported
loss values keep their existing owners. Parameter-only penalties and locally partitioned
objectives must use a separately derived reduction contract.

Sharing the backward boundary does not grant CP admission. Every registered trainer now declares
its full-output capability explicitly; future trainers and subclasses must still opt in after
objective and lifecycle qualification. Guard/DPPO use independent CPU objective boundaries and
the [Flux intersections](models/flux.md#coupled-evidence-and-its-limits). The
[algorithm inventory](../../../roadmap/handoffs/v0.5-algorithm-closure.md) records the selected witnesses;
it is not a native model-by-algorithm matrix.

## NFT: decoupled matching under CP

NFT's concrete declaration reuses the prepared model, full-output backward and drained-state
owners. It does not add an algorithm branch to the adapter or an additional loss-scaling path.
The sampling policy uses live or EMA parameters as configured; each training time draws one
forward-noised terminal state, reused by sampling-policy, current-policy and reference queries.
Each latent component owns its detached mean-absolute-deviation normalization. Component masks,
positive/negative reconstruction branches and the velocity-reference term are reduced over the
complete output before the shared CP/GAS boundary.

Two native intersections combine complementary obligations:

| Case | Obligations |
|---|---|
| `wan-nft-overlap-native` | Full Wan, DP2 × TP2 × CP2 with SP, EMA sampling, ready overlap, real updates, EMA evaluation and drained fresh-process continuation |
| `flux-nft-overlap-native` | LoRA Flux, DP2 × CP2, packed output, live sampling, ordered overlap and the same optimizer/evaluation/state boundaries |

`nft-objective-contracts` checks the real optimizer entry path against independent losses
and output derivatives, including detached per-component scales, active masks, positive/negative
and clipped advantages, reference KL and CP/GAS factors. The reference models public operand
dtypes explicitly: Wan BF16 affine terms round before clean-state projection. FP32 arithmetic
error bounds propagate through those quantization boundaries and finite branch accumulation
orders; there is no blanket BF16 loss tolerance. KL separately records its actual output dtype
because CUDA autocast promotes the squared BF16 difference to FP32. Native observers bind those checks to
actual model outputs and verify reuse of the same noised state and timestep objects. Existing
model-layout controls supply unchanged preparation and transformer-gradient obligations.
NFT consumes terminal latents and has no retained transition-likelihood replay requirement.

Overlap requires `global_std: false` and a group-local reducer, exactly as in the existing shared
contract. NFT's default acquisition-wide normalization remains valid with overlap disabled;
turning on CP does not silently change that algorithm setting. Independent asynchronous schedules
need not produce identical future trajectories. Ordered overlap continuation retains the existing
BF16 bounds for the first resumed update from identical parameters, then independently checks each
actual continuation. Ready continuation restores saved state and validates subsequent updates.
These selected intersections do not claim every model, tuning mode and topology combination.

## Online feedback and continuation

TP × CP peers describe one logical sample. Reward processing splits pointwise requests over
these peers, keeps groupwise requests indivisible, and combines their results through the existing
TP and CP groups. Non-repeatable and asynchronous rewards are scored once per logical request;
different data replicas keep their distinct samples. Logical group statistics and sampling RNG
do not depend on the number of physical model ranks.

Set `log.save_model_only: false` to save optimizer, scheduler, progress, RNG and auxiliary state.
Resume with `model.resume_type: state` and the checkpoint directory, retaining the original
physical topology, precision policy and trainer capability. Checkpoint preflight checks those
identities and rank layouts before restoring state. Exported weights can initialize a new run
on another supported layout; this does not continue its old optimizer/RNG trajectory.

Trainer checkpoints begin after the first real optimizer update for every backend and both
checkpoint kinds. Periodic and direct saves at step zero are skipped before serialization or
filesystem mutation; standalone adapter weight exports remain separate. See
[parameter state](../../development/parameter-state.md) for the shared policy. Online saves occur after reward
work and all role updates are drained; arbitrary in-flight continuation is excluded.

## GRPO rollout/replay consistency

Same-policy replay must preserve velocity, transition mean and log probability. This is a
separate contract from comparing two BF16 training trajectories with different CP degrees.
Rounding in local parameter gradients, accumulation and FSDP reduction can change subsequent
weights across those trajectories without breaking rollout/replay within either trajectory.

The supported Ulysses forward exchanges sequence/head partitions using all-to-all and restores
the output with rank-ordered all-gather. It introduces no cross-CP floating-point summation in
the forward path. TP normalization and row projections do reduce values, using the same
prepared modules and peer groups in rollout and replay. The native path keeps its communication
algorithm selection; no global deterministic mode or forced NCCL Ring/Simple policy is needed
for this capability. Native Ring attention and expert parallelism remain outside this scope.
Any future expert-combination path must preserve the same combination order in rollout and
replay before coupled-policy algorithms can opt in.

The online probe stores actual rollout velocity and transition-mean callbacks and compares them,
along with log probabilities, exactly during on-policy replay. It repeats these checks after
optimizer updates and fixed-topology checkpoint restore. Numerical exceptions in cross-layout
gradient qualification never relax these within-run assertions.

## Online numerical evidence

The online probe exercises actual GRPO feedback and DMD2 fake/generator updates, activation
recomputation, EMA, a frozen reference, named snapshots and fixed-topology resume. GRPO's
rollout/replay velocity, transition mean and log probability must agree exactly within each run.
The native Ulysses exchanges described above follow the
[Diffusers parallelism design](https://huggingface.co/docs/diffusers/training/distributed_inference)
and [rank-ordered NCCL all-gather semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html).

**Known DMD2 limitation: BF16 feedback sensitivity.** In the tested LoRA configurations,
fake/reference score cancellation amplifies small BF16 differences through subsequent training
feedback. Generator update deltas differ by roughly 8–13% across the retained CP trajectories,
exceeding the original acceptance limit. Record this as numerical instability of the tested
DMD2 training configuration; it is not evidence of a rollout/replay mismatch, nor a finding that
all DMD2 configurations diverge. The local derivative and optimizer checks below do not establish
equivalent trajectories, convergence or model quality. This update-limit exception applies only
to the demonstrated DMD2 generator cases.

BF16 DMD2 and guided GRPO can amplify local gradient rounding through subsequent score or
guidance feedback. Only these demonstrated cases use a separate trajectory qualification;
Full-weight SFT, unguided GRPO and the separate fixed-topology state runners retain their original checks.
Ordered overlap uses the first-update and own-continuation contract described below.
SFT LoRA has the separate bounded-gradient qualification below, without the DMD2 feedback allowance. Two labeled
common-state controls install the other trajectory's parameters after each observed update:
CP2 follows CP1's actual states, and CP1 follows CP2's actual states. Before the next
derivative comparison, initial/live parameter values, samples, conditioning, replay inputs and
objective forward operands must agree exactly. Each common-state gradient still passes the
original elementwise and global gradient limits, including zero/half/double negative controls.
This control is derivative evidence; its overwritten updates do not qualify optimizer behavior.

The two ordinary, independently evolving runs separately verify clipping, every Adam moment
and actual parameter delta against FP64 arithmetic. Cross-trajectory gradient/moment norms are
reported as diagnostics for these exceptional cases. Parameter caps and propagated elementwise
Adam bounds remain enforced. Guided GRPO and DMD2 fake-role updates retain the original cross-CP
update cap. DMD2 generator feedback may also exceed that cap: the test reports this failure
explicitly and independently predicts the update from CP1 native gradients at the actual CP2
parameter states. It reconstructs clipping and the complete moment history in FP64, using no
shadow optimizer states or recorded deltas. Actual-to-predicted updates must pass the original
`4/128` global limit and input-derived elementwise bounds. The difference between the two
independent predictions must explain the actual cross-trajectory update difference within those
bounds. Both same-state gradient gates are prerequisites; an unexplained local gradient error
cannot become a feedback allowance. This qualifies local CP derivatives and optimizer behavior
on both actual histories, not closeness or convergence of the two closed-loop trajectories.

DMD2 additionally checks objective and root-output
derivatives against an independent FP64 reference, including detached-target construction,
normalizer clamping, CP/GAS scaling and localized corruption controls. No observed derivative
residual sets its arithmetic budget. Loaded state, the separate fixed-topology state runners and snapshot
recurrences remain separate checks. Ordered overlap uses the contract below. The SFT numerical qualification below is independent of
this DMD2-generator feedback allowance.

<a id="numerical-evidence"></a>
## SFT numerical evidence

[`test_context_parallel_probe.py`](../../../tests/distributed/test_context_parallel_probe.py) uses real
Wan blocks and strict FP32 elementwise comparisons (`rtol=3e-4`, `atol=2e-6`) over three updates,
for full and nonzero-initialized LoRA weights, with and without backend recomputation. Its
unscaled-loss negative control detects the erroneous
half-sized gradients.

[`test_context_parallel_training.py`](../../../tests/distributed/test_context_parallel_training.py)
runs `load_trainer` and `SFTTrainer.start` with a tiny native Wan pipeline, real decoded videos,
text encoding, VAE encoding, scheduler/noise construction, GAS=2, two sampled timesteps and four
optimizer steps. It compares FSDP2 DP2 against DP2 × CP2 for full and LoRA weights, each with and
without recomputation. Initial parameters, sample identities, stochastic inputs and CP-peer
observations must match exactly; every trainable gradient must exist and gradients must be finite
and nonzero. Frozen weights remain unchanged and every exported tensor must equal the final prepared model state in its declared storage dtype
(BF16 full weights; FP32 LoRA adapters).

BF16 reduction order differs between the two meshes. The test checks every output, gradient,
parameter, update delta and Adam moment. Output/gradient/parameter comparisons include explicit
absolute floors for cancellation near zero; update bounds propagate the accepted gradient error
through the optimizer. Gradient comparisons use `rtol=0.02`, `atol=1e-3`; a separate global relative L2 bound of
`2/128` prevents the floor from accepting missing or mis-scaled gradients. Actual update deltas
retain a `4/128` relative L2 bound for full-weight SFT. SFT LoRA records that same cap and its
pass/fail result as a diagnostic: small accepted near-zero gradient differences can cross zero
and produce disproportionate Adam deltas. This opt-in applies only to cross-CP SFT LoRA
comparisons; default callers, GRPO and the separate fixed-topology state runners keep the enforced cap.
Ordered overlap retains this cap for its first resumed update from identical parameters.
Every SFT LoRA gradient, parameter, loss, moment, independently reconstructed clipping/Adam
history and propagated per-element update bound must still pass. Missing/zero/half/double
gradients, nonfinite values and clipping/moment/parameter/update corruption remain failures.
Negative oracle tests reject zero, half and double gradients even below the absolute floor.
The strict FP32 component proof remains independent of these BF16 bounds.

The TP+CP matrix repeats the strict FP32 probe against an unsharded reference, with SP off/on,
full/LoRA and recomputation off/on. Complete BF16 SFT compares DP2 × CP2 × TP2 against
DP2 × TP2: TP/SP stay fixed while CP changes. Both use the same four-head fixture, records,
stochastic inputs and two logical replicas. Every TP × CP peer must retain identical full
observations. The CP-only matrix and its two-head fixtures remain separate regressions.

Changing TP and CP simultaneously is a different BF16 comparison. In the retained LoRA
investigation, TP2 alone and TP2+CP2 both exceeded the CP-only update cap against TP1
(roughly 3.5–4.7% update relative L2). Four small cross-attention q/k LoRA-B gradients dominated
the difference. FP64 reconstruction verified their matrix products, reductions and Adam updates;
common-input attention replay localized the remaining sensitivity to native BF16 backward.
Joining the same heads, inputs and upstream gradients reproduced native BF16 outputs and derivatives
exactly in that investigation. Three additional retained fixtures also failed the unchanged
update bound at fixed TP, motivating the explicit FP32 cross-attention policy. The complete
LoRA test observes actual FP32 SDPA operands and derivatives in CP-off and CP-on runs, with
common-input replay, zero/half/double derivative controls and FP64 diagnostics.
Native FP32 efficient attention can accumulate dQ partials in different orders. Its local
reference therefore checks every derivative against an explicit FP64 softmax VJP with a
forward-only error budget. The budget includes the qualified Torch 2.10 Sm80+ CUTLASS FastF32
three-product arithmetic, partial reductions, underflow and CPU FP64/SLEEF evaluation; it is a
conservative numerical model, not a machine-certified interval proof for arbitrary kernels.
Actual forward outputs and replayed LSE must be reproducible exactly. Captured derivatives and
joined-head native derivatives are checked independently, and local corruption controls use the
same budgets. The gradient and propagated Adam/update bounds above remain enforced, including for SFT LoRA.
The layered evidence qualifies CP composition at fixed TP;
it does not claim that changing TP degree preserves a BF16 trajectory within the CP-only cap.
The original failing cross-TP measurements remain part of the investigation evidence.

Adam moments are checked with an independent FP64 arithmetic reference. The test records actual
pre-clip and post-clip gradients and optimizer hyperparameters, verifies global-norm clipping,
then reconstructs every first moment, second moment and parameter update. Adam's FP32 roundoff
budgets come from operation counts (`gamma(k) = k*u/(1-k*u)`, `u = eps32/2`). Clipping uses
positive per-parameter and scalar norm intervals with observed process-count provenance; an
interval unable to distinguish a half-scale error fails closed. See
[dense optimizer evidence](../../development/validation/validation.md#dense-clipping-and-optimizer-evidence). Cross-CP moment bounds
propagate the already bounded gradient and clipping errors through the Adam recurrence, retaining
the global relative L2 limit. A fixed absolute moment floor would incorrectly ignore accumulated
history when signed gradients cancel. CPU controls cover that cancellation, warm-state corruption,
incorrect clipping and an omitted parameter update.

Each recorded FP32 delta must exactly equal the observed after-minus-before parameters. Its
cross-CP elementwise bound comes from actual, independently accepted post-clip gradient
differences propagated through both moment recurrences. For bias-corrected moments `M`, `V`,
let `s=sqrt(V)` and `d=s+eps`. The direction difference is bounded by
`B_M/d_a + abs(M_r)*B_V/((s_a+s_r)*d_a*d_r)`; the square-root term is zero when both variances
are zero. Taking the smaller bound after swapping the two runs preserves validity. The test
adds weight-decay drift and each run's FP32 update/subtraction roundoff. All denominators come
from independently verified moment states, and no bound is inferred from observed deltas.

A fixed absolute delta floor does not follow from the accepted raw-gradient floor: near-zero
sign changes can produce a larger Adam update difference even when the complete gradient and
update norms pass. The earlier retained CP-only regression passes this case under the original gradient
thresholds, optimizer epsilon and `4/128` actual-update cap. Local delta-only corruption and
consistent parameter-plus-delta corruption must fail even when their global error is below that
cap. These checks explain accepted low-precision input differences; they do not establish
high-precision gradient accuracy or convergence.

The later retained TP2/CP2 SFT LoRA fixture (checkpointing on, SP off) exceeds that global
update cap at step one: 3.37103% against 3.125%, despite a 0.43781% global gradient difference.
A cross-attention output-projection LoRA-B gradient changes from +3.05176e-5 to -1.14441e-4;
independent FP64 Adam reconstruction explains the amplified delta. Both the original cap
failure and a controlled FP32 cross-attention linear intervention that still fails are retained.
The SFT-LoRA-only diagnostic treatment was explicitly approved after this evidence. It does
not establish equal training trajectories, high-precision gradient accuracy or model quality.

This is Q2 evidence on small random-weight native components. It does not certify pretrained
Wan output quality, convergence, peak-memory scaling, or every CP degree. Preserve the exact
source, dependency tuple and physical placement in the selected validation results.

Qwen-Image T2I uses its native masked joint layout and model-owned image/text SP composition.
Text padding extends to TP × CP when SP is enabled, and the first-block text scatter follows
native rotary construction and CP splitting. See
[Qwen context parallelism](models/qwen.md) for conditioning, topology and evidence boundaries.


### Ordered continuation evidence

The native overlap lifecycle runner uses ordered to mean identical work membership and order.
Its two fixed equal-size cycles require twice as many objective rows in the uninterrupted run
as in the one-cycle continuation; this is this fixture geometry, not a general algorithm rule.
It verifies exact checkpoint parameter, optimizer, runtime and RNG restoration, then
compares the first resumed model-gradient/update step from identical parameters with
the original BF16 bounds. Every subsequent actual backward retains its fixture-owned
independent objective and public-output derivative checks. Each actual continuation
also retains independent FP64 clipping/Adam, EMA and final-state checks, with exact
optimizer settings, work identity, runtime metadata and final CPU/CUDA RNG.

Later cross-run gradient/update statistics are explicitly diagnostic. Two valid BF16
updates can slightly change current parameters and subsequently choose different GRPO
clipping branches; ordered execution does not guarantee matching autonomous multi-step
trajectories. The default GRPO clipping interval is unchanged. Independent model probes
remain responsible for model-parameter gradient equivalence and its negative controls.
Training/inference parity continues to compare each execution at its own identical inputs.
