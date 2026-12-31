# Flow-Factory Architecture Overview

## Module Dependency Graph

Follow the [public training architecture](../../docs/architecture/README.md) for
entry points, execution owners and checkpoint boundaries. The repository checker
enforces [dependency direction](../../docs/development/validation/repository-consistency.md).

## Execution Pipelines

The trainer and its arguments declare the same immutable
[execution contract](../../src/flow_factory/contracts/execution.py). Consult the
[four training paths](../../guidance/training/workflow.md#overview) before editing
an acquisition driver. Generation with `differentiable_reward` computes the score
during optimization and bypasses runtime score buffering. A finite dataset calls
`optimize_batch` and advances `data_epoch` only after clean exhaustion.

Generated runtime-feedback trainers may separately declare a
`RewardOptimizationOverlapContract`. `BaseTrainer` then seals the async `RewardBuffer`, builds
optimizer work units from the algorithm's rank-local, global-batch, or global-tile geometry,
including subgroup-tile geometry when groups are confined to contiguous rank subgroups,
intersects readiness across ranks, and invokes internal prepare/tile/finalize lifecycle hooks
without changing the public `sample`/`prepare_feedback`/`optimize` API. `SamplerLayoutContract`
owns where complete groups become available; `SamplerSelectionContract` declares what an
algorithm can consume; `FeedbackReducerContract` declares whether reward-to-advantage reduction
needs acquisition-wide statistics. Reward-model request batching remains independent of optimizer
work-unit boundaries. `SamplingPlan` assigns group/member/sample identity before rank placement;
`GroupCoordinator` scopes only group-relative collectives while global optimizer symmetry remains
unchanged. An `AcquisitionManifest` preserves canonical `(source_id, unique_id)`
identity and original rollout microbatch boundaries for pack-composition-dependent adapters such
as Bagel. The trainer declares the accumulation scope. ART and FlowRDM consume
complete rank-local groups while accumulating across tiles. This capability does not change `ExecutionContract`;
dataset acquisition and differentiable or absent feedback bypass streamed rewards.
Generated cycles also publish distributed critical-path timings from `BaseTrainer`: generic stage
durations use the top-level `timing/` namespace, streamed-reward diagnostics use
`timing/reward_overlap/`, and algorithm loss/reward metrics remain under `train/`.

Exact runtime identity is built from realized prepared state. It locks optimizer/model/backend
semantics, the checkpoint-realized pipeline I/O contract, ordered training data, and the complete
replayed evaluation path (cadence, arguments,
per-dataset overrides, rewards, and ordered prepared loaders). Logging, checkpoint cadence, run
budget, and resume location remain operational. Exact-state save fails before mutation on MPS
because Accelerate does not persist the device RNG needed for exact continuation.

---

## Registry System

Check the [registry specifications](../../scripts/repo_checks/registries.py)
and the selected resolver for supported keys and direct import behavior.

### Registered Components

- Match [trainer](../../src/flow_factory/trainers/registry.py) and [argument](../../src/flow_factory/hparams/training_args/_registry.py) keys. Check [algorithm coverage](../../guidance/parallelism/algorithms.md).
- Resolve [model adapters](../../src/flow_factory/models/registry.py) and read the [layout table](../../guidance/parallelism/models.md). SenseNova keeps ordered variable-count references in independent B=1 prefixes. See [adapter conventions](topics/adapter_conventions.md) for ragged input handling.
- Check [rewards](../../guidance/training/rewards.md), [acceleration](../../guidance/configuration/acceleration.md) and [prompt enhancement](../../guidance/training/prompt-enhance.md) at their respective entry points.

Training feeds every dataset `prompt` to the model verbatim; prompt enhancement is a separate offline step that writes a new dataset (`guidance/training/prompt-enhance.md`).

Configured via the `acceleration:` block (`hparams/acceleration_args.py`): two ordered lists of `{name, params}` entries — `shared` (persistent `stage='both'` accelerators applied to rollout and training) and `rollout` (Stage-3 only). **List order is application order**: `shared` entries run their `setup()` in order (so `attention_backend` must precede `torch_compile`), and `rollout` entries nest their `rollout_context()` in order. The `acceleration/validator.py` enforces that a **lossy `rollout`** accelerator runs only on `decoupled`/`distillation` trainers (each trainer declares a `paradigm`), preserving train-inference consistency (constraint #7). A **lossy `stage='both'` accelerator in the `shared` slot** (e.g. `torch_compile`, applied symmetrically but not bit-exact across stages) is allowed on any paradigm but the validator **warns** on coupled trainers that the on-policy ratio will be ≈1, not exactly 1. Off by default.

---

## Extension Points

- **New model adapter**: `docs/development/new-model.md`, skill `/ff-new-model`, conventions `topics/adapter_conventions.md`
- **New reward model**: `guidance/training/rewards.md`, skill `/ff-new-reward`
- **New algorithm**: `guidance/training/algorithms.md`, skill `/ff-new-algorithm`. `BaseTrainer` owns the cycle loop, acquisition drivers, feedback/advantages, optimizer step, and velocity KL. Generation trainers implement `optimize(samples)`; dataset trainers implement `optimize_batch(batch)`. An algorithm that trains several model copies declares them in `_declare_model_variants()` (`topics/component_variants.md`).
- **New accelerator**: subclass `acceleration/abc.py::BaseAccelerator` (declare `safety`/`stage`), register in `acceleration/registry.py`

---

## Key Design Patterns

### Timestep & Sigma Convention

Timesteps are `[0, 1000]` (scheduler scale); sigmas are `[0, 1]` (flow-matching noise level). Details: `topics/timestep_sigma.md`.

### Adapter Pattern (Models)
Adapters expose Diffusers pipelines or custom components through the `BaseAdapter` interface:
- `preprocess_func()` — prompt/input-condition preprocessing and cache projection
- `pipeline_io_contract` — model-neutral input/output modality and geometry declaration
- `effective_pipeline_io_contract` — checkpoint-realized specialization of the class contract
- `prepare_condition_state()` — one validated input-owned runtime realization reused across
  candidate encoding and model forwards
- `encode_output_state()` — validated on-the-fly offline target encoding through an optional codec
- `inference()` — full denoising loop (Stage 3)
- `forward()` — single-step denoising (Stage 6)

**Per-modality encoders** (`encode_prompt`, `encode_image`, `encode_video`, `encode_audio`) are no-op by default on `BaseAdapter` — override only the modalities your model consumes. `preprocess_func` dispatches to all four and skips any that return `None`, so text/image/video-only adapters need no stub overrides for unused modalities.

Offline condition preparers and codecs declare logical required components without materializing
them. Condition/output encoders share role-neutral transforms where possible, while callers retain
explicit official posterior `sample` versus `argmax` semantics. Candidate-specific output context
cannot overwrite cached or prepared input fields. A separate flow-matching objective reducer lets
multi-modal SFT/DPO specialize loss aggregation without changing online trajectory reductions.
Built-in image, video, and audio helpers are thin modality entry points over the common
`utils/media.py` representation validator. Decoded output batches are also checked centrally
against their declared `MediaFormat.representation`. Geometry is represented by the shared
`MediaGeometry` primitive; subsequent model-specific pixel/latent normalization remains
adapter-owned.

Input contracts may declare semantic media slots and aggregate cross-type cardinality rules. In
strict V2 data, an explicit input-only `slot` reserves its argument; unslotted media fills remaining
slots in declaration order. Outputs reject slots. This keeps algorithm data model-neutral while the
adapter owns bindings such as first/last frame and ordered heterogeneous references.

**Flat hierarchy**: All adapters inherit directly from `BaseAdapter` — never from another adapter (see constraint #12). Shared logic within a model family uses helper functions, code duplication, or mixins — not adapter subclassing.

Details: `topics/adapter_conventions.md`

### Sample Dataclass Hierarchy
Two-layer structure (constraint #14): task-level samples (`T2ISample`, `I2VSample`, `I2AVSample`, ...) live in `samples/samples.py` and inherit from `BaseSample` or condition mixins. Model-specific samples (`LTX2Sample`, `LTX2I2AVSample`, ...) inherit from the matching task-level sample — never from another model-specific sample.

`BaseSample.trajectory` is the opt-in structured path for independently shaped/timed latent
components; legacy trajectory fields remain unchanged and authoritative when it is `None`.
LTX2 T2AV/I2AV rollouts are the first adapters to opt in: they publish an authoritative
`StructuredTrajectory` and leave every legacy trajectory field `None`
(see `topics/adapter_conventions.md` gotcha #12).

### Component Management
`BaseAdapter` delegates component discovery, canonical access, runtime overrides, lazy
materialization, and stage-device lifecycle to `models/runtime/`. Runtime overrides include
prepared/proxied modules and LoRA/checkpoint replacements; all are excluded from manual device
management. Declared lazy specs are separate from materialized module enumeration, so stage-wide
operations and `materialize_components(None)` never materialize tokenizers, schedulers, processors,
or configs implicitly. Explicit names are required to materialize a lazy spec. Role groups retain
non-`None` modular specs but exclude absent classic optional components. The default
`ClassicPipelineRuntime` preserves eager DiffusionPipeline behavior;
`ModularPipelineRuntime` materializes selected lazy component specs; and
`PseudoPipelineRuntime` manages explicit containers and non-enumerated aliases such as Bagel's
`transformer -> bagel.language_model`, as well as direct canonical components such as SenseNova's
`transformer -> SenseNovaDenoiser`. `adapter.pipeline` remains the backend compatibility alias,
while `ModelBundle` and `RoutedComponentProxy` remain the sole distributed preparation runtime.
`loading/` compiles logical component names into physical ownership roots before trainer-stage
loads. `ModelLoadCoordinator` excludes prepared target routes from auxiliary movement while
allowing frozen siblings in the same composite root to become resident. `BackendLoadRuntime`
owns FSDP target-buffer setup, replicated-load scopes, and cached sampled fingerprints. Trainer
methods only request component loading and distributed preparation.
`SchedulerGroup` separately provides immutable component names and ordered scheduler mode/seed
dispatch; its primary scheduler remains available through `adapter.scheduler`.

Component membership resolves through the runtime, never through `hasattr(adapter, name)`:
`has_component` asks whether a name is declared, and `_require_component` fetches a module a
lifecycle loop cannot proceed without. Details: `topics/component_runtime.md`.

### Component Variants
`BaseAdapter` is infrastructure: it supplies mechanisms and holds no algorithm vocabulary. Two
mechanisms cover parameter ownership. Named parameter snapshots (`add_named_parameters` /
`use_named_parameters`) are temporal, one set of weights installed at a time, and cover references,
EMAs and old snapshots. `ComponentVariantRegistry` (`models/variants.py`) is spatial: several
trainable copies live at once, each with its own optimizer group, storage (`lora` or `full`) and
`component_routes`. Variant names are caller-chosen and the base variant is positional, so the
model layer never learns what a "generator" is. `RoutedComponentProxy` resolves a canonical
component name through the active variant, so adapter code is unchanged.

A variant is always a live trainable copy. A frozen reference is the same weights at another point
in time, so it belongs to the temporal mechanism: `use_ref_parameters()` for the pre-finetune
weights, or a named snapshot. Only the trainable copy carries gradients and optimizer state, which
is what forces it into the prepared bundle in the first place.

Roles are the trainer's vocabulary. `RoleOptimizationCoordinator`
(`trainers/role_optimization.py`) is a utility a trainer composes to drive disjoint role updates
through one physical optimizer, and `BaseTrainer._validate_multirole_backend` rejects the
distributed layouts multi-role cannot support. Algorithms may duplicate their own small role
helpers rather than share an abstraction that would push their vocabulary down a layer.
Details: `topics/component_variants.md`.

### Reward Processing
`RewardProcessor` dispatches by model type:
- **Pointwise**: applicable sub-batches of at most `batch_size`
- **Groupwise**: group by sampler-assigned canonical `(source_id, unique_id)` identity (local or distributed path; legacy manually created samples may use the content-fingerprint fallback)
- **Multi-reward**: weighted aggregation
- **Async**: optional non-blocking computation

### Advantage Computation
`AdvantageProcessor` (`advantage/advantage_processor.py`): communication-aware, consumes a
`GroupCoordinator` to select rank-local, subgroup, or global collection. Strategies: `"sum"`
(GRPO) and `"gdpo"`. Runtime-reward trainers delegate to
`self.advantage_processor.compute_advantages()`. Trainers with feedback `none` bypass reward and advantage stages structurally.

### Configuration Hierarchy

Use [Arguments.from_dict](../../src/flow_factory/hparams/args.py) to trace YAML
blocks. `model.model_name_or_path` selects the checkpoint. Training and evaluation
own their resolution and inference step count. The objective owns optional
`train.timestep_range`. The scheduler owns dynamics, solver and replay selection.
`parallelism` defines topology and `component_execution` declares auxiliary placement.
