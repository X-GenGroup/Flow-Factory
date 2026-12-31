# Training architecture

Use this map to find the owner of a change. For configuration examples, start with
[choosing a workflow](../../guidance/overview.md).

```mermaid
flowchart TD
    CLI["ff-train + YAML"] --> Args["Arguments and registries"]
    Args --> Load["load_trainer and ModelPreparation"]
    Load --> Loop["BaseTrainer.start"]
    Loop --> Gen["Generation driver"]
    Loop --> Data["Dataset driver"]
    Gen --> Rollout["Adapter sampling"]
    Rollout --> Score["Runtime scores and advantages"]
    Score --> Update["optimize"]
    Rollout -->|Differentiable reward or no feedback| Update
    Data --> Batch["optimize_batch"]
    Update --> Bundle["Prepared ModelBundle"]
    Batch --> Bundle
    Bundle --> Step["Optimizer and progress"]
    Step --> Boundary["Checkpoint and evaluation boundaries"]
```

## Execution contracts

[Arguments](../../src/flow_factory/hparams/args.py) resolves the training argument
class from `train.trainer_type`. [load_trainer](../../src/flow_factory/trainers/loader.py)
checks the trainer's declaration against those arguments before loading weights.
The [execution contract](../../src/flow_factory/contracts/execution.py) separates
acquisition from feedback. [Drivers](../../src/flow_factory/trainers/execution.py)
own cycle boundaries. [BaseTrainer](../../src/flow_factory/trainers/abc.py) owns
initialization, the outer loop and shared update helpers.

Use the [workflow table](../../guidance/training/workflow.md#overview) to choose a
composition. For example, ReFL consumes a differentiable score inside `optimize`.
SwD distills from demonstrations in `optimize_batch`. A distillation objective
alone tells you neither the data source nor the update cadence.

## Adapters and trajectories

An [adapter](../../src/flow_factory/models/abc.py) maps declared pipeline inputs,
conditioning, output codecs and component calls to the native model. It may wrap a
Diffusers pipeline or expose a custom runtime. During offline training, prepare
conditioning once and bind the target or both preference candidates to that state.
Keep target encoding out of the preprocessing cache.

Use [the trajectory bridge](../../src/flow_factory/models/trajectory_bridge/) for
terminal state, replay and noise. A single-component sample may use legacy fields.
When a structured trajectory exists it owns the states, transition statistics and
component order. Keep conditioning coordinates fixed using active masks. Normalize
predicted velocity to `noise - clean` at the adapter boundary. Use
`project_velocity_to_clean_state` for a clean estimate.

## Sampling and replay

For transition i the replay inputs are the retained state at i, the next state at
i+1 and the required transition metadata. Ask the adapter for replay positions
and `get_replay_step`. Component schedules can share positions while using
different numerical times.

The [scheduler](../../src/flow_factory/scheduler/abc.py) resolves exploration,
the eligible replay positions and the optional subset. GRPO needs a stochastic
transition and its old log probability. NFT can reuse the endpoint and draw fresh
noise. Keep the same generation-affecting inputs, precision, pack boundaries and
solver semantics when reconstructing a prediction. See [sampling](../../guidance/training/sampling.md)
and [scheduler capabilities](../../src/flow_factory/contracts/scheduler.py).

## Rewards and feedback

Runtime scoring uses the planned group identity `(source_id, unique_id)`. The
[reward processor](../../src/flow_factory/rewards/reward_processor.py) owns scoring
and applicability. The [advantage processor](../../src/flow_factory/advantage/advantage_processor.py)
reduces the applicable scores. Reward request size, complete group size and
optimizer accumulation windows are separate quantities.

[Async workers](../../guidance/training/workflow/async_reward.md) can score while
sampling continues. [Tile scheduling](../../guidance/training/workflow/reward_optimization_overlap.md)
starts optimization after rollout, as eligible complete tiles become ready across
ranks. The trainer declares valid layouts and accumulation scope. A differentiable
objective instead needs [input gradients](../../guidance/training/rewards.md#input-gradient-capabilities)
through its frozen decoder and scorer.

## Parameter ownership and preparation

Use [live variants](../../src/flow_factory/models/variants.py) for roles with
trainable parameters. LoRA variants can share base weights. Full variants have
distinct module routes. A snapshot stores values for a temporary reference,
teacher or EMA query. Restore live weights after the query and respect the
[parameter write boundary](../development/parameter-state.md).

[Preparation](../development/model-preparation.md) places live variants and
trainer-owned heads in one prepared root. For example, SwD's optional discriminator
belongs to the fake role. A frozen scorer has its own
[placement policy](../../guidance/configuration/loading-and-resume.md#auxiliary-component-execution).
The trainer determines when roles update.

## Distributed execution

Data replicas own distinct records. TP partitions model computation, SP reuses TP
peers for selected token activations, and CP partitions one sample's context.
Count samples over logical DP. Check [topology](../reference/parallelism/topology.md)
before deriving accumulation or collective scopes.

Accelerate manages backend preparation. Flow-Factory applies model-specific
[parallel plans](../development/model-parallelism.md) and validates the layout.
For a complete prediction reconstructed on CP peers, pass the objective loss to
`_backward_full_output_loss` once. Keep parameter-only regularizers outside that
correction. Check [admission and evidence](../reference/parallelism/README.md)
for the chosen model, objective and backend.

## Checkpoints and resume

The generation driver counts completed rollouts. The finite driver advances
`data_epoch` after loader exhaustion. `optimizer_step` tracks updates separately.
Periodic saves and evaluation run before generation or after a completed finite
epoch. Drain pending feedback before a checkpoint.

[Runtime identity](../../src/flow_factory/trainers/common/runtime_identity.py)
includes resolved execution, placement and replayed evaluation settings.
Use [exact state restore](../../guidance/configuration/loading-and-resume.md#choosing-a-resume-mode)
for compatible continuations. For changed topology or incompatible objectives,
start a new run from compatible model weights. A student inference export may
omit trainable heads needed to continue the original training program.
