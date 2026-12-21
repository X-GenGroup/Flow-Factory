---
name: ff-new-model
description: Add a Flow-Factory model adapter with validation depth selected from runtime, modality, trajectory, offline, loading, and backend capabilities.
---

# Model Adapter Integration

Start from the closest adapter by contract, not model-family name alone.

## Context Routing

Read `../../../docs/development/new-model.md`, `../../knowledge/topics/adapter_conventions.md`, and
`../../knowledge/topics/parity_testing.md`. Add component-runtime, structured-trajectory, dataset,
or distributed detail only when the adapter claims those capabilities. Use
[references/integration.md](references/integration.md) for the complete contract checklist.

For TP/SP/CP declarations, token-boundary changes or accelerator composition with model
parallelism, also read [support navigation](../../knowledge/topics/parallelism_support.md).

Run `python3 ../../../scripts/agent_scope.py --base origin/main --intent new-model`.

## Profile Selection

- **R1 fast**: family-local classic eager pipeline, existing modality and sample type, one latent
  component, existing dtype policy, online-only, no new runtime or backend capability.
- **R2 focused**: new preprocessing, checkpoint specialization, or an existing output-codec
  pattern without shared contract changes.
- **R3 strict**: modular/pseudo runtime, structured multimodal trajectory, ordered references,
  pack-sensitive batches, offline geometry specialization, prefix/cache behavior, FSDP capability,
  or adapter-owned checkpoint/offload policy.
- **R4 shared contracts**: change to `BaseAdapter`, component runtime, loading coordinator, shared media/I/O
  contract, trajectory bridge, or distributed preparation infrastructure.

## Required Boundaries

**Four-axis orthogonality (`constraints.md #11a`)**: A new or extended model adapter MUST compose
orthogonally across **all registered algorithms** (coupled, decoupled, distillation, differentiable
feedback, offline), **both `lora` and `full`**, **all standard backends (`DDP`, `FSDP2`,
`DeepSpeed ZeRO-1/2`)**, and **shared `TP`/`SP`/`CP` parallelism** by implementing the shared
trajectory/bridge, forward-override, output-codec, differentiable-decode, and parallelism hooks
(`tensor_parallel_plan`, `sequence_parallel_plan`, `context_parallel_capability`,
`validate_context_parallel_module`, `compose_context_parallel_sequence_boundaries`,
`supports_sharded_target_materialization`). Any genuine exception MUST fail fast pre-load with an
actionable reason, be documented, and be verified in `tests/hparams/test_execution_contracts.py`.

Implement the four abstract methods, preserve train-inference parity, normalize velocity to
canonical noise-ward (`v = noise - clean`) at the transformer boundary (reparameterize any
non-standard checkpoint convention inside the adapter — never leak sign flags into trainers or
schedulers), declare component ownership, register the adapter, and add only the examples and docs
for modes actually supported. Offline
support requires a lossless `PipelineIOContract`, declaration-only output codec and condition
preparer, geometry validation, and complete forward overrides. Unsupported offline modes must fail
before weights load.

R1 uses focused import/registry, fake-pipeline, and adapter-specific tests. R3 adds real parity,
legacy/structured claims, model-only checkpoint, exact resume when state changes, and affected
backends. R3/R4 use selected evidence under constraint #30. Never claim GPU or quality evidence that was not executed. Run `/ff-review` before commit.
