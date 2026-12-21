# Train-Inference Consistency

**Read when**: Touching `trainers/*.optimize()`, `adapter.forward()`, `adapter.inference()`, or `scheduler.step()`.

---

## The Atomic Unit: `adapter.forward()`

`forward()` is the single function that must produce identical output given identical input across rollout and training. During rollout, `inference()` calls `forward()` per denoising step; during training, `optimize()` replays each step by calling `forward()` with the same arguments.

Train-inference consistency means: **same `forward()` inputs -> same `forward()` outputs**.

ALL arguments that affect `forward()` output must be preserved between rollout and training:

- **Latent state**: `latents`, `next_latents`, `t`, `t_next` (stored in trajectory)
- **Model conditioning**: `prompt_embeds`, `connector_prompt_embeds`, `guidance_scale`, `stg_scale`, etc. (stored on Sample dataclass, replayed from there)
- **Scheduler config**: `noise_level`, `dynamics_type` (must not change between phases)
- **Precision**: `cast_latents()` applied identically in both paths (-> `dtype_precision.md`)

## The Invariant

Before any gradient update: `ratio = exp(new_log_prob - old_log_prob) == 1.0` (up to float precision).

```
Rollout:  inference() -> forward(args) -> scheduler.step(next_latents=None)    -> sample & store
Training: optimize()  -> forward(same args) -> scheduler.step(next_latents=STORED) -> recompute log_prob
```

If rollout and training `forward()` diverge, `ratio` deviates from 1.0 at epoch start and the policy gradient is wrong.

## What Breaks It

1. **Different forward arguments**: `guidance_scale`, `noise_level`, or prompt embeddings differ between rollout and training.
2. **Different `noise_level`**: rollout uses one value, training uses another.
3. **Inconsistent `cast_latents()`**: rollout stores bf16 latents, training reloads as float32.
4. **Model weight change**: EMA swap without restore between `inference()` and first `forward()` call.
5. **Scheduler state mismatch**: `step_index` not matching (e.g., dual-scheduler models).
6. **`num_inference_steps` changed**: invalidates sigma schedule, all trajectory timesteps are wrong.
7. **Batch/pack composition mismatch (pack-dependent adapters)**: For adapters whose batched `forward()` is *pack-composition-dependent* (e.g. Bagel NaViT sequence packing, where a sample's linear-projection matmuls run over the concatenated `sum_seqlen` of the whole pack), bf16 rounding depends on *which* samples share the pack. If a training micro-batch packs a different sample set than the corresponding rollout pack, the on-policy `forward()` is no longer bit-identical -> `ratio != 1` (~1e-4) even though every stored argument matches. Per-sample (B=1) adapters are immune. The trigger is an optimize-time shuffle that reorders individual samples before chunking into micro-batches; adapters declare the dependence with `requires_preserved_replay_batch_composition`, and the optimize loop then shuffles whole rollout packs (see below).
8. **Stochastic conditioning encoder recomputed per forward**: When `forward()` *rebuilds* its conditioning from raw inputs each call (rather than replaying a stored embedding) and that encoder is non-deterministic, rollout and training diverge. Bagel I2I is the canonical case: the condition-image VAE (`DiagonalGaussian`, default `sample=True` -> `mean + std*randn`) is encoded **once** at rollout but **re-encoded every training `forward()`** (`_forward_rebuild` -> `_build_gen_context`), so each draws different noise -> different KV context -> on-policy `ratio != 1` (~2e-4). T2I is immune (text-only context, deterministic). Fix: make the condition encode deterministic (`vae.reg.sample = False`, posterior mean) or cache the rollout encoding and replay it. (Only affects `vae.encode` of conditions; generation uses init noise and `vae.decode` is unaffected.) **Bagel applies this fix**: `pipeline.vae.reg.sample = False` in `BagelAdapter.load_pipeline()`.
9. **Preference arms replayed with the wrong batch**: DPO shares forward-process noise across chosen/rejected states, but each arm still owns its conditioning batch. Both policy and reference forwards for the rejected state must receive `rejected_batch`; pairing it with `chosen_batch` evaluates the rejected trajectory under another conditioning context.
10. **Condition realization redrawn per candidate**: Geometry-bound VAE conditions and stochastic
    condition prefixes belong to the input, not to a demonstration/preference candidate. Offline
    training must call `prepare_condition_state()` once per batch and reuse the resulting tensor
    leaves for every target arm and policy/reference forward. MiniMax H3 FL2VA/Ref2VA is the
    stochastic reference: its official condition augmentation must be drawn once before target
    noise. Wan I2V and LTX2 I2AV use deterministic posterior mode but follow the same ownership
    boundary so mask/layout binding cannot drift between candidates.
11. **Non-canonical velocity or hand-rolled `x0` projection**: All Flow-Factory adapters MUST normalize velocity at their transformer boundary to canonical noise-ward `v = noise - clean` (e.g. MiniMax H3 negates its raw data-ward output in `run_h3_joint_transformer()`). Trainers must still compute `x0` through `adapter.project_velocity_to_clean_state()` rather than spelling `xt - sigma * velocity` inline so compute dtype, component order, and `active_masks` stay authoritative.
12. **Different forward graph for the same inputs**: A prefix KV cache (prefill + cached decode) and a joint forward are mathematically equal but not bf16-equal. On Qwen-Image 2.1 they differ by 0.9–2.5% relative L2 in velocity (about 6e-6 in fp32), far outside `clip_range` and exact replay tolerances; grad mode alone does not change the result. Rollout and replay must build the same graph, so Qwen-Image 2.1 records `use_kv_cache` on the rollout sample and replay reads it back as a batch key.
13. **Execution path chosen from the batch's contents**: An adapter that runs a uniform batch batched and a mixed batch one sample at a time computes the same sample with different GEMM shapes whenever its rollout pack and its training micro-batch differ in that respect, and bf16 rounding then differs. FLUX.3 did this with its 80-token prompt windows: group-contiguous rollout packs repeat one prompt and ran batched, while shuffled micro-batches mix window counts and ran per sample, so about half the replays differed by up to 7e-6 in log-prob. Prompts long enough to span two windows trigger it, including some short captions once the chat template is added. FLUX.3 therefore declares `requires_preserved_replay_batch_composition`, so replay keeps its rollout packs (item 7).
14. **Inference generator reused for SDE noise**: The `generator` passed to `inference()` /
    rollout / `sample()` seeds only `x_T`. Forwarding it into `scheduler.step` makes every
    transition noise a continuation of that same stream, so a group that shares `x_T` also
    shares the whole trajectory. SDE steps do not receive that generator. Each transition
    gets a fresh per-sample generator on `scheduler.step`, keyed by
    `(seed, step, source_id, sampling_sample_id)` (constraint #12b). Rollout builds the `x_T` generator
    from the sampling identity rather than the process RNG: group id when `init_same_noise`
    is set, plus `sampling_sample_id` when it is not.

## Pack-composition-dependent adapters: `shuffle_samples`

`samples` reaches `optimize()` in rollout-pack order (`generate_samples` appends each `inference` pack in order; `compute_advantages(store_to_samples=True)` attaches advantages in place without reordering), so `samples[i*B:(i+1)*B]` is exactly rollout pack `i`. `train.shuffle_samples` keeps that pack structure whenever the adapter needs it:

- `true` (default) with a batch-invariant adapter: every inner epoch permutes individual samples.
- `true` with an adapter that declares `requires_preserved_replay_batch_composition` (Bagel, FLUX.3): every inner epoch permutes whole rollout packs and keeps each pack's samples and order, so each training micro-batch replays exactly one rollout pack -> deterministic bf16 -> on-policy `ratio == 1`. For these adapters `generate_samples` always records the rollout packs in an `AcquisitionManifest`, and the ordering fails fast if a pack does not match `per_device_batch_size` or the samples changed after rollout (for example a custom `generate_samples()` that does not record boundaries).
- `false`: the rollout order is kept for every adapter.
- Rollout and optimize chunk by the same `training_args.per_device_batch_size` (the train DataLoader in `data_utils/loader.py` and `optimize()`), so a replayed pack has its rollout size unless a separate sampling batch size is introduced.
- Shuffling packs instead of samples costs little decorrelation: the rollout order is already sampler-randomized, and with one optimizer step per epoch the accumulated gradient covers the same samples in any order.
- Wired via `BaseTrainer._order_samples_for_optimize(samples, inner_epoch)` (used by grpo/dppo/nft/awm/opd; dpo shuffles chosen/rejected pairs separately because it compares policy and reference on the same micro-batch rather than against rollout log-probs). Reward/optimization overlap keeps requiring `shuffle_samples: false` and validates the same packs against its reward tiles.

## Where in Code

- Rollout: `adapter.inference()` -> `forward()` -> `scheduler.step()` -> `sample.log_probs[i]`
- Training: `Trainer.optimize()` -> `adapter.forward()` -> `output.log_prob`
- Ratio: `trainers/rl/grpo.py` (`GRPOTrainer.optimize`): `ratio = torch.exp(output.log_prob - old_log_prob)`
- PPO clip: `max(-adv * ratio, -adv * clamp(ratio, 1-eps, 1+eps))`
- Dtype round-trip guard: `scheduler/*.py` — `next_latents = next_latents.to(_input_dtype).float()` ensures stored trajectory matches training replay (grep the expression in `scheduler/flow_match_euler_discrete.py` and `scheduler/unipc_multistep.py`; it appears once per dynamics branch)
- `cast_latents()`: `BaseAdapter.cast_latents()` (`models/abc.py`) — applied identically in `inference()` before/after each `forward()` call

## Fix Records

### Stabilize exact on-policy log-prob reductions
- **Date**: 2026-09-21
- **Symptom**: Qwen-Image 2.1 rollout and replay produced bit-identical velocities, next latents, and elementwise transition statistics, but `ratio_mean` could still differ from `1` by one ULP.
- **Root Cause**: CUDA FP32 parallel reduction can choose a different summation tree for otherwise identical tensors at different memory addresses.
- **Fix**: The shared SDE scheduler helper now accumulates per-sample transition log-prob means in FP64 and casts the result back to the input dtype; both FlowMatch and UniPC use it, and the regression test checks exact values and preserved gradients.
- **Lesson**: Exact coupled-policy parity must include the final scheduler reduction, not only transformer and trajectory tensors; use a stable accumulator for scalar statistics that become PPO old/new log-probs.
- **Related Constraint**: Constraint #7

### Release no-grad Qwen-Image 2.1 prefix caches
- **Date**: 2026-09-30
- **Symptom**: Qwen-Image 2.1 TDM grew allocated memory by about 1 GiB per boundary (more for long prompts) under both FSDP2 and ZeRO-2 until OOM; `gc.collect()` freed nothing and no Python cache object stayed alive.
- **Root Cause**: `forward()` re-enabled grad around the whole prediction for kernel parity, so the prefix prefill judged no-grad callers (TDM generator replay, fake score queries) differentiable and kept its checkpointed graph; checkpointing saves `layer_cache` with the block inputs, forming a cycle through autograd nodes that only a backward pass breaks.
- **Fix**: `forward()` keeps the caller's grad mode; `_predict_velocity_one` and `_prefill_kv_cache_one` already scope grad-enabled kernels to each transformer call, so no-grad callers detach the prefix exactly like rollout. Rollout samples record `use_kv_cache`, which replay reads back, so `train.use_kv_cache: false` switches both sides to the joint forward.
- **Lesson**: Never flip the grad mode above code that decides from it whether a graph may outlive the call. A graph built under forced grad without a later backward is a leak whenever activation checkpointing saves non-tensor inputs that point back into it.
- **Related Constraint**: N/A

### Replay FLUX.3 rollout packs whole
- **Date**: 2026-10-18
- **Symptom**: FLUX.3 GRPO with `per_device_batch_size: 8` logged on-policy ratios that rounded to 1.0000 but were not exactly 1 (`ratio_std` up to 1e-4), while Qwen-Image 2.1 under the same trainer stayed exactly 1. An exact-replay probe found 421 of 768 replayed log-probs off by up to 7e-6 with GenEval prompts rewritten by the FLUX.3 upsampler, and 140 of 768 with PickScore captions.
- **Root Cause**: `inference()` and `forward()` each chose batched execution for a batch whose prompts shared one 80-token window count and per-sample execution otherwise. Rollout packs of one repeated prompt ran at batch size 8; after the optimize-loop shuffle the same samples replayed at batch size 1, or the other way round. Keeping the rollout packs (`shuffle_samples: false`) made every replay exact, which isolated the pack composition.
- **Fix**: FLUX.3 declares `requires_preserved_replay_batch_composition`, and `shuffle_samples` now shuffles a pack-dependent adapter's recorded rollout packs as whole units instead of individual samples, so every micro-batch replays one rollout pack in rollout order. FLUX.3 keeps batched execution for uniform-window packs. Running every sample alone was also exact but cost about 13% rollout and 15% optimization time at `per_device_batch_size: 8`.
- **Lesson**: A GPU parity gate must include `per_device_batch_size > 1`, prompts of mixed lengths, and the default shuffle, and compare log-probs exactly rather than through the rounded ratio metric. Gates inherited from a `per_device_batch_size: 1` example never ran the batched path.
- **Related Constraint**: Constraint #7

## Cross-refs

- UP: [`constraints.md` #7](../constraints.md#7-coupled-vs-decoupled-paradigm), [Architecture Execution Pipelines](../architecture.md#execution-pipelines)
- PEER: [Dtype and Precision](dtype_precision.md), [Adapter Conventions](adapter_conventions.md)
