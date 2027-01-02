# Expert parallelism with MAGI-2

The experimental `magi2` adapter trains the [SandAI MAGI-2](https://github.com/SandAI-org/MAGI-2)
base denoiser on a text prompt and a joint video/audio target. Start with
[LoRA SFT](../../examples/sft/lora/magi2/default.yaml). The other entry points are
[offline DPO](../../examples/offline_dpo/lora/magi2/default.yaml) and
[GRPO](../../examples/grpo/lora/magi2/default.yaml).
The [combined SFT configuration](../../examples/sft/lora/magi2/tp_sp_cp_ep.yaml)
enables FSDP2, TP, SP, CP and EP together. The LoRA examples start with two eight-GPU nodes.
The [full SFT example](../../examples/sft/full/magi2/default.yaml) uses eight nodes and
a [sharded FSDP2 checkpoint policy](../../config/accelerate_configs/fsdp2_sharded.yaml).
Size the job for the actual sequence lengths, reward model and hardware.

## Choose a layout

| Setting | Ownership and training scope |
|---|---|
| `ep_size: 1`, `ep_backend: torch` | All experts participate locally. FSDP2 can load them directly into their prepared shards with `target_materialization: sharded`. This still requires all-gathering each layer. |
| `ep_size: P` with P > 1 | Each rank holds 1/P of every head. LoRA updates the projections and keeps the routed matrices frozen. Full training updates the experts, router and dense weights under the conditions below. |
| `ep_backend: torch` | PyTorch collectives use the process group's backend. Use Gloo for CPU controls or NCCL on CUDA. |
| `ep_backend: deep_ep` | Optional [DeepEP](https://github.com/deepseek-ai/DeepEP) normal-mode `Buffer` transport for node-local groups. Requires CUDA, NCCL and BF16 activations. |
| `ep_backend: deep_ep_internode` | Native DeepEP normal mode over RDMA. Requires a compatible NVSHMEM installation and complete eight-GPU nodes in contiguous, node-major order. |
| `ep_backend: deep_ep_hybrid` | NCCL between nodes, then DeepEP normal mode within each node. Use two or more whole nodes per group with contiguous, node-major ranks. |

`P` must divide both the world size and 256. Groups contain consecutive ranks. Under DDP with 16
processes and P = 8, ranks 0–7 form one expert group, ranks 8–15 form another, and the
global microbatch at batch size one contains **16 different samples**. The EP group reuses
the data ranks. Accelerate's mesh, seed assignment, sampler and optimizer accumulation
continue to count all 16 data replicas. Keep the number and order of model calls equal
on group peers, including replays and checkpoint recomputation. Sequence lengths may differ.
Start with reward overlap disabled.

For FSDP2 the world size is `dp_replicate_size × dp_shard_size × cp_size × tp_size`.
EP partitions the expert bank across these **physical** ranks. SP reuses TP peers.
For example, DP4 × CP2 × TP2 with SP and EP16 uses 16 GPUs, four independent
samples per microbatch and 16 experts per head on each GPU.

- TP shards the inputs of the QKV, attention output, split and merge projections.
  SP reduce-scatters the split projection. Routing consumes local token rows and
  the merge projection receives the gathered rows. Padding is removed at the boundary.
- CP splits the packed video/audio/text sequence. Ulysses exchanges sequence rows
  for heads and removes padding before attention. The attention sink, grouped
  query layout and rotary positions follow those heads. The native base has eight KV
  heads, so CP must divide eight. Use the native attention backend.
- For P > 1 use `target_materialization: replicated`. The MAGI-2 loader slices the routed
  matrices at read time. Dense projections use the framework's normal preparation.
  LoRA supports DDP, FSDP2, FSDP1 and DeepSpeed ZeRO stages 1 and 2. FSDP1 requires
  `fsdp_use_orig_params: true` and `fsdp_cpu_ram_efficient_loading: false`. It
  synchronizes replicated tensors before wrapping to preserve rank-local buffers.
  ZeRO-3 partitions model parameters during loading and is unsupported with EP.
  Use FSDP2 for TP, CP or training-state checkpoints with trainable experts.

### Weight budget

The released base has 482,259,313,024 parameters. The 36 MoE layers account for 864 GiB
of routed weights. Under DDP the original BF16/FP32 checkpoint requires approximately
`34.8065 + 864 / P` GiB per process, including buffers.

| P | Experts per head on a rank | DiT weights per rank |
|---:|---:|---:|
| 1 | 256 | 898.81 GiB |
| 8 | 32 | 142.81 GiB |
| 16 | 16 | 88.81 GiB |
| 32 | 8 | 61.81 GiB |
| 64 | 4 | 48.31 GiB |

Budget separately for activations, Qwen, VAEs, adapters, optimizer, reward models,
communication buffers and temporary initialization copies. Eight 80 GiB GPUs cannot
hold an EP8 DDP job. Larger groups may cross node boundaries and need the
matching transport, network and launcher configuration. FSDP2 changes dense weight
residency and its FP32 master storage can increase the initialization peak.

## How routing works

The upstream inference implementation uses one shared context and assigns whole MoE
heads to peers. Training here keeps attention within each sample's CP group. Every MoE head has
its own 256 experts, with 512 input features per head. On each source rank the router
selects eight experts using the biased sigmoid score. It normalizes the **unbiased**
selected scores and multiplies by 5.16. Every assignment contributes. There is no
capacity truncation, token dropping or added load-balancing loss. Shared and
modality-specific MLPs stay on the source.

1. For global expert `e`, the owner is `e // (256 / P)` and its local ID is
   `e % (256 / P)`. Each owner maps exactly that contiguous interval in every head
   from the native flattened `[head, expert]` bank. The loader validates all tensor
   names, shapes and dtypes on meta before assigning any values.
2. The PyTorch path sorts assignments by destination, exchanges uneven counts, IDs
   and activations, evaluates local experts, and reverses the exchange. The source
   applies the routing weights in FP32 and sums by original token. Autograd reverses
   the all-to-all operations, including empty receive sets.
3. Node-local DeepEP sends one token per destination. The destination skips masked `-1` slots,
   multiplies by the local router probabilities, then returns BF16 partial sums.
   Dispatch backward uses combine for activation and probability gradients. Combine
   backward redispatches through the saved handle. Partial-sum rounding can differ
   from the PyTorch path. Each group uses one synchronous workspace per model.
4. The native inter-node mode sends one BF16 row per assignment through
   DeepEP dispatch and combine. The source applies the original probabilities in
   FP32 in slot order. This uses more traffic than a single row per destination
   when a token selects several experts on that rank. It avoids variable BF16
   reduction order during trajectory replay and preference reference scoring.
5. For the hybrid transport, each source sends assignments to the same local rank
   on each destination node through NCCL. DeepEP routes node-relative IDs with
   unit coefficients. The original source restores the top-k order and weights in
   FP32. Empty receivers still participate in the two backward exchanges. This
   transport transfers one activation per assignment across nodes. Measure the
   traffic for your routing distribution.
6. Token gradients are summed through the inverse permutation. DDP averages the
   replicated trainable gradients once. Under LoRA each rank's expert buffers move
   with the model and stay outside replica broadcasts, master casts, optimizer and
   LoRA files. Training-state identity records the enabled EP size and transport.
   Keep the original native base available when reloading a LoRA checkpoint.

## Train the full transformer

For `finetune_type: full` with EP, set `target_modules: all` and
`trainable_parameters_dtype: fp32`. Use one world-wide EP group and no
data-parallel replication. Every rank reads its own expert interval.
Smaller groups would replicate expert masters without synchronizing their
gradients. Keep `fsdp_cpu_ram_efficient_loading: false` for both FSDP versions.

| Backend | Expert gradient and optimizer ownership |
| --- | --- |
| FSDP2 | Each head uses a DTensor sharded by expert ID over the prepared mesh. FSDP2 skips a second sharding pass. The optimizer, global gradient clipping and training-state code see global parameters. |
| DDP | The replica reducer skips local expert parameters. Clipping sums expert squared norms over all ranks and counts replicated dense gradients once. |
| FSDP1 | Use `FULL_SHARD` or `SHARD_GRAD_OP` with original parameters and no additional ignored modules. The wrapper shards the dense parameters. Clipping sums local squared norms for dense shards and experts. |
| ZeRO-1 and ZeRO-2 | DeepSpeed manages one local bank of pre-routed experts per rank. Its optimizer uses separate dense and expert groups. Use gradient averaging and reduce-scatter with contiguous gradients. |

BF16 grouped matrix products use the local interval only. With SP each TP
peer sends distinct rows, so the local expert gradient is scaled by
TP / world size. Without SP the factor is 1 / world size. These factors
account for the trainer's CP loss scaling and average over logical data
replicas. ZeRO applies the average in its own reduction.

With gradient checkpointing enabled, each trainable routed head recomputes
its local GEMMs and SwiGLU separately during backward. This limits the lifetime
of FP32 intermediates without duplicating the dispatch inside that checkpoint.
Budget for the FP32 masters, gradients, AdamW moments and communication.
For variable token counts, consider `PYTORCH_ALLOC_CONF=expandable_segments:True`
on supported CUDA builds to reduce allocator fragmentation.
Set `foreach: false` on each AdamW entry to avoid tensor-list temporaries.
Unspecified entries retain PyTorch's default. For full training with FSDP2, setting
`offload_state: true` on **every** AdamW entry moves both FP32 moments to host
memory between updates and selects single-tensor updates. This saves idle device
memory at the cost of synchronous transfers. Reserve eight host bytes for every
local FP32 parameter element with an initialized gradient history, in addition to
any host snapshots and checkpoint buffers. The first update initializes the
moments. Always measure at least one later backward pass and optimizer step.
A second trainable variant,
reference snapshots or EMA may need substantially more memory and storage.

For full training with checkpoints, use FSDP2. Set
`save_model_only: false` with `fsdp_state_dict_type: SHARDED_STATE_DICT`
and a shared checkpoint directory. Restore the same topology and transport
with `resume_type: state`. A model-only export would write the per-head
training layout instead of the original flattened checkpoint. It is rejected.
Keep the native base available on every worker. For DDP, FSDP1 and ZeRO
with trainable experts, set `save_freq: 0` and start from the native
checkpoint. Those layouts reject training-state save and resume because
their expert parameters have rank-local names and shapes.

## Prepare the components and data

Use the Flow-Factory environment and the official MAGI-2 Python source on `PYTHONPATH`.
The integration targets SandAI revision [7d76568](https://github.com/SandAI-org/MAGI-2/tree/7d76568).
The native text encoder checks `transformers==5.17.0`. Its audio VAE imports
`flash-attn`. Keep Flow-Factory's Torch and Diffusers requirements. Install a FlashAttention
build compatible with the local Torch/CUDA combination. Use trusted weights from the
[base release](https://huggingface.co/sand-ai/MAGI-2) and
[TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) under their respective terms.

Set `model.model_name_or_path` to the local component root. The examples expect this layout.

```text
checkpoints/MAGI-2/
  base/config.json
  base/model.safetensors.index.json
  base/model-*.safetensors
  base/audio_latent_stats.safetensors
  text_encoder/
  vae/Wan2.2_VAE.pth
  turbo_vae/
  ear_vae/pretrained_weight/ear_vae_44k.pyt
```

Use `target_components: [transformer]` and `target_modules: default` for LoRA. The
default projections are `linear_qkv`, `linear_proj`, `split_linear` and `merge_linear`.
Leave `component_load_dtypes` and `frozen_parameters_dtype` unset to preserve FP32
normalization, gating and routing. Use `trainable_parameters_dtype: fp32` for master
weights. The native transformer exposes video, audio and text block features.

The SFT example keeps every prompt with `condition_dropout: 0.0`.
Keep training and evaluation batches at one per process. Use `guidance_scale: 1.0`
and omit negative prompts. Only text conditioning is implemented. First-frame
conditioning and ordered references need their own conditioning and loss masks.
Use spatial dimensions divisible by 16. At 25 FPS use `4*k + 2` saved frames.
The encoder consumes the first `4*k + 1` frames and the decoder repeats its last
frame. At 12.5 FPS use `4*k + 1` frames without a repeated tail. Stereo audio is
resampled to 44.1 kHz, trimmed to the video duration and padded to a 1024-sample
boundary. Supply enough source audio to cover the clip. Decoding returns complete
audio hops. Offline supervision uses the deterministic VAE means.

Place [V2 records](../training/datasets.md#offline-v2-records) in `train.jsonl`.
Each demonstration or preference arm must supply video followed by audio. The media
must match the configured frame rate, frame count and resolution at the codec boundary.

```jsonl
{"schema_version":2,"input":{"prompt":"Rain falling on a tin roof.","media":[]},"supervision":{"type":"demonstration","target":{"media":[{"type":"video","path":"rain.mp4","fps":25.0},{"type":"audio","path":"rain.wav","sample_rate":44100}]}}}
```

For GRPO use a prompt dataset. The example scores audio/text alignment only.
The two schedules use shifts 7 and 3 on one uniform clock. For video noise level
`v` the audio level is `3*v/(7-4*v)`. Sampling and replay use the same exact
component boundaries and the joint log probability weights components by their
latent element counts. Use FP32 latent storage when comparing to native Euler.

```bash
export PYTHONPATH="/path/to/MAGI-2:$PWD:$PWD/src:$PYTHONPATH"
# Supply the launcher settings for each node as described in the distributed setup.
ff-train examples/sft/lora/magi2/default.yaml
```

## Verify a deployment

```bash
export MAGI2_CKPT_ROOT="$PWD/checkpoints/MAGI-2"
python -m pytest -q tests/models/magi2 tests/distributed/test_expert_parallel.py
torchrun --standalone --nproc-per-node=2 tests/gpu/test_magi2_ep_cuda.py
torchrun --standalone --nproc-per-node=2 tests/gpu/test_magi2_ep_cuda.py --deep-ep
```

The CPU tests use a small trainable checkpoint with fixture media components. Setting
`MAGI2_CKPT_ROOT` also checks the released safetensor headers. On a host with sufficient
RAM and fast local checkpoint storage, `MAGI2_RUN_LARGE_EP=1` enables a separate
two-process comparison using all 40 released blocks and synthetic latent inputs.
Set `MAGI2_RUN_CPU_STEP=1` to include the real text encoder, VAEs and a full LoRA
update on a synthetic 16 × 16 clip. The CPU test substitutes PyTorch SDPA for the
ear VAE FlashAttention call. Run these opt-in checks only on a large host. The
single-process smoke run can touch hundreds of GiB of file-backed pages.

The CUDA check exercises grouped GEMM, uneven routing, empty destinations, activation,
expert and router gradients. Use a DeepEP build exposing `Buffer.get_dispatch_layout`,
`dispatch`, `combine` and normal-mode buffer sizing. Low-latency inference mode and
the newer elastic-only API have no training path here. Before scaling up, compare
an optimizer update and a fresh-process resume at the same topology, check all ranks
for correct expert ownership, then record tokens/s, dispatch and combine time,
per-rank token imbalance, and peak allocated memory for both transports.

### Exercise the trainer

Run these commands from the repository root with the checkout and `src` on
`PYTHONPATH`. Use a fresh output directory per run. The default test uses small
MAGI-2 blocks and fixture codecs. It loads the registered trainer, generates local
inputs, checks checkpoint slices on every rank after preparation and checks finite
nonzero gradient norms and parameter updates. For distillation it checks both
generator and fake adapters. The GRPO test checks initial replay ratios and the
DPO test compares the initial policy and reference errors.

```bash
for algo in sft offline_dpo grpo nft refl dmd2 tdm; do
  torchrun --standalone --nproc-per-node=8 tests/gpu/test_magi2_training.py \
    "$algo" --layout combo --transport torch --output "runs/$algo" || exit 1
done
torchrun --standalone --nproc-per-node=8 tests/gpu/test_magi2_training.py \
  sft --transport deep_ep --epochs 2 --save-state --output runs/baseline
torchrun --standalone --nproc-per-node=8 tests/gpu/test_magi2_training.py \
  sft --transport deep_ep --epochs 2 --save-state --output runs/restarted \
  --resume runs/baseline/runs/magi2/checkpoints/checkpoint-1 --compare runs/baseline
```

The last command compares every final local LoRA tensor exactly in a fresh process.
For a native checkpoint smoke test, set `MAGI2_CKPT_ROOT` on every host and run the
following command on each of two nodes. Use a shared filesystem for multi-node
checkpointing. The `--node-local` option below builds input files and caches per node.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tests/gpu/test_magi2_training.py sft --layout combo --transport torch \
  --native --node-local --output runs/native-sft
```

The native smoke test uses the released weights and codecs with six frames at
16 × 16 and rank-two LoRA. GRPO and NFT use a deterministic varying test reward.
ReFL differentiates through a test media reward. Test full-resolution data and
your production reward service separately.

### Verify cross-node transports

Use an RDMA-capable build of DeepEP exposing the normal-mode `Buffer` API.
Match its PyTorch, CUDA and NVSHMEM binaries on all ranks. Confirm RDMA
interfaces, GPU affinity and distinct host identities with your cluster operator.
Run `tests/gpu/test_magi2_ep_cuda.py --internode` under the same multi-node
launcher before training. It checks exact slot-order replay, unbalanced routing,
empty receivers and the input, router and expert derivatives. For the hybrid
backend, use `--hybrid` instead. Neither mode auto-selects the other. Node width
is part of the resume identity for these transports.

### Profile real training

The following example uses eight nodes with eight GPUs each. Supply at least
12 complete SFT samples for three global optimizer updates. Use a fresh output
directory for each run. Keep the dataset, order, seed, topology and precision
fixed when comparing EP sizes or transports.

```bash
torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tests/gpu/test_magi2_training.py sft --layout combo --native \
  --ep 64 --cp 8 --transport deep_ep_internode --lora-rank 16 \
  --dataset-dir "$DATASET" --resolution 512 896 --frames 25 --fps 12.5 \
  --epochs 1 --profile --min-updates 3 --output "$NEW_RUN"
```

For a restart test with external data, add `--save-state --checkpoint-dir "$SHARED"`
to the uninterrupted run. Use a shared path for the checkpoint and a fresh
node-local output path for the records and preprocessing cache. Resume at the
same topology with `--resume "$SHARED/magi2/checkpoints/checkpoint-1"` and
`--compare "$NEW_RUN"`. Set the same total epoch count on both runs and allow
at least one more update after the saved boundary. In the resumed process
`--min-updates` counts only new updates.

For a whole-model control use `--ep 1 --transport torch`. The harness selects
checkpoint-backed FSDP2 loading for this control. Each full layer is
large, so sharded loading also uses the framework's default-stream unshard and
disables backward prefetch. Budget separately for all-gather buffers. Pass `--full` to measure all
weights. Keep the precision and optimizer settings identical for EP1 and EP64. The harness checks nonzero updates in the
router, dense layers and experts of each trainable role. For the native model
it samples the first 4,096 entries of each local tensor to bound probe memory.
The small fixture compares all entries, including a fresh-process resume.
Pass `--full --offload-state` under FSDP2 to profile AdamW with CPU
moments. Keep moment placement fixed when comparing EP transports.

Choose `offline_dpo` for preference pairs. For `grpo`, `nft` or `refl`, pass
`--rewards path/to/rewards.yaml` with a top-level `rewards` list and the
corresponding media scoring model. Use differentiable PickScore for ReFL.
Use prompts alone for `dmd2` and `tdm`. For online or distillation runs,
set `--epochs` and `--denoising-steps` explicitly. For TDM, the probe sets
gradient accumulation to the number of denoising steps so that each update
covers all boundaries of a trajectory. Each rank writes a JSON
record with synchronized update intervals, losses, pre-clip gradient norms,
parameter changes, setup peak and per-interval peak allocated and reserved
CUDA memory. The intervals include acquisition, reward and replay when used.
Exclude startup and report warmup separately. Take the maximum rank time for
each update and distinguish pairs, trajectories and optimizer updates.

Optionally pass `--capture-ep-input` to store one rank-local activation for
each process. Treat these files as private data. Replay them under the same
launcher using `tests/gpu/benchmark_magi2_ep.py --input-dir "$NEW_RUN" --ep 64
--transport deep_ep_internode`. This compares one routed layer at EP1 and
EP64 on identical activations and upstream gradients. It reports the median
and p95 maximum-rank latency, tokens/s, allocator peaks and relative L2
errors. These measurements exclude the rest of the transformer, the codecs,
the optimizer and external allocations such as NVSHMEM.

A separate forward replay reports dispatch, expert compute and combine times
from CUDA events around the local expert callback. Each time is the largest
per-rank sum over heads. Different ranks can be slowest in different phases.
Dispatch and combine include adjacent packing, indexing and reduction work.
The `routing` record includes the assignment count, padding, per-rank load
range and maximum divided by mean load. A ratio of one is balanced. Hybrid
padding counts toward compute load. This replay runs outside the timed loop.
