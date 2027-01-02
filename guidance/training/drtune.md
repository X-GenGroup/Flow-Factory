# DRTune

DRTune uses a differentiable reward on the decoded Euler endpoint or an early
clean estimate. It adapts the sparse stop-gradient estimator from
[Deep Reward Supervisions for Tuning Text-to-Image Diffusion Models](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10922.pdf)
to model-agnostic Euler flow matching across all registered image, video, and
joint audio-video adapters.

## Recipe

Start with the [SD3.5 PickScore example](../../examples/drtune/lora/sd3_5/pickscore.yaml).
Set the prompt dataset path and run `ff-train examples/drtune/lora/sd3_5/pickscore.yaml`.

```yaml
train:
  trainer_type: drtune
  num_inference_steps: 40
  drtune_backprop_steps: 2
  drtune_stop_step_range: [32, 36]
scheduler:
  dynamics_type: ODE
```

`num_inference_steps` defines the full native schedule T. When
`drtune_stop_step_range` is omitted or null, all T predictions run and the reward
scores the native final sample. With `[32, 36]`, DRTune draws an integer N
uniformly from 32 through 36 each optimizer microbatch. These are prediction
counts. For N=32, the last visited prediction has zero-based index 31 and
projects the live latent to a clean estimate using its current sigma and
velocity, through the same adapter method as ReFL.

DRTune then selects K = `drtune_backprop_steps` predictions within the N visited
positions. It uses stride `floor(N / K)` and a uniform offset from zero through
`N - 1 - (K - 1) * stride`. The stop-first draw guarantees that every selected
prediction is visited. It also covers divisible schedules and K=N, which
require special care when reading the interval printed in Algorithm 1.
Choose `1 <= K <= minimum <= maximum <= T` for a stop interval. A fixed interval
such as `[32, 32]` always visits 32 predictions.

All ranks share the two draws for each microbatch, and a training-state resume
restores the same stop and mask sequence. The denoiser sees detached inputs.
Selected predictions keep parameter gradients, while the Euler state and
ReFL-style projection keep their direct state gradient even when the last
prediction is unselected. `scheduler.replay_steps` controls trajectory storage.
The training logger reports `train/drtune/visited_steps` and
`train/drtune/backprop_steps` averaged across the accumulated microbatches.

For a two-GPU data-only FSDP2 run, apply these settings to the recipe. Keep
`enable_gradient_checkpointing: true` in the training section to reduce the
activations retained by selected calls.

```yaml
config_file: config/accelerate_configs/fsdp2.yaml
num_processes: 2
parallelism:
  dp_shard_size: 2
```

## Support and qualification

DRTune uses the shared training interface for registered image, video, and joint
audio-video adapters (using each model's declared `differentiable_decode_fields`
and `differentiable_decode_modules`, supporting `FlowMatchEulerDiscreteSDEScheduler`,
`UniPCMultistepSDEScheduler`, and `MiniMaxH3SDEScheduler` in `ODE` mode), both
`lora` and `full` fine-tuning, standard distributed backends (`local`, `DDP`,
`FSDP2`, `DeepSpeed ZeRO-1/2`), and shared `TP`/`SP`/`CP` model parallelism.
CUDA tests cover SD3.5 DDP/FSDP2, FLUX.1 ZeRO-2 LoRA, Wan2 T2V DDP Full,
MiniMax-H3 T2VA DDP Full, LTX-2 I2AV DDP LoRA, and 8-GPU LTX-2 I2AV FSDP2
TP2/SP/CP2/DP2. See the [DRTune roadmap](../../roadmap/milestones/v0.5x-v0.6.md#p22)
for milestone context.

### SD3.5 Medium timing

The following measurements use one NVIDIA L20Y with Torch 2.11.0, native SD3.5
Medium and PickScore, 512 × 512 images, batch size 1, rank-16 LoRA, BF16 and
activation checkpointing. All three conditions use the same initial sample
and T=40, K=2. Step time includes sampling, decoding, scoring, backward and the
optimizer update. The median timing and maximum allocated memory are taken
over three measured steps after two warm-up steps.

| Objective | Denoiser calls | Median step | Peak allocated |
| --- | ---: | ---: | ---: |
| DRaFT-K | 40 | 2.44 s | 18.88 GiB |
| DRTune, full endpoint | 40 | 2.66 s | 18.88 GiB |
| DRTune, early projection | 35 | 2.18 s | 18.88 GiB |

In this workload, shortening the visited prefix saved five forward calls.
All three runs differentiated two predictions and reached the same peak
allocated memory with checkpointing enabled.
