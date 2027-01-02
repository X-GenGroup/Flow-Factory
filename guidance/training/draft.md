# DRaFT-K

DRaFT-K maximizes a differentiable reward on the media produced by the Euler ODE
sampling chain. This implementation adapts [Directly Fine-Tuning Diffusion Models
on Differentiable Rewards](https://arxiv.org/html/2309.17400#S4) to model-agnostic
Euler flow matching across all registered image, video, and joint audio-video
adapters.

## Recipe

Start with the [SD3.5 PickScore example](../../examples/draft/lora/sd3_5/pickscore.yaml).
Prepare a prompt dataset with a `prompt` column, set its path in the recipe, and
run `ff-train examples/draft/lora/sd3_5/pickscore.yaml`.

```yaml
train:
  trainer_type: draft
  num_inference_steps: 40
  draft_backprop_steps: 2
scheduler:
  dynamics_type: ODE
```

The trainer acquires the initial latent state, conditioning, and native per-component
schedule for each sample (both legacy single-component and `StructuredTrajectory`
audio-video states). During optimization, the current policy runs the first `T - K`
steps under no-grad and the last `K` contiguous steps with gradients. The adapter's
frozen `differentiable_decode_modules` and synchronous
[differentiable reward](rewards.md) preserve gradients to the policy. The prompt
source selects its usual reward weights.

Set `draft_backprop_steps: 1` for the last transition alone or set it to
`num_inference_steps` for the full chain. Activation memory grows with the length
of the differentiated suffix. The scheduler replay retention setting has no
effect on the unroll, which starts from the initial state and uses each live
Euler state.

## Support and qualification

DRaFT-K uses the shared training interface for registered image, video, and joint
audio-video adapters (using each model's declared `differentiable_decode_fields`
and `differentiable_decode_modules`, supporting `FlowMatchEulerDiscreteSDEScheduler`,
`UniPCMultistepSDEScheduler`, and `MiniMaxH3SDEScheduler` in `ODE` mode), both
`lora` and `full` fine-tuning, standard distributed backends (`local`, `DDP`,
`FSDP2`, `DeepSpeed ZeRO-1/2`), and shared `TP`/`SP`/`CP` model parallelism.
Local CPU tests check the native endpoint, multi-component `StructuredTrajectory`
active masks, the first update, and exact next-update continuation. CUDA tests
cover SD3.5 DDP/FSDP2, FLUX.1 ZeRO-2 LoRA, Wan2 T2V DDP Full, MiniMax-H3 T2VA
DDP Full, LTX-2 I2AV DDP LoRA, and 8-GPU LTX-2 I2AV FSDP2 TP2/SP/CP2/DP2. See
[P21](../../roadmap/milestones/v0.5x-v0.6.md#p21) for milestone context.
