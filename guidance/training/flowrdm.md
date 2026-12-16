# FlowRDM

[FlowRDM](https://arxiv.org/abs/2612.16508) matches a prompt group's terminal
samples to a reward-weighted version of the same group. The kernel assigns a
direction to each sample. The trainer then regresses against the cached rollout
velocity shifted by that direction.

Select `train.trainer_type: flowrdm`. The default Gaussian kernel works on each
adapter's terminal latent components. The linear kernel recovers the shared ART
direction on latents. `train.flowrdm_representation: backbone` adds a model's
declared frozen transformer features. SD3.5 uses text-stream tokens and latents.
FLUX.1 uses pooled image tokens. Choose the default latent representation for other model families. The vector-Jacobian product differentiates
only the endpoint input through the frozen transformer. It uses FP32 when the
prepared weights permit it and retains the backend's lower compute dtype
when the backend stores or gathers weights in that dtype. Reward models score
completed rollouts.

Wan I2V with expanded timesteps uses its first-frame mask for endpoint matching
and velocity regression, so the reference frame contributes neither distance
nor gradient. Exact-state checkpoints from before this mask was used encode a
different objective for that workflow. Start that workflow from model weights
when switching to the masked objective.

Use `data.sampler_type: rank_local` to keep each comparison group complete.
`scheduler.replay_steps` controls which rollout velocities enter the regression.
Use `all` for the published SD3.5 recipe, including the final transition.
Keep `train.gradient_accumulation_steps: auto` to derive the replay update window.

The [SD3.5 GenEval example](../../examples/flowrdm/lora/sd3_5/geneval.yaml) maps
the official single-node launch to Flow-Factory. It requires a local GenEval
training and evaluation dataset and the detector dependencies described in
[Rewards](rewards.md). Each rollout uses 48 prompt groups of 24 images and
makes two optimizer updates. The example follows the released SD3.5 budget
and feature taps and uses Flow-Factory's rank-local sampler and GenEval evaluator. Gaussian bandwidths are measured on the first
acquisition per data replica and stored in exact-state checkpoints.
