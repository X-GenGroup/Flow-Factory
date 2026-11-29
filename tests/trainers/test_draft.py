# Copyright 2026 Jayce-Ping
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from flow_factory.hparams import Arguments
from flow_factory.samples import (
    BaseSample,
    ComponentTrajectory,
    LatentState,
    MultiModalStepOutput,
    StructuredTrajectory,
)
from flow_factory.scheduler import SchedulerGroup
from flow_factory.scheduler.flow_match_euler_discrete import FlowMatchEulerDiscreteSDEScheduler
from flow_factory.scheduler.minimax_h3 import MiniMaxH3SDEScheduler
from flow_factory.scheduler.unipc_multistep import UniPCMultistepSDEScheduler
from flow_factory.trainers.common.euler_reward import (
    sample_euler_endpoint,
    validate_euler_ode_schedulers,
)
from flow_factory.trainers.registry import get_trainer_class
from flow_factory.trainers.rl.draft import unroll_sampling_suffix


@pytest.mark.parametrize("steps", [1, 2, 4])
def test_suffix_gradients_against_independent_euler_unroll(steps):
    times = torch.tensor([1.0, 0.7, 0.46, 0.19])
    initial = torch.tensor([0.6, -0.4], requires_grad=True)
    weight = torch.tensor(0.29, requires_grad=True)
    modes = []
    suffix_entry = None

    def advance(state, current, following):
        nonlocal suffix_entry
        modes.append(torch.is_grad_enabled())
        if modes[-1] and suffix_entry is None:
            suffix_entry = state.detach().requires_grad_()
            state = suffix_entry
        return state + (following - current) * (weight * state.sin() + weight.square())

    endpoint = unroll_sampling_suffix(initial, times, steps, advance)
    gradient, entry_grad = torch.autograd.grad(endpoint.square().sum(), (weight, suffix_entry))
    assert modes == [False] * (4 - steps) + [True] * steps

    x = initial.detach()
    reference_weight = weight.detach().requires_grad_()
    deltas = (-0.3, -0.24, -0.27, -0.19)
    for index, delta in enumerate(deltas):
        if index == 4 - steps:
            reference_entry = x.detach().requires_grad_()
            x = reference_entry
        x = x + delta * (reference_weight * x.sin() + reference_weight.square())
    reference_grad, reference_entry_grad = torch.autograd.grad(
        x.square().sum(), (reference_weight, reference_entry)
    )
    torch.testing.assert_close(endpoint, x)
    torch.testing.assert_close(gradient, reference_grad)
    torch.testing.assert_close(entry_grad, reference_entry_grad)
    assert initial.grad is None
    assert gradient.abs() > 0

    if steps > 1:
        isolated = unroll_sampling_suffix(
            initial, times, steps, lambda x, t, n: advance(x.detach(), t, n)
        )
        wrong_grad = torch.autograd.grad(isolated.square().sum(), weight)[0]
        assert not torch.isclose(wrong_grad, gradient, rtol=1e-3)


def test_draft_example_and_registry():
    config = Arguments.load_from_yaml("examples/draft/lora/sd3_5/pickscore.yaml")
    trainer = get_trainer_class("draft")
    assert trainer.execution_contract == config.training_args.execution_contract
    assert config.training_args.draft_backprop_steps == 2
    assert config.training_args.get_num_train_timesteps(config) == 1


@pytest.mark.parametrize("invalid", [0, True, 41])
def test_draft_admission_rejects_invalid_suffix_length(invalid):
    raw = yaml.safe_load(Path("examples/draft/lora/sd3_5/pickscore.yaml").read_text())
    raw["train"]["draft_backprop_steps"] = invalid
    with pytest.raises(ValueError, match="draft_backprop_steps"):
        Arguments.from_dict(raw)


@pytest.mark.parametrize(
    ("model_type", "expected_fields", "decoder_component"),
    [
        ("flux1", ("image",), "vae"),
        ("wan2_t2v", ("video",), "vae"),
        ("ltx2_i2av", ("video", "audio"), "audio_vae"),
        ("minimax-h3-t2va", ("video", "audio"), "audio_vae"),
        ("sensenova", ("image",), None),
    ],
)
def test_draft_admits_all_modalities_and_guards_declared_decoders(
    model_type, expected_fields, decoder_component
):
    raw = yaml.safe_load(Path("examples/draft/lora/sd3_5/pickscore.yaml").read_text())
    raw["model"]["model_type"] = model_type
    raw["rewards"][0]["reward_model"] = "tests.distributed.refl_reward.MediaReward"
    args = Arguments.from_dict(raw)
    assert args.training_args.get_reward_gradient_fields(args) == expected_fields

    if decoder_component is not None:
        raw_bad = yaml.safe_load(Path("examples/draft/lora/sd3_5/pickscore.yaml").read_text())
        raw_bad["model"]["model_type"] = model_type
        raw_bad["model"]["target_components"] = ["transformer", decoder_component]
        raw_bad["rewards"][0]["reward_model"] = "tests.distributed.refl_reward.MediaReward"
        with pytest.raises(ValueError, match="requires frozen decoders"):
            Arguments.from_dict(raw_bad)


@pytest.mark.parametrize(
    "scheduler_cls",
    [FlowMatchEulerDiscreteSDEScheduler, UniPCMultistepSDEScheduler, MiniMaxH3SDEScheduler],
)
def test_draft_validates_all_admitted_euler_ode_schedulers(scheduler_cls):
    scheduler = scheduler_cls(dynamics_type="ODE")
    adapter = SimpleNamespace(
        scheduler=scheduler,
        scheduler_group=SchedulerGroup({"latent": scheduler}, primary_name="latent"),
    )
    validate_euler_ode_schedulers(adapter, algorithm_name="DRaFT-K")

    bad_scheduler = scheduler_cls(dynamics_type="Flow-SDE")
    bad_adapter = SimpleNamespace(
        scheduler=bad_scheduler,
        scheduler_group=SchedulerGroup({"latent": bad_scheduler}, primary_name="latent"),
    )
    with pytest.raises(ValueError, match="admitted flow ODE scheduler"):
        validate_euler_ode_schedulers(bad_adapter, algorithm_name="DRaFT-K")


def test_draft_structured_multimodal_endpoint_preserves_active_masks():
    weight_v = torch.nn.Parameter(torch.tensor(0.35))
    weight_a = torch.nn.Parameter(torch.tensor(-0.25))
    sched_v = FlowMatchEulerDiscreteSDEScheduler(dynamics_type="ODE")
    sched_a = FlowMatchEulerDiscreteSDEScheduler(dynamics_type="ODE")
    modes = []

    def forward_state(*, batch, state, times, return_fields, **kwargs):
        modes.append((torch.is_grad_enabled(), return_fields))
        v_lat = state.components["video"]
        a_lat = state.components["audio"]
        v_pred = weight_v * v_lat.sin() + weight_v.square()
        a_pred = weight_a * a_lat.cos() + weight_a.square()
        v_next = sched_v.step(
            velocity=v_pred,
            timestep=times.timestep["video"],
            latents=v_lat,
            timestep_next=times.next_timestep["video"],
            compute_log_prob=False,
            return_dict=True,
            return_kwargs=["next_latents"],
            noise_level=0.0,
        ).next_latents
        mask_v = state.active_masks["video"]
        v_next = torch.where(mask_v, v_next, v_lat)
        a_next = sched_a.step(
            velocity=a_pred,
            timestep=times.timestep["audio"],
            latents=a_lat,
            timestep_next=times.next_timestep["audio"],
            compute_log_prob=False,
            return_dict=True,
            return_kwargs=["next_latents"],
            noise_level=0.0,
        ).next_latents
        return MultiModalStepOutput(
            next_state=LatentState(
                {"video": v_next, "audio": a_next}, active_masks=state.active_masks
            )
        )

    adapter = SimpleNamespace(
        trajectory_component_order=("video", "audio"),
        scheduler_group=SchedulerGroup({"video": sched_v, "audio": sched_a}, primary_name="video"),
        forward_state=forward_state,
        cast_latents=lambda value, *, default_dtype: value.to(default_dtype),
    )
    trainer = SimpleNamespace(
        adapter=adapter,
        model_bundle=torch.nn.ParameterList([weight_v, weight_a]),
        training_args={},
    )
    v0 = torch.tensor([[[1.2, -0.5], [0.4, 0.8]]])  # (1, 2, 2); token 0 pinned
    a0 = torch.tensor([[[0.3, -0.7]]])  # (1, 1, 2)
    t_grid = torch.tensor([1000.0, 600.0, 200.0, 0.0])
    s_grid = t_grid / 1000.0
    traj = StructuredTrajectory(
        components={
            "video": ComponentTrajectory(
                states=v0,
                state_index_map=torch.tensor([0, -1, -1, -1]),
                timesteps=t_grid,
                sigmas=s_grid,
                active_mask=torch.tensor([[False], [True]]),
            ),
            "audio": ComponentTrajectory(
                states=a0,
                state_index_map=torch.tensor([0, -1, -1, -1]),
                timesteps=t_grid,
                sigmas=s_grid,
                active_mask=torch.tensor([[True]]),
            ),
        }
    )
    batch = BaseSample.stack([BaseSample(trajectory=traj)])
    endpoint = sample_euler_endpoint(
        trainer,
        batch,
        lambda init, sched, adv: unroll_sampling_suffix(init, sched, 2, adv),
    )
    assert modes == [
        (False, ("next_latents",)),
        (True, ("next_latents",)),
        (True, ("next_latents",)),
    ]
    assert endpoint.component_names == ("video", "audio")
    torch.testing.assert_close(endpoint.components["video"][:, 0], v0[:, 0])
    loss = endpoint.components["video"].square().sum() + endpoint.components["audio"].square().sum()
    gv, ga = torch.autograd.grad(loss, (weight_v, weight_a))
    assert gv.isfinite() and gv.abs() > 0
    assert ga.isfinite() and ga.abs() > 0
