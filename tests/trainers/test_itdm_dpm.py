from pathlib import Path

import pytest
import torch

from diffusers import DPMSolverMultistepScheduler, FlowMatchEulerDiscreteScheduler
from flow_factory.hparams import Arguments
from flow_factory.hparams.scheduler_args import SchedulerArguments
from flow_factory.scheduler.flow_match_euler_discrete import set_scheduler_timesteps
from flow_factory.scheduler.loader import load_scheduler


@pytest.mark.parametrize("steps", [10, 40])
def test_dpmpp_rollout_and_velocity_query(steps):
    args = SchedulerArguments(dynamics_type="ODE", solver="dpmpp_2m")
    scheduler = load_scheduler(FlowMatchEulerDiscreteScheduler(shift=3.0), args)
    ref = DPMSolverMultistepScheduler(
        use_flow_sigmas=True,
        flow_shift=3.0,
        prediction_type="flow_prediction",
        solver_order=2,
        solver_type="midpoint",
        algorithm_type="dpmsolver++",
    )
    for _ in range(2):
        ref.set_timesteps(steps)
        actual_times = set_scheduler_timesteps(scheduler, steps, seq_len=1024, device="cpu")
        torch.testing.assert_close(actual_times, ref.timesteps)
        torch.testing.assert_close(scheduler.sigmas, ref.sigmas)
        x = expected = torch.randn(2, 4, 8, 8)
        for t in actual_times:
            v = torch.randn_like(x, requires_grad=True)
            prediction = scheduler.step(
                v, actual_times[-1:].expand(2), x, return_kwargs=["velocity"]
            )
            prediction.velocity.sum().backward()
            torch.testing.assert_close(v.grad, torch.ones_like(v))
            with torch.no_grad():
                expected = ref.step(v, t, expected).prev_sample
                x = scheduler.step(v, t, x).next_latents
            torch.testing.assert_close(x, expected, rtol=0, atol=0)
    assert args.to_dict()["solver"] == "dpmpp_2m"
    assert "solver" not in SchedulerArguments().to_dict()
    with pytest.raises(ValueError, match="requires"):
        SchedulerArguments(solver="dpmpp_2m", dynamics_type="CPS")


def test_dpmpp_inherits_pipeline_shift_and_dynamic_shifting():
    args = SchedulerArguments(dynamics_type="ODE", solver="dpmpp_2m")

    # Fixed shift (e.g. Wan2 shift=5.0) is inherited directly from the pipeline scheduler.
    fixed_pipe = FlowMatchEulerDiscreteScheduler(shift=5.0)
    fixed_sched = load_scheduler(fixed_pipe, args)
    fixed_ref = DPMSolverMultistepScheduler(
        use_flow_sigmas=True,
        flow_shift=5.0,
        prediction_type="flow_prediction",
        solver_order=2,
        solver_type="midpoint",
        algorithm_type="dpmsolver++",
    )
    fixed_sched.set_timesteps(10)
    fixed_ref.set_timesteps(10)
    torch.testing.assert_close(fixed_sched.sigmas, fixed_ref.sigmas)
    torch.testing.assert_close(fixed_sched.timesteps, fixed_ref.timesteps)

    # Dynamic shifting (e.g. Flux1 / QwenImage) propagates mu via set_scheduler_timesteps.
    dyn_pipe = FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting=True,
        base_shift=0.5,
        max_shift=1.15,
        base_image_seq_len=256,
        max_image_seq_len=4096,
    )
    dyn_sched = load_scheduler(dyn_pipe, args)
    t_small = set_scheduler_timesteps(dyn_sched, 10, seq_len=256, device="cpu").clone()
    s_small = dyn_sched.sigmas.clone()
    t_large = set_scheduler_timesteps(dyn_sched, 10, seq_len=4096, device="cpu").clone()
    s_large = dyn_sched.sigmas.clone()
    assert not torch.allclose(s_small, s_large)
    assert not torch.equal(t_small, t_large)
    assert float(s_large[1]) > float(s_small[1])

    # Custom sigmas and custom timesteps are both accepted cleanly.
    dyn_sched.set_timesteps(sigmas=[1.0, 0.75, 0.5, 0.25], mu=0.5, device="cpu")
    assert len(dyn_sched.timesteps) == 4
    assert len(dyn_sched.sigmas) == 5 and float(dyn_sched.sigmas[-1]) == 0.0

    fixed_sched.set_timesteps(timesteps=[900, 600, 300], device="cpu")
    assert fixed_sched.timesteps.tolist() == [900, 600, 300]
    assert len(fixed_sched.sigmas) == 4 and float(fixed_sched.sigmas[-1]) == 0.0


@pytest.mark.parametrize("solver", ["pipeline", "dpmpp_2m"])
def test_pickscore_recipe_solver_selection(solver, tmp_path, monkeypatch):
    import yaml

    monkeypatch.setenv("WORLD_SIZE", "8")
    path = Path(__file__).resolve().parents[2] / "examples/itdm/lora/sd3_5/pickscore.yaml"
    recipe = yaml.safe_load(path.read_text())
    recipe["log"]["save_dir"] = str(tmp_path)
    recipe["scheduler"]["solver"] = solver
    args = Arguments.from_dict(recipe)
    assert args.scheduler_args.solver == solver
    assert args.scheduler_args.to_dict().get("solver", "pipeline") == solver
    if solver == "dpmpp_2m":
        # Any standard noise-ward flow model (e.g. flux1) admits dpmpp_2m orthogonally.
        flux_recipe = yaml.safe_load(path.read_text())
        flux_recipe["log"]["save_dir"] = str(tmp_path)
        flux_recipe["model"]["model_type"] = "flux1"
        flux_recipe["scheduler"]["solver"] = solver
        flux_args = Arguments.from_dict(flux_recipe)
        assert flux_args.scheduler_args.solver == "dpmpp_2m"

        # Data-ward velocity adapters (MiniMax-H3) are rejected by mathematical convention.
        mm_recipe = yaml.safe_load(path.read_text())
        mm_recipe["log"]["save_dir"] = str(tmp_path)
        mm_recipe["model"]["model_type"] = "minimax-h3-t2va"
        mm_recipe["scheduler"]["solver"] = solver
        with pytest.raises(ValueError, match="flow_velocity_direction='noise'"):
            Arguments.from_dict(mm_recipe)
