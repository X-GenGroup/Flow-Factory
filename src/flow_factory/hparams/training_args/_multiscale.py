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

"""Pure-Python multi-scale schedule configuration types shared across hparams and models."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any, Literal, Optional, Tuple

TransitionMode = Literal["re_noise_x0", "corrected_noise"]
JumpUpsampleMode = Literal["area", "tight_frame", "area_beta", "nearest"]
CleanUpsampleMode = Literal["bicubic", "bilinear", "area", "nearest"]

VALID_TRANSITION_MODES: frozenset[str] = frozenset({"re_noise_x0", "corrected_noise"})
VALID_JUMP_UPSAMPLE_MODES: frozenset[str] = frozenset(
    {"area", "tight_frame", "area_beta", "nearest"}
)
VALID_CLEAN_UPSAMPLE_MODES: frozenset[str] = frozenset({"bicubic", "bilinear", "area", "nearest"})


def require_pos_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"expected int for {name}, received {type(value).__name__}: {value!r}")
    if value < 1:
        raise ValueError(f"expected positive int >= 1 for {name}, received {value!r}")
    return value


def require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"expected real number for {name}, received {type(value).__name__}: {value!r}"
        )
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{name} must be finite, received {value!r}")
    return resolved


@dataclass(frozen=True)
class ScaleGeometry:
    """Pixel-space spatial (and optional temporal) geometry for one multi-scale stage."""

    height: int
    width: int
    num_frames: Optional[int] = None

    def __post_init__(self) -> None:
        require_pos_int(self.height, "ScaleGeometry.height")
        require_pos_int(self.width, "ScaleGeometry.width")
        if self.num_frames is not None:
            require_pos_int(self.num_frames, "ScaleGeometry.num_frames")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ScaleGeometry":
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"expected mapping for ScaleGeometry, received {type(raw).__name__}: {raw!r}"
            )
        allowed = {"height", "width", "num_frames"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(
                f"unknown keys in ScaleGeometry: {unknown}; allowed keys are {sorted(allowed)}"
            )
        if "height" not in raw or "width" not in raw:
            raise ValueError(f"ScaleGeometry requires 'height' and 'width', received {dict(raw)!r}")
        return cls(
            height=raw["height"],
            width=raw["width"],
            num_frames=raw.get("num_frames"),
        )

    def to_identity_dict(self) -> dict[str, Any]:
        return {
            "height": self.height,
            "width": self.width,
            "num_frames": self.num_frames,
        }


@dataclass(frozen=True)
class JumpOperatorSpec:
    """Linear upsampling / downsampling specification for ``corrected_noise`` transitions."""

    upsample: JumpUpsampleMode = "area"
    beta: Optional[float] = None
    downsample: Literal["area"] = "area"

    def __post_init__(self) -> None:
        if self.upsample not in VALID_JUMP_UPSAMPLE_MODES:
            raise ValueError(
                f"invalid JumpOperatorSpec.upsample {self.upsample!r}; "
                f"expected one of {sorted(VALID_JUMP_UPSAMPLE_MODES)}"
            )
        if self.downsample != "area":
            raise ValueError(
                f"invalid JumpOperatorSpec.downsample {self.downsample!r}; expected 'area'"
            )
        if self.upsample == "area_beta":
            if self.beta is None:
                raise ValueError(
                    "JumpOperatorSpec.beta is required in (0, 1) when upsample='area_beta'"
                )
            beta = require_finite_float(self.beta, "JumpOperatorSpec.beta")
            if not (0.0 < beta < 1.0):
                raise ValueError(
                    f"JumpOperatorSpec.beta must lie strictly in (0, 1) for upsample='area_beta' "
                    f"(use 'area' for 0 and 'tight_frame' for 1), received {beta!r}"
                )
            object.__setattr__(self, "beta", beta)
        elif self.beta is not None:
            raise ValueError(
                f"JumpOperatorSpec.beta is only valid when upsample='area_beta', "
                f"received upsample={self.upsample!r}, beta={self.beta!r}"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "JumpOperatorSpec":
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"expected mapping for JumpOperatorSpec, received {type(raw).__name__}: {raw!r}"
            )
        allowed = {"upsample", "beta", "downsample"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(
                f"unknown keys in JumpOperatorSpec: {unknown}; allowed keys are {sorted(allowed)}"
            )
        return cls(
            upsample=raw.get("upsample", "area"),
            beta=raw.get("beta"),
            downsample=raw.get("downsample", "area"),
        )

    @property
    def effective_beta(self) -> Optional[float]:
        """Return the spectral-equalization exponent in ``[0, 1]`` for area-family operators."""
        if self.upsample == "area":
            return 0.0
        if self.upsample == "tight_frame":
            return 1.0
        if self.upsample == "area_beta":
            return self.beta
        return None

    def to_identity_dict(self) -> dict[str, Any]:
        return {
            "upsample": self.upsample,
            "beta": self.beta,
            "downsample": self.downsample,
        }


@dataclass(frozen=True)
class ScaleStage:
    """One resolution stage in a progressive multi-scale schedule."""

    geometry: ScaleGeometry
    sigma_start: float | Literal["auto"]
    sigma_end: float
    num_steps: int = 1
    transition: TransitionMode = "re_noise_x0"
    jump_spec: JumpOperatorSpec = JumpOperatorSpec()
    clean_upsample_mode: CleanUpsampleMode = "bicubic"

    def __post_init__(self) -> None:
        if not isinstance(self.geometry, ScaleGeometry):
            raise TypeError(
                f"expected ScaleGeometry for ScaleStage.geometry, "
                f"received {type(self.geometry).__name__}"
            )
        sigma_end = require_finite_float(self.sigma_end, "ScaleStage.sigma_end")
        if not (0.0 <= sigma_end < 1.0):
            raise ValueError(f"ScaleStage.sigma_end must lie in [0, 1), received {sigma_end!r}")
        object.__setattr__(self, "sigma_end", sigma_end)

        if self.sigma_start != "auto":
            sigma_start = require_finite_float(self.sigma_start, "ScaleStage.sigma_start")
            if not (0.0 < sigma_start <= 1.0):
                raise ValueError(
                    f"ScaleStage.sigma_start must lie in (0, 1] or be 'auto', "
                    f"received {sigma_start!r}"
                )
            if sigma_start <= sigma_end:
                raise ValueError(
                    f"ScaleStage requires sigma_start > sigma_end, "
                    f"received sigma_start={sigma_start!r}, sigma_end={sigma_end!r}"
                )
            object.__setattr__(self, "sigma_start", sigma_start)

        require_pos_int(self.num_steps, "ScaleStage.num_steps")
        if self.transition not in VALID_TRANSITION_MODES:
            raise ValueError(
                f"invalid ScaleStage.transition {self.transition!r}; "
                f"expected one of {sorted(VALID_TRANSITION_MODES)}"
            )
        if not isinstance(self.jump_spec, JumpOperatorSpec):
            raise TypeError(
                f"expected JumpOperatorSpec for ScaleStage.jump_spec, "
                f"received {type(self.jump_spec).__name__}"
            )
        if self.clean_upsample_mode not in VALID_CLEAN_UPSAMPLE_MODES:
            raise ValueError(
                f"invalid ScaleStage.clean_upsample_mode {self.clean_upsample_mode!r}; "
                f"expected one of {sorted(VALID_CLEAN_UPSAMPLE_MODES)}"
            )

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        default_transition: TransitionMode = "re_noise_x0",
        default_jump_spec: JumpOperatorSpec = JumpOperatorSpec(),
        default_clean_upsample_mode: CleanUpsampleMode = "bicubic",
    ) -> "ScaleStage":
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"expected mapping for ScaleStage, received {type(raw).__name__}: {raw!r}"
            )
        allowed = {
            "height",
            "width",
            "num_frames",
            "geometry",
            "sigma_start",
            "sigma_end",
            "num_steps",
            "transition",
            "jump_spec",
            "upsample_mode",
            "upsample_beta",
            "clean_upsample_mode",
        }
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(
                f"unknown keys in ScaleStage: {unknown}; allowed keys are {sorted(allowed)}"
            )
        if "geometry" in raw:
            geom_raw = raw["geometry"]
            geometry = (
                geom_raw
                if isinstance(geom_raw, ScaleGeometry)
                else ScaleGeometry.from_dict(geom_raw)
            )
        else:
            if "height" not in raw or "width" not in raw:
                raise ValueError(
                    f"ScaleStage requires 'geometry' or both 'height' and 'width', "
                    f"received {dict(raw)!r}"
                )
            geometry = ScaleGeometry(
                height=raw["height"],
                width=raw["width"],
                num_frames=raw.get("num_frames"),
            )
        transition = raw.get("transition", default_transition)
        has_nested_jump = "jump_spec" in raw
        has_flat_jump = "upsample_mode" in raw or "upsample_beta" in raw
        if has_nested_jump and has_flat_jump:
            raise ValueError(
                "ScaleStage cannot specify both 'jump_spec' and flat 'upsample_mode'/'upsample_beta'"
            )
        if has_nested_jump:
            js_raw = raw["jump_spec"]
            jump_spec = (
                js_raw
                if isinstance(js_raw, JumpOperatorSpec)
                else JumpOperatorSpec.from_dict(js_raw)
            )
        elif has_flat_jump:
            jump_spec = JumpOperatorSpec(
                upsample=raw.get("upsample_mode", default_jump_spec.upsample),
                beta=raw.get("upsample_beta"),
            )
        else:
            jump_spec = default_jump_spec
        if "sigma_end" not in raw:
            raise ValueError(f"ScaleStage requires 'sigma_end', received {dict(raw)!r}")
        return cls(
            geometry=geometry,
            sigma_start=raw.get("sigma_start", "auto"),
            sigma_end=raw["sigma_end"],
            num_steps=raw.get("num_steps", 1),
            transition=transition,
            jump_spec=jump_spec,
            clean_upsample_mode=raw.get("clean_upsample_mode", default_clean_upsample_mode),
        )

    def to_identity_dict(self) -> dict[str, Any]:
        return {
            "geometry": self.geometry.to_identity_dict(),
            "sigma_start": self.sigma_start,
            "sigma_end": self.sigma_end,
            "num_steps": self.num_steps,
            "transition": self.transition,
            "jump_spec": self.jump_spec.to_identity_dict(),
            "clean_upsample_mode": self.clean_upsample_mode,
        }


@dataclass(frozen=True)
class ScaleSchedule:
    """Ordered coarse-to-fine sequence of ``ScaleStage`` definitions."""

    stages: Tuple[ScaleStage, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.stages, tuple) or not self.stages:
            raise ValueError(
                f"ScaleSchedule requires a non-empty tuple of ScaleStage, received {self.stages!r}"
            )
        for index, stage in enumerate(self.stages):
            if not isinstance(stage, ScaleStage):
                raise TypeError(
                    f"expected ScaleStage at stages[{index}], received {type(stage).__name__}"
                )
        if self.stages[0].sigma_start == "auto":
            raise ValueError("ScaleSchedule stages[0].sigma_start cannot be 'auto' (e.g. use 1.0)")
        ref_frames = self.stages[0].geometry.num_frames
        for index in range(1, len(self.stages)):
            prev = self.stages[index - 1]
            curr = self.stages[index]
            if curr.geometry.num_frames != ref_frames:
                raise ValueError(
                    "ScaleSchedule spatial-pyramid stages must share a constant num_frames; "
                    f"stages[0].num_frames={ref_frames!r} vs "
                    f"stages[{index}].num_frames={curr.geometry.num_frames!r}"
                )
            if (
                curr.geometry.height < prev.geometry.height
                or curr.geometry.width < prev.geometry.width
            ):
                raise ValueError(
                    f"ScaleSchedule spatial geometry must be non-decreasing across stages; "
                    f"stages[{index - 1}]={(prev.geometry.height, prev.geometry.width)} > "
                    f"stages[{index}]={(curr.geometry.height, curr.geometry.width)}"
                )
            if curr.sigma_start == "auto" and curr.transition != "corrected_noise":
                raise ValueError(
                    f"ScaleSchedule stages[{index}].sigma_start='auto' is only supported for "
                    f"transition='corrected_noise', received transition={curr.transition!r}"
                )
            if curr.transition == "corrected_noise":
                if not (0.0 < prev.sigma_end < 1.0):
                    raise ValueError(
                        f"ScaleSchedule stages[{index}] with transition='corrected_noise' requires "
                        f"previous stage sigma_end in (0, 1), received {prev.sigma_end!r}"
                    )
                if curr.sigma_start != "auto" and not (0.0 < float(curr.sigma_start) < 1.0):
                    raise ValueError(
                        f"ScaleSchedule stages[{index}] with transition='corrected_noise' requires "
                        f"sigma_start strictly in (0, 1), received {curr.sigma_start!r}"
                    )
                if (
                    curr.sigma_start != "auto"
                    and curr.geometry.height % prev.geometry.height == 0
                    and curr.geometry.width % prev.geometry.width == 0
                ):
                    # For exact integer ratios, rho = sqrt(r_h * r_w) is scale-invariant across
                    # every uniform spatial VAE stride, so infeasible jumps fail fast at parse time.
                    r_h = curr.geometry.height // prev.geometry.height
                    r_w = curr.geometry.width // prev.geometry.width
                    rho = math.sqrt(float(r_h * r_w))
                    e = float(prev.sigma_end)
                    min_sigma = (rho * e) / (1.0 - e + rho * e)
                    if float(curr.sigma_start) + 1e-9 * max(1.0, min_sigma) < min_sigma:
                        raise ValueError(
                            f"ScaleSchedule stages[{index}] infeasible corrected_noise jump: "
                            f"sigma_start={float(curr.sigma_start):.6f} < minimum feasible "
                            f"sigma_start={min_sigma:.6f} for exit_sigma={e:.6f} and "
                            f"scale ratio {r_h}x{r_w}"
                        )

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    @property
    def target_geometry(self) -> ScaleGeometry:
        return self.stages[-1].geometry

    @classmethod
    def from_sequence(
        cls,
        raw: Sequence[ScaleStage | Mapping[str, Any]],
        *,
        default_transition: TransitionMode = "re_noise_x0",
        default_jump_spec: JumpOperatorSpec = JumpOperatorSpec(),
        default_clean_upsample_mode: CleanUpsampleMode = "bicubic",
        require_initial_sigma_one: bool = False,
    ) -> "ScaleSchedule":
        if isinstance(raw, ScaleSchedule):
            schedule = raw
        else:
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or not raw:
                raise TypeError(
                    f"expected non-empty sequence of ScaleStage entries, "
                    f"received {type(raw).__name__}: {raw!r}"
                )
            parsed = tuple(
                (
                    entry
                    if isinstance(entry, ScaleStage)
                    else ScaleStage.from_dict(
                        entry,
                        default_transition=default_transition,
                        default_jump_spec=default_jump_spec,
                        default_clean_upsample_mode=default_clean_upsample_mode,
                    )
                )
                for entry in raw
            )
            schedule = cls(parsed)
        if require_initial_sigma_one and float(schedule.stages[0].sigma_start) != 1.0:
            raise ValueError(
                "Pure-noise multi-scale schedules require stages[0].sigma_start == 1.0, "
                f"received {schedule.stages[0].sigma_start!r}"
            )
        return schedule

    def resolve_for_latent_grids(self, latent_grids: Sequence[Tuple[int, int]]) -> "ScaleSchedule":
        """Resolve ``'auto'`` ``sigma_start`` entries and validate Theorem 4.1 feasibility."""
        from ...models.multiscale import get_separable_jump

        if len(latent_grids) != len(self.stages):
            raise ValueError(
                f"expected {len(self.stages)} latent grids, received {len(latent_grids)}"
            )
        resolved: list[ScaleStage] = [self.stages[0]]
        for index in range(1, len(self.stages)):
            prev_stage = resolved[index - 1]
            stage = self.stages[index]
            if stage.transition != "corrected_noise":
                resolved.append(stage)
                continue
            jump = get_separable_jump(latent_grids[index - 1], latent_grids[index], stage.jump_spec)
            optimal_sigma = jump.optimal_start_sigma(prev_stage.sigma_end)
            if stage.sigma_start == "auto":
                resolved.append(replace(stage, sigma_start=optimal_sigma))
            else:
                assert isinstance(stage.sigma_start, float)
                if stage.sigma_start + 1e-9 * max(1.0, optimal_sigma) < optimal_sigma:
                    raise ValueError(
                        f"infeasible corrected_noise jump at stage {index}: "
                        f"sigma_start={stage.sigma_start:.6f} < minimum feasible "
                        f"sigma_start*={optimal_sigma:.6f} for exit_sigma={prev_stage.sigma_end:.6f} "
                        f"and rho={jump.rho:.6f} ({latent_grids[index - 1]} -> "
                        f"{latent_grids[index]}, upsample={stage.jump_spec.upsample!r})"
                    )
                resolved.append(stage)
        return ScaleSchedule(tuple(resolved))

    def to_identity_dict(self) -> list[dict[str, Any]]:
        return [stage.to_identity_dict() for stage in self.stages]


def validate_and_sync_multiscale_target_geometry(
    training_args: Any,
    schedule: ScaleSchedule,
) -> None:
    """Ensure explicit resolution/height/width/num_frames agree with target stage."""
    finest = schedule.target_geometry
    target_res = (finest.height, finest.width)
    raw_res = training_args.resolution
    if raw_res is not None:
        if type(raw_res) is int:
            dim = require_pos_int(raw_res, "train.resolution")
            parsed_res = (dim, dim)
        elif isinstance(raw_res, (list, tuple)):
            if len(raw_res) == 1:
                dim = require_pos_int(raw_res[0], "train.resolution[0]")
                parsed_res = (dim, dim)
            elif len(raw_res) == 2:
                parsed_res = (
                    require_pos_int(raw_res[0], "train.resolution[0]"),
                    require_pos_int(raw_res[1], "train.resolution[1]"),
                )
            else:
                raise ValueError(
                    "expected train.resolution as int or 1/2-element sequence, "
                    f"received {raw_res!r}"
                )
        else:
            raise TypeError(
                "expected int or sequence of positive ints for train.resolution, "
                f"received {type(raw_res).__name__}: {raw_res!r}"
            )
        if parsed_res != target_res:
            raise ValueError(
                f"train.resolution={parsed_res} disagrees with scale_schedule[-1]="
                f"{target_res}; omit train.resolution or match scale_schedule[-1]"
            )
    if training_args.height is not None:
        h_val = require_pos_int(training_args.height, "train.height")
        if h_val != finest.height:
            raise ValueError(
                f"train.height={h_val} disagrees with scale_schedule[-1].height="
                f"{finest.height}; omit train.height or match scale_schedule[-1]"
            )
    if training_args.width is not None:
        w_val = require_pos_int(training_args.width, "train.width")
        if w_val != finest.width:
            raise ValueError(
                f"train.width={w_val} disagrees with scale_schedule[-1].width="
                f"{finest.width}; omit train.width or match scale_schedule[-1]"
            )
    if training_args.num_frames is not None:
        nf_val = require_pos_int(training_args.num_frames, "train.num_frames")
        if finest.num_frames is not None and nf_val != finest.num_frames:
            raise ValueError(
                f"train.num_frames={nf_val} disagrees with "
                f"scale_schedule[-1].num_frames={finest.num_frames}; omit train.num_frames or "
                "match scale_schedule[-1]"
            )
    training_args.resolution = target_res
    if finest.num_frames is not None:
        training_args.num_frames = finest.num_frames
