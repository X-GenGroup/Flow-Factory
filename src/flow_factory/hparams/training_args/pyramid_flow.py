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

"""Training arguments for offline multi-scale Pyramid-Flow matching."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Optional, Tuple

from ...contracts.execution import OFFLINE_EXECUTION_CONTRACT, ExecutionContract
from ._base import TrainingArguments
from ._multiscale import (
    VALID_CLEAN_UPSAMPLE_MODES,
    VALID_JUMP_UPSAMPLE_MODES,
    CleanUpsampleMode,
    JumpOperatorSpec,
    JumpUpsampleMode,
    ScaleGeometry,
    ScaleSchedule,
    ScaleStage,
)

if TYPE_CHECKING:
    from ..args import Arguments

StageEncodingMode = Literal["latent_resample", "pixel_encode"]
AudioClockMode = Literal["auto", "independent", "shared"]


def _default_scale_schedule() -> Tuple[ScaleStage, ...]:
    return (
        ScaleStage(
            geometry=ScaleGeometry(256, 256),
            sigma_start=1.0,
            sigma_end=0.5,
            num_steps=10,
            transition="corrected_noise",
            jump_spec=JumpOperatorSpec(upsample="area"),
        ),
        ScaleStage(
            geometry=ScaleGeometry(512, 512),
            sigma_start="auto",
            sigma_end=0.0,
            num_steps=10,
            transition="corrected_noise",
            jump_spec=JumpOperatorSpec(upsample="area"),
        ),
    )


@dataclass
class PyramidFlowTrainingArguments(TrainingArguments):
    """Configure offline multi-scale piecewise flow matching (Pyramid-Flow).

    Inherits directly from ``TrainingArguments`` (flat hierarchy) so single-scale
    ``timestep_range`` fields do not conflict with per-stage ``scale_schedule``
    noise intervals. Pyramid-Flow piecewise velocity matching strictly uses
    ``transition_mode='corrected_noise'`` (Theorem 4.1); for ``re_noise_x0`` clean
    extrapolation use ``SwDTrainingArguments``.
    """

    execution_contract: ClassVar[ExecutionContract] = OFFLINE_EXECUTION_CONTRACT

    trainer_type: Literal["pyramid-flow"] = field(
        default="pyramid-flow",
        metadata={"help": "Select the offline multi-scale Pyramid-Flow trainer."},
    )
    max_epochs: int = field(
        default=1,
        metadata={"help": "Number of complete offline dataloader traversals."},
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={"help": "Explicit offline microbatches per optimizer update."},
    )
    resolution: Any = field(
        default=None,
        metadata={
            "help": (
                "Derived automatically from scale_schedule[-1]. If explicitly provided, "
                "must match scale_schedule[-1].(height, width)."
            )
        },
    )
    scale_schedule: Any = field(
        default_factory=_default_scale_schedule,
        metadata={
            "help": (
                "Ordered coarse-to-fine list of scale stages (height, width, optional "
                "num_frames, sigma_start or 'auto', sigma_end, num_steps)."
            )
        },
    )
    transition_mode: Literal["corrected_noise"] = field(
        default="corrected_noise",
        metadata={"help": "Pyramid-Flow stage transition ('corrected_noise' only)."},
    )
    upsample_mode: JumpUpsampleMode = field(
        default="area",
        metadata={
            "help": (
                "Linear upsampler for corrected_noise jumps ('area', 'tight_frame', "
                "'area_beta', or 'nearest'). On exact integer ratios all four are "
                "mathematically identical and take the fast block-projection path."
            )
        },
    )
    upsample_beta: Optional[float] = field(
        default=None,
        metadata={
            "help": "Spectral-equalization exponent in (0, 1); required iff upsample_mode='area_beta'."
        },
    )
    clean_upsample_mode: CleanUpsampleMode = field(
        default="bicubic",
        metadata={"help": "Retained for schedule schema compatibility."},
    )
    stage_sampling_weights: Optional[Tuple[float, ...]] = field(
        default=None,
        metadata={"help": "Optional positive per-stage sampling weights (None = uniform)."},
    )
    stage_encoding_mode: StageEncodingMode = field(
        default="latent_resample",
        metadata={
            "help": (
                "How coarse stage clean latents are obtained: 'latent_resample' encodes "
                "target media once and applies exact area downsampling; 'pixel_encode' "
                "resizes decoded target media before VAE encoding."
            )
        },
    )
    audio_clock: AudioClockMode = field(
        default="auto",
        metadata={
            "help": (
                "Audio timestep policy for audio-video models ('auto', 'independent', "
                "or 'shared')."
            )
        },
    )
    condition_dropout: float | Literal["native"] = field(
        default=0.1,
        metadata={"help": "Condition dropout probability in [0, 1], or 'native'."},
    )
    time_shift: float = field(
        default=1.0,
        metadata={
            "help": (
                "Noise-odds multiplier warping both intra-stage training sampling and "
                "progressive Euler step placement within each stage's [sigma_end, sigma_start]. "
                "1.0 is linear; larger values (e.g. 3.0 for SD3.5) concentrate steps at higher noise."
            )
        },
    )

    def __post_init__(self) -> None:
        if self.trainer_type != "pyramid-flow":
            raise ValueError(
                "PyramidFlowTrainingArguments requires trainer_type='pyramid-flow', "
                f"received {self.trainer_type!r}"
            )
        if type(self.max_epochs) is not int or self.max_epochs < 1:
            raise ValueError(f"train.max_epochs must be int >= 1, received {self.max_epochs!r}")
        if self.transition_mode != "corrected_noise":
            raise ValueError(
                "PyramidFlowTrainingArguments supports only transition_mode='corrected_noise' "
                "(piecewise velocity does not extrapolate clean x0_hat on intermediate stages; "
                f"use trainer_type='swd' for re_noise_x0), received {self.transition_mode!r}"
            )
        if self.upsample_mode not in VALID_JUMP_UPSAMPLE_MODES:
            raise ValueError(
                f"invalid train.upsample_mode {self.upsample_mode!r}; "
                f"expected one of {sorted(VALID_JUMP_UPSAMPLE_MODES)}"
            )
        if self.clean_upsample_mode not in VALID_CLEAN_UPSAMPLE_MODES:
            raise ValueError(
                f"invalid train.clean_upsample_mode {self.clean_upsample_mode!r}; "
                f"expected one of {sorted(VALID_CLEAN_UPSAMPLE_MODES)}"
            )
        default_jump_spec = JumpOperatorSpec(
            upsample=self.upsample_mode,
            beta=self.upsample_beta,
        )
        if self.stage_encoding_mode not in ("latent_resample", "pixel_encode"):
            raise ValueError(
                f"invalid train.stage_encoding_mode {self.stage_encoding_mode!r}; "
                "expected 'latent_resample' or 'pixel_encode'"
            )
        if self.audio_clock not in ("auto", "independent", "shared"):
            raise ValueError(
                f"invalid train.audio_clock {self.audio_clock!r}; "
                "expected 'auto', 'independent', or 'shared'"
            )
        mode = self.condition_dropout
        if mode != "native":
            if (
                isinstance(mode, bool)
                or not isinstance(mode, Real)
                or not math.isfinite(float(mode))
            ):
                raise ValueError(
                    f"train.condition_dropout must be in [0, 1] or 'native', got {mode!r}"
                )
            if not (0.0 <= float(mode) <= 1.0):
                raise ValueError(
                    f"train.condition_dropout must be in [0, 1] or 'native', got {mode!r}"
                )
            self.condition_dropout = float(mode)

        if isinstance(self.time_shift, bool) or not isinstance(self.time_shift, Real):
            raise TypeError(
                "train.time_shift must be a finite positive real number, received "
                f"{type(self.time_shift).__name__}: {self.time_shift!r}"
            )
        resolved_shift = float(self.time_shift)
        if not math.isfinite(resolved_shift) or resolved_shift <= 0.0:
            raise ValueError(
                f"train.time_shift must be finite and > 0, received {self.time_shift!r}"
            )
        self.time_shift = resolved_shift

        schedule = ScaleSchedule.from_sequence(
            self.scale_schedule,
            default_transition="corrected_noise",
            default_jump_spec=default_jump_spec,
            default_clean_upsample_mode=self.clean_upsample_mode,
        )
        for index, stage in enumerate(schedule.stages):
            if stage.transition != "corrected_noise":
                raise ValueError(
                    f"PyramidFlowTrainingArguments scale_schedule[{index}] must use "
                    f"transition='corrected_noise', received {stage.transition!r}"
                )
        if schedule.stages[-1].sigma_end != 0.0:
            raise ValueError(
                "PyramidFlowTrainingArguments requires terminal stage sigma_end == 0.0, "
                f"received {schedule.stages[-1].sigma_end!r}"
            )
        self.scale_schedule = schedule.stages

        if self.stage_sampling_weights is not None:
            if isinstance(self.stage_sampling_weights, (str, bytes)) or not isinstance(
                self.stage_sampling_weights, Sequence
            ):
                raise TypeError(
                    "expected sequence of positive numbers for train.stage_sampling_weights, "
                    f"received {type(self.stage_sampling_weights).__name__}"
                )
            weights = tuple(float(w) for w in self.stage_sampling_weights)
            if len(weights) != schedule.num_stages:
                raise ValueError(
                    f"train.stage_sampling_weights length {len(weights)} must match "
                    f"scale_schedule length {schedule.num_stages}"
                )
            if any(not math.isfinite(w) or w <= 0.0 for w in weights):
                raise ValueError(
                    f"train.stage_sampling_weights must be finite and > 0, received {weights!r}"
                )
            self.stage_sampling_weights = weights

        # scale_schedule[-1] is the single owner of target resolution/num_frames.
        finest = schedule.target_geometry
        target_res = (finest.height, finest.width)
        if self.resolution is not None:
            parsed_res = (
                (int(self.resolution), int(self.resolution))
                if isinstance(self.resolution, int)
                else (int(self.resolution[0]), int(self.resolution[1]))
            )
            if parsed_res != target_res:
                raise ValueError(
                    f"train.resolution={parsed_res} disagrees with scale_schedule[-1]="
                    f"{target_res}; omit train.resolution or match scale_schedule[-1]"
                )
        self.resolution = target_res
        if finest.num_frames is not None:
            self.num_frames = finest.num_frames
        super().__post_init__()

    @property
    def resolved_scale_schedule(self) -> ScaleSchedule:
        """Return the parsed immutable ``ScaleSchedule``."""
        return ScaleSchedule(self.scale_schedule)

    @property
    def requires_ref_model(self) -> bool:
        return False

    def get_preprocess_guidance_scale(self) -> float:
        """Offline flow-matching training never applies CFG during condition preprocessing."""
        return 1.0

    def validate_configuration(self, args: "Arguments") -> None:
        """Validate adapter MultiScaleSurface, audio_clock, and SP-aware TP/CP pre-load."""
        from ...models.multiscale import (
            MultiScaleSurface,
            validate_multiscale_schedule_for_adapter_class,
        )
        from ...models.registry import get_model_adapter_class, list_registered_models

        model_type = args.model_args.model_type
        try:
            adapter_cls = get_model_adapter_class(model_type)
        except ImportError as exc:
            # Optional model runtime deps (e.g. flash-attn for Bagel) may be absent during
            # CPU-only config parsing; trainer loading still validates before model load.
            if model_type.lower() in list_registered_models() and "flash-attn" in str(exc):
                return
            raise
        par = args.parallelism_args
        validate_multiscale_schedule_for_adapter_class(
            adapter_cls,
            self.resolved_scale_schedule,
            tp_size=par.effective_tensor_parallel_size,
            cp_size=par.effective_context_parallel_size,
            sequence_parallel=bool(par.sequence_parallel),
        )
        surface = getattr(adapter_cls, "multiscale_surface", None)
        if (
            isinstance(surface, MultiScaleSurface)
            and self.audio_clock == "independent"
            and not surface.supports_independent_non_spatial_clock
        ):
            raise ValueError(
                f"{adapter_cls.__name__} does not support train.audio_clock='independent'; "
                "use 'auto' or 'shared'"
            )
        from ...models.sft_dropout import resolve_sft_dropout

        resolve_sft_dropout(adapter_cls, args.model_args.model_name_or_path, self.condition_dropout)


__all__ = ["PyramidFlowTrainingArguments"]
