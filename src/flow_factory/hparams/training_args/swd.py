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

"""Training arguments for offline Scale-wise Distillation (SwD: L_MMD + L_DMD + L_GAN)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Mapping, Optional, Tuple

from ...contracts.execution import OFFLINE_EXECUTION_CONTRACT, ExecutionContract
from ..optimizer_args import AdamWOptimizerArguments, OptimizerArguments
from ._backbone_taps import (
    BackboneTapConfig,
    coerce_backbone_taps,
    require_positive_int,
    require_real,
)
from ._base import TrainingArguments
from ._multiscale import (
    VALID_CLEAN_UPSAMPLE_MODES,
    CleanUpsampleMode,
    ScaleSchedule,
    validate_and_sync_multiscale_target_geometry,
)

if TYPE_CHECKING:
    from ...trainers.role_optimization import RoleUpdatePlan
    from ..args import Arguments

StageEncodingMode = Literal["pixel_encode", "latent_resample"]
MMDFeatureRole = Literal["real", "fake"]
MMDKernel = Literal["linear", "rbf"]
AudioClockMode = Literal["auto", "independent", "shared"]


def _default_swd_schedule() -> Tuple[dict[str, Any], ...]:
    # Official 4-step progressive SD3.5 schedule (512 -> 640 -> 768 -> 1024 px);
    # kept unresolved so top-level train.upsample_mode overrides apply cleanly.
    return (
        {
            "height": 512,
            "width": 512,
            "sigma_start": 1.0,
            "sigma_end": 0.75,
            "num_steps": 1,
            "transition": "re_noise_x0",
        },
        {
            "height": 640,
            "width": 640,
            "sigma_start": 0.75,
            "sigma_end": 0.5,
            "num_steps": 1,
            "transition": "re_noise_x0",
        },
        {
            "height": 768,
            "width": 768,
            "sigma_start": 0.5,
            "sigma_end": 0.25,
            "num_steps": 1,
            "transition": "re_noise_x0",
        },
        {
            "height": 1024,
            "width": 1024,
            "sigma_start": 0.25,
            "sigma_end": 0.0,
            "num_steps": 1,
            "transition": "re_noise_x0",
        },
    )


def _default_mmd_taps() -> Tuple[BackboneTapConfig, ...]:
    return (BackboneTapConfig(stream="image", depth=0.5),)


SWD_DEFAULT_MULTI_ROLE_OPTIMIZERS: Tuple[AdamWOptimizerArguments, ...] = (
    AdamWOptimizerArguments(name="generator", learning_rate=1e-5, update_frequency=1),
    AdamWOptimizerArguments(name="fake", learning_rate=1e-5, update_frequency=5),
)
SWD_DEFAULT_SINGLE_ROLE_OPTIMIZERS: Tuple[AdamWOptimizerArguments, ...] = (
    AdamWOptimizerArguments(name="generator", learning_rate=1e-5, update_frequency=1),
)


@dataclass
class SwDTrainingArguments(TrainingArguments):
    """Configure offline multi-scale or single-scale distillation (L_MMD + L_DMD + L_GAN).

    All three loss components are independently toggleable:
    - ``mmd_loss_weight > 0, dmd_loss_weight = 0, gan_loss_weight = 0, mmd_feature_role = 'real'``:
      pure patch-MMD distillation (single-role ``generator``, omits ``fake`` backbone & GAN head).
    - Single-stage ``scale_schedule`` with ``dmd_loss_weight > 0, gan_loss_weight > 0``:
      standard offline real-data DMD2 + GAN distillation.
    - Multi-stage ``scale_schedule`` with ``L_MMD + L_DMD + L_GAN``: full progressive SwD.
    """

    execution_contract: ClassVar[ExecutionContract] = OFFLINE_EXECUTION_CONTRACT
    repeatable_roles: ClassVar[Tuple[str, ...]] = ("fake",)

    trainer_type: Literal["swd"] = field(
        default="swd",
        metadata={"help": "Select the offline Scale-wise Distillation (SwD) trainer."},
    )
    max_epochs: int = field(
        default=1,
        metadata={"help": "Number of complete offline dataloader traversals."},
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={"help": "Offline microbatches per role optimizer update window."},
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
        default_factory=_default_swd_schedule,
        metadata={
            "help": "Single- or multi-stage progressive scale schedule (transition='re_noise_x0')."
        },
    )
    upsample_mode: CleanUpsampleMode = field(
        default="bicubic",
        metadata={
            "help": "Clean x0_hat spatial upsampler ('bicubic', 'bilinear', 'area', 'nearest')."
        },
    )
    stage_encoding_mode: StageEncodingMode = field(
        default="pixel_encode",
        metadata={
            "help": "'pixel_encode' (official SwD dual-scale VAE encode) or 'latent_resample'."
        },
    )
    dmd_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for stop-grad DMD2 distribution-matching loss (0 disables DMD)."},
    )
    mmd_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Weight for patch-MMD feature-matching loss (0 disables MMD)."},
    )
    gan_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight for generator adversarial softplus loss (0 disables GAN & head)."
        },
    )
    gan_discriminator_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for discriminator softplus loss during the fake phase."},
    )
    mmd_taps: Any = field(
        default_factory=tuple,
        metadata={"help": "Intermediate BackboneTapConfig entries used for patch MMD."},
    )
    gan_taps: Any = field(
        default_factory=tuple,
        metadata={
            "help": "Intermediate BackboneTapConfig entries fed to FeatureDiscriminatorHead."
        },
    )
    mmd_feature_role: MMDFeatureRole = field(
        default="real",
        metadata={
            "help": (
                "Backbone role providing patch-MMD features: 'real' (frozen teacher, paper Eq. 2) "
                "or 'fake' (mutable fake-score backbone, official script)."
            )
        },
    )
    mmd_kernel: MMDKernel = field(
        default="linear",
        metadata={"help": "Patch-MMD kernel ('linear' pseudo-Huber/MSE or 'rbf' Gaussian)."},
    )
    mmd_huber_c: Optional[float] = field(
        default=1e-3,
        metadata={"help": "Positive pseudo-Huber constant for linear patch MMD (None = pure MSE)."},
    )
    mmd_rbf_sigma: float = field(
        default=1.0,
        metadata={"help": "Positive Gaussian bandwidth for RBF patch MMD."},
    )
    mmd_batch_level: bool = field(
        default=False,
        metadata={"help": "Pool tokens across the batch before computing patch MMD."},
    )
    gan_head_hidden_dim: int = field(
        default=1024,
        metadata={"help": "Hidden width of FeatureDiscriminatorHead."},
    )
    gan_head_num_layers: int = field(
        default=3,
        metadata={"help": "Linear layer depth of FeatureDiscriminatorHead (>= 1)."},
    )
    gan_multi_tap_aggregation: Literal["mean_logits", "mean_features"] = field(
        default="mean_logits",
        metadata={"help": "How FeatureDiscriminatorHead aggregates multiple GAN taps."},
    )
    perturbation_timestep_range: Tuple[float, float] = field(
        default=(0.02, 0.98),
        metadata={"help": "Probe sigma interval (lower, upper) for DMD/MMD/GAN matching."},
    )
    teacher_guidance_scale: Optional[float] = field(
        default=None,
        metadata={"help": "Real teacher CFG scale for DMD2 (None inherits train.guidance_scale)."},
    )
    fake_guidance_scale: float = field(
        default=1.0,
        metadata={"help": "Fake score CFG scale (normally 1.0)."},
    )
    audio_clock: AudioClockMode = field(
        default="auto",
        metadata={
            "help": "Audio timestep policy for audio-video adapters ('auto', 'independent', 'shared')."
        },
    )

    def __post_init__(self) -> None:
        if self.trainer_type != "swd":
            raise ValueError(
                f"SwDTrainingArguments requires trainer_type='swd', received {self.trainer_type!r}"
            )
        require_positive_int(self.max_epochs, "train.max_epochs")
        if self.upsample_mode not in VALID_CLEAN_UPSAMPLE_MODES:
            raise ValueError(
                f"invalid train.upsample_mode {self.upsample_mode!r}; "
                f"expected one of {sorted(VALID_CLEAN_UPSAMPLE_MODES)}"
            )
        if self.stage_encoding_mode not in ("pixel_encode", "latent_resample"):
            raise ValueError(
                f"invalid train.stage_encoding_mode {self.stage_encoding_mode!r}; "
                "expected 'pixel_encode' or 'latent_resample'"
            )
        if self.mmd_feature_role not in ("real", "fake"):
            raise ValueError(
                f"invalid train.mmd_feature_role {self.mmd_feature_role!r}; "
                "expected 'real' or 'fake'"
            )
        if self.mmd_kernel not in ("linear", "rbf"):
            raise ValueError(
                f"invalid train.mmd_kernel {self.mmd_kernel!r}; expected 'linear' or 'rbf'"
            )
        if self.mmd_huber_c is not None:
            self.mmd_huber_c = require_real(self.mmd_huber_c, "train.mmd_huber_c")
            if self.mmd_huber_c <= 0.0:
                raise ValueError(
                    f"train.mmd_huber_c must be > 0 or None, received {self.mmd_huber_c!r}"
                )
        self.mmd_rbf_sigma = require_real(self.mmd_rbf_sigma, "train.mmd_rbf_sigma")
        if self.mmd_rbf_sigma <= 0.0:
            raise ValueError(f"train.mmd_rbf_sigma must be > 0, received {self.mmd_rbf_sigma!r}")
        if type(self.mmd_batch_level) is not bool:
            raise TypeError(
                f"expected bool for train.mmd_batch_level, received {type(self.mmd_batch_level).__name__}"
            )
        require_positive_int(self.gan_head_hidden_dim, "train.gan_head_hidden_dim")
        require_positive_int(self.gan_head_num_layers, "train.gan_head_num_layers")
        if self.gan_multi_tap_aggregation not in ("mean_logits", "mean_features"):
            raise ValueError(
                f"invalid train.gan_multi_tap_aggregation {self.gan_multi_tap_aggregation!r}; "
                "expected 'mean_logits' or 'mean_features'"
            )
        if self.audio_clock not in ("auto", "independent", "shared"):
            raise ValueError(
                f"invalid train.audio_clock {self.audio_clock!r}; "
                "expected 'auto', 'independent', or 'shared'"
            )

        for field_name in (
            "dmd_loss_weight",
            "mmd_loss_weight",
            "gan_loss_weight",
            "gan_discriminator_weight",
        ):
            val = require_real(getattr(self, field_name), f"train.{field_name}")
            if val < 0.0:
                raise ValueError(f"train.{field_name} must be >= 0, received {val!r}")
            setattr(self, field_name, val)

        if self.dmd_loss_weight + self.mmd_loss_weight + self.gan_loss_weight <= 0.0:
            raise ValueError(
                "SwD requires at least one enabled objective: set one or more of "
                "dmd_loss_weight, mmd_loss_weight, or gan_loss_weight > 0"
            )
        if self.gan_loss_weight > 0.0 and self.gan_discriminator_weight <= 0.0:
            raise ValueError("train.gan_discriminator_weight must be > 0 when gan_loss_weight > 0")

        self.mmd_taps = coerce_backbone_taps(self.mmd_taps, field_name="train.mmd_taps")
        self.gan_taps = coerce_backbone_taps(self.gan_taps, field_name="train.gan_taps")
        if self.mmd_loss_weight > 0.0 and not self.mmd_taps:
            raise ValueError("train.mmd_taps must be non-empty when mmd_loss_weight > 0")
        if self.gan_loss_weight > 0.0 and not self.gan_taps:
            raise ValueError("train.gan_taps must be non-empty when gan_loss_weight > 0")
        for field_label, taps in (
            ("train.mmd_taps", self.mmd_taps),
            ("train.gan_taps", self.gan_taps),
        ):
            for idx, tap in enumerate(taps):
                if tap.sigma is not None:
                    raise ValueError(
                        f"{field_label}[{idx}] must not set explicit sigma={tap.sigma!r}; "
                        "SwD draws probe sigma from train.perturbation_timestep_range"
                    )
                if (
                    tap.pool != "none"
                    or tap.grid is not None
                    or tap.token_limit is not None
                    or tap.layer_norm
                ):
                    raise ValueError(
                        f"{field_label}[{idx}] must use raw token capture (pool='none', "
                        f"grid=None, token_limit=None, layer_norm=False), received pool={tap.pool!r}, "
                        f"grid={tap.grid!r}, token_limit={tap.token_limit!r}, "
                        f"layer_norm={tap.layer_norm!r}"
                    )
                if field_label == "train.gan_taps" and tap.weight != 1.0:
                    raise ValueError(
                        f"train.gan_taps[{idx}] does not support non-unit weight={tap.weight!r}; "
                        "FeatureDiscriminatorHead aggregates taps uniformly"
                    )

        if self.teacher_guidance_scale is not None:
            self.teacher_guidance_scale = require_real(
                self.teacher_guidance_scale, "train.teacher_guidance_scale"
            )
            if self.teacher_guidance_scale < 1.0:
                raise ValueError(
                    f"train.teacher_guidance_scale must be >= 1.0, received {self.teacher_guidance_scale!r}"
                )
        self.fake_guidance_scale = require_real(
            self.fake_guidance_scale, "train.fake_guidance_scale"
        )
        if self.fake_guidance_scale < 1.0:
            raise ValueError(
                f"train.fake_guidance_scale must be >= 1.0, received {self.fake_guidance_scale!r}"
            )

        if (
            not isinstance(self.perturbation_timestep_range, (tuple, list))
            or len(self.perturbation_timestep_range) != 2
        ):
            raise TypeError(
                "expected train.perturbation_timestep_range as a 2-tuple, "
                f"received {self.perturbation_timestep_range!r}"
            )
        lo = require_real(
            self.perturbation_timestep_range[0], "train.perturbation_timestep_range[0]"
        )
        hi = require_real(
            self.perturbation_timestep_range[1], "train.perturbation_timestep_range[1]"
        )
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError(
                f"train.perturbation_timestep_range must satisfy 0 <= lo < hi <= 1, got {(lo, hi)!r}"
            )
        self.perturbation_timestep_range = (lo, hi)

        schedule = ScaleSchedule.from_sequence(
            self.scale_schedule,
            default_transition="re_noise_x0",
            default_clean_upsample_mode=self.upsample_mode,
            require_initial_sigma_one=True,
        )
        for index, stage in enumerate(schedule.stages):
            if stage.transition != "re_noise_x0":
                raise ValueError(
                    f"SwDTrainingArguments scale_schedule[{index}] must use "
                    f"transition='re_noise_x0', received {stage.transition!r}"
                )
            if stage.num_steps != 1:
                raise ValueError(
                    f"SwDTrainingArguments scale_schedule[{index}] requires num_steps=1 "
                    f"(single-step x0 distillation per stage), received {stage.num_steps!r}"
                )
        if schedule.stages[-1].sigma_end != 0.0:
            raise ValueError(
                "SwDTrainingArguments requires terminal stage sigma_end == 0.0, "
                f"received {schedule.stages[-1].sigma_end!r}"
            )
        self.scale_schedule = schedule.stages
        validate_and_sync_multiscale_target_geometry(self, schedule)
        super().__post_init__()

    @property
    def resolved_scale_schedule(self) -> ScaleSchedule:
        return ScaleSchedule(self.scale_schedule)

    @property
    def uses_fake_role(self) -> bool:
        """Whether this configuration requires the mutable ``fake`` score backbone."""
        return (
            self.dmd_loss_weight > 0.0
            or self.gan_loss_weight > 0.0
            or (self.mmd_loss_weight > 0.0 and self.mmd_feature_role == "fake")
        )

    @property
    def uses_gan_head(self) -> bool:
        return self.gan_loss_weight > 0.0

    @property
    def required_trainable_roles(self) -> Tuple[str, ...]:
        return ("generator", "fake") if self.uses_fake_role else ("generator",)

    @property
    def requires_ref_model(self) -> bool:
        return (self.dmd_loss_weight > 0.0) or (
            self.mmd_loss_weight > 0.0 and self.mmd_feature_role == "real"
        )

    def get_preprocess_guidance_scale(self) -> float:
        scales = [min(1.0, float(self.guidance_scale))]
        if self.dmd_loss_weight > 0.0:
            scales.append(self.get_teacher_guidance_scale())
        if self.uses_fake_role and self.fake_guidance_scale > 1.0:
            scales.append(self.fake_guidance_scale)
        return max(scales)

    def get_teacher_guidance_scale(self) -> float:
        if self.teacher_guidance_scale is None:
            return self.guidance_scale
        return self.teacher_guidance_scale

    def default_role_optimizers(self) -> Tuple[OptimizerArguments, ...]:
        if self.uses_fake_role:
            return SWD_DEFAULT_MULTI_ROLE_OPTIMIZERS
        return SWD_DEFAULT_SINGLE_ROLE_OPTIMIZERS

    def role_update_plan(self, update_frequencies: Mapping[str, int]) -> "RoleUpdatePlan":
        from ...trainers.role_optimization import RolePhase, RoleUpdatePlan

        missing = [r for r in self.required_trainable_roles if r not in update_frequencies]
        if missing:
            raise ValueError(
                f"expected update_frequency for roles {list(self.required_trainable_roles)}, "
                f"missing {missing}"
            )
        if update_frequencies["generator"] != 1:
            raise ValueError(
                f"SwD requires generator update_frequency=1, received {update_frequencies['generator']}"
            )
        if self.uses_fake_role:
            return RoleUpdatePlan(
                phases=(
                    RolePhase("fake", repeats=update_frequencies["fake"]),
                    RolePhase("generator"),
                )
            )
        return RoleUpdatePlan(phases=(RolePhase("generator"),))

    def validate_configuration(self, args: "Arguments") -> None:
        """Validate MultiScaleSurface and BackboneFeatureSurface taps pre-load."""
        from ...models.backbone_features import validate_backbone_taps_for_adapter_class
        from ...models.multiscale import validate_multiscale_schedule_for_adapter_class
        from ...models.registry import get_model_adapter_class, list_registered_models

        model_type = args.model_args.model_type
        try:
            adapter_cls = get_model_adapter_class(model_type)
        except ImportError as exc:
            if model_type.lower() in list_registered_models() and "flash-attn" in str(exc):
                return
            raise
        par = args.parallelism_args
        validate_multiscale_schedule_for_adapter_class(
            adapter_cls,
            self.resolved_scale_schedule,
            tp_size=par.effective_tensor_parallel_size,
            cp_size=par.effective_context_parallel_size,
            sequence_parallel=par.sequence_parallel,
        )
        from ...models.multiscale import MultiScaleSurface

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
        if self.mmd_loss_weight > 0.0:
            validate_backbone_taps_for_adapter_class(adapter_cls, self.mmd_taps)
        if self.gan_loss_weight > 0.0:
            validate_backbone_taps_for_adapter_class(adapter_cls, self.gan_taps)
        # True-CFG adapters (single-pass override guidance_scale <= 1.0) double the batch when
        # fake_guidance_scale > 1.0, which breaks single-pass fake-role feature taps.
        # Embedded-guidance adapters (e.g. FLUX.1 guidance_scale=3.5) stay single-pass.
        overrides = getattr(adapter_cls, "offline_training_forward_overrides", None) or {}
        single_pass_gs = float(overrides.get("guidance_scale", 1.0))
        if (
            single_pass_gs <= 1.0
            and self.fake_guidance_scale > 1.0
            and (
                self.uses_gan_head
                or (self.mmd_loss_weight > 0.0 and self.mmd_feature_role == "fake")
            )
        ):
            raise ValueError(
                f"{adapter_cls.__name__} uses true CFG (single-pass guidance_scale={single_pass_gs}); "
                "train.fake_guidance_scale > 1.0 is incompatible with fake-role backbone feature "
                "taps (gan_loss_weight > 0 or mmd_feature_role='fake') because CFG doubles the "
                f"forward batch (received fake_guidance_scale={self.fake_guidance_scale!r})"
            )


__all__ = ["SwDTrainingArguments"]
