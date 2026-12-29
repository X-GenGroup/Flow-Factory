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

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Mapping, Optional, Tuple, Union

import yaml

from ...contracts.execution import (
    ONLINE_EXECUTION_CONTRACT,
    AcquisitionMode,
    ExecutionContract,
)
from ...contracts.sampler import (
    FLEXIBLE_SAMPLER_SELECTION,
    SamplerSelectionContract,
)
from ...contracts.scheduler import (
    ANY_ROLLOUT_SCHEDULER_REQUIREMENT,
    SchedulerRequirement,
)
from ...utils.dist import get_world_size
from ...utils.logger_utils import setup_logger
from ..abc import ArgABC
from ..gradient_checkpointing import (
    GradientCheckpointingPolicy,
    gradient_checkpointing_enabled,
    normalize_gradient_checkpointing_policy,
    serialize_gradient_checkpointing_policy,
)

if TYPE_CHECKING:
    from ..args import Arguments

logger = setup_logger(__name__, rank_zero_only=True)


@dataclass
class EvaluationArguments(ArgABC):
    resolution: Union[int, tuple[int, int], list[int]] = field(
        default=(1024, 1024),
        metadata={"help": "Resolution for evaluation."},
    )
    height: Optional[int] = field(
        default=None,
        metadata={"help": "Height for evaluation. If None, use the first element of `resolution`."},
    )
    width: Optional[int] = field(
        default=None,
        metadata={"help": "Width for evaluation. If None, use the second element of `resolution`."},
    )
    num_frames: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Number of output frames for video-capable model evaluation. "
                "If None, use `train.num_frames`."
            )
        },
    )
    frame_rate: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Output video frame rate for model evaluation. If None, use `train.frame_rate`."
            )
        },
    )
    per_device_batch_size: int = field(
        default=1,
        metadata={"help": "Batch size per device for evaluation."},
    )
    seed: Optional[int] = field(
        default=None,
        metadata={"help": "Random seed. Default to be the same as training."},
    )
    guidance_scale: float = field(
        default=3.5,
        metadata={"help": "Guidance scale for evaluation sampling."},
    )
    num_inference_steps: int = field(
        default=30,
        metadata={"help": "Number of timesteps for SDE."},
    )
    eval_freq: int = field(
        default=10,
        metadata={"help": "Evaluation frequency (in epochs). 0 for no evaluation."},
    )

    def __post_init__(self):
        if not self.resolution:
            logger.warning("`resolution` is not set, using default (512, 512).")
            self.resolution = (512, 512)
        elif isinstance(self.resolution, (list, tuple)):
            if len(self.resolution) == 1:
                self.resolution = (self.resolution[0], self.resolution[0])
            elif len(self.resolution) > 2:
                logger.warning(
                    f"`resolution` has {len(self.resolution)} elements, only using the first two: ({self.resolution[0]}, {self.resolution[1]})."
                )
                self.resolution = (self.resolution[0], self.resolution[1])
            else:  # len == 2
                self.resolution = (self.resolution[0], self.resolution[1])
        else:  # int
            self.resolution = (self.resolution, self.resolution)

        # height/width override
        if self.height is not None and self.resolution[0] != self.height:
            logger.warning(
                f"Both `resolution={self.resolution}` and `height={self.height}` are set. "
                f"Using height to override: ({self.height}, {self.resolution[1]})."
            )
            self.resolution = (self.height, self.resolution[1])
        if self.width is not None and self.resolution[1] != self.width:
            logger.warning(
                f"Both `resolution={self.resolution}` and `width={self.width}` are set. "
                f"Using width to override: ({self.resolution[0]}, {self.width})."
            )
            self.resolution = (self.resolution[0], self.width)

        # Final assignment
        self.height, self.width = self.resolution

    def to_dict(self) -> dict[str, Any]:
        return super().to_dict()


# ============================================================================
# Training Arguments Base Class
# ============================================================================


@dataclass
class TrainingArguments(ArgABC):
    r"""Base training arguments shared across all algorithms."""

    execution_contract: ClassVar[ExecutionContract] = ONLINE_EXECUTION_CONTRACT
    reward_gradient_fields: ClassVar[tuple[str, ...]] = ()
    sampler_selection_contract: ClassVar[SamplerSelectionContract] = FLEXIBLE_SAMPLER_SELECTION
    scheduler_requirement: ClassVar[SchedulerRequirement] = ANY_ROLLOUT_SCHEDULER_REQUIREMENT
    auto_align_batch_geometry: ClassVar[bool] = True
    fixed_auto_gradient_accumulation_steps: ClassVar[Optional[int]] = None
    fsdp1_activation_checkpointing_unsafe: ClassVar[bool] = False

    def get_reward_gradient_fields(self, args) -> tuple[str, ...]:
        """Return media available to the algorithm's differentiable feedback."""
        return self.reward_gradient_fields

    def get_sampler_selection_contract(self) -> SamplerSelectionContract:
        """Return the algorithm's sampler requirement for this configuration."""

        return type(self).sampler_selection_contract

    def default_replay_steps(self) -> list[int] | None:
        """Override the scheduler's automatic pool for an objective with its own step band."""
        return None

    def get_scheduler_requirement(self) -> SchedulerRequirement:
        """Return the algorithm's mathematical scheduler requirement for this configuration."""
        return type(self).scheduler_requirement

    # --- Trainer type ---
    trainer_type: str = field(
        default="grpo",
        metadata={"help": "Type of trainer to use."},
    )

    # --- Resolution ---
    resolution: Union[int, tuple[int, int], list[int]] = field(
        default=(512, 512),
        metadata={"help": "Resolution for sampling and training."},
    )
    height: Optional[int] = field(
        default=None,
        metadata={
            "help": "Height for sampling and training. If None, use the first element of `resolution`."
        },
    )
    width: Optional[int] = field(
        default=None,
        metadata={
            "help": "Width for sampling and training. If None, use the second element of `resolution`."
        },
    )
    num_frames: Optional[int] = field(
        default=None,
        metadata={"help": "Number of output frames for video-capable model sampling and training."},
    )
    frame_rate: Optional[float] = field(
        default=None,
        metadata={"help": "Output video frame rate for model sampling and training."},
    )

    # --- Sampling and training ---
    max_epochs: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Maximum acquisition cycles: rollout iterations for generation and complete "
                "dataloader epochs for dataset acquisition. The compatibility `epoch` counter "
                "runs from 0 through max_epochs - 1. "
                "None or a negative value means no limit (train until interrupted)."
            ),
        },
    )
    per_device_batch_size: int = field(
        default=1,
        metadata={"help": "Batch size per device for sampling and training."},
    )
    gradient_step_per_epoch: int = field(
        default=2,
        metadata={"help": "Number of gradient steps per epoch."},
    )
    max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "Maximum gradient norm for clipping."},
    )
    num_batches_per_epoch: int = field(init=False)
    gradient_accumulation_steps: Union[int, Literal["auto"]] = field(
        default="auto",
        metadata={
            "help": (
                "Number of backward passes before each optimizer step. "
                "'auto' derives from `gradient_step_per_epoch`. "
                "When set to an integer, `gradient_step_per_epoch` is ignored "
                "and this value is passed directly to Accelerator."
            )
        },
    )
    num_inner_epochs: int = field(
        default=1,
        metadata={"help": "Number of epochs for each inner loop optimization."},
    )
    group_size: int = field(
        default=1,
        metadata={"help": "Group size for GRPO sampling."},
    )
    unique_sample_num_per_epoch: int = field(
        default=8,
        metadata={"help": "Number of unique samples per group."},
    )
    # --- Sampling ---
    num_inference_steps: int = field(
        default=10,
        metadata={"help": "Number of timesteps for inference/SDE."},
    )
    guidance_scale: float = field(
        default=3.5,
        metadata={"help": "Guidance scale for sampling."},
    )

    # Read by `BaseAdapter._init_ref_parameters`, which every algorithm inherits, so it
    # belongs to every algorithm's arguments.
    ref_param_device: Literal["cpu", "cuda"] = field(
        default="cuda",
        metadata={"help": "Device to store reference model parameters."},
    )

    # --- Seed ---
    seed: int = field(
        default=42,
        metadata={"help": "Random seed."},
    )

    # --- Optimization ---
    learning_rate: float = field(
        default=1e-5,
        metadata={"help": "Initial learning rate."},
    )
    adam_weight_decay: float = field(
        default=1e-4,
        metadata={"help": "Weight decay for AdamW optimizer."},
    )
    adam_betas: tuple[float, float] = field(
        default=(0.9, 0.999),
        metadata={"help": "Betas for AdamW optimizer."},
    )
    adam_epsilon: float = field(
        default=1e-8,
        metadata={"help": "Epsilon for AdamW optimizer."},
    )
    enable_gradient_checkpointing: GradientCheckpointingPolicy = field(
        default=False,
        metadata={
            "help": "Bool for full/disabled gradient checkpointing, or a selective "
            "mapping with mode full, none, fraction, every_n, or layers."
        },
    )
    offload_samples_to_cpu: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, sample tensor fields are moved to CPU at the end of each "
                "sample() iteration and lazily reloaded per micro-batch in optimize(). "
                "Reduces sample()/optimize() GPU peak by ~num_batches_per_epoch x "
                "per_batch_size at the cost of one D2H per sample plus per-reward H2D "
                "(~100ms/epoch total). Required for large per-sample tensors (video "
                "models such as Wan); recommended for higher resolutions or larger "
                "batch sizes; safe to leave off for moderate-VRAM image models. "
                "See .agents/knowledge/topics/sample_lifecycle.md for details."
            ),
        },
    )

    # --- EMA (accessed by models/abc.py for all algorithms) ---
    ema_decay: float = field(
        default=0.995,
        metadata={"help": "Decay for EMA model. Set to 0 to disable EMA."},
    )
    ema_update_interval: int = field(
        default=10,
        metadata={"help": "Update EMA every N epochs."},
    )
    ema_device: Literal["cpu", "cuda"] = field(
        default="cuda",
        metadata={"help": "Device to store EMA model."},
    )
    ema_decay_schedule: Literal[
        "constant", "power", "linear", "piecewise_linear", "cosine", "warmup_cosine"
    ] = field(
        default="power",
        metadata={"help": "Decay schedule for EMA."},
    )

    # --- Latent storage precision ---
    latent_storage_dtype: Optional[Literal["bf16", "fp16", "fp32"]] = field(
        default="fp16",
        metadata={
            "help": (
                "Dtype for storing latents in trajectory. "
                "Default fp16 uses `float16`. It's recommended to use fp16 for both precision and memory efficiency. "
                "Options: bf16, fp16, fp32, None (use model-native dtype)."
            )
        },
    )

    # --- Optimize-loop sample ordering ---
    shuffle_samples: bool = field(
        default=True,
        metadata={
            "help": (
                "Shuffle before each inner optimize epoch. Batch-invariant adapters shuffle "
                "individual samples. Adapters whose batched forward depends on batch composition "
                "(they declare `requires_preserved_replay_batch_composition`, e.g. Bagel and "
                "FLUX.3) shuffle whole rollout packs instead, keeping each pack's samples and "
                "order, so every training micro-batch replays one rollout pack and the on-policy "
                "ratio stays exactly 1. False keeps the rollout order for every adapter."
            )
        },
    )
    reward_optimization_overlap: bool = field(
        default=False,
        metadata={
            "help": (
                "Overlap asynchronous runtime rewards with optimization of complete "
                "reward tiles. Supported trainers validate the required "
                "sampler, advantage, and replay-order constraints before model loading."
            )
        },
    )
    reward_optimization_overlap_mode: Literal["ordered", "ready"] = field(
        default="ready",
        metadata={
            "help": (
                "Tile scheduling for reward/optimization overlap. 'ordered' preserves "
                "rollout order; 'ready' consumes the lowest globally ready tile and may "
                "change optimizer order according to reward latency."
            )
        },
    )
    reward_optimization_overlap_poll_interval: float = field(
        default=0.05,
        metadata={
            "help": (
                "Initial seconds between distributed reward-readiness polls. "
                "Globally idle polls back off together and reset after progress."
            )
        },
    )

    def __post_init__(self):
        if type(self.reward_optimization_overlap) is not bool:
            raise TypeError(
                "reward_optimization_overlap must be bool, received "
                f"{type(self.reward_optimization_overlap).__name__}: "
                f"{self.reward_optimization_overlap!r}"
            )
        if self.reward_optimization_overlap_mode not in {"ordered", "ready"}:
            raise ValueError(
                "reward_optimization_overlap_mode must be 'ordered' or 'ready', received "
                f"{self.reward_optimization_overlap_mode!r}"
            )
        self.reward_optimization_overlap_poll_interval = float(
            self.reward_optimization_overlap_poll_interval
        )
        if (
            not math.isfinite(self.reward_optimization_overlap_poll_interval)
            or self.reward_optimization_overlap_poll_interval <= 0
        ):
            raise ValueError(
                "reward_optimization_overlap_poll_interval must be finite and > 0, received "
                f"{self.reward_optimization_overlap_poll_interval}"
            )
        self.enable_gradient_checkpointing = normalize_gradient_checkpointing_policy(
            self.enable_gradient_checkpointing
        )
        # Resolution standardization
        if not self.resolution:
            logger.warning("`resolution` is not set, using default (512, 512).")
            self.resolution = (512, 512)
        elif isinstance(self.resolution, (list, tuple)):
            if len(self.resolution) == 1:
                self.resolution = (self.resolution[0], self.resolution[0])
            elif len(self.resolution) > 2:
                logger.warning(
                    f"`resolution` has {len(self.resolution)} elements, only using the first two: ({self.resolution[0]}, {self.resolution[1]})."
                )
                self.resolution = (self.resolution[0], self.resolution[1])
            else:
                self.resolution = (self.resolution[0], self.resolution[1])
        else:
            self.resolution = (self.resolution, self.resolution)

        if self.height is not None and self.resolution[0] != self.height:
            logger.warning(
                f"Both `resolution={self.resolution}` and `height={self.height}` are set. "
                f"Using height to override: ({self.height}, {self.resolution[1]})."
            )
            self.resolution = (self.height, self.resolution[1])
        if self.width is not None and self.resolution[1] != self.width:
            logger.warning(
                f"Both `resolution={self.resolution}` and `width={self.width}` are set. "
                f"Using width to override: ({self.resolution[0]}, {self.width})."
            )
            self.resolution = (self.resolution[0], self.width)

        self.height, self.width = self.resolution

        self._initialize_batch_geometry()

        # Optimizer defaults
        # Explicit float() casts guard against scientific-notation values (e.g. 1e-4)
        # arriving as strings from non-standard config sources or future CLI overrides.
        self.adam_betas = (float(self.adam_betas[0]), float(self.adam_betas[1]))
        self.adam_weight_decay = float(self.adam_weight_decay)
        self.adam_epsilon = float(self.adam_epsilon)
        self.max_grad_norm = float(self.max_grad_norm)

        if self.learning_rate is None:
            if "lora" in self.trainer_type.lower():
                self.learning_rate = 1e-4
            else:
                self.learning_rate = 1e-5
            logger.info(
                f"`learning_rate` is not set, using default {self.learning_rate} for `{self.trainer_type}` training."
            )
        else:
            self.learning_rate = float(self.learning_rate)

    def _initialize_batch_geometry(self) -> None:
        """Initialize acquisition-specific batch fields without mixing samplers."""
        contract = getattr(type(self), "execution_contract", None)
        if not isinstance(contract, ExecutionContract):
            raise TypeError(
                f"training arguments {type(self).__name__}.execution_contract must be "
                f"ExecutionContract, got {type(contract).__name__}: {contract!r}"
            )
        if contract.acquisition is AcquisitionMode.DATASET:
            accumulation_steps = self.gradient_accumulation_steps
            if type(accumulation_steps) is not int:
                raise TypeError(
                    "dataset acquisition requires explicit integer "
                    "gradient_accumulation_steps >= 1, received "
                    f"{type(accumulation_steps).__name__}: {accumulation_steps!r}"
                )
            if accumulation_steps < 1:
                raise ValueError(
                    "dataset acquisition requires gradient_accumulation_steps >= 1, "
                    f"received {accumulation_steps}"
                )
            self._manual_gradient_accumulation_steps = True
            self.num_batches_per_epoch = 0
            return

        # Grouped generation geometry is finalized by Arguments after the sampler
        # strategy is resolved. These are only the pre-resolution placeholders.
        world_size = get_world_size()
        logger.info(f"World Size: {world_size}")

        sample_num_per_iteration = world_size * self.per_device_batch_size
        self.num_batches_per_epoch = (self.unique_sample_num_per_epoch * self.group_size) // max(
            1, sample_num_per_iteration
        )
        if self.gradient_accumulation_steps == "auto":
            self._manual_gradient_accumulation_steps = False
            self.gradient_accumulation_steps = self.compute_gradient_accumulation_steps(
                self.num_batches_per_epoch,
                # A placeholder: this runs during `training_args` construction, before
                # `Arguments` exists to say how many ranks tensor parallelism reserves.
                # `Arguments._recompute_derived_batch_quantities` overwrites both values
                # with the replica-counted ones for every generative path, and dataset
                # acquisition returned above with an explicit user value.
                data_parallel_size=world_size,
            )
        else:
            self._manual_gradient_accumulation_steps = True
            self.gradient_accumulation_steps = int(self.gradient_accumulation_steps)
            if self.gradient_accumulation_steps < 1:
                raise ValueError(
                    f"`gradient_accumulation_steps` must be >= 1, "
                    f"got {self.gradient_accumulation_steps}."
                )

    def compute_gradient_accumulation_steps(
        self,
        num_batches_per_epoch: int,
        *,
        data_parallel_size: int,
    ) -> int:
        """Compute gradient accumulation steps (before x num_train_timesteps).

        Default: the optimize loop iterates over all ``num_batches_per_epoch``
        sample batches, so ``GAS = num_batches_per_epoch / gradient_step_per_epoch``.
        ``num_batches_per_epoch`` already accounts for the replica count, so this
        implementation has no use for ``data_parallel_size``.

        Subclasses may override when their optimize loop iterates over a
        different number of batches than the sampling loop (e.g. DPO consumes
        K during pair formation, reducing the batch count) -- those need the
        replica count, which is why it is passed rather than read from the
        environment: under tensor parallelism the launched world is
        ``data_parallel_size * tp_size`` and only the caller knows ``tp_size``.
        """
        return max(1, num_batches_per_epoch // self.gradient_step_per_epoch)

    def validate_configuration(self, args: Arguments) -> None:
        """Validate algorithm requirements against normalized sibling configuration.

        Called after scheduler and sampler resolution, regardless of whether
        gradient accumulation is automatic, before runtime allocation.
        Subclasses use this hook for requirements that need more than training arguments.

        Args:
            args: The resolved parent configuration.
        """
        from ...contracts.scheduler import validate_scheduler_contract

        validate_scheduler_contract(args.scheduler_args, self)

    def validate_batch_geometry(self, args: Arguments) -> None:
        """Validate finalized batch and accumulation geometry after alignment.

        Args:
            args: Parent arguments object after batch-geometry alignment and
                gradient-accumulation derivation.
        """

    def validate_adapter_class(self, adapter_cls: type, config: Arguments) -> None:
        """Validate algorithm-specific compatibility against the resolved model adapter class.

        Args:
            adapter_cls: Resolved ``BaseAdapter`` subclass prior to weight loading.
            config: Normalized parent configuration.
        """

    def get_num_train_timesteps(self, args: Any) -> int:
        """Derive the number of backward terms per optimizer microbatch.

        This is a pure count used by accumulation and reward-tile geometry;
        cross-configuration admission belongs in ``validate_configuration``.
        Offline Monte Carlo timesteps averaged inside one backward still count as one.
        The `args` parameter is the parent `Arguments` object, giving access
        to sibling config groups like `scheduler_args` if needed.
        """
        return 1

    @property
    def requires_ref_model(self) -> bool:
        """Whether the algorithm requires maintaining reference model parameters.

        Defaults to True when ``kl_beta`` exists and is positive.
        Subclasses may override for custom semantics (e.g. always False for
        algorithms that never use a reference model, or always True for
        algorithms that need one regardless of KL).
        """
        return getattr(self, "kl_beta", 0) > 0.0

    def get_preprocess_guidance_scale(self) -> float:
        """Return the guidance_scale for data preprocessing.

        The preprocessing stage uses this to decide whether to encode
        negative prompts.  Base implementation returns ``self.guidance_scale``.
        Subclasses may override to account for optimizer-time CFG needs
        (e.g., DGPO ``kl_cfg``), ensuring negative prompts are always
        encoded when any stage might require them.
        """
        return self.guidance_scale

    @property
    def gradient_checkpointing_enabled(self) -> bool:
        """Return whether the normalized model-level policy checkpoints any block."""
        return gradient_checkpointing_enabled(self.enable_gradient_checkpointing)

    @classmethod
    def from_dict(cls, args_dict: Mapping[str, Any]):
        """Parse fields while keeping execution semantics algorithm-owned.

        Args:
            args_dict: User training configuration.

        Returns:
            Resolved training arguments instance.
        """
        if not isinstance(args_dict, Mapping):
            raise TypeError(
                "expected training arguments as a mapping, received "
                f"{type(args_dict).__name__}: {args_dict!r}"
            )
        explicit_extras = args_dict.get("extra_kwargs")
        if "execution_contract" in args_dict or (
            isinstance(explicit_extras, Mapping) and "execution_contract" in explicit_extras
        ):
            raise ValueError(
                "train.execution_contract is selected by trainer_type and cannot be configured"
            )
        return super().from_dict(dict(args_dict))

    def to_dict(self) -> dict[str, Any]:
        values = super().to_dict()
        values["enable_gradient_checkpointing"] = serialize_gradient_checkpointing_policy(
            self.enable_gradient_checkpointing
        )
        return values

    def __str__(self) -> str:
        """Pretty print configuration as YAML."""
        return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False, indent=2)

    def __repr__(self) -> str:
        """Same as __str__ for consistency."""
        return self.__str__()


# ============================================================================
# Shared Utilities
# ============================================================================


def require_config_bool(value: Any, name: str) -> bool:
    """Reject non-bool config values, including truthy strings from YAML or CLI."""
    if not isinstance(value, bool):
        raise TypeError(f"expected bool for {name}, got {type(value).__name__}: {value!r}")
    return value


def _standardize_clip_range(value, name: str) -> tuple[float, float]:
    """Convert a scalar to a symmetric (lo, hi) tuple, or validate a (lo, hi) sequence.

    Handles values that may arrive as strings (e.g. "1e-4" from YAML parsing)
    by explicitly casting to float.
    """
    if not isinstance(value, (tuple, list)):
        v = float(value)
        return (-abs(v), abs(v))
    lo, hi = float(value[0]), float(value[1])
    assert lo < hi, f"`{name}` lower bound must be less than upper bound, got ({lo}, {hi})."
    return (lo, hi)


def _standardize_timestep_range(value: Union[float, Tuple[float, float]]) -> Tuple[float, float]:
    """Convert float or tuple to ``(frac_lo, frac_hi)`` along denoising 1000->0.

    Fraction ``f`` maps to scheduler time ``1000 * (1 - f)``. Thus ``(0, 0.99)``
    corresponds to times from ``1000`` down to ``10``.
    """
    if not isinstance(value, (list, tuple)):
        result = (0.0, float(value))
    else:
        result = (float(value[0]), float(value[1]))
    assert (
        0 <= result[0] < result[1] <= 1.0
    ), f"`timestep_range` must satisfy 0 <= start < end <= 1, got {result}"
    return result
