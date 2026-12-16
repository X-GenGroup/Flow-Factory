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

"""Configuration for online representation distribution matching."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from ...contracts.sampler import (
    RANK_LOCAL_SAMPLER_SELECTION,
    SamplerSelectionContract,
    get_sampler_layout_contract,
)
from ._base import TrainingArguments

if TYPE_CHECKING:
    from ..args import Arguments

StreamKind = Literal["image", "text", "video", "audio", "reference", "joint"]
PoolKind = Literal["none", "mean", "adaptive_grid"]

VALID_STREAM_KINDS: frozenset[str] = frozenset(
    {"image", "text", "video", "audio", "reference", "joint"}
)
VALID_POOL_KINDS: frozenset[str] = frozenset({"none", "mean", "adaptive_grid"})
_TAP_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "stream",
        "sigma",
        "layer",
        "depth",
        "stack",
        "token_limit",
        "layer_norm",
        "pool",
        "grid",
        "weight",
    }
)


def _require_real(value: Any, name: str) -> float:
    """Validate a finite non-boolean real scalar and coerce it to ``float``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"expected real number for {name}, received {type(value).__name__}: {value!r}"
        )
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{name} must be finite, received {value!r}")
    return resolved


def _require_positive_int(value: Any, name: str) -> int:
    """Validate a strictly positive exact integer."""
    if type(value) is not int:
        raise TypeError(f"expected int for {name}, received {type(value).__name__}: {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, received {value!r}")
    return value


@dataclass(frozen=True)
class BackboneTapConfig:
    """Describe one user-selected frozen backbone representation tap.

    Exactly one of ``layer`` (exact integer index, negative allowed) or ``depth``
    (relative fraction in ``[0.0, 1.0]``) must be provided so YAML configs cannot
    confuse layer index ``1`` with relative depth ``1.0``.
    """

    stream: StreamKind
    sigma: float
    layer: int | None = None
    depth: float | None = None
    stack: str | None = None
    token_limit: int | None = None
    layer_norm: bool = False
    pool: PoolKind = "none"
    grid: int | tuple[int, ...] | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.stream, str) or self.stream not in VALID_STREAM_KINDS:
            raise ValueError(
                f"invalid BackboneTapConfig.stream {self.stream!r}; "
                f"expected one of {sorted(VALID_STREAM_KINDS)}"
            )
        sigma = _require_real(self.sigma, "BackboneTapConfig.sigma")
        if not (0.0 < sigma < 1.0):
            raise ValueError(f"BackboneTapConfig.sigma must lie in (0, 1), received {sigma!r}")
        object.__setattr__(self, "sigma", sigma)

        if (self.layer is None) == (self.depth is None):
            raise ValueError(
                "BackboneTapConfig requires exactly one of 'layer' (exact int) or "
                f"'depth' (relative float in [0, 1]); received layer={self.layer!r}, depth={self.depth!r}"
            )
        if self.layer is not None and type(self.layer) is not int:
            raise TypeError(
                f"expected int for BackboneTapConfig.layer, received "
                f"{type(self.layer).__name__}: {self.layer!r}"
            )
        if self.depth is not None:
            depth = _require_real(self.depth, "BackboneTapConfig.depth")
            if not (0.0 <= depth <= 1.0):
                raise ValueError(f"BackboneTapConfig.depth must lie in [0, 1], received {depth!r}")
            object.__setattr__(self, "depth", depth)

        if self.stack is not None:
            if not isinstance(self.stack, str) or not self.stack.strip():
                raise ValueError(
                    f"BackboneTapConfig.stack must be a non-empty string or None, received {self.stack!r}"
                )
            object.__setattr__(self, "stack", self.stack.strip())

        if self.token_limit is not None:
            _require_positive_int(self.token_limit, "BackboneTapConfig.token_limit")

        if type(self.layer_norm) is not bool:
            raise TypeError(
                f"expected bool for BackboneTapConfig.layer_norm, received "
                f"{type(self.layer_norm).__name__}: {self.layer_norm!r}"
            )

        if not isinstance(self.pool, str) or self.pool not in VALID_POOL_KINDS:
            raise ValueError(
                f"invalid BackboneTapConfig.pool {self.pool!r}; "
                f"expected one of {sorted(VALID_POOL_KINDS)}"
            )

        if self.pool == "adaptive_grid":
            if self.token_limit is not None:
                raise ValueError(
                    "BackboneTapConfig.token_limit cannot be combined with pool='adaptive_grid'"
                )
            if self.grid is None:
                raise ValueError("BackboneTapConfig.grid is required when pool='adaptive_grid'")
            if type(self.grid) is int:
                _require_positive_int(self.grid, "BackboneTapConfig.grid")
            elif isinstance(self.grid, (list, tuple)) and len(self.grid) > 0:
                normalized = tuple(
                    _require_positive_int(dim, f"BackboneTapConfig.grid[{index}]")
                    for index, dim in enumerate(self.grid)
                )
                object.__setattr__(self, "grid", normalized)
            else:
                raise ValueError(
                    "BackboneTapConfig.grid must be a positive int or non-empty sequence of "
                    f"positive ints, received {self.grid!r}"
                )
        elif self.grid is not None:
            raise ValueError(
                f"BackboneTapConfig.grid is only valid when pool='adaptive_grid', "
                f"received pool={self.pool!r}, grid={self.grid!r}"
            )

        weight = _require_real(self.weight, "BackboneTapConfig.weight")
        if weight <= 0.0:
            raise ValueError(f"BackboneTapConfig.weight must be > 0, received {weight!r}")
        object.__setattr__(self, "weight", weight)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BackboneTapConfig":
        """Parse one tap specification from a YAML/JSON mapping."""
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"expected mapping for flowrdm_backbone_taps entry, received "
                f"{type(raw).__name__}: {raw!r}"
            )
        unknown = sorted(set(raw) - _TAP_CONFIG_KEYS)
        if unknown:
            raise ValueError(
                f"unknown keys in BackboneTapConfig: {unknown}; "
                f"allowed keys are {sorted(_TAP_CONFIG_KEYS)}"
            )
        return cls(**raw)

    def to_identity_dict(self, *, resolved_stack: str, resolved_layer: int) -> dict[str, Any]:
        """Return a JSON-serializable canonical identity record for exact resume."""
        grid = list(self.grid) if isinstance(self.grid, tuple) else self.grid
        return {
            "stack": resolved_stack,
            "stream": self.stream,
            "layer": resolved_layer,
            "sigma": self.sigma,
            "token_limit": self.token_limit,
            "layer_norm": self.layer_norm,
            "pool": self.pool,
            "grid": grid,
            "weight": self.weight,
        }


def _coerce_backbone_taps(raw: Any) -> tuple[BackboneTapConfig, ...]:
    """Parse ``flowrdm_backbone_taps`` from YAML lists, tuples, or configs."""
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise TypeError(
            "expected list or tuple of tap mappings for flowrdm_backbone_taps, "
            f"received {type(raw).__name__}: {raw!r}"
        )
    parsed: list[BackboneTapConfig] = []
    for index, entry in enumerate(raw):
        if isinstance(entry, BackboneTapConfig):
            parsed.append(entry)
        elif isinstance(entry, Mapping):
            parsed.append(BackboneTapConfig.from_dict(entry))
        else:
            raise TypeError(
                f"expected BackboneTapConfig or mapping at flowrdm_backbone_taps[{index}], "
                f"received {type(entry).__name__}: {entry!r}"
            )
    return tuple(parsed)


@dataclass
class FlowRDMTrainingArguments(TrainingArguments):
    """Replay velocities against reward-weighted endpoint directions."""

    sampler_selection_contract: ClassVar[SamplerSelectionContract] = RANK_LOCAL_SAMPLER_SELECTION
    trainer_type: Literal["flowrdm"] = "flowrdm"
    group_size: int = 4
    ema_decay: float = 0.0
    latent_storage_dtype: str = "float32"
    gradient_step_per_epoch: int = 2
    global_std: bool = False
    advantage_aggregation: Literal["sum", "gdpo"] = "sum"
    flowrdm_kernel: Literal["gaussian", "linear"] = "gaussian"
    flowrdm_latent_weight: float = 1.0
    flowrdm_backbone_taps: tuple[BackboneTapConfig, ...] = field(default_factory=tuple)
    flowrdm_feature_normalization: Literal["joint", "per_tap"] = "joint"
    flowrdm_bandwidth_multiplier: float = 0.5
    flowrdm_guidance_scale: float = 1.0
    flowrdm_kl_threshold: float = 1e-5
    flowrdm_reference_noise_level: float = 0.8
    flowrdm_feature_batch_size: int = 2
    flowrdm_restore_zero_signal: bool = False

    @property
    def requires_ref_model(self) -> bool:
        """Declare the frozen base weights whenever backbone taps are configured."""
        return bool(self.flowrdm_backbone_taps)

    def __post_init__(self) -> None:
        if self.trainer_type != "flowrdm":
            raise ValueError("FlowRDMTrainingArguments requires trainer_type='flowrdm'")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError(f"FlowRDM requires group_size >= 2, received {self.group_size!r}")
        if self.flowrdm_kernel not in {"gaussian", "linear"}:
            raise ValueError(f"Invalid FlowRDM kernel {self.flowrdm_kernel!r}")
        self.flowrdm_latent_weight = _require_real(
            self.flowrdm_latent_weight, "flowrdm_latent_weight"
        )
        if self.flowrdm_latent_weight < 0.0:
            raise ValueError(
                f"flowrdm_latent_weight must be >= 0, received {self.flowrdm_latent_weight!r}"
            )
        self.flowrdm_backbone_taps = _coerce_backbone_taps(self.flowrdm_backbone_taps)
        if self.flowrdm_latent_weight == 0.0 and not self.flowrdm_backbone_taps:
            raise ValueError(
                "FlowRDM requires at least one representation: set flowrdm_latent_weight > 0 "
                "or provide one or more entries in flowrdm_backbone_taps"
            )
        if self.flowrdm_feature_normalization not in {"joint", "per_tap"}:
            raise ValueError(
                f"Invalid flowrdm_feature_normalization {self.flowrdm_feature_normalization!r}; "
                "expected 'joint' or 'per_tap'"
            )
        _require_positive_int(self.flowrdm_feature_batch_size, "flowrdm_feature_batch_size")
        for name in (
            "flowrdm_bandwidth_multiplier",
            "flowrdm_guidance_scale",
            "flowrdm_kl_threshold",
            "flowrdm_reference_noise_level",
        ):
            value = _require_real(getattr(self, name), name)
            if value <= 0.0:
                raise ValueError(f"{name} must be finite and positive, received {value!r}")
            setattr(self, name, value)
        super().__post_init__()

    def validate_configuration(self, args: "Arguments") -> None:
        """Require complete groups, replayable velocities, and valid backbone taps."""
        if not get_sampler_layout_contract(args.data_args.sampler_type).groups_are_rank_local:
            raise ValueError("FlowRDM requires a rank_local/group_contiguous sampler")
        if args.acceleration_args.rollout:
            raise ValueError("FlowRDM requires identical rollout and replay model forwards")
        args.scheduler_args.validate_replay_selection(self.num_inference_steps)
        if self.flowrdm_backbone_taps:
            # Circular import guard: models.abc imports hparams at module load time.
            from ...models.backbone_features import validate_backbone_taps_for_adapter_class
            from ...models.registry import get_model_adapter_class

            adapter_cls = get_model_adapter_class(args.model_args.model_type)
            validate_backbone_taps_for_adapter_class(adapter_cls, self.flowrdm_backbone_taps)

    def get_num_train_timesteps(self, args: "Arguments") -> int:
        return args.scheduler_args.get_num_replay_steps(self.num_inference_steps)
