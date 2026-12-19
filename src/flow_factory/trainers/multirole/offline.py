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

"""Finite-dataloader multi-role TTUR scheduling bridge with exact-resume state."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, List, Optional

from ..distillation.distillation_runtime import log_distillation_metrics, run_role_phase

_STATE_VERSION = 1


@dataclass
class OfflineMultiRoleState:
    """Checkpointed TTUR cadence counter for finite offline multi-role training."""

    fake_steps_since_generator: int = 0
    max_fake_steps: Optional[int] = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": _STATE_VERSION,
            "fake_steps_since_generator": int(self.fake_steps_since_generator),
        }

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError(
                f"expected mapping for OfflineMultiRoleState, received {type(state).__name__}"
            )
        if state.get("version") != _STATE_VERSION:
            raise ValueError(
                f"expected OfflineMultiRoleState version {_STATE_VERSION}, "
                f"received {state.get('version')!r}"
            )
        count = state.get("fake_steps_since_generator")
        if type(count) is not int or count < 0:
            raise ValueError(
                f"expected non-negative int fake_steps_since_generator, received {count!r}"
            )
        if self.max_fake_steps is not None and count > self.max_fake_steps:
            raise ValueError(
                f"fake_steps_since_generator={count} must be <= "
                f"fake_update_frequency={self.max_fake_steps}"
            )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.validate_state_dict(state)
        self.fake_steps_since_generator = int(state["fake_steps_since_generator"])


def _require_step_bool(value: Any, role_name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(
            f"run_role_phase({role_name!r}) must return bool, "
            f"received {type(value).__name__}: {value!r}"
        )
    return value


@dataclass
class OfflineMultiRoleScheduler:
    """Buffer finite offline microbatches into GAS windows and dispatch role phases.

    Preserves finite epoch traversal semantics: incomplete trailing microbatches
    fewer than ``accumulation_steps`` are cleanly cleared at epoch boundaries so
    no role phase is ever left open across checkpoint boundaries. When a generator
    step skips on FP16 grad-scaler overflow, ``fake_steps_since_generator`` stays
    at ``fake_update_frequency`` (generator-pending) so the next window retries
    the generator directly without running extra fake updates or corrupting state.
    """

    accumulation_steps: int
    fake_update_frequency: int
    uses_fake_role: bool
    state: OfflineMultiRoleState = field(default_factory=OfflineMultiRoleState)
    _window: List[Any] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.accumulation_steps) is not int or self.accumulation_steps < 1:
            raise ValueError(
                f"expected accumulation_steps >= 1, received {self.accumulation_steps!r}"
            )
        if type(self.fake_update_frequency) is not int or self.fake_update_frequency < 1:
            raise ValueError(
                f"expected fake_update_frequency >= 1, received {self.fake_update_frequency!r}"
            )
        self.state.max_fake_steps = self.fake_update_frequency
        if self.state.fake_steps_since_generator > self.fake_update_frequency:
            raise ValueError(
                f"OfflineMultiRoleState.fake_steps_since_generator="
                f"{self.state.fake_steps_since_generator} must be <= "
                f"fake_update_frequency={self.fake_update_frequency}"
            )

    def reset_window(self) -> None:
        """Drop any incomplete microbatch buffer at an epoch boundary."""
        self._window.clear()

    def push_microbatch(
        self,
        trainer: Any,
        work_item: Any,
        *,
        generator_loss_fn: Callable[[Any], Any],
        fake_loss_fn: Optional[Callable[[Any], Any]] = None,
        on_generator_step: Optional[Callable[[], None]] = None,
    ) -> tuple[bool, bool]:
        """Accept one offline microbatch and run scheduled role phases when a GAS window completes.

        Advances TTUR counters and fires ``on_generator_step`` (e.g. generator EMA)
        strictly when the underlying ``run_role_phase`` reports an actual optimizer step.

        Returns:
            ``(ran_fake_step, ran_generator_step)`` flags for this microbatch.
        """
        self._window.append(work_item)
        if len(self._window) < self.accumulation_steps:
            return False, False

        window: Sequence[Any] = tuple(self._window)
        self._window.clear()

        if not self.uses_fake_role:
            gen_stepped = _require_step_bool(
                run_role_phase(trainer, "generator", window, generator_loss_fn),
                "generator",
            )
            if gen_stepped and on_generator_step is not None:
                on_generator_step()
            log_distillation_metrics(trainer)
            return False, gen_stepped

        if fake_loss_fn is None:
            raise ValueError(
                "OfflineMultiRoleScheduler requires fake_loss_fn when uses_fake_role=True"
            )
        fake_stepped = False
        if self.state.fake_steps_since_generator < self.fake_update_frequency:
            fake_stepped = _require_step_bool(
                run_role_phase(trainer, "fake", window, fake_loss_fn),
                "fake",
            )
            if fake_stepped:
                self.state.fake_steps_since_generator += 1

        ran_generator = False
        if self.state.fake_steps_since_generator >= self.fake_update_frequency:
            gen_stepped = _require_step_bool(
                run_role_phase(
                    trainer,
                    "generator",
                    window,
                    generator_loss_fn,
                    frozen_roles=("fake",),
                ),
                "generator",
            )
            if gen_stepped:
                self.state.fake_steps_since_generator = 0
                ran_generator = True
                if on_generator_step is not None:
                    on_generator_step()

        log_distillation_metrics(trainer)
        return fake_stepped, ran_generator
