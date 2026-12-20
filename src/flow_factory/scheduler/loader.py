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

# src/flow_factory/scheduler/loader.py
"""Scheduler loader.

Factory function to instantiate SDE schedulers from pipeline schedulers.
"""

from typing import Union

from diffusers.schedulers.scheduling_utils import SchedulerMixin

from ..hparams import SchedulerArguments
from ..utils.logger_utils import setup_logger
from .abc import SDESchedulerMixin
from .registry import get_solver_factory

logger = setup_logger(__name__)


def load_scheduler(
    pipeline_scheduler: SchedulerMixin,
    scheduler_args: SchedulerArguments,
) -> SDESchedulerMixin:
    """Create an SDE/ODE scheduler from a pipeline scheduler and scheduler args.

    Dispatches through the solver registry so solver selection stays decoupled
    from concrete scheduler classes.

    Args:
        pipeline_scheduler: Scheduler from pipeline.from_pretrained()
        scheduler_args: SchedulerArguments with solver and SDE/ODE config

    Returns:
        Custom scheduler instance

    Example:
        >>> pipe = DiffusionPipeline.from_pretrained("...")
        >>> sde_scheduler = load_scheduler(pipe.scheduler, scheduler_args)
    """
    factory = get_solver_factory(scheduler_args.solver)
    return factory(pipeline_scheduler, scheduler_args)
