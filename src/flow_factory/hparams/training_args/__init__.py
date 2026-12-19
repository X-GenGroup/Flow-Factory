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

"""Training arguments for all algorithms.

This package is the public API; import algorithm arguments and the registry lookup
from it directly:

    from flow_factory.hparams.training_args import GRPOTrainingArguments
    from flow_factory.hparams.training_args import get_training_args_class
"""

from ..gradient_checkpointing import (
    GradientCheckpointingPolicy,
    GradientCheckpointingSpec,
)
from ._base import EvaluationArguments, TrainingArguments
from ._registry import get_training_args_class, list_registered_training_args
from .art import ARTTrainingArguments
from .awm import AWMTrainingArguments
from .crd import CRDTrainingArguments
from .dgpo import DGPOTrainingArguments
from .dmd2 import DMD2TrainingArguments
from .dpo import DPOTrainingArguments
from .dppo import DPPOTrainingArguments
from .draft import DRaFTTrainingArguments
from .drtune import DRTuneTrainingArguments
from .flowrdm import BackboneTapConfig, FlowRDMTrainingArguments
from .grpo import GRPOTrainingArguments
from .itdm import ITDMTrainingArguments
from .nft import NFTTrainingArguments
from .offline_dpo import OfflineDPOTrainingArguments
from .opd import DiffusionOPDTrainingArguments, TeacherConfig
from .pyramid_flow import PyramidFlowTrainingArguments
from .refl import ReFLTrainingArguments
from .sft import SFTTrainingArguments
from .swd import SwDTrainingArguments
from .tdm import TDMQuerySamplingPolicy, TDMTrainingArguments
from .tdm_r1 import TDMR1TrainingArguments

__all__ = [
    "EvaluationArguments",
    "TrainingArguments",
    "GradientCheckpointingPolicy",
    "GradientCheckpointingSpec",
    "GRPOTrainingArguments",
    "DPPOTrainingArguments",
    "NFTTrainingArguments",
    "ARTTrainingArguments",
    "BackboneTapConfig",
    "FlowRDMTrainingArguments",
    "ReFLTrainingArguments",
    "DRaFTTrainingArguments",
    "DRTuneTrainingArguments",
    "AWMTrainingArguments",
    "DPOTrainingArguments",
    "DGPOTrainingArguments",
    "DMD2TrainingArguments",
    "ITDMTrainingArguments",
    "TDMTrainingArguments",
    "TDMQuerySamplingPolicy",
    "TDMR1TrainingArguments",
    "CRDTrainingArguments",
    "DiffusionOPDTrainingArguments",
    "SFTTrainingArguments",
    "PyramidFlowTrainingArguments",
    "SwDTrainingArguments",
    "OfflineDPOTrainingArguments",
    "TeacherConfig",
    "get_training_args_class",
    "list_registered_training_args",
]
