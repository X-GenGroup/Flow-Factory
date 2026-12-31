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

import re
import sys
from pathlib import Path

import pytest

from flow_factory.trainers.registry import get_trainer_class, list_registered_trainers

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / "guidance/training/workflow"
sys.path.insert(0, str(ROOT / "scripts"))
from repo_checks.documents import table_rows


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _keys(cell: str) -> list[str]:
    keys = []
    for part in cell.split(","):
        match = re.fullmatch(r"`([a-z0-9_-]+)`", part.strip())
        assert match, f"Expected a backticked registry key in {cell!r}"
        keys.append(match[1])
    return keys


def _overlap_table(text: str) -> dict[str, tuple[str, ...]]:
    table = {}
    column = "Trainer (`trainer_type`)"
    for row in table_rows(text, column):
        layouts = tuple(sorted(_keys(row["Sampler layouts (`data.sampler_type`)"])))
        for name in _keys(row[column]):
            assert name not in table, f"Duplicate trainer {name}"
            table[name] = layouts
    return table


def test_workflow_guide_links_execution_mode_guides() -> None:
    main = _text(ROOT / "guidance/training/workflow.md")
    assert "## Execution Modes" in main
    for guide in ("async_reward.md", "reward_optimization_overlap.md"):
        assert (WORKFLOW / guide).is_file()
        assert f"](workflow/{guide})" in main


def test_rewards_guide_routes_async_execution_to_workflow_guides() -> None:
    rewards = _text(ROOT / "guidance/training/rewards.md")
    assert "](workflow/async_reward.md)" in rewards
    assert "](workflow/reward_optimization_overlap.md)" in rewards
    assert "reward_optimization_overlap_mode" not in rewards


def test_overlap_guide_lists_every_validated_requirement() -> None:
    overlap = " ".join(_text(WORKFLOW / "reward_optimization_overlap.md").split())
    for requirement in (
        "`async_reward: true`",
        "`device: cpu`",
        "`train.global_std: false`",
        "`train.num_inner_epochs: 1`",
        "`train.shuffle_samples: false`",
    ):
        assert requirement in overlap


def _builtins():
    for name, class_path in list_registered_trainers().items():
        if class_path.startswith("flow_factory.trainers."):
            yield name, get_trainer_class(name)


def _check_execution_table(text: str) -> None:
    expected = {}
    for name, trainer in _builtins():
        contract = trainer.execution_contract
        mode = (contract.acquisition.value, contract.feedback.value)
        expected.setdefault(mode, []).append(name)
    actual = {}
    for row in table_rows(text, "Acquisition"):
        (acquisition,) = _keys(row["Acquisition"])
        (feedback,) = _keys(row["Feedback"])
        mode = (acquisition, feedback)
        assert mode not in actual, f"Duplicate mode {mode}"
        actual[mode] = sorted(_keys(row["Trainers (`trainer_type`)"]))
    assert actual == {mode: sorted(names) for mode, names in expected.items()}


def test_workflow_covers_registered_execution_modes() -> None:
    _check_execution_table(_text(ROOT / "guidance/training/workflow.md"))


def test_execution_table_rejects_swapped_trainers() -> None:
    text = _text(ROOT / "guidance/training/workflow.md")
    swapped = text.replace("`swd`", "SWAP").replace("`itdm`", "`swd`").replace("SWAP", "`itdm`")
    with pytest.raises(AssertionError):
        _check_execution_table(swapped)


@pytest.mark.parametrize("bad_cell", ["`art`, sft", "`art` sft", "`art`, `art`"])
def test_overlap_table_rejects_partial_or_duplicate_entries(bad_cell):
    text = _text(WORKFLOW / "reward_optimization_overlap.md")
    with pytest.raises(AssertionError):
        _overlap_table(text.replace("`art`", bad_cell, 1))


def test_overlap_guide_support_table_matches_trainer_contracts() -> None:
    table = _overlap_table(_text(WORKFLOW / "reward_optimization_overlap.md"))
    expected = {}
    for name, trainer in _builtins():
        contract = trainer.reward_optimization_overlap_contract
        if contract.supported:
            expected[name] = tuple(sorted(contract.sampler_group_placements))
            assert set(contract.scheduling_modes) == {"ordered", "ready"}, name
    assert table == expected
