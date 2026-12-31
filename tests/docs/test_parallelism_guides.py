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

"""Keep the user-facing parallelism inventory aligned with the live registries."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from repo_checks.core import Repository
from repo_checks.documents import MARKDOWN
from repo_checks.registries import check_registries


def _inventory(text, column):
    """Read one named column from actual Markdown tables, including grouped model IDs."""
    keys = []
    matches = 0
    index = None
    row = None
    for token in MARKDOWN.parse(text):
        if token.type == "table_open":
            index = None
        elif token.type == "thead_open":
            in_header = True
        elif token.type == "thead_close":
            in_header = False
        elif token.type == "tr_open":
            row = []
        elif token.type == "inline" and row is not None:
            row.append(token.content.strip())
        elif token.type == "tr_close":
            if in_header and column in row:
                index = row.index(column)
                matches += 1
            elif index is not None:
                keys.extend(key.strip().strip("`") for key in row[index].split(","))
            row = None
    assert matches == 1, f"Expected one table headed by {column}"
    return sorted(keys)


@pytest.mark.parametrize(
    "registry,page,column,label",
    [
        ("model", "guidance/parallelism/models.md", "Registry key", "model adapters"),
        ("trainer", "guidance/parallelism/algorithms.md", "Trainer", "trainers"),
        ("trainer", "README.md", "`trainer_type`", "trainers"),
    ],
)
def test_parallelism_guide_accounts_for_every_registered_key(registry, page, column, label):
    view = Repository(ROOT)
    keys = check_registries(view)[registry]
    assert not view.findings
    text = (ROOT / page).read_text()
    assert _inventory(text, column) == sorted(keys), page
    assert re.search(rf"\b{len(keys)} registered {label}\b", text)


def test_inventory_does_not_count_prose_or_code_and_preserves_duplicates():
    text = """| Trainer | Input |
|---|---|
| `a` | `b` |
| `a` | generated |

See `b` in the following example.

```
| Trainer | Input |
|---|---|
| `b` | generated |
```
"""
    assert _inventory(text, "Trainer") == ["a", "a"]
