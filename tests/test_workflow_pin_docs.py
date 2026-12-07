"""Real-file check that prose quoting CI action pins matches the workflow.

Dependabot bumps the SHA-pinned actions in ``.github/workflows/ci.yml``; the
documents that quote those SHAs must move with it instead of drifting.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
SETUP_UV_PIN = re.compile(r"astral-sh/setup-uv@([0-9a-f]{40})")
QUOTED_SHA = re.compile(r"`([0-9a-f]{40})`")


def _workflow_setup_uv_shas() -> set[str]:
    return set(SETUP_UV_PIN.findall(WORKFLOW.read_text(encoding="utf-8")))


def test_workflow_pins_setup_uv_to_one_sha() -> None:
    assert len(_workflow_setup_uv_shas()) == 1


@pytest.mark.parametrize("document", (".github/GNN.md", "docs/RUN_GUIDE.md"))
def test_documented_setup_uv_sha_matches_workflow(document: str) -> None:
    text = (ROOT / document).read_text(encoding="utf-8")
    anchor = text.index("astral-sh/setup-uv")
    quoted = QUOTED_SHA.findall(text[anchor : anchor + 200])
    assert quoted, f"{document} names setup-uv without its pinned SHA"
    assert set(quoted) == _workflow_setup_uv_shas()
