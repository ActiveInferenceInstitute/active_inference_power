"""Check the two live pin references and preview updates on real files."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ".github/workflows/ci.yml"
DOCUMENTS = (".github/GNN.md", "docs/RUN_GUIDE.md")
SCRIPT = ROOT / "scripts" / "preview_setup_uv.py"
START = "<!-- power:setup-uv:start -->"
END = "<!-- power:setup-uv:end -->"


def _preview(root: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root)], capture_output=True
    )


def _workflow_pin() -> str:
    jobs = yaml.safe_load((ROOT / WORKFLOW).read_bytes())["jobs"]
    pins = [
        step["uses"].split("@")[1]
        for job in ("test", "gnn-conformance")
        for step in jobs[job]["steps"]
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    ]
    assert len(pins) == 2 and pins[0] == pins[1]
    assert re.fullmatch("[0-9a-f]{40}", pins[0])
    return pins[0]


def test_workflow_pins_setup_uv_to_one_sha() -> None:
    _workflow_pin()
    result = _preview(ROOT)
    assert result.returncode == 0, result.stderr or result.stdout
    assert not result.stdout


@pytest.mark.parametrize("document", DOCUMENTS)
def test_documented_setup_uv_sha_matches_workflow(document: str) -> None:
    text = (ROOT / document).read_text(encoding="utf-8")
    assert text.count(START) == text.count(END) == 1
    managed = text.split(START)[1].split(END)[0]
    assert "`astral-sh/setup-uv`" in managed
    assert re.findall(r"`([0-9a-f]{40})`", managed) == [_workflow_pin()]


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    for name in (WORKFLOW, *DOCUMENTS, "models/gnn-pin.json"):
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    return tmp_path


def test_preview_is_read_only_and_patch_is_idempotent(checkout: Path) -> None:
    old = _workflow_pin()
    new = ("a" if old[0] != "a" else "b") * 40
    ci = checkout / WORKFLOW
    updated = ci.read_text().replace("setup-uv@" + old, "setup-uv@" + new)
    updated += f"      - run: echo astral-sh/setup-uv@{old}\n"
    updated += f"      - uses: astral-sh/setup-uv-helper@{old}\n"
    ci.write_text(updated)
    parser = checkout / "models/gnn-pin.json"
    pin = parser.read_bytes()
    expected = {}
    for name in DOCUMENTS:
        doc = checkout / name
        historical = f"\nHistorical `astral-sh/setup-uv` used `{old}`.\n"
        text = historical + doc.read_text() + historical
        if name == DOCUMENTS[0]:
            text = text.replace("\n", "\r\n")
        doc.write_bytes(text.encode())
        before, active = text.split(START)
        expected[name] = (before + START + active.replace(old, new, 1)).encode()
    originals = [(checkout / name).read_bytes() for name in DOCUMENTS]
    result = _preview(checkout)
    assert result.returncode == 1 and not result.stderr
    assert originals == [(checkout / name).read_bytes() for name in DOCUMENTS]
    for option in (["--check"], []):
        subprocess.run(
            ["git", "apply", *option, "-"],
            input=result.stdout,
            cwd=checkout,
            check=True,
        )
    assert all((checkout / name).read_bytes() == expected[name] for name in DOCUMENTS)
    assert ci.read_text() == updated and parser.read_bytes() == pin
    repeated = _preview(checkout)
    assert repeated.returncode == 0 and not repeated.stdout and not repeated.stderr


@pytest.mark.parametrize(
    "replacement",
    [
        "astral-sh/setup-uv@" + "f" * 40,
        "astral-sh/setup-uv@main",
        "astral-sh/setup-uv@" + "d" * 41,
        "astral-sh/setup-uv-extra@main",
    ],
)
def test_invalid_workflow_has_no_patch(checkout: Path, replacement: str) -> None:
    ci = checkout / WORKFLOW
    uses = "astral-sh/setup-uv@" + _workflow_pin()
    ci.write_text(ci.read_text().replace(uses, replacement, 1))
    result = _preview(checkout)
    assert result.returncode == 2 and result.stderr and not result.stdout


@pytest.mark.parametrize(
    "problem", ["absent", "duplicate", "historical", "wrong-action", "fenced"]
)
def test_bad_second_reference_never_prints_a_partial_patch(
    checkout: Path, problem: str
) -> None:
    first, second = (checkout / name for name in DOCUMENTS)
    first.write_text(first.read_text().replace(_workflow_pin(), "b" * 40))
    doc = second.read_text()
    block = doc[doc.index(START) : doc.index(END) + len(END)]
    malformed = {
        "absent": "",
        "duplicate": block + "\n" + block,
        "historical": block.replace(END, f"Previously `{'c' * 40}`.\n{END}"),
        "wrong-action": block.replace("setup-uv`", "setup-uv-extra`"),
        "fenced": "```markdown\n" + block + "\n```",
    }
    second.write_text(doc.replace(block, malformed[problem]))
    result = _preview(checkout)
    assert result.returncode == 2 and result.stderr and not result.stdout


@pytest.mark.parametrize("scenario", ["duplicate-step", "duplicate-key", "missing-job"])
def test_ambiguous_or_missing_job_fails_closed(checkout: Path, scenario: str) -> None:
    ci = checkout / WORKFLOW
    uses = "uses: astral-sh/setup-uv@" + _workflow_pin()
    text = ci.read_text()
    if scenario == "missing-job":
        text = text.replace("gnn-conformance:", "other:")
    else:
        indent = "      - " if scenario == "duplicate-step" else "        "
        text = text.replace(uses, uses + "\n" + indent + uses, 1)
    ci.write_text(text)
    result = _preview(checkout)
    assert result.returncode == 2 and result.stderr and not result.stdout


def test_only_stale_guide_is_included(checkout: Path) -> None:
    doc = checkout / DOCUMENTS[0]
    original = doc.read_text()
    shortened = original[: original.index(END) + len(END)]
    doc.write_text(shortened.replace(_workflow_pin(), "c" * 40))
    result = _preview(checkout)
    assert result.returncode == 1 and not result.stderr
    assert DOCUMENTS[1].encode() not in result.stdout
    subprocess.run(["git", "apply", "-"], input=result.stdout, cwd=checkout, check=True)
    assert doc.read_text() == shortened
