"""Provenance and lifecycle contracts for the measured quality producer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts.artifacts import artifact_record, sha256_file
from scripts.generate_quality_report import (
    _coverage_percentages,
    _invalidate_existing_manifest_before_quality,
    _passes_quality_gate,
    _record_quality_manifest,
    QUALITY_INPUT_DIRECTORIES,
    QUALITY_INPUT_ROOT_FILES,
    quality_input_paths,
    quality_input_sha256,
    validate_quality_input_provenance,
)


def _quality_report(digest: str) -> dict[str, object]:
    return {
        "schema_version": "2.0",
        "test_count": 1,
        "line_coverage_pct": 100.0,
        "branch_coverage_pct": 100.0,
        "coverage_gate_pct": 95.0,
        "branch_coverage_gate_pct": 95.0,
        "quality_pass": True,
        "quality_input_sha256": digest,
        "pytest_exit_code": 0,
        "command": "python -m pytest tests/",
    }


def _write_quality_input_tree(project_root: Path) -> None:
    """Create real authored inputs for byte/path provenance checks only."""
    for directory in QUALITY_INPUT_DIRECTORIES:
        (project_root / directory).mkdir(parents=True, exist_ok=True)
    for relative in QUALITY_INPUT_ROOT_FILES:
        (project_root / relative).write_text(f"# {relative}\n", encoding="utf-8")
    source_root = Path(__file__).resolve().parent.parent
    for relative in (
        "models/gnn-pin.json",
        "models/reference_action_loop.gnn.md",
        "models/sequential_evidence_agent.gnn.md",
    ):
        destination = project_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source_root / relative).read_bytes())


def test_real_producer_rejects_low_line_coverage_despite_combined_pass(
    tmp_path: Path,
) -> None:
    """Run the producer on a measured module with one uncovered return line."""
    _write_quality_input_tree(tmp_path)
    project = Path(__file__).resolve().parents[1]
    command = tmp_path / "scripts" / "generate_quality_report.py"
    shutil.copyfile(project / "scripts" / command.name, command)
    module = tmp_path / "src" / "active_inference_power"
    module.mkdir()
    (module / "__init__.py").touch()
    (module / "tally.py").write_text(
        "def count_bits(n):\n"
        "    count = 0\n"
        + "".join(f"    if n & {1 << i}:\n        count += 1\n" for i in range(6))
        + "    return count\n\ndef untouched():\n    return -1\n",
        encoding="utf-8",
    )
    (tmp_path / "tests/test_tally.py").write_text(
        "from active_inference_power.tally import count_bits\n\n"
        "def test_all_patterns():\n"
        "    for n in range(64):\n"
        "        assert count_bits(n) == n.bit_count()\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n', encoding="utf-8"
    )
    # The CLI uses the actual project schema and artifact helpers. Its child
    # pytest measures only the temporary package, independently of this suite.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COV_CORE_", "COVERAGE_", "PYTEST_"))
    }
    env["PYTHONPATH"] = str(project)
    result = subprocess.run(
        [sys.executable, str(command)], cwd=tmp_path, env=env, capture_output=True
    )
    raw = json.loads((tmp_path / "output/coverage.json").read_bytes())["totals"]
    report = json.loads((tmp_path / "output/quality.json").read_bytes())
    assert (raw["covered_lines"], raw["num_statements"]) == (16, 17)
    assert (raw["covered_branches"], raw["num_branches"]) == (12, 12)
    assert raw["percent_covered"] == pytest.approx(100 * 28 / 29)
    assert report["test_count"] == 1 and report["pytest_exit_code"] == 0
    assert report["line_coverage_pct"] == pytest.approx(100 * 16 / 17)
    assert report["branch_coverage_pct"] == 100.0
    assert report["quality_pass"] is False and result.returncode == 1
    validate_quality_input_provenance(report, project_root=tmp_path)


@pytest.mark.parametrize("key", [
    "covered_lines", "num_statements", "covered_branches", "num_branches"
])
@pytest.mark.parametrize("invalid", [None, True, 1.5, -1])
def test_invalid_coverage_counts_are_rejected(key: str, invalid: object) -> None:
    totals: dict[str, object] = {
        "covered_lines": 19, "num_statements": 20,
        "covered_branches": 38, "num_branches": 40,
    }
    assert _coverage_percentages(totals) == (95.0, 95.0)
    if invalid is None:
        del totals[key]
    else:
        totals[key] = invalid
    with pytest.raises(ValueError, match="coverage counts"):
        _coverage_percentages(totals)


@pytest.mark.parametrize("covered,total", [(1, 0), (0, 0), (21, 20)])
def test_impossible_or_undefined_coverage_is_rejected(covered: int, total: int) -> None:
    with pytest.raises(ValueError, match="coverage counts"):
        _coverage_percentages({
            "covered_lines": covered, "num_statements": total,
            "covered_branches": 19, "num_branches": 20,
        })
    with pytest.raises(ValueError, match="coverage counts"):
        _coverage_percentages({
            "covered_lines": 19, "num_statements": 20,
            "covered_branches": covered, "num_branches": total,
        })


def test_quality_pass_requires_real_collection_and_both_coverage_gates() -> None:
    assert _passes_quality_gate(
        test_count=1,
        pytest_exit_code=0,
        line_coverage_pct=95.0,
        branch_coverage_pct=95.0,
    )
    assert not _passes_quality_gate(
        test_count=0,
        pytest_exit_code=0,
        line_coverage_pct=100.0,
        branch_coverage_pct=100.0,
    )
    assert not _passes_quality_gate(
        test_count=1,
        pytest_exit_code=0,
        line_coverage_pct=94.9,
        branch_coverage_pct=100.0,
    )
    assert not _passes_quality_gate(
        test_count=1,
        pytest_exit_code=0,
        line_coverage_pct=100.0,
        branch_coverage_pct=94.9,
    )
    assert not _passes_quality_gate(
        test_count=1,
        pytest_exit_code=1,
        line_coverage_pct=100.0,
        branch_coverage_pct=100.0,
    )


def test_quality_input_witness_is_path_bound_and_tracks_test_harness_changes(
    tmp_path: Path,
) -> None:
    _write_quality_input_tree(tmp_path)
    (tmp_path / "src" / "active_inference_power").mkdir(exist_ok=True)
    (tmp_path / "tests" / "fixtures").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts" / "generate_quality_report.py").write_text(
        "# runner\n", encoding="utf-8"
    )
    test_path = tmp_path / "tests" / "test_real.py"
    test_path.write_text("def test_real():\n    assert True\n", encoding="utf-8")
    fixture = tmp_path / "tests" / "fixtures" / "input.txt"
    fixture.write_text("first\n", encoding="utf-8")
    source_path = tmp_path / "src" / "active_inference_power" / "domain.py"
    source_path.write_text("VALUE = 1\n", encoding="utf-8")
    script_path = tmp_path / "scripts" / "non_generator_helper.py"
    script_path.write_text("VALUE = 1\n", encoding="utf-8")
    example_path = tmp_path / "examples" / "example.py"
    example_path.write_text("VALUE = 1\n", encoding="utf-8")
    documentation_path = tmp_path / "docs" / "contract.md"
    documentation_path.write_text("first\n", encoding="utf-8")
    manuscript_path = tmp_path / "docs" / "manuscript" / "section.md"
    manuscript_path.parent.mkdir(exist_ok=True)
    manuscript_path.write_text("first\n", encoding="utf-8")
    data_path = tmp_path / "data" / "fixture.csv"
    data_path.write_text("x\n1\n", encoding="utf-8")

    included = {
        path.relative_to(tmp_path).as_posix() for path in quality_input_paths(tmp_path)
    }
    assert {
        "scripts/non_generator_helper.py",
        "examples/example.py",
        "docs/contract.md",
        "docs/manuscript/section.md",
        "data/fixture.csv",
        "models/gnn-pin.json",
        "models/reference_action_loop.gnn.md",
        "models/sequential_evidence_agent.gnn.md",
    } <= included

    first = quality_input_sha256(tmp_path)
    assert validate_quality_input_provenance(
        {"quality_input_sha256": first}, project_root=tmp_path
    ) == first

    fixture.write_text("changed\n", encoding="utf-8")
    assert quality_input_sha256(tmp_path) != first
    with pytest.raises(ValueError, match="quality-input provenance mismatch"):
        validate_quality_input_provenance(
            {"quality_input_sha256": first}, project_root=tmp_path
        )

    second = quality_input_sha256(tmp_path)
    source_path.write_text("VALUE = 2\n", encoding="utf-8")
    assert quality_input_sha256(tmp_path) != second
    with pytest.raises(ValueError, match="quality-input provenance mismatch"):
        validate_quality_input_provenance(
            {"quality_input_sha256": second}, project_root=tmp_path
        )

    third = quality_input_sha256(tmp_path)
    for path in (
        script_path,
        example_path,
        documentation_path,
        manuscript_path,
        data_path,
    ):
        path.write_text("changed\n", encoding="utf-8")
        assert quality_input_sha256(tmp_path) != third
        third = quality_input_sha256(tmp_path)


@pytest.mark.parametrize(
    "relative",
    (
        "models/gnn-pin.json",
        "models/reference_action_loop.gnn.md",
        "models/sequential_evidence_agent.gnn.md",
    ),
    ids=("pin", "reference-spec", "sequential-spec"),
)
def test_quality_input_witness_rejects_changed_model_bytes(
    tmp_path: Path, relative: str,
) -> None:
    _write_quality_input_tree(tmp_path)
    initial = quality_input_sha256(tmp_path)
    report = {"quality_input_sha256": initial}
    path = tmp_path / relative
    original = path.read_bytes()

    path.write_bytes(original + b"\n")
    assert quality_input_sha256(tmp_path) != initial
    with pytest.raises(ValueError, match="quality-input provenance mismatch"):
        validate_quality_input_provenance(report, project_root=tmp_path)

    path.write_bytes(original)
    assert validate_quality_input_provenance(report, project_root=tmp_path) == initial


@pytest.mark.parametrize("mutation", ("add", "delete", "rename"))
def test_quality_input_witness_rejects_model_membership_changes(
    tmp_path: Path, mutation: str,
) -> None:
    _write_quality_input_tree(tmp_path)
    initial = quality_input_sha256(tmp_path)
    report = {"quality_input_sha256": initial}
    original_path = tmp_path / "models" / "reference_action_loop.gnn.md"
    original = original_path.read_bytes()
    other_path = original_path.with_name("another_model.gnn.md")

    if mutation == "add":
        other_path.write_bytes(original)
    elif mutation == "delete":
        original_path.unlink()
    else:
        original_path.rename(other_path)
    assert quality_input_sha256(tmp_path) != initial
    with pytest.raises(ValueError, match="quality-input provenance mismatch"):
        validate_quality_input_provenance(report, project_root=tmp_path)

    if mutation == "add":
        other_path.unlink()
    elif mutation == "delete":
        original_path.write_bytes(original)
    else:
        other_path.rename(original_path)
    assert validate_quality_input_provenance(report, project_root=tmp_path) == initial


def test_quality_input_witness_excludes_generated_outputs_and_model_caches(
    tmp_path: Path,
) -> None:
    _write_quality_input_tree(tmp_path)
    initial = quality_input_sha256(tmp_path)
    report = {"quality_input_sha256": initial}
    for relative in (
        "output/quality.json",
        "build/package.whl",
        ".venv/lib/site.py",
        ".pytest_cache/v/cache/nodeids",
        "src/active_inference_power.egg-info/SOURCES.txt",
        "models/__pycache__/cached.py",
        "models/cached.pyc",
        "models/.DS_Store",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        for contents in ("first\n", "changed\n"):
            path.write_text(contents, encoding="utf-8")
            assert validate_quality_input_provenance(
                report, project_root=tmp_path
            ) == initial


def test_quality_input_witness_requires_models_directory(tmp_path: Path) -> None:
    _write_quality_input_tree(tmp_path)
    initial = quality_input_sha256(tmp_path)
    (tmp_path / "models").rename(tmp_path / "removed-models")
    with pytest.raises(
        FileNotFoundError, match="authored input directory is missing: .*models"
    ):
        validate_quality_input_provenance(
            {"quality_input_sha256": initial}, project_root=tmp_path
        )


def test_quality_refresh_revokes_completion_before_replacing_quality_evidence(
    tmp_path: Path,
) -> None:
    quality_path = tmp_path / "quality.json"
    quality_path.write_text(json.dumps(_quality_report("a" * 64)), encoding="utf-8")
    html_path = tmp_path / "web" / "index.html"
    html_path.parent.mkdir()
    html_path.write_text("old render\n", encoding="utf-8")
    manifest = {
        "schema_version": "2.0",
        "run_id": "prior-run",
        "complete": True,
        "config_sha256": "b" * 64,
        "artifacts": {
            "quality": artifact_record(
                quality_path, tmp_path, "quality_report", root_label="output"
            ),
            "rendered_html": artifact_record(
                html_path, tmp_path, "rendered_html", root_label="output"
            ),
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    refreshed = _invalidate_existing_manifest_before_quality(tmp_path)
    assert refreshed is not None
    revoked = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert revoked["complete"] is False
    assert revoked["validation_pending"] == [
        "quality.json",
        "manuscript_hydration",
        "publication_render",
        "release_finalization",
    ]
    assert set(revoked["artifacts"]) == {"quality"}

    replacement = _quality_report("c" * 64)
    quality_path.write_text(json.dumps(replacement), encoding="utf-8")
    pending = _record_quality_manifest(tmp_path, refreshed, replacement)
    persisted = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert pending == [
        "manuscript_hydration",
        "publication_render",
        "release_finalization",
    ]
    assert persisted["complete"] is False
    assert persisted["artifacts"]["quality"]["sha256"] == sha256_file(quality_path)
