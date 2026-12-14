#!/usr/bin/env python3
"""Preview the documentation patch for the setup-uv action without writing files."""

from __future__ import annotations

import argparse
import difflib
from pathlib import Path
import re
import sys
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DOCS = (".github/GNN.md", "docs/RUN_GUIDE.md")
ACTION = "astral-sh/setup-uv"
START = "<!-- power:setup-uv:start -->"
END = "<!-- power:setup-uv:end -->"
REFERENCE = re.compile(
    rf"^{START}\r?\nThe workflow pins `{ACTION}` to\r?\n"
    rf"`([0-9a-f]{{40}})`\.\r?\n{END}\r?$",
    re.MULTILINE,
)


class _UniqueLoader(yaml.SafeLoader):
    """Reject shadowed jobs or uses keys instead of trusting the last one."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("duplicate YAML keys in workflow")
        return result


def workflow_pin(root: Path) -> str:
    data = yaml.load(
        (root / ".github/workflows/ci.yml").read_bytes(), Loader=_UniqueLoader
    )
    jobs = data["jobs"]
    pins = set()
    for name, job in jobs.items():
        steps = job.get("steps", [])
        refs = [step["uses"] for step in steps if "uses" in step]
        matches = [ref for ref in refs if ref.partition("@")[0] == ACTION]
        if not matches and name not in {"test", "gnn-conformance"}:
            continue
        if len(matches) != 1 or not re.fullmatch(
            rf"{ACTION}@[0-9a-f]{{40}}", matches[0]
        ):
            raise ValueError(f"expected one full {ACTION} commit in {name}")
        pins.add(matches[0].split("@")[1])
    if not {"test", "gnn-conformance"} <= jobs.keys() or len(pins) != 1:
        raise ValueError(f"both CI jobs must agree on one {ACTION} commit")
    return pins.pop()


def _in_fence(prefix: str) -> bool:
    fence = ""
    for line in prefix.splitlines():
        if fence:
            if re.fullmatch(rf" {{0,3}}{fence}{fence[0]}*[ \t]*", line):
                fence = ""
        elif opening := re.match(r" {0,3}(`{3,}|~{3,})", line):
            fence = opening[1]
    return bool(fence)


def document_patch(root: Path, name: str, pin: str) -> str:
    text = (root / name).read_bytes().decode("utf-8")
    block = REFERENCE.search(text)
    if (
        text.count(START) != 1
        or text.count(END) != 1
        or block is None
        or _in_fence(text[: block.start()])
    ):
        raise ValueError(f"{name} needs one unambiguous, unfenced {ACTION} reference")
    updated = text[: block.start(1)] + pin + text[block.end(1) :]
    diff = difflib.unified_diff(
        text.splitlines(True), updated.splitlines(True), f"a/{name}", f"b/{name}"
    )
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in diff
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="project checkout to inspect"
    )
    args = parser.parse_args()
    root = ROOT / args.root
    try:
        pin = workflow_pin(root)
        patch = "".join(document_patch(root, name, pin) for name in DOCS)
    except (
        OSError,
        ValueError,
        yaml.YAMLError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        parser.error(f"cannot preview setup-uv references ({exc})")
    sys.stdout.buffer.write(patch.encode("utf-8"))
    return int(bool(patch))


if __name__ == "__main__":
    raise SystemExit(main())
