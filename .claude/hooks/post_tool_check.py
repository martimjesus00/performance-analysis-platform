#!/usr/bin/env python3
"""PostToolUse check after Claude edits a Python file.

1. ruff format + ruff check (critical rules) on the edited file, when ruff is installed.
2. The fast tests that cover the edited module (pytest -m "not slow").

Silent on success (no context cost). On failure: a short summary on stderr and exit 2,
which Claude Code shows to Claude so it can fix the problem.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from _common import project_root, read_hook_input, relative_path

CHECKED_DIRS = ("pap/", "tests/", "scripts/", ".claude/hooks/")
# edited path prefix -> test files to run (fast subset)
TEST_MAP = [
    ("pap/config", ["tests/test_config.py"]),
    ("config/settings.json", ["tests/test_config.py"]),
    ("pap/io/manifest", ["tests/test_manifest_video_cli.py"]),
    ("pap/io/", ["tests/test_01_data_layer.py"]),
    ("pap/model/availability", ["tests/test_p1_availability.py"]),
    ("pap/model/", ["tests/test_01_data_layer.py", "tests/test_p3_phases.py"]),
    ("pap/analysis/visibility", ["tests/test_p2_visibility.py"]),
    ("pap/analysis/", ["tests/test_p1_availability.py", "tests/test_p2_visibility.py"]),
    ("pap/video/", ["tests/test_manifest_video_cli.py"]),
    ("pap/cli", ["tests/test_manifest_video_cli.py"]),
    ("scripts/ingest_match", ["tests/test_manifest_video_cli.py"]),
    (".claude/hooks/", ["tests/test_hooks.py"]),
    ("scripts/", ["tests/test_hooks.py"]),
]
MAX_LINES = 25
SYNTAX_CHECK = "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1])"


def python_bin(root: Path) -> str:
    venv = root / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def ruff_cmd(py: str, root: Path):
    """`python -m ruff` from the project venv, else a ruff binary on PATH, else None."""
    if run([py, "-m", "ruff", "--version"], root, 20)[0] == 0:
        return [py, "-m", "ruff"]
    exe = shutil.which("ruff")
    return [exe] if exe else None


def run(cmd, root: Path, timeout: int):
    try:
        p = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 1, f"timeout after {timeout}s: {' '.join(cmd)}"
    except FileNotFoundError as exc:
        return 127, str(exc)


def tests_for(rel: str, root: Path):
    if rel.startswith("tests/") and rel.endswith(".py") and Path(rel).name.startswith("test_"):
        return [rel]
    for prefix, targets in TEST_MAP:
        if rel.startswith(prefix):
            return [t for t in targets if (root / t).exists()]
    return []


def main() -> None:
    data = read_hook_input()
    root = project_root()
    tin = data.get("tool_input") or {}
    rel = relative_path(tin.get("file_path"), root)
    if not rel or not (rel.endswith(".py") or rel == "config/settings.json"):
        return
    if not (rel.startswith(CHECKED_DIRS) or rel == "config/settings.json"):
        return
    py = python_bin(root)
    problems = []

    if rel.endswith(".py"):
        rc, out = run([py, "-c", SYNTAX_CHECK, rel], root, 20)
        if rc != 0:
            problems.append("syntax:\n" + "\n".join(out.strip().splitlines()[-MAX_LINES:]))
        ruff = ruff_cmd(py, root)
        if ruff and rc == 0:
            run([*ruff, "format", "--quiet", rel], root, 30)
            rc, out = run([*ruff, "check", "--quiet", "--output-format", "concise", rel], root, 30)
            if rc != 0:
                problems.append("ruff:\n" + "\n".join(out.strip().splitlines()[:MAX_LINES]))

    targets = tests_for(rel, root)
    if targets:
        rc, out = run(
            [py, "-m", "pytest", "-x", "-m", "not slow", "--tb=line", "-p", "no:cacheprovider", *targets],
            root,
            110,
        )
        if rc not in (0, 5):  # 5 = no tests collected
            lines = [ln for ln in out.strip().splitlines() if ln.strip()]
            problems.append("pytest " + " ".join(targets) + ":\n" + "\n".join(lines[-MAX_LINES:]))

    if problems:
        sys.stderr.write(f"Checks failed after editing {rel}:\n" + "\n\n".join(problems) + "\n")
        sys.exit(2)


if __name__ == "__main__":
    main()
