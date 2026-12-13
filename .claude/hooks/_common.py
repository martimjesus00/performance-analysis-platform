"""Shared helpers for the project's Claude Code hooks.

Standard library only (Python 3.9+), so the hooks run even before the project's
virtual environment exists.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

FINGERPRINT_GLOBS = (
    "pap/**/*.py",
    "tests/**/*.py",
    "scripts/**/*.py",
    "config/settings.json",
    ".claude/hooks/*.py",
    "private/**/*.py",  # confidential set-piece rules and their tests (git-ignored)
)
STATE_FILE = Path(".claude") / "state" / "validation.json"


def project_root() -> Path:
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def read_hook_input() -> dict:
    try:
        data = sys.stdin.read()
        return json.loads(data) if data.strip() else {}
    except (ValueError, OSError):
        return {}


def relative_path(path: Optional[str], root: Path) -> str:
    """Project-relative POSIX path when `path` is inside the project, else the path as given."""
    if not path:
        return ""
    p = Path(path)
    if not p.is_absolute():
        s = p.as_posix()
        while s.startswith("./"):
            s = s[2:]
        return s
    try:
        return p.resolve().relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


def code_files(root: Path, globs: Iterable[str] = FINGERPRINT_GLOBS):
    seen = set()
    for g in globs:
        for p in root.glob(g):
            if p.is_file() and "__pycache__" not in p.parts:
                seen.add(p)
    return sorted(seen)


def fingerprint(root: Path) -> str:
    """Hash of every file that defines behaviour (code, tests, settings, hooks)."""
    h = hashlib.sha256()
    for p in code_files(root):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def load_state(root: Path) -> dict:
    f = root / STATE_FILE
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def save_state(root: Path, state: dict) -> None:
    f = root / STATE_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_settings(root: Path) -> dict:
    f = root / "config" / "settings.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
