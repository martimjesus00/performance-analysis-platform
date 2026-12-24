#!/usr/bin/env python3
"""Git-level guard against versioning private, licensed or raw material.

    .venv/bin/python scripts/git_guard.py install    # writes .git/hooks/pre-commit, commit-msg, pre-push

The hooks then run `git_guard.py pre-commit`, `commit-msg <file>` and `pre-push <remote> <url>`.
They refuse:
1. paths that are never versioned: private/, .claude/skills/local-*/, .claude/state/, local
   settings, .env, outputs/, data files and media;
2. new files that .gitignore excludes (they can only arrive through a forced add);
3. text matching a protected term listed one per line in private/leak_terms.txt (git-ignored and
   optional; lines starting with # are comments), in staged lines, commit messages and pushed commits;
4. text that looks like an API key (OpenAI keys start with sk-), in the same places.

The Claude Code PreToolUse hook is the first line of defence; these hooks also cover manual git use.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

NEVER_RE = re.compile(
    r"^(private/|\.claude/skills/local-[^/]+/|\.claude/state/|\.claude/settings\.local\.json$|CLAUDE\.local\.md$"
    r"|\.env$|outputs/(?!\.gitkeep$)|.*\.(parquet|mp4|mov|bundle)$)",
    re.IGNORECASE,
)
DATA_RE = re.compile(r"^data/(raw|video|processed|cache)/(?!(README\.md|\.gitkeep)$)")
KEY_RE = re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}")  # OpenAI API keys
HOOKS = ("pre-commit", "commit-msg", "pre-push")
MARK = "installed by scripts/git_guard.py"
ZERO = "0" * 40
HOOK_TEMPLATE = """#!/bin/sh
# {mark}
root="$(git rev-parse --show-toplevel)"
py="$root/.venv/bin/python"
[ -x "$py" ] || py="{fallback}"
[ -x "$py" ] || py=python3
exec "$py" "$root/scripts/git_guard.py" {name} "$@"
"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def repo_root() -> Path:
    return Path(git("rev-parse", "--show-toplevel").strip())


def never_versioned(path: str) -> bool:
    return bool(NEVER_RE.search(path) or DATA_RE.search(path))


def ignored(paths: list) -> list:
    """Paths excluded by .gitignore (so only a forced add can bring them in); placeholders aside."""
    paths = [p for p in paths if Path(p).name not in ("README.md", ".gitkeep")]
    if not paths:
        return []
    done = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin", "-z"],
        input="\0".join(paths) + "\0",
        capture_output=True,
        text=True,
    )
    return [p for p in done.stdout.split("\0") if p]


def protected_terms(root: Path) -> list:
    f = root / "private" / "leak_terms.txt"
    if not f.exists():
        return []
    lines = (ln.strip() for ln in f.read_text(encoding="utf-8").splitlines())
    return [ln.lower() for ln in lines if ln and not ln.startswith("#")]


def term_hits(text: str, terms: list) -> int:
    low = text.lower()
    return sum(1 for t in terms if t in low)


def added_lines(diff: str) -> str:
    return "\n".join(ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))


def problems_in(paths: list, text: str, where: str, terms: list, added: tuple = ()) -> list:
    out = [f"{where}: {p} is never versioned" for p in paths if never_versioned(p)]
    out += [
        f"{where}: {p} is ignored by .gitignore (forced add)" for p in ignored(list(added)) if not never_versioned(p)
    ]
    n = term_hits(text, terms)
    if n:
        out.append(f"{where}: matches {n} protected term(s) from private/leak_terms.txt")
    keys = len(KEY_RE.findall(text))
    if keys:
        out.append(f"{where}: contains {keys} string(s) that look like an API key (keys belong in .env only)")
    return out


def pre_commit(root: Path) -> list:
    paths = [p for p in git("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z").split("\0") if p]
    added = [p for p in git("diff", "--cached", "--name-only", "--diff-filter=A", "-z").split("\0") if p]
    diff = git("diff", "--cached", "-U0", "--no-color", "--no-ext-diff")
    return problems_in(paths, added_lines(diff), "staged changes", protected_terms(root), tuple(added))


def commit_msg(root: Path, message_file: str) -> list:
    text = Path(message_file).read_text(encoding="utf-8", errors="replace")
    return problems_in([], text, "commit message", protected_terms(root))


def pre_push(root: Path, remote: str, lines: list) -> list:
    terms, out = protected_terms(root), []
    for line in lines:
        parts = line.split()
        if len(parts) != 4 or parts[1] == ZERO:  # malformed, or deleting a remote branch
            continue
        local_sha, remote_sha = parts[1], parts[3]
        span = [local_sha, "--not", f"--remotes={remote}"] if remote_sha == ZERO else [f"{remote_sha}..{local_sha}"]
        for c in git("rev-list", *span).split():
            paths = [
                p for p in git("diff-tree", "--no-commit-id", "--name-only", "-r", "--root", "-z", c).split("\0") if p
            ]
            text = (
                git("log", "-1", "--format=%B", c)
                + "\n"
                + added_lines(git("show", "--format=", "-U0", "--no-color", c))
            )
            new = git("diff-tree", "--no-commit-id", "--name-only", "-r", "--root", "--diff-filter=A", "-z", c)
            out += problems_in(paths, text, f"commit {c[:7]}", terms, tuple(p for p in new.split("\0") if p))
    return out


def install(root: Path) -> int:
    hooks = Path(git("rev-parse", "--git-path", "hooks").strip())
    hooks = hooks if hooks.is_absolute() else root / hooks
    hooks.mkdir(parents=True, exist_ok=True)
    for name in HOOKS:
        f = hooks / name
        if f.exists() and MARK not in f.read_text(encoding="utf-8", errors="replace"):
            print(f"{f} was not written by this script: left unchanged")
            continue
        f.write_text(HOOK_TEMPLATE.format(mark=MARK, fallback=sys.executable, name=name), encoding="utf-8")
        f.chmod(0o755)
    print("git hooks installed: " + ", ".join(HOOKS))
    return 0


def main(argv: list) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    root = repo_root()
    if cmd == "install":
        return install(root)
    if cmd == "pre-commit":
        problems = pre_commit(root)
    elif cmd == "commit-msg" and len(argv) > 2:
        problems = commit_msg(root, argv[2])
    elif cmd == "pre-push":
        problems = pre_push(root, argv[2] if len(argv) > 2 else "origin", sys.stdin.read().splitlines())
    else:
        print(__doc__)
        return 2
    for p in problems:
        print(f"git_guard: {p}", file=sys.stderr)
    if problems:
        print("git_guard: refused. Private, licensed and raw material is never versioned.", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
