#!/usr/bin/env python3
"""Run the test suite and record the result for the Stop and SessionStart hooks.

    .venv/bin/python scripts/validate.py --fast            # pytest -m "not slow"
    .venv/bin/python scripts/validate.py --full            # every test
    .venv/bin/python scripts/validate.py --record-review PASS --part "P1 availability"

A run counts as successful only when pytest exits with 0. The state (timestamp, scope,
code fingerprint, summary) is stored in .claude/state/validation.json (not versioned).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".claude" / "hooks"))
from _common import fingerprint, load_state, now_iso, save_state  # noqa: E402


def run_tests(scope: str) -> tuple:
    cmd = [sys.executable, "-m", "pytest", "--tb=line", "-p", "no:cacheprovider"]  # -q comes from pyproject addopts
    if scope == "fast":
        cmd += ["-m", "not slow"]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    summary = [ln for ln in out.strip().splitlines() if ln.strip()][-1:] or ["(no output)"]
    failures = [ln for ln in out.splitlines() if ln.startswith(("FAILED", "ERROR"))]
    return p.returncode, summary[0], failures[:20]


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fast", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--record-review", choices=["PASS", "FAIL"])
    ap.add_argument("--part", default="")
    args = ap.parse_args()
    state = load_state(ROOT)

    if args.record_review:
        last = state.get("last_validation") or {}
        fp = fingerprint(ROOT)
        if args.record_review == "PASS" and last.get("fingerprint") != fp:
            print("Refusing to record a passing review: run validate.py on the current code first.")
            return 1
        state["last_review"] = {
            "part": args.part,
            "verdict": args.record_review,
            "timestamp": now_iso(),
            "fingerprint": fp,
        }
        save_state(ROOT, state)
        print(f"Review recorded: {args.part} -> {args.record_review}")
        return 0

    scope = "full" if args.full else "fast"
    fp_before = fingerprint(ROOT)
    rc, summary, failures = run_tests(scope)
    print(f"[{scope}] {summary}")
    for f in failures:
        print("  " + f)
    if rc == 0 and fingerprint(ROOT) == fp_before:
        state["last_validation"] = {
            "scope": scope,
            "timestamp": now_iso(),
            "fingerprint": fp_before,
            "summary": summary,
        }
        save_state(ROOT, state)
        print("Validation recorded.")
        return 0
    print("Validation NOT recorded (tests failed or files changed during the run).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
