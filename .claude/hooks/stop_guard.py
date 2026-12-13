#!/usr/bin/env python3
"""Stop guard: a task cannot be reported as complete on unvalidated code.

If behaviour-defining files (pap/, tests/, scripts/, hooks, settings) changed since the last
successful `scripts/validate.py` run, Claude is asked once to validate before stopping.
When Claude is already continuing because of this hook (stop_hook_active), the stop is
allowed and the outstanding work is reported to the user instead, so the hook never loops.
"""

from __future__ import annotations

import json

from _common import fingerprint, load_state, project_root, read_hook_input


def main() -> None:
    data = read_hook_input()
    root = project_root()
    state = load_state(root)
    current = fingerprint(root)
    last = state.get("last_validation") or {}
    review = state.get("last_review") or {}

    outstanding = []
    if last.get("fingerprint") != current:
        outstanding.append("tests: run `.venv/bin/python scripts/validate.py --fast` (or --full)")
    if review.get("fingerprint") != current and last.get("fingerprint") == current:
        outstanding.append("independent review: run /validate-part for the changed component")

    if not outstanding:
        return
    tests_missing = outstanding[0].startswith("tests")
    if tests_missing and not data.get("stop_hook_active"):
        print(
            json.dumps(
                {
                    "decision": "block",
                    "reason": "Code changed since the last successful validation. Before reporting the task as complete: "
                    + "; ".join(outstanding)
                    + ". If you are deliberately stopping mid-task, say clearly that the work is unvalidated.",
                }
            )
        )
        return
    print(json.dumps({"systemMessage": "Outstanding before this work counts as validated: " + "; ".join(outstanding)}))


if __name__ == "__main__":
    main()
