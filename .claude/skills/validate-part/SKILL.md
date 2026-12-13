---
name: validate-part
description: Validate a finished component - run the tests, get an independent read-only code review, optionally a video check, then record the result. Use after every fix or component, before calling it done.
when_to_use: The user (or the workflow) asks to validate, review or close a component, fix or part.
argument-hint: <component or fix name, e.g. P1-availability>
disable-model-invocation: true
---
# Validate: $ARGUMENTS

1. **Tests:** `.venv/bin/python scripts/validate.py --full`. If it fails, stop: fix first (the review is pointless on failing code). Keep only the summary line.
2. **What changed:** `git status --short` and `git diff --stat HEAD` (or the commit range of the component). Collect the list of changed files; do not paste diffs into the conversation.
3. **Independent review:** delegate to the `code-reviewer` agent with: component name, approved specification (from `docs/DECISIONS.md` or `docs/METHODOLOGY.md`, cite the section), changed files, test summary. Ask for its standard output (VERDICT + findings).
4. **Video check** (only if the component makes claims visible on video: positions, structures, timings): delegate to `video-verifier` with 1–3 timestamps and the claims.
5. **Decide:**
   - `CHANGES REQUIRED` or a high-severity finding → fix (tests first), then run this skill again.
   - `PASS` / `PASS WITH NOTES` → `.venv/bin/python scripts/validate.py --record-review PASS --part "$ARGUMENTS"` (it refuses if code changed since the last test run). Record notes you decide not to fix in `docs/DECISIONS.md`.
6. **Document:** update `project_status.json` (component status, date, evidence) and the relevant `docs/` section. Report to the user in ≤ 15 lines: tests, verdict, open notes, video result.

A component is complete only when tests pass, the review passes and the result is analytically credible (golden facts, video where applicable). Never mark it complete on "the code runs".
