---
name: analyze-offense
description: Produce the offensive-phase analysis of one team in one match (structures, build-up, progression, final-third occupation, finishing) from validated components only, with evidence and confidence, in English.
when_to_use: The user asks for an opponent's offensive analysis, build-up/progression/finishing patterns, or a first opponent report.
argument-hint: <match_id> <team>
disable-model-invocation: true
context: fork
---
# Offensive analysis: $ARGUMENTS

You run in a separate context; return only the final summary (≤ 30 lines) and the output paths.

## 1. Gate: only validated components
Read `project_status.json`. List the Phase 1 components and their status. Use **only** components with `"status": "validated"`. For anything else write "not yet available (pending validation)" in the report. If no offensive component is validated, stop and return that message: do not improvise an analysis from raw data or from prototypes (for example `pap/analysis/structure.py` while it is marked prototype).

## 2. Data check
`.venv/bin/python -m pap.cli audit <match_id>` → stop if the manifest is invalid, orientation disagrees or the availability check fails.

## 3. Analysis
Run the validated CLI commands listed in `project_status.json` → `components.<name>.command` for the team. Read their JSON outputs; never print raw tables.

## 4. Report (rules: `.claude/rules/reports.md`, methodology: skill `offensive-model`)
- English, descriptive, observed behaviour only, no game plan or "how to attack them".
- Organise by moment: build-up (static from goal kicks / dynamic), progression, finishing; for each: structure (line notation, with the nominal formation for contrast), who takes the ball forward, repeated routes, channels, response to pressure, second balls, players behind the ball.
- Every statement carries sample size, confidence label and visibility basis; low-confidence items are labelled.
- Write to `outputs/<match_id>_<team>_offense.md` and list suggested clips (event `video_s`) for `/clips`.

## 5. Return
Output path, components used, components missing, main limitations.
