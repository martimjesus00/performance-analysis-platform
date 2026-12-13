# Performance Analysis Platform

Opponent analysis for a football performance analyst: Wyscout event data + broadcast
tracking + match video, organised as phases → moments → structures → patterns
(definitions in `docs/METHODOLOGY.md`). Reports are for coaches: English, descriptive.

## Phases of development
1. **Phase 1, offensive phase** (current): build-up, progression, final-third occupation, finishing.
2. Defensive phase · 3. Transitions · 4. Set pieces · 5. Reporting and video products.
Do not start a later phase, a new analysis module or a new report before the current
component is validated (see Workflow). Live status: `project_status.json`.

## Architecture (`pap/`)
| Module | Responsibility |
|---|---|
| `config.py` | Loads and validates `config/settings.json` (the only source of thresholds) and `.env` |
| `model/match.py` | `MatchData`, `TrackingData`, team coordinate frame |
| `model/possessions.py` | Possessions; projection of possession onto the video clock |
| `model/phases.py` | Possession-level phase table; moments (thirds); channels and lanes |
| `model/availability.py` | Who is on the pitch at every instant (lineups, substitutions, dismissals) |
| `io/wyscout_files.py` · `io/clickhouse.py` | Events from Wyscout JSON (any league) or a ClickHouse event store |
| `io/tracking.py` | Broadcast tracking parquet → frames + players (keeps observed/estimated flag) |
| `io/manifest.py` · `io/load.py` | Match manifest (files, checksums, offset) and the single load entry point |
| `analysis/structure.py` · `analysis/visibility.py` | Structures per moment, confidence and visibility sensitivity |
| `video/sportscode.py` · `cli.py` | Sportscode XML timelines; compact JSON CLI used by skills |
Details in `docs/ARCHITECTURE.md` (deliberately not imported, to save context; read it when needed).

## Commands (run from the project root)
- Setup (once per machine): `bash scripts/setup_mac.sh`
- Fast tests: `.venv/bin/python -m pytest -m "not slow"` · Full: `.venv/bin/python -m pytest`
- Record a validation (needed by the Stop hook): `.venv/bin/python scripts/validate.py --fast|--full`
- Match audit (compact JSON): `.venv/bin/python -m pap.cli audit 5828004`
- Configuration check: `.venv/bin/python scripts/check_claude_config.py`

## Core invariants (never break)
1. **One coordinate system.** Team frame in metres: depth `d` 0–105 from the analysed team's own goal line, width `w` 0–68 from its attacking-left touchline. Wyscout `x,y` → `d = 1.05x`, `w = 0.68y`. Raw tracking is converted only through `TrackingData.team_frame`.
2. **One clock.** Wyscout `videoTimestamp` (s) = tracking `videoTimeMs`/1000 = match video time + manifest `offset_s`.
3. **Every analytical threshold lives in `config/settings.json`**, validated by `pap/config.py`. No magic numbers, no inline defaults. Only exception: the confidential set-piece thresholds, which stay in `private/`.
4. **Reports are in clear, professional English.**
5. **Reports describe observed behaviour.** No invented intentions and no game plans or "how to beat them" sections.
6. **Set-piece panels follow the approved scope**: corners only in panels; free kicks and throw-ins are video-only. Set pieces follow the confidential definition (D-011) when installed, otherwise provisional rule A.
7. **Never run unrestricted `SELECT *` on large ClickHouse tables** (tracking, events): always filter by `match_id`, name columns, `LIMIT`.
8. **The set-piece definition is confidential.** Its rules and thresholds live only in `private/` (git-ignored). Never copy them into versioned files, docs, commit messages, issues or public reports; call it only "the confidential set-piece definition". The same applies to private skills in `.claude/skills/local-*/` (licensed reference material).
9. **Raw data is immutable.** `data/raw/**`, `*.parquet`, `*.mp4` are read-only; derived data goes to `data/processed/`, outputs to `outputs/`.

## Coding standards
- Python ≥ 3.9 (Intel Mac). `from __future__ import annotations` in every module. Standard scientific stack only (numpy, pandas, pyarrow).
- Vectorise over frames/rows; no per-row Python loops on tracking data.
- Pure functions where possible; caches are explicit (no hidden attributes on `MatchData`).
- Each public function has a docstring stating units and coordinate frame.
- Keep functions small; one module per analytical concept.

## Analytical accuracy requirements
- A result is reported only with its evidence: sample size (frames/seconds/events), confidence label and known limitations.
- Estimated (off-camera) tracking positions are never presented as observations; structures carry a confidence score and a visibility sensitivity check.
- Dismissed and substituted players are excluded from on-pitch calculations (`model/availability.py`).
- Wyscout nominal formations are shown only for contrast: structure ≠ formation.
- Validate against known facts of the reference match (World Cup 2026 final, 5828004) and, where relevant, against video stills.

## Methodology approval
- Football definitions come from `docs/METHODOLOGY.md` (offensive-phase model, see skill `offensive-model`).
- Any change that alters a football interpretation (a definition, a threshold that changes meaning, a new category) is **proposed** in `docs/DECISIONS.md` and **approved by the user** before production code uses it. The `methodology-analyst` agent proposes; it never approves.

## Workflow for every analytical component
1. Define the football concept → 2. propose a measurable definition (methodology-analyst) → 3. user approval if interpretation changes → 4. acceptance criteria → 5. tests first (test-validator) → 6. implement (analysis-engineer) → 7. run tests (`scripts/validate.py`) → 8. independent review (`/validate-part`, code-reviewer) → 9. video check where applicable (video-verifier) → 10. document in `docs/` and update `project_status.json`.
A component is complete only when it is validated AND analytically credible.

## Agents, skills and hooks
- Agents (`.claude/agents/`): data-auditor (haiku), methodology-analyst (opus), analysis-engineer (sonnet), test-validator (sonnet), code-reviewer (opus, read-only), video-verifier (sonnet). Delegate bounded, read-heavy work; avoid parallel agents doing the same thing.
- Skills: `/ingest-match`, `/analyze-offense`, `/validate-part`, `/clips` (user-invoked); `offensive-model`, `clickhouse` (reference). Private notes of one machine go to `.claude/skills/local-*/` (git-ignored, never versioned).
- Hooks guard raw data/credentials/ClickHouse, run fast checks after edits, show status at session start and block "done" on unvalidated code.

## Context discipline
- Prefer `python -m pap.cli …` (compact JSON) over printing DataFrames. Never dump raw tracking or event tables.
- Use `-q --tb=line` for pytest output. Read only the files you need.
- No screenshots unless verifying video; stills at ≤ 960 px wide.

## Data and credentials
- Matches are described by `data/manifests/<match_id>.json` (paths, sha256, video offset, fps, orientation, periods).
- ClickHouse credentials live only in `.env` (read by Python and the MCP launcher; Claude is denied access). Use the read-only MCP server `clickhouse` for schema inspection and bounded queries; the Python loader remains the ingestion path.
