# Performance Analysis Platform

Opponent analysis for football performance analysts. The platform combines **Wyscout event
data**, **broadcast tracking** and the **match video** and is being built to describe how a
team attacks: its structures in each moment of the attack, the routes it uses, its key
players and its patterns, with the evidence and confidence behind every statement and clips
for the video room (see Status).

Author: Martim Jesus, football data analyst.

The match cut into the moments of the game is also published as a tool of its own,
[matchcut](https://github.com/martimjesus00/matchcut) (events and video only); this platform stays
the complete tool, where the video analysis is being added.

## Status

| Part | State |
|---|---|
| Data layer: one coordinate frame and one clock for events, tracking and video, pinned by a match manifest with checksums | done |
| P1 Players on the pitch from lineups, substitutions and dismissals (the tracking provider keeps sent-off players in its lists) | done, independently reviewed |
| P2 Observed vs estimated tracking positions: coverage, confidence and sensitivity of every structure | done, independently reviewed |
| P3 One possession-level phase table shared by events and tracking frames | done, independently reviewed |
| P4 Strictly validated configuration: every threshold in `config/settings.json`, no hidden defaults | done, independently reviewed |
| Phase 1.1 Set-piece situations: a confidential set-piece definition when installed (kept outside this repository), otherwise a public provisional rule | done |
| Phase 1.2–1.3 Formations frame by frame (EFPI templates plus in-possession structures) and tactical view with the lines linked | done, reviewed |
| Phase 1.4 Lines drawn on the broadcast image: semi-automatic calibration from picked landmarks | done, review pending |
| Phase 1.4 Automatic calibration of every frame (PnLCalib, tested) | awaiting the owner's choice of where it runs |
| Clip review tool: clips by moment with the suggested system, corrected by the analyst | done, review pending |
| GPT reading of each clip's system from the video (GPT-6.3 Astra), with the analyst's rules and labelled clips as examples, compared with his labels | done; each reading justified by a drawing of its lines on the frame |
| The match cut into the moments of the game (organised attack and defence, transitions, set pieces), with or without tracking | done |
| Phase 1, offensive phase: build-up, progression and finishing analyses, report | next |

Live status: `project_status.json`. Decisions and their approval: `docs/DECISIONS.md`.

**Reference match:** World Cup 2026 final, Spain 1-0 Argentina after extra time (Wyscout 5828004).
Tests reproduce known facts: Argentina without a shot in the first 90 minutes, the red card
at 90+2', the goal in extra time.

## Data is not included

Event and tracking data are licensed from their providers and the broadcast video is
copyrighted, so none of them is in this repository. `data/manifests/5828004.json` pins the
expected files (names, sizes, sha256); with a licensed copy in place,
`python -m pap.cli manifest-check 5828004 --hash` verifies it. Without the data, the tests
that need the reference match are skipped and the rest run.

The set-piece definition the author works with is confidential and is not included either.
Without it the platform uses a public provisional rule (see `docs/DECISIONS.md`, D-011).

## Quick start

macOS:
```bash
bash scripts/setup_mac.sh   # creates .venv, installs the requirements and the git hooks, checks the setup, runs the tests
```
Any system with Python 3.11 to 3.13 (the formation templates need 3.11 or newer):
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest
```
Optional ClickHouse event store: `cp .env.example .env`, fill in a read-only account, the
database and the table names (`.env` is never committed). The Claude Code MCP server for it
also needs `uv`.

Optional GPT reading of clips (OpenAI API, paid per use): `bash scripts/set_openai_key.sh` saves the
key in `.env` without showing it; `.venv/bin/python -m pap.cli gpt-check` checks it with a free call.

## Everyday commands

Commands that read a match need its licensed files in place (see the manifest).

| Task | Command |
|---|---|
| Tests (fast / full, recorded for the hooks) | `.venv/bin/python scripts/validate.py --fast` · `--full` |
| Data integrity summary of a match | `.venv/bin/python -m pap.cli audit 5828004` |
| Files and checksums of a match | `.venv/bin/python -m pap.cli manifest-check 5828004 --hash` |
| Sportscode XML timeline of events | `.venv/bin/python -m pap.cli clips 5828004 --team Spain --type shot` |
| The match cut into the moments of the game: Sportscode timeline and a page to browse | `.venv/bin/python -m pap.cli parts 5828004` |
| Review page of the clips, with the suggested system to confirm or correct (and GPT's reading) | `.venv/bin/python -m pap.cli review 5828004` |
| GPT reads the labelled clips, one request per clip with its drawing, and is compared with the labels (asks before spending) | `.venv/bin/python -m pap.cli gpt-systems 5828004` |
| The same at half the price through OpenAI's Batch API: run it again later to save the answers | `.venv/bin/python -m pap.cli gpt-systems 5828004 --batch` |
| GPT reads a sample of clips over teams and moments (clips mostly off camera left out) | `.venv/bin/python -m pap.cli gpt-systems 5828004 --sample 100 --batch` |
| GPT reads one team's clips only (e.g. the next opponent), here a sample of 45 over its three moments | `.venv/bin/python -m pap.cli gpt-systems 5828004 --team Spain --sample 45 --batch` |
| Label again, blind, the clips labelled before (no suggestion, GPT or earlier label shown) | `.venv/bin/python -m pap.cli review 5828004 --relabel` |
| GPT draws the lines of its readings on the clearest frame of each clip (asks before spending) | `.venv/bin/python -m pap.cli gpt-draw 5828004` |
| Check the Claude Code setup | `.venv/bin/python scripts/check_claude_config.py` |

## Built to work with Claude Code

The repository is set up so that an AI coding agent works inside clear limits:

- **Project memory** (`CLAUDE.md`): invariants, workflow and context discipline.
- **Six subagents**: data-auditor, methodology-analyst (proposes, never approves),
  analysis-engineer, test-validator, code-reviewer (independent, read-only) and video-verifier.
- **Skills**: `/ingest-match`, `/analyze-offense`, `/validate-part`, `/clips`, plus the
  reference skills `offensive-model` and `clickhouse`.
- **Hooks**: raw data, media and credentials are protected; ClickHouse queries must be
  read-only and bounded; edits are checked; each session opens with the project status; a
  task is not reported as done on code that changed since the last test run, and a missing
  independent review is flagged.
- **Workflow**: define → tests first → implement → independent review (`/validate-part`) →
  document. A football definition changes only after the analyst approves it in
  `docs/DECISIONS.md`.

First session: run `claude` in the project folder, trust the folder, and approve the project
MCP server `clickhouse` (it stays disconnected until `.env` is filled in). `/agents` lists the
six agents.

## Layout
```
CLAUDE.md                 project memory for Claude Code
.claude/                  agents, skills, rules, hooks, settings
.mcp.json                 read-only ClickHouse MCP server (credentials from .env)
config/settings.json      every analytical threshold (validated by pap/config.py)
pap/                      Python package: io → model → analysis → video, cli
tests/                    unit, golden (reference match) and hook tests
data/manifests/           one JSON per match (versioned)
data/raw/  data/video/    source data: read-only, never versioned
data/processed/ outputs/  derived data and products: not versioned
docs/                     METHODOLOGY, ARCHITECTURE, DATA_SOURCES, DECISIONS
scripts/                  setup, validation, ingestion, config check, MCP launcher
```

## Principles

One coordinate frame and one clock; thresholds only in `config/settings.json`; raw data
immutable; estimated tracking positions never presented as observed; reports describe
observed behaviour with sample size and confidence; no football definition changes without
approval. Methodology: `docs/METHODOLOGY.md`.

## Licence

Copyright © 2026 Martim Jesus. All rights reserved; see `LICENSE`.

## Credits

Formation detection uses EFPI (Bekkers 2025, arXiv:2506.23843) through the unravelsports package (MPL-2.0) and the formation templates of mplsoccer (MIT).
