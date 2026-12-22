# Architecture

## Layers

```
data/manifests/<id>.json ──► pap/io (sources → common model) ──► pap/model (match, availability, possessions, phases)
                                                                      │
                                   pap/analysis (structures, visibility, … one module per concept)
                                                                      │
                          pap/video (Sportscode XML, clips) · pap/report (English reports) · pap/cli (JSON)
```

| Layer | Modules | Rules |
|---|---|---|
| Configuration | `pap/config.py`, `config/settings.json`, `.env` | `settings.json` is the only source of thresholds; it is validated against a schema at import (unknown, missing or mistyped keys are errors). `.env` holds the ClickHouse credentials, database and table names (never versioned). |
| Sources (`pap/io`) | `manifest.py`, `load.py`, `wyscout_files.py`, `clickhouse.py`, `tracking.py` | Every source maps onto the common schema (`EVENT_COLUMNS`, `TrackingData`). `load.load_match()` is the single entry point; file paths and the video offset come from the manifest (`data/manifests`, or `private/manifests` for club matches that must not be published). |
| Model (`pap/model`) | `match.py`, `availability.py`, `possessions.py`, `phases.py` | Source-independent facts: who is on the pitch, possessions on the video clock, one possession-level phase table used by both events and frames, moments, channels, lanes. |
| Analysis (`pap/analysis`) | `common.py`, `visibility.py`, `formations.py`, `clips.py`, `parts.py` (the match cut into the moments of the game), `structure.py` (prototype) | One module per analytical concept; pure functions on the model; every result carries sample size, confidence and visibility basis. |
| Products | `pap/video/sportscode.py`, `pap/report/` (to come), `pap/cli.py` | Outputs only go to `outputs/` or `data/processed/`. The CLI prints compact JSON for skills and agents. |

## Conventions
- **Coordinates:** team frame (metres, `d` depth from own goal line, `w` width from attacking-left touchline). Conversions only through `wyscout_to_team_m` and `TrackingData.team_frame`.
- **Clock:** `video_s` everywhere; `match_s` only for labels. Video file time = `(video_s - offset_s) / (1 + offset_rate)`, through `MatchData.file_time` / `tracking_time` (D-015).
- **Periods:** `1H`, `2H`, `1E`, `2E`, `P` (penalty shoot-out, never counted as match goals).
- **Players on the pitch:** `pap.model.availability` (lineups, substitutions, dismissals). Tracking presence is not proof of being on the pitch (the provider keeps dismissed players).
- **Observed vs estimated:** tracking rows keep `visible`; analyses choose a visibility policy (`pap.analysis.visibility`) and report a confidence label.
- **Caching:** explicit and keyed (`frames_view`, `team_positions` keyed by match, team, rate and policy). No hidden attributes on `MatchData` beyond the documented caches.

## Tests
`tests/` mirrors the modules. Golden facts of the reference match (5828004) + synthetic cases with hand-computed values. Tests that need the full tracking are marked `slow`; the PostToolUse hook runs the fast subset after each edit; `scripts/validate.py` records full runs for the Stop hook.

## Claude Code project infrastructure (`.claude/`)
| Part | Content |
|---|---|
| `CLAUDE.md` | Invariants, architecture summary, commands, workflow (< 200 lines, loaded every session). |
| `rules/` | Path-scoped rules: coordinates, data-sources, methodology, testing, reports, video. Loaded only when matching files are touched. |
| `agents/` | data-auditor (haiku), methodology-analyst (opus, proposes only), analysis-engineer (sonnet), test-validator (sonnet), code-reviewer (opus, read-only), video-verifier (sonnet). |
| `skills/` | `/ingest-match`, `/analyze-offense` (forked context), `/validate-part`, `/clips` (user-invoked only); `offensive-model`, `clickhouse` (reference); `local-*` skills are private to one machine and git-ignored. |
| `hooks/` | `pre_tool_guard.py` (raw data, media, `.env`, destructive commands, ClickHouse SQL), `post_tool_check.py` (ruff + fast tests), `session_start.py` (status), `stop_guard.py` (no "done" on unvalidated code). Standard library only; tested in `tests/test_hooks.py`. |
| `settings.json` | Permissions (allow/ask/deny) + hook registration. Personal overrides go to `settings.local.json` (git-ignored). |
| `../.mcp.json` | Project MCP server `clickhouse` (read-only, launched by `scripts/mcp/clickhouse_mcp.sh`, credentials from `.env`). |

## Adding a component
Follow the 10-step workflow in `CLAUDE.md`. Place it in the layer where it belongs, add its thresholds to the schema in `pap/config.py` and to `config/settings.json`, add a CLI command if skills need it, and record its status in `project_status.json`.
