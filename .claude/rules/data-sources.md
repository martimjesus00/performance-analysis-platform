---
paths:
  - "pap/io/**"
  - "data/manifests/**"
  - "scripts/mcp/**"
  - ".mcp.json"
---
# Data sources

- **One entry point:** `pap.io.load.load_match(match_id, source=...)`. Sources map onto the common schema in `pap/model/match.py` (`EVENT_COLUMNS`). Never let a source-specific column leak into analysis code.
- **Manifest first:** every match has `data/manifests/<match_id>.json` (paths, sha256, video offset, fps, orientation, periods). Loaders read paths from the manifest; do not guess file names.
- **Raw files are immutable.** Copy in, never edit in place; refuse to overwrite an existing raw file. Derived files go to `data/processed/`.
- **Wyscout files:** newest `vN/` folder wins; `formations.json` gives on-pitch segments, `directions.json` the attacking direction per period.
- **Tracking (Hudl broadcast, 25 fps):** keep `visible` (observed) vs estimated positions; tracking can keep a dismissed player "on the pitch" — filter with `pap/model/availability.py`.
- **ClickHouse event store (read-only):**
  - Credentials, database and table names come only from `.env` (python-dotenv). Never print, log or echo credentials; database and table names are deployment settings that stay out of versioned files.
  - Column names are introspected and mapped through `COLUMN_ALIASES`; when a mapping is uncertain, run `python -m pap.io.clickhouse --describe` and add a test, do not guess.
  - Always filter large tables (tracking, events) by `match_id`; name columns; `LIMIT`. Tracking tables are never read without `match_id`.
  - Versioned tables keep several rows per id: deduplicate (e.g. `ORDER BY _version DESC LIMIT 1 BY id`) before joining.
  - Timeouts and row caps come from `config/settings.json` (`clickhouse`).
- See skill `clickhouse` for safe query patterns. Notes about one specific deployment live in a git-ignored local skill (`.claude/skills/local-*/`), never in versioned files.
