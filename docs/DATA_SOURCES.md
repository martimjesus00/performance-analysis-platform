# Data sources

Each match is described by `data/manifests/<match_id>.json` (files, sizes, checksums, clock, orientation, periods). `python -m pap.cli manifest-check <id> [--hash]` verifies it.

**No data is distributed with this repository.** Event and tracking data are licensed from their providers and the broadcast video is copyrighted; the manifest only pins the files (names, sizes, checksums) so that a licensed copy can be verified. Tests that need the reference match are skipped when its files are absent.

## Wyscout event files (API v5 JSON)
- Location: `data/raw/<id>/v5/` (newest `vN` folder wins). Files used: `events.json` (events with `videoTimestamp`), `match.json` (teams, scores incl. `scoreET`/`scoreP`), `formations.json` (lineup segments, substitutions), `directions.json` (attacking direction per period; keys `1H`, `2H`, `E1`, `E2`), `physicaldata.json`, `advancedstats*.json`.
- Coordinates `x, y` 0–100 in the acting team's attacking direction.
- Periods `1H`, `2H`, `1E`, `2E`, `P`.
- Known traps: `match.json` `score` is the regular-time score (use the event-based `score_total`); penalty shoot-out kicks are not goals of the match; `fulltracking.json` is not needed by the code.

## Broadcast tracking (Hudl / Wyscout "fulltracking" parquet)
- One row per frame at 25 fps; `videoTimeMs` on the same clock as the events' `videoTimestamp`.
- `homePlayers` / `awayPlayers`: lists of {jerseyNum, x, y, speed, visibility}; `balls`: {x, y, z, visibility, confidence}.
- Coordinates in metres, centred, `Y` positive towards the top of the image.
- `visibility = ESTIMATED` means the provider estimated an off-camera position (≈ 63 % of player rows in the reference match). Estimated ≠ observed (see `pap/analysis/visibility.py`).
- Known issues: one row with null period/time; dismissed players can remain in the data (reference match: E. Fernández after his red card).

## Match video
- Full-match broadcast obtained by the author from a licensed video platform; never distributed.
- Stored once in `data/video/<id>/`, never re-encoded. Offset to the event clock in the manifest (with its drift, `offset_rate`, D-015), verified with stills and at frame level (`data/processed/video_checks/`).

## OpenAI API (optional, D-020)
- Used only when the analyst asks GPT to read clips (`pap.cli gpt-systems`, or "Ask GPT" on the review page). The model receives frames of the clip (JPEG; quick mode, the default: `gpt.quick_frames` frames `gpt.draw_width` pixels wide with a pixel grid; agent mode: the frames it asks for, at most `gpt.frame_max_width` pixels wide), frames of the analyst's labelled clips as examples, the team names and the prompt; no video file is uploaded. Quick-mode requests are not stored by OpenAI, but their shared part (the instructions and the analyst's example frames) stays in OpenAI's prompt cache for at least `gpt.cache_ttl` (30 minutes; OpenAI may keep entries longer); agent-mode responses are stored for up to 30 days (needed to continue a reading between requests).
- With `gpt-systems --batch` the requests, frames included, go to OpenAI as JSONL files for the Batch API (job files in `data/cache/gpt_batches/`, never versioned); the request files are deleted at OpenAI once every answer of the job is saved (the next run of the command), and the answer files stay in the account's file storage.
- Key only in `.env` (`OPENAI_API_KEY`, set with `scripts/set_openai_key.sh`); never in code, settings, logs or git.

## ClickHouse event store (optional)
- Read-only access over HTTPS (port 443) to a Wyscout-style event store. Credentials, database and table names only in `.env` (template `.env.example`); nothing about a specific deployment is versioned.
- Ingestion path: `pap/io/clickhouse.py` (named columns, `match_id` filter, row cap, timeouts from `config/settings.json`). Exploration: MCP server `clickhouse` (read-only; queries checked by the PreToolUse hook). Column aliases checked against a live store's schema (2026-12-22); locations kept in metres become Wyscout units again (`clickhouse.location_units`) and the newest version of each event is kept, so the store and the files give the same events.

## Reference match: World Cup 2026 final (Wyscout 5828004)
Spain 1-0 Argentina a.e.t. (Ferrán Torres, second half of extra time). Argentina had no shot in the first 90 minutes; E. Fernández was sent off at 92:23 (video 5798.7 s). Events (2,178), tracking (211,300 frames) and video (8,452.9 s, 1080p60) share one clock; the video offset drifts from +0.10 s at the start of the file to -0.78 s at its end (`offset_s` +0.099, `offset_rate` -1.042e-4 s per s), verified at frame level with the ball on calibrated broadcast frames (D-015).

## Training match: World Cup 2026 semi-final (Wyscout 5828002)
England 1-2 Argentina (15 July 2026; A. Gordon; E. Fernández, L. Martínez). Events, tracking (25 fps) and video (6,301.7 s, 1080p60) share one clock; the video offset drifts from +0.11 s at the start of the file to -0.58 s at its end (`offset_s` +0.105, `offset_rate` -1.085e-4 s per s), verified at frame level with the ball (D-015). Used with the final to train the suggested systems of the clip review (D-014).
