---
name: ingest-match
description: Bring a new match into the platform (Wyscout events, broadcast tracking, video), write its manifest, audit the data and verify the video offset with stills.
when_to_use: The user asks to add, import or ingest a match, or to prepare a match for analysis.
argument-hint: <match_id> --events <folder|zip> [--tracking <parquet>] [--video <mp4>]
disable-model-invocation: true
allowed-tools: Read, Grep, Glob, Bash(.venv/bin/python -m pap.cli *)
---
# Ingest a match: $ARGUMENTS

Side effects: copies files into `data/raw/` and `data/video/` (write-once) and creates `data/manifests/<id>.json`. Sources are only read, never moved or deleted.

1. **Already there?** If `data/manifests/<match_id>.json` exists, do not ingest again: run step 3 only.
2. **Copy + manifest:** `.venv/bin/python scripts/ingest_match.py $ARGUMENTS`
   (Claude Code asks for permission: this script writes raw data). It refuses to overwrite anything. ClickHouse matches: events come from the database at load time (`source="clickhouse"`); ingest only tracking and video files.
3. **Audit:** delegate to the `data-auditor` agent: "Audit match <id>: run `.venv/bin/python -m pap.cli audit <id>` and `manifest-check <id>`; report per the checklist". Relay its ≤ 25-line report.
4. **Orientation:** the audit's `orientation_agrees` must be true. If not, stop and report: analyses would mirror the pitch.
A club match that must not be published (club data) is ingested with `--private`: its manifest goes to `private/manifests` (git-ignored) and nothing about it may appear in versioned files, tests, docs or commit messages.

5. **Video offset** (when a video was ingested): delegate to the `video-verifier` agent with: the kick-off of the first half (first event `video_s`), the kick-off of the second half, and one goal or other unmistakable event (`video_s` from the events). It extracts stills at `video_s - offset_s` and reports whether play matches. If confirmed, set in the manifest `video.offset_status` to `verified_visual`, fill `offset_tolerance_s` and `offset_evidence` (stills under `data/processed/video_checks/`). If not, estimate the offset from the stills, record it with status `unverified`, and tell the user. Stills only confirm the offset to about 1 s; for frame-level work (`verified_frame`), read the ball on calibrated frames spread over the whole video (at least one early and one late: the offset can drift, D-015) and record `offset_s` and `offset_rate` from a straight-line fit.
6. **Report to the user:** files ingested, checksums recorded, audit status, offset status, open problems. Update `project_status.json` → `data` if this match becomes a reference match.

Never edit files in `data/raw/` after ingestion; corrections belong in the manifest or in code.
