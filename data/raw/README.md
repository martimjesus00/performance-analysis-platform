# data/raw (read-only, not versioned)

Source files exactly as received: `data/raw/<match_id>/vN/*.json` (Wyscout), `<match_id>_fulltracking.parquet`
(broadcast tracking), `source/` (original archives). Added only by `scripts/ingest_match.py` (write-once).
Never edited or deleted by code or by Claude (enforced by `.claude/hooks/pre_tool_guard.py`).
Each match is pinned by `data/manifests/<match_id>.json` (sizes and sha256).
