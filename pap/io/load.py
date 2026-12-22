"""One entry point to load a match from any source.

File locations, the video offset and the attacking directions come from the match manifest
(`data/manifests/<match_id>.json`, see pap/io/manifest.py). Without a manifest only the
conventional files under data/raw/<match_id>/ are used, no video is attached, and a note says so.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pap import config
from pap.io.manifest import find_manifest, resolve
from pap.model.match import MatchData
from pap.model.phases import annotate_events
from pap.model.set_pieces import resolve_mode


def local_match_dir(match_id: int) -> Path:
    return config.RAW_DIR / str(match_id)


def find_events_path(match_id: int) -> Path:
    m = find_manifest(match_id)
    return resolve(m["events"]["path"]) if m else local_match_dir(match_id)


def find_tracking_file(match_id: int) -> Optional[Path]:
    """Tracking parquet from the manifest; without a manifest, the conventional file names."""
    m = find_manifest(match_id)
    if m is not None:
        t = m.get("tracking") or {}
        p = resolve(t["path"]) if t.get("path") else None
        return p if p is not None and p.exists() else None
    d = local_match_dir(match_id)
    for name in (f"{match_id}_fulltracking.parquet", "tracking.parquet"):
        if (d / name).exists():
            return d / name
    return None


def find_video_file(match_id: int) -> Optional[Path]:
    """Match video from the manifest only (file names are never guessed)."""
    m = find_manifest(match_id)
    v = (m or {}).get("video") or {}
    p = resolve(v["path"]) if v.get("path") else None
    return p if p is not None and p.exists() else None


def load_match(
    match_id: Optional[int] = None,
    source: str = "files",
    path: Optional[str] = None,
    tracking: bool = True,
    tracking_path: Optional[str] = None,
    video_path: Optional[str] = None,
    video_offset_s: Optional[float] = None,
    set_piece_rules: Optional[str] = None,
) -> MatchData:
    """Load events (+ tracking + video reference) for one match.

    source="files": Wyscout JSON from the manifest's events.path (or `path`).
    source="clickhouse": events from a ClickHouse event store (credentials, database and tables in .env).
    `video_offset_s` overrides the manifest offset with a fixed one (seconds; file time = video_s -
    offset, no drift). Otherwise the manifest's `offset_s` and `offset_rate` apply (MatchData.file_time).
    `set_piece_rules`: 'auto' (default: confidential rules when installed), 'provisional' or
    'confidential' (see pap.model.set_pieces).
    """
    if source == "files":
        from pap.io.wyscout_files import load_match as load_files

        md = load_files(path or find_events_path(match_id))
    elif source == "clickhouse":
        from pap.io.clickhouse import ClickHouseSource

        md = ClickHouseSource().load_match(int(match_id))
    else:
        raise ValueError(f"Unknown source {source}")

    manifest = find_manifest(md.match_id)
    if manifest is None:
        md.notes.append("No manifest: file paths are conventional, no video attached (run /ingest-match).")

    if tracking:
        tp = Path(tracking_path) if tracking_path else find_tracking_file(md.match_id)
        if tp is not None and tp.exists():
            from pap.io.tracking import attach_tracking

            attach_tracking(md, tp, fps=((manifest or {}).get("tracking") or {}).get("fps"))
        else:
            md.notes.append("No tracking file: structure, pressure and runs are not available.")

    vp = Path(video_path) if video_path else find_video_file(md.match_id)
    video_meta = (manifest or {}).get("video") or {}
    if vp is not None and vp.exists():
        md.video_path = str(vp)
    # the offset belongs to the match's video, so it applies even where the file is not present
    # (frames extracted elsewhere, timelines written for the analyst's copy of the video)
    if video_offset_s is not None:
        md.video_offset_s = float(video_offset_s)
    elif md.video_path or video_meta:
        md.video_offset_s = float(video_meta.get("offset_s", 0.0))
        md.video_offset_rate = float(video_meta.get("offset_rate", 0.0))
        if video_meta.get("offset_status", "unverified") == "unverified":
            md.notes.append("Video offset unverified: clip timings may be shifted.")
    md.set_piece_rules = resolve_mode(set_piece_rules)
    annotate_events(md)
    return md
