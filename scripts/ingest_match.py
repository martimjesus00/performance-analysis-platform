#!/usr/bin/env python3
"""Copy a new match into the project and write its manifest (write-once, never overwrites).

    python scripts/ingest_match.py <match_id> --events <folder|zip> [--tracking <parquet>] [--video <file>]

* Events: the newest vN folder holding events.json is copied to data/raw/<id>/vN; a zip is also
  kept as data/raw/<id>/source/<zip name>.
* Tracking -> data/raw/<id>/<id>_fulltracking.parquet; video -> data/video/<id>/<id>_broadcast.<ext>.
* Sources are only read. Destinations must not exist. Copies are made read-only (chmod 444).
* The manifest gets sha256 (block digest for the video), periods and orientation, and
  video.offset_status = "unverified" until stills confirm it (skill /ingest-match).
This script is deliberately not in the permission allow-list: Claude Code asks before running it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pap import config  # noqa: E402
from pap.io.manifest import (  # noqa: E402
    MANIFEST_DIR,
    PRIVATE_MANIFEST_DIR,
    SCHEMA_VERSION,
    block_digest,
    manifest_path,
    sha256_file,
    validate_manifest,
)
from pap.io.wyscout_files import find_data_dir  # noqa: E402

PERIOD_KEYS = {"E1": "1E", "E2": "2E"}


def _rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT.resolve()).as_posix()


def _copy_new(src: Path, dst: Path) -> Path:
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    dst.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return dst


def _fps(tracking: Path) -> float:
    """Provider frame rate measured from the timestamps (never assumed)."""
    import numpy as np
    import pyarrow.parquet as pq

    from pap.io.tracking import measured_fps

    fps = measured_fps(
        pq.read_table(tracking, columns=["videoTimeMs"]).column("videoTimeMs").to_numpy(zero_copy_only=False)
    )
    if not np.isfinite(fps):
        raise SystemExit(f"{tracking}: cannot measure the frame rate")
    return fps


def _periods(events_dir: Path, tracking: Path = None) -> dict:
    """[start, end) on the video clock: from tracking frames when available, else from events."""
    if tracking is not None:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        tbl = pq.read_table(tracking, columns=["videoTimeMs", "period"])
        tbl = tbl.filter(pc.is_valid(tbl.column("period")))
        names = {1: "1H", 2: "2H", 3: "1E", 4: "2E", 5: "P"}
        t = tbl.column("videoTimeMs").to_numpy(zero_copy_only=False) / 1000.0
        per = tbl.column("period").to_numpy(zero_copy_only=False).astype(int)
        step = 1.0 / _fps(tracking)  # one frame
        return {
            names[p]: [round(float(t[per == p].min()), 3), round(float(t[per == p].max()) + step, 3)]
            for p in sorted(set(per))
        }
    events = json.loads((events_dir / "events.json").read_text(encoding="utf-8"))
    events = events.get("events", events) if isinstance(events, dict) else events
    spans = {}
    for e in events:
        p, v = e.get("matchPeriod"), e.get("videoTimestamp")
        if p and v is not None:
            lo, hi = spans.get(p, (float(v), float(v)))
            spans[p] = (min(lo, float(v)), max(hi, float(v)))
    return {p: [round(lo, 3), round(hi + 1.0, 3)] for p, (lo, hi) in spans.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("match_id", type=int)
    ap.add_argument("--events", required=True, type=Path, help="Wyscout folder or zip (holds events.json)")
    ap.add_argument("--tracking", type=Path)
    ap.add_argument("--video", type=Path)
    ap.add_argument(
        "--private", action="store_true", help="club match: write the manifest to private/manifests (never published)"
    )
    args = ap.parse_args()

    mid = args.match_id
    mpath = manifest_path(mid, private=args.private)
    for existing in (MANIFEST_DIR / f"{mid}.json", PRIVATE_MANIFEST_DIR / f"{mid}.json"):
        if existing.exists():
            raise SystemExit(f"manifest already exists: {_rel(existing)} (edit it deliberately instead)")
    raw = config.RAW_DIR / str(mid)

    with tempfile.TemporaryDirectory() as tmp:
        src = args.events.expanduser()
        if src.suffix.lower() == ".zip":
            with zipfile.ZipFile(src) as zf:
                zf.extractall(tmp)
            data_dir = find_data_dir(Path(tmp))
        else:
            data_dir = find_data_dir(src)
        version = data_dir.name if data_dir.name.startswith("v") else "v0"
        files = {}
        for f in sorted(data_dir.glob("*.json")):
            dst = _copy_new(f, raw / version / f.name)
            files[f.name] = {"size_bytes": dst.stat().st_size, "sha256": sha256_file(dst)}
    events = {"source": "wyscout_files", "api_version": version, "path": _rel(raw / version), "files": files}
    if src.suffix.lower() == ".zip":
        z = _copy_new(src, raw / "source" / src.name)
        events["archive"] = {"path": _rel(z), "size_bytes": z.stat().st_size, "sha256": sha256_file(z)}

    tracking = None
    if args.tracking:
        t = _copy_new(args.tracking.expanduser(), raw / f"{mid}_fulltracking.parquet")
        tracking = {
            "source": "hudl_broadcast_tracking",
            "path": _rel(t),
            "size_bytes": t.stat().st_size,
            "sha256": sha256_file(t),
            "fps": _fps(t),
            "clock": "videoTimeMs / 1000 == events videoTimestamp == video_s",
        }
    video = None
    if args.video:
        v = _copy_new(args.video.expanduser(), config.VIDEO_DIR / str(mid) / f"{mid}_broadcast{args.video.suffix}")
        video = {
            "source": "match video",
            "path": _rel(v),
            "original_name": args.video.name,
            "size_bytes": v.stat().st_size,
            "block_sha256": block_digest(v, 128),
            "block_mb": 128,
            "offset_s": 0.0,
            "offset_status": "unverified",
            "offset_evidence": [],
        }

    data_dir = config.ROOT / events["path"]
    directions = {}
    dpath = data_dir / "directions.json"
    if dpath.exists():
        for p, d in json.loads(dpath.read_text(encoding="utf-8")).items():
            if d.get("leftToRightTeamId") is None:
                continue  # a period that was not played (no extra time)
            directions[PERIOD_KEYS.get(p, p)] = int(d["leftToRightTeamId"])
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "match_id": mid,
        "events": events,
        "tracking": tracking,
        "video": video,
        "orientation": {
            "source": "directions.json (confirm with tracking: /ingest-match)",
            "l2r_team_by_period": directions,
        },
        "periods": _periods(data_dir, config.ROOT / tracking["path"] if tracking else None),
    }
    manifest["orientation"]["l2r_team_by_period"] = {p: t for p, t in directions.items() if p in manifest["periods"]}
    validate_manifest(manifest)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "match_id": mid,
                "manifest": _rel(mpath),
                "events_files": len(files),
                "tracking": bool(tracking),
                "video": bool(video),
                "offset_status": "unverified",
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
