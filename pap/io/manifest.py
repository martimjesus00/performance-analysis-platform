"""Match manifest: one JSON file per match describing its sources, checksums and clocks.

`data/manifests/<match_id>.json` is the single description of a match's files. Loaders read
paths from it instead of guessing file names, and `verify()` checks that the files on disk are
the ones the analysis was validated on (sizes always; checksums on request).

Clock convention (see .claude/rules/coordinates.md): Wyscout `videoTimestamp` = tracking
`videoTimeMs / 1000` = `video_s`; time inside the video file =
`(video_s - video.offset_s) / (1 + video.offset_rate)`. `offset_rate` (optional, default 0) is a
clock drift: the offset changes by `offset_rate` seconds per second of video.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from pap import config

MANIFEST_DIR = config.DATA_DIR / "manifests"
# Matches that must not be published (club data) keep their manifest here; private/ is git-ignored.
PRIVATE_MANIFEST_DIR = config.ROOT / "private" / "manifests"
SCHEMA_VERSION = 1
REQUIRED_KEYS = ("schema_version", "match_id", "events", "tracking", "video", "orientation", "periods")
OFFSET_STATUSES = ("unverified", "verified_visual", "verified_frame")
_CHUNK = 8 * 1024 * 1024


class ManifestError(ValueError):
    """The manifest is missing, malformed or inconsistent."""


def manifest_path(match_id: int, private: bool = False) -> Path:
    """Where the manifest of `match_id` is (or would be written): the public folder, or the private
    one when asked or when the match already has a private manifest."""
    name = f"{int(match_id)}.json"
    if private or (PRIVATE_MANIFEST_DIR / name).exists() and not (MANIFEST_DIR / name).exists():
        return PRIVATE_MANIFEST_DIR / name
    return MANIFEST_DIR / name


def resolve(path: str) -> Path:
    """Manifest paths are relative to the project root (absolute paths are kept)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else config.ROOT / p


def validate_manifest(m: dict) -> None:
    """Raise ManifestError if required fields are missing or inconsistent."""
    missing = [k for k in REQUIRED_KEYS if k not in m]
    if missing:
        raise ManifestError(f"manifest missing keys: {missing}")
    if m["schema_version"] != SCHEMA_VERSION:
        raise ManifestError(f"schema_version {m['schema_version']} != {SCHEMA_VERSION}")
    periods = m["periods"]
    if not isinstance(periods, dict) or not periods:
        raise ManifestError("periods must be a non-empty {period: [start_video_s, end_video_s]} map")
    for name, span in periods.items():
        if not (isinstance(span, list) and len(span) == 2 and float(span[0]) < float(span[1])):
            raise ManifestError(f"period {name}: expected [start, end] with start < end")
    l2r = (m["orientation"] or {}).get("l2r_team_by_period", {})
    unknown = sorted(set(l2r) - set(periods))
    if unknown:
        raise ManifestError(f"orientation refers to unknown periods {unknown}")
    if not (m["events"] or {}).get("path"):
        raise ManifestError("events.path is required")
    tracking = m["tracking"] or {}
    if tracking and (not tracking.get("path") or not tracking.get("fps")):
        raise ManifestError("tracking needs path and fps (or set tracking to null)")
    video = m["video"] or {}
    if video:
        if not video.get("path"):
            raise ManifestError("video.path is required (or set video to null)")
        if video.get("offset_status") not in OFFSET_STATUSES:
            raise ManifestError(f"video.offset_status must be one of {OFFSET_STATUSES}")
        if not isinstance(video.get("offset_s"), (int, float)):
            raise ManifestError("video.offset_s must be a number (seconds)")
        rate = video.get("offset_rate", 0.0)
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not -1 < rate < 1:
            raise ManifestError("video.offset_rate must be a number between -1 and 1 (seconds per second)")


def load_manifest(match_id: int, path: Optional[Path] = None) -> dict:
    """Read and validate the manifest of `match_id`."""
    p = Path(path) if path else manifest_path(match_id)
    if not p.exists():
        raise ManifestError(f"no manifest for match {match_id} ({p})")
    m = json.loads(p.read_text(encoding="utf-8"))
    validate_manifest(m)
    if int(m["match_id"]) != int(match_id):
        raise ManifestError(f"manifest {p.name} describes match {m['match_id']}, not {match_id}")
    return m


def find_manifest(match_id: int) -> Optional[dict]:
    """The manifest if one exists, else None (a malformed manifest still raises)."""
    return load_manifest(match_id) if manifest_path(match_id).exists() else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def block_digest(path: Path, block_mb: int = 128) -> str:
    """sha256 of the concatenated hex sha256 of consecutive `block_mb` MiB blocks.

    Used for multi-GB videos: blocks can be hashed in separate, resumable steps.
    """
    size = block_mb * 1024 * 1024
    hexes = []
    with open(path, "rb") as fh:
        while True:
            h = hashlib.sha256()
            remaining = size
            while remaining:
                chunk = fh.read(min(_CHUNK, remaining))
                if not chunk:
                    break
                h.update(chunk)
                remaining -= len(chunk)
            if remaining == size:
                break
            hexes.append(h.hexdigest())
    return hashlib.sha256("".join(hexes).encode()).hexdigest()


def file_entries(m: dict) -> Iterator[Dict]:
    """Every file the manifest pins, as {role, path, size_bytes, sha256 | block_sha256 + block_mb}."""
    events = m["events"]
    base = events["path"]
    for name, meta in sorted((events.get("files") or {}).items()):
        yield {"role": f"events:{name}", "path": f"{base}/{name}", **meta}
    if events.get("archive"):
        yield {"role": "events:archive", **events["archive"]}
    for role in ("tracking", "video"):
        meta = m.get(role) or {}
        if meta.get("path"):
            keep = ("path", "size_bytes", "sha256", "block_sha256", "block_mb")
            yield {"role": role, **{k: meta[k] for k in keep if k in meta}}


def verify(m: dict, hashes: bool = False) -> List[Dict]:
    """Check every pinned file: exists, size, and (with hashes=True) checksum.

    Returns one dict per file: role, path, exists, size_ok, hash_ok (None when not checked).
    """
    out = []
    for e in file_entries(m):
        p = resolve(e["path"])
        row = {"role": e["role"], "path": e["path"], "exists": p.exists(), "size_ok": None, "hash_ok": None}
        if row["exists"]:
            if "size_bytes" in e:
                row["size_ok"] = p.stat().st_size == int(e["size_bytes"])
            if hashes and e.get("sha256"):
                row["hash_ok"] = sha256_file(p) == e["sha256"]
            elif hashes and e.get("block_sha256"):
                row["hash_ok"] = block_digest(p, int(e.get("block_mb", 128))) == e["block_sha256"]
        out.append(row)
    return out


def period_of(m: dict, video_s: float) -> Optional[str]:
    """Period containing `video_s` according to the manifest (None outside all periods)."""
    for name, (start, end) in m["periods"].items():
        if float(start) <= video_s < float(end):
            return name
    return None
