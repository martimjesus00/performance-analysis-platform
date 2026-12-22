"""Compact command-line interface used by the skills and subagents.

Every command prints one line of JSON (small enough to read in a terminal or an LLM context)
and never prints raw tables.

    python -m pap.cli audit 5828004 [--no-tracking]
    python -m pap.cli manifest-check 5828004 [--hash]
    python -m pap.cli clips 5828004 --team Spain --type shot [--period 2E] [--out outputs/x.xml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from pap import config


def _dump(obj) -> None:
    print(json.dumps(obj, separators=(",", ":"), default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _manifest_summary(match_id: int, hashes: bool = False) -> dict:
    from pap.io.manifest import ManifestError, find_manifest, verify

    try:
        m = find_manifest(match_id)
    except ManifestError as exc:
        return {"present": True, "valid": False, "error": str(exc)}
    if m is None:
        return {"present": False}
    rows = verify(m, hashes=hashes)
    out = {
        "present": True,
        "valid": True,
        "files": len(rows),
        "missing": [r["role"] for r in rows if not r["exists"]],
        "size_mismatch": [r["role"] for r in rows if r["size_ok"] is False],
        "offset_s": (m.get("video") or {}).get("offset_s"),
        "offset_rate": (m.get("video") or {}).get("offset_rate", 0.0) if m.get("video") else None,
        "offset_status": (m.get("video") or {}).get("offset_status"),
    }
    if hashes:
        out["hash_mismatch"] = [r["role"] for r in rows if r["hash_ok"] is False]
        out["hash_checked"] = sum(r["hash_ok"] is not None for r in rows)
    return out


def cmd_manifest_check(args) -> int:
    summary = _manifest_summary(args.match_id, hashes=args.hash)
    _dump({"match_id": args.match_id, "manifest": summary})
    bad = (
        not summary.get("present")
        or not summary.get("valid")
        or summary.get("size_mismatch")
        or summary.get("hash_mismatch")
    )
    return 1 if bad else 0


def _events_summary(md) -> dict:
    from pap.model.match import PERIOD_ORDER

    ev = md.events
    periods = [p for p in PERIOD_ORDER if p in set(ev["period"].dropna())]
    monotonic = {p: bool(g["video_s"].dropna().is_monotonic_increasing) for p, g in ev.groupby("period")}
    reds = ev[ev["red_card"].fillna(False).astype(bool)] if "red_card" in ev else ev.iloc[0:0]
    return {
        "n": int(len(ev)),
        "periods": periods,
        "teams": {str(t): info.get("name") for t, info in md.teams.items()},
        "score_final": {info.get("name"): info.get("score_total") for info in md.teams.values()},
        "score_regular_time": {info.get("name"): info.get("score") for info in md.teams.values()},
        "video_s_monotonic_by_period": monotonic,
        "video_s_missing": int(ev["video_s"].isna().sum()),
        "red_cards": [
            {"team": int(r.team_id), "player": r.player_name, "period": r.period, "video_s": round(float(r.video_s), 3)}
            for r in reds.itertuples()
        ],
    }


def _players_on_pitch(md, pl, fr):
    from pap.model import availability

    t = pl["frame"].map(fr.set_index("frame")["video_s"]).to_numpy()
    return pl[availability.on_pitch_mask(md, pl["team_id"].to_numpy(), pl["player_id"].to_numpy(), t)]


def _tracking_summary(md) -> dict:
    td = md.tracking
    if td is None:
        return {"present": False}
    fr, pl = td.frames, td.players
    out = {
        "present": True,
        "frames": int(len(fr)),
        "fps": td.fps,
        "periods": {
            p: [round(float(g.video_s.min()), 2), round(float(g.video_s.max()), 2)]
            for p, g in fr.groupby("period", sort=False)
        },
        "ball_present_share": round(float(fr["ball_X"].notna().mean()), 3),
        "estimated_share_by_team": {
            str(t): round(float(1 - g["visible"].mean()), 3)
            for t, g in _players_on_pitch(md, pl, fr).groupby("team_id")
        },
        "unmapped_jersey_share": round(float(pl["player_id"].isna().mean()), 4),
        "l2r": {p: int(t) for p, t in td.l2r.items()},
        "directions_file": {p: int(t) for p, t in (md.directions or {}).items()},
    }
    out["orientation_agrees"] = all(out["l2r"].get(p) == t for p, t in out["directions_file"].items())
    return out


def _availability_summary(md) -> dict:
    try:
        from pap.model import availability
    except ImportError:  # pragma: no cover - module added in P1
        return {"available": False}
    return availability.audit(md)


def cmd_audit(args) -> int:
    from pap.io.load import load_match

    md = load_match(args.match_id, tracking=not args.no_tracking)
    report = {
        "match_id": md.match_id,
        "label": md.label,
        "manifest": _manifest_summary(md.match_id),
        "events": _events_summary(md),
        "tracking": _tracking_summary(md),
        "availability": _availability_summary(md),
        "notes": md.notes,
    }
    _dump(report)
    return 0


def cmd_tactical(args) -> int:
    from pap.io.load import load_match
    from pap.video.tactical import draw

    md = load_match(args.match_id, tracking=True)
    team_id = md.team_id_by_name(args.team) if not str(args.team).isdigit() else int(args.team)
    out = Path(args.out) if args.out else config.OUTPUT_DIR / f"{md.match_id}_{team_id}_tactical_{args.at:g}.png"
    try:
        print(draw(md, team_id, args.at, out, image=Path(args.image) if args.image else None))
    except ValueError as e:
        print(e)
        return 1
    return 0


def cmd_broadcast(args) -> int:
    """Formation lines drawn on the broadcast frame, calibrated from landmarks picked on it."""
    import json

    import numpy as np
    from PIL import Image

    from pap.video import camera
    from pap.video.broadcast import draw, estimate_offset, extract_frame

    if args.list_landmarks:
        for name, (x, y) in camera.landmarks().items():
            print(f"{name:24s} X={x:7.2f}  Y={y:6.2f}")
        return 0
    if args.match_id is None or args.team is None or args.at is None:
        print("broadcast needs <match_id> --team --at (or --list-landmarks)")
        return 2
    from pap.io.load import load_match

    md = load_match(args.match_id, tracking=True)
    team_id = md.team_id_by_name(args.team) if not str(args.team).isdigit() else int(args.team)
    stem = f"{md.match_id}_{team_id}_broadcast_{args.at:g}"
    out = Path(args.out) if args.out else config.OUTPUT_DIR / f"{stem}.png"
    image = Path(args.image) if args.image else None
    if image is None:
        if not md.video_path:
            print("no video for this match: pass --image with the frame")
            return 2
        image = extract_frame(Path(md.video_path), args.at, out.with_name(f"{stem}_frame.jpg"))
    rgb = np.asarray(Image.open(image).convert("RGB"))
    if args.calibration:
        cal = camera.Calibration.load(Path(args.calibration))
    else:
        if not args.landmarks:
            print("give --landmarks (JSON: name or 'X,Y' -> [u, v]) or --calibration; see --list-landmarks")
            return 2
        text = Path(args.landmarks).read_text() if Path(args.landmarks).is_file() else args.landmarks
        try:
            cal = camera.calibrate(rgb, {k: tuple(v) for k, v in json.loads(text).items()}, file_s=args.at)
        except camera.CalibrationError as e:
            print(f"calibration refused: {e}")
            return 1
        print(cal.save(out.with_name(f"{stem}_calibration.json")))
    if args.check_sync:
        print(json.dumps(estimate_offset(md, cal, rgb, args.at)))
    try:
        print(draw(md, team_id, args.at, image, cal, out, offset_s=args.offset))
    except ValueError as e:
        print(e)
        return 1
    return 0


def cmd_parts(args) -> int:
    """The match cut into the moments of the game, as a Sportscode timeline and a page to browse."""
    from pap.analysis import parts as P
    from pap.io.load import load_match
    from pap.io.manifest import find_manifest
    from pap.video.sportscode import write_xml

    md = load_match(args.match_id, tracking=True)
    p = P.parts(md)
    if args.team:
        team_id = md.team_id_by_name(args.team) if not str(args.team).isdigit() else int(args.team)
        p = p[p["team_id"] == team_id]
    video = (find_manifest(md.match_id) or {}).get("video") or {}
    out = Path(args.xml) if args.xml else config.OUTPUT_DIR / f"{md.match_id}_parts.xml"
    from pap.review.labels import extensions_path, load_extensions

    write_xml(P.instances(p, video.get("duration_s"), load_extensions(extensions_path(md.match_id))), out)
    _dump(
        {
            "match_id": md.match_id,
            "parts": len(p),
            "minutes": P.summary(p),
            "set_piece_rules": str(md.set_piece_rules),
            "ball_from": "tracking" if md.tracking is not None else "events",
            "xml": str(out),
            "offset_status": video.get("offset_status", "no video in the manifest"),
        }
    )
    if args.no_page:
        return 0
    from pap.review.server import serve_parts

    serve_parts(md, port=args.port, open_browser=not args.no_browser, video=args.video)
    return 0


def cmd_review(args) -> int:
    """Review page of the clips by phase and moment, with the suggested system of each."""
    from pap.io.load import load_match
    from pap.review import labels as L

    md = load_match(args.match_id, tracking=True)
    labels_file = Path(args.labels) if args.labels else L.labels_path(md.match_id)
    if args.report or args.xml:
        from pap.analysis.clips import match_clips

        clips = match_clips(md)
    if args.report:
        print(json.dumps(L.agreement(L.load_labels(labels_file), clip_ids=clips["clip_id"]), indent=1))
        return 0
    if args.xml:
        from pap.analysis import formations as F
        from pap.video.sportscode import Instance, write_xml

        labels = L.load_labels(labels_file).set_index("clip_id")["label"].to_dict()
        extensions = L.load_extensions(L.extensions_path(md.match_id))
        pre, post = config.get("clips", "pre_s"), config.get("clips", "post_s")
        inst = []
        for c in clips.itertuples():
            label = labels.get(c.clip_id)
            system = c.suggested if label is None else label
            before, after = extensions.get(c.clip_id, (0.0, 0.0))
            inst.append(
                Instance(
                    round(max(0.0, c.start_file_s - pre - before), 3),
                    round(c.end_file_s + post + after, 3),
                    f"{c.team} {c.moment.replace('_', '-')}",
                    {
                        "System": "No clear system" if system == L.UNCLEAR else F.display(system),
                        "Suggested": F.display(c.suggested),
                        "Reviewed": "no" if label is None else "yes",
                    },
                )
            )
        print(write_xml(inst, Path(args.xml)))
        return 0
    from pap.review.server import serve

    per_match = 0 if args.all else args.per_match
    serve(
        md,
        port=args.port,
        open_browser=not args.no_browser,
        video=args.video,
        labels_file=labels_file,
        per_match=per_match,
    )
    return 0


def cmd_clips(args) -> int:
    from pap.io.load import load_match
    from pap.io.manifest import find_manifest
    from pap.model.match import match_clock_label
    from pap.video.sportscode import Instance, window, write_xml

    md = load_match(args.match_id, tracking=False)
    team_id = md.team_id_by_name(args.team) if not str(args.team).isdigit() else int(args.team)
    ev = md.events
    sel = ev[(ev["team_id"] == team_id) & (ev["type"] == args.type) & ev["video_s"].notna()]
    if args.period:
        sel = sel[sel["period"] == args.period]
    manifest = find_manifest(md.match_id) or {}
    video = manifest.get("video") or {}
    duration = video.get("duration_s")
    code = f"{md.team_name(team_id)} {args.type}"
    instances: List[Instance] = []
    for r in sel.itertuples():
        w = window(r.video_s, md.offset_at(r.video_s), duration_s=duration)
        if w is None:
            continue
        labels = {"Period": r.period, "Match clock": match_clock_label(r.match_s), "Player": r.player_name or ""}
        if args.type == "shot":
            labels["Outcome"] = "goal" if r.shot_goal else ("on target" if r.shot_on_target else "off target")
        instances.append(Instance(w[0], w[1], code, labels))
    out = Path(args.out) if args.out else config.OUTPUT_DIR / f"{md.match_id}_{team_id}_{args.type}.xml"
    write_xml(instances, out)
    _dump(
        {
            "match_id": md.match_id,
            "code": code,
            "instances": len(instances),
            "out": str(out),
            "offset_s": md.video_offset_s,
            "offset_rate": md.video_offset_rate,
            "offset_status": video.get("offset_status", "no manifest"),
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pap.cli", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="data integrity summary of a match (JSON)")
    a.add_argument("match_id", type=int)
    a.add_argument("--no-tracking", action="store_true")
    a.set_defaults(func=cmd_audit)

    m = sub.add_parser("manifest-check", help="files, sizes and (optionally) checksums of a match manifest")
    m.add_argument("match_id", type=int)
    m.add_argument("--hash", action="store_true", help="also verify checksums (slow for the video)")
    m.set_defaults(func=cmd_manifest_check)

    c = sub.add_parser("clips", help="Sportscode XML timeline of one event type for one team")
    c.add_argument("match_id", type=int)
    c.add_argument("--team", required=True, help="team name or id")
    c.add_argument("--type", required=True, help="Wyscout primary event type, e.g. shot, corner, pass")
    c.add_argument("--period", help="1H, 2H, 1E, 2E or P")
    c.add_argument("--out", help="output XML path (default outputs/<match>_<team>_<type>.xml)")
    c.set_defaults(func=cmd_clips)

    t = sub.add_parser("tactical", help="tactical view (lines linked) of one team at one video time, as PNG")
    t.add_argument("match_id", type=int)
    t.add_argument("--team", required=True, help="team name or id")
    t.add_argument(
        "--at", type=float, required=True, help="video time in seconds (nearest frame of the offensive phase)"
    )
    t.add_argument("--image", help="broadcast image of that instant, shown beside the pitch")
    t.add_argument("--out", help="output PNG path (default outputs/<match>_<team>_tactical_<at>.png)")
    t.set_defaults(func=cmd_tactical)

    q = sub.add_parser("parts", help="the match cut into the moments of the game: Sportscode timeline and a page")
    q.add_argument("match_id", type=int)
    q.add_argument("--team", help="only this team's rows (name or id)")
    q.add_argument("--xml", help="output XML path (default outputs/<match>_parts.xml)")
    q.add_argument("--no-page", action="store_true", help="write the timeline only, do not open the page")
    q.add_argument("--video", help="the match video, if it is not in data/video/<match>/")
    q.add_argument("--port", type=int, default=8765)
    q.add_argument("--no-browser", action="store_true", help="do not open the browser")
    q.set_defaults(func=cmd_parts)
    r = sub.add_parser("review", help="review page: clips by moment with the suggested system, to confirm or correct")
    r.add_argument("match_id", type=int)
    r.add_argument("--port", type=int, default=8765)
    r.add_argument("--no-browser", action="store_true", help="do not open the browser")
    r.add_argument("--report", action="store_true", help="print how often the suggestions were right, and stop")
    r.add_argument("--xml", help="write the clips with their systems as a Sportscode timeline, and stop")
    r.add_argument("--video", help="the match video, if it is not in data/video/<match>/")
    r.add_argument("--per-match", type=int, help="how many clips to offer (default: clips.review_per_match)")
    r.add_argument("--all", action="store_true", help="offer every clip, in video order")
    r.add_argument("--labels", help="labels file (default data/labels/<match>_systems.csv)")
    r.set_defaults(func=cmd_review)

    b = sub.add_parser("broadcast", help="formation lines drawn on the broadcast frame at one video-file time, as PNG")
    b.add_argument("match_id", type=int, nargs="?")
    b.add_argument("--team", help="team name or id")
    b.add_argument("--at", type=float, help="time in the video file (s), as shown by the video player")
    b.add_argument("--image", help="the frame at that time (default: extracted from the match video with ffmpeg)")
    b.add_argument("--landmarks", help="JSON (or a JSON file): landmark name or 'X,Y' -> [u, v] pixel in the frame")
    b.add_argument("--calibration", help="a calibration JSON saved by an earlier run, instead of --landmarks")
    b.add_argument(
        "--offset",
        type=float,
        help="video offset (s): tracking time = file time + offset (default: the manifest's, with its drift)",
    )
    b.add_argument("--check-sync", action="store_true", help="also estimate the offset from the players in the frame")
    b.add_argument("--list-landmarks", action="store_true", help="print the landmark names and their pitch coordinates")
    b.add_argument("--out", help="output PNG path (default outputs/<match>_<team>_broadcast_<at>.png)")
    b.set_defaults(func=cmd_broadcast)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
