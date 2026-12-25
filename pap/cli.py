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
        blind=args.blind,
        relabel=args.relabel,
    )
    return 0


def cmd_gpt_check(args) -> int:
    """Check, with a free call, that the OpenAI key works and the reading model is open to it."""
    from pap.video import gpt as G

    try:
        model = G.check()
    except G.GptUnavailable as e:
        print(f"STOPPED: {e}")
        return 1
    except Exception as e:  # noqa: BLE001 (the API's own message, key masked)
        print(f"STOPPED: OpenAI answered: {G.safe(e)}")
        return 1
    print(f"OpenAI key works · {model} is available to this account")
    return 0


def _gpt_report_lines(rep: dict) -> List[str]:
    from pap.video.gpt import display

    def r(x):
        return f"{x['right']} of {x['of']} ({round(100 * x['rate'])}%)" if x and x.get("of") else "no clips"

    if not rep.get("clips"):
        return ["No labelled clip has a GPT reading yet."]
    out = [
        f"GPT right in {r(rep['gpt'])} labelled clips (main structure) · your system among its structures: "
        f"{r(rep.get('gpt_any'))} · when it names a system: {r(rep['gpt_when_it_answers'])}"
        f" · tracking suggestion on the same clips: {r(rep['tracking'])}",
        " | ".join(
            f"{m.replace('_', '-')}: GPT {v['gpt']['right']}/{v['gpt']['of']}, tracking {v['tracking']['right']}/{v['tracking']['of']}"
            for m, v in rep["by_moment"].items()
        ),
        f"Clips you found impossible to identify: {rep['unclear_labels']['clips']}, GPT also unclear in "
        f"{rep['unclear_labels']['gpt_unclear_too']}; GPT unclear where you saw a system: {rep['gpt_unclear_on_labelled_systems']}",
    ]
    if rep["confusions"]:
        out.append(
            "Mix-ups (yours -> GPT): "
            + ", ".join(f"{c['label']} -> {display(c['gpt'])} x{c['clips']}" for c in rep["confusions"])
        )
    out.append(
        f"Estimated cost of these readings: ${rep['cost_usd']:.2f} (list prices; the OpenAI dashboard has the billed amount)"
    )
    return out


def _reading_line(md, label_of: dict, head: str, row: dict) -> str:
    """One line on a reading: GPT's structures, the analyst's label when there is one (✓ the main
    structure, ≈ one of them, ✗ neither), frames, cost and the drawing."""
    from pap.video import gpt as G

    head = f"{head} {md.team_name(int(row['team_id']))} {row['moment'].replace('_', '-')}"
    if row.get("error"):
        return f"{head}: not read, {row['error']}"
    lab = label_of.get(row["clip_id"])
    found = G.structure_lines(row)
    mark = ""
    if lab is not None:
        mark = " ✓" if G.lines_of(lab) == G.lines_of(row["system"]) else " ≈" if G.lines_of(lab) in found else " ✗"
    yours = "" if lab is None else f" · yours {G.display(G.lines_of(lab))}{mark}"
    seen = " → ".join(G.display(x) for x in found)
    drawing = row.get("drawing") or {}
    drawn = (
        "" if not drawing else " · no drawing" if drawing.get("error") else f" · drawn at {drawing['frame_clip_s']:g} s"
    )
    return (
        f"{head}: GPT {seen} ({round(100 * float(row['confidence']))}% sure){yours}"
        f" · {row['frames_read']} frames · ${float(row['cost_usd']):.2f}{drawn}"
    )


def _team_id(md, text: str):
    """The id of the match's team named (or numbered) `text`; None when it is no team or more than one."""
    ids = [int(t) for t in md.teams]
    text = str(text).strip()
    if text.isdigit() and int(text) in ids:
        return int(text)
    low = text.lower()
    exact = [t for t in ids if md.team_name(t).lower() == low]
    part = [t for t in ids if low in md.team_name(t).lower()]
    return exact[0] if exact else part[0] if len(part) == 1 else None


def cmd_gpt_systems(args) -> int:
    """GPT reads the system of clips from the video (labelled clips by default) and the readings are
    compared with the analyst's labels and with the tracking suggestion. In quick mode (the default)
    each clip is one request with the reading and its drawing; with --batch the requests go to the
    Batch API, and running the command again saves the answers that came in."""
    from pap.io.load import load_match
    from pap.review import labels as L
    from pap.video import gpt as G
    from pap.video import gpt_quick as Q

    st = G.settings()
    if args.effort:
        st["reasoning_effort"] = args.effort
    if args.mode:
        st["mode"] = args.mode
    quick = st["mode"] == "quick"
    if args.batch and not quick:
        print("STOPPED: the Batch API takes one request per clip, which is the quick mode (--mode quick).")
        return 1
    labels = L.load_labels(L.labels_path(args.match_id))
    report_path = config.DATA_DIR / "labels" / f"{args.match_id}_gpt_report.json"
    if not args.report:
        every_clip = args.clips == "all" or bool(args.sample)
        md = load_match(args.match_id, tracking=every_clip)
        reader = G.Reader(
            md,
            Path(args.video) if args.video else None,
            st=st,
            labels_file=L.labels_path(args.match_id),
            examples=not args.no_examples,
        )
        why = reader.unavailable()
        if why:
            print(f"STOPPED: {why}")
            return 1
        team_id = None
        if args.team:
            team_id = _team_id(md, args.team)
            if team_id is None:
                names = ", ".join(md.team_name(int(t)) for t in md.teams)
                print(f"STOPPED: no single team of this match is called {args.team!r} (teams: {names}).")
                return 1
        label_of = {r["clip_id"]: r.get("label") for r in labels.to_dict("records")}
        if args.batch:  # first save the answers of batches sent before
            for path in Q.pending(md.match_id):
                res = Q.collect(reader, path, st, lambda row: print(_reading_line(md, label_of, "[batch]", row)))
                for note in res["notes"]:
                    print(f"Batch sent {Q.load_job(path)['created_at'][:16].replace('T', ' ')} UTC, {note}")
        version = Q.QUICK_VERSION if quick else G.PROMPT_VERSION
        if every_clip:
            from pap.analysis.clips import match_clips, review_sample

            clips = match_clips(md)
            if team_id is not None:  # one team only, e.g. the next opponent
                clips = clips[clips["team_id"].astype(int) == team_id].reset_index(drop=True)
            share = config.get("clips", "review_max_estimated_share")
            hard = clips["estimated_share"] > share
            if args.sample:  # the review page's sampler: teams and moments in equal shares, readable clips only
                clips = review_sample(clips, args.sample, seed=md.match_id)
                over = "teams and moments" if team_id is None else f"the moments of {md.team_name(team_id)}"
                print(
                    f"A sample of {len(clips)} clips over {over}, leaving out the {int(hard.sum())} where "
                    f"more than {share:.0%} of the positions are estimated off camera."
                )
            elif not args.no_skip and hard.any():
                clips = clips[~hard]
                print(
                    f"Leaving out {int(hard.sum())} clips where more than {share:.0%} of the positions are estimated "
                    "off camera: GPT cannot see the structure there either (--no-skip reads them too)."
                )
            rows = clips.to_dict("records")
        else:
            rows = labels.to_dict("records")
            if team_id is not None:
                rows = [r for r in rows if int(r["team_id"]) == team_id]
        if args.clip:
            rows = [r for r in rows if r["clip_id"] in set(args.clip)]
        done = G.load_readings(reader.path)
        same = done[(done["model"] == st["model"]) & (done["prompt"] == version)]
        if not args.redo:
            rows = [r for r in rows if r["clip_id"] not in set(same["clip_id"])]
        waiting = Q.in_flight(md.match_id) if args.batch else set()
        rows = [r for r in rows if r["clip_id"] not in waiting]
        rows = rows[: args.limit] if args.limit else rows
        if rows:
            ext = L.load_extensions(L.extensions_path(md.match_id))
            tasks = [reader.task(r, ext.get(r["clip_id"], (0.0, 0.0))) for r in rows]
            seconds = sum(t.end_file_s - t.start_file_s for t in tasks)
            n_ex = int(st["examples_per_request"]) if reader.use_examples and len(labels) > 1 else 0
            if quick:
                est = Q.estimate(len(tasks), st, n_ex, same if len(same) else None, batch=args.batch)
                how = "sent to OpenAI's Batch API" if args.batch else "one request per clip"
                worst = (
                    f"; up to ${est['total_max']:.2f} if OpenAI never reuses the cached instructions and examples"
                    if est["per_clip_max"] > est["per_clip"]
                    else ""
                )
                print(
                    f"{len(tasks)} clips ({seconds:.0f} s of video) for {st['model']}, {st['reasoning_effort']} effort, "
                    f"{how} with {st['quick_frames']} frames, reading and drawing together: about ${est['total']:.2f} "
                    f"(${est['per_clip']:.2f} a clip{worst}; {est['basis']})."
                )
                if args.batch:
                    print("The answers come within 24 hours; run this same command again to save them.")
            elif len(same):
                est = G.estimate(len(tasks), seconds, st, same["cost_usd"])
            else:  # from the latest earlier prompt with this model, plus what it did not have
                history = G.load_readings(reader.path, latest=False)
                history = history[history["model"] == st["model"]].sort_values("read_at")
                base = history[history["prompt"] == history["prompt"].iloc[-1]] if len(history) else history
                had = bool(base["examples"].dropna().astype(str).str.len().gt(0).any())
                efforts = list(G.EFFORTS)
                before = base["effort"].mode().iloc[0] if len(base) else st["reasoning_effort"]
                more = before in efforts and efforts.index(st["reasoning_effort"]) > efforts.index(before)
                est = G.estimate(
                    len(tasks),
                    seconds,
                    st,
                    base["cost_usd"] if len(base) else None,
                    0 if had else n_ex * int(st["example_frames"]),
                    float(st["max_output_tokens"]) / 4 if more else 0.0,
                )
            if not quick:
                print(
                    f"{len(tasks)} clips ({seconds:.0f} s of video) for {st['model']}, {st['reasoning_effort']} effort: "
                    f"about ${est['total']:.2f} (${est['per_clip']:.2f} a clip; {est['basis']})."
                )
            if n_ex:
                print(
                    f"Each clip goes with up to {n_ex} of your labelled clips as examples: never itself, and for a "
                    "labelled clip only clips of the other half, so the score counts clips that were not examples."
                )
            if st["draw"] and not quick:
                from pap.video import gpt_draw as D

                print(
                    f"Each reading that names a system also gets a drawing of its lines: up to "
                    f"${D.estimate_per_drawing(st) * len(tasks):.2f} more."
                )
            if not args.yes and input("Go ahead? [y/N] ").strip().lower() not in ("y", "yes", "s", "sim"):
                print("Nothing read." if not args.batch else "Nothing sent.")
                return 0
            if args.batch:
                job = Q.submit(
                    reader,
                    tasks,
                    st,
                    lambda i: print(f"Preparing clip {i} of {len(tasks)}", end="\r", flush=True),
                    lambda message: print("\r" + message.ljust(30), flush=True),
                )
                sent = sum(len(b["clip_ids"]) for b in job["batches"])
                print()
                for note in job["notes"]:
                    print(note)
                if sent:
                    print(
                        f"Sent {sent} clips to OpenAI's Batch API in {len(job['batches'])} part(s) (job: {job['path']}). "
                        "The answers come within 24 hours: run this same command again to save them."
                    )
            else:

                def progress(i, row):
                    print(_reading_line(md, label_of, f"[{i}/{len(tasks)}]", row))

                out = reader.read_many(tasks, progress)
                failed = [r for r in out if r.get("error")]
                spent = sum(float(r["cost_usd"] or 0) for r in out if not r.get("error"))
                print(
                    f"Read {len(out) - len(failed)} of {len(out)} clips · about ${spent:.2f}"
                    + (f" · {len(failed)} failed" if failed else "")
                )
        elif waiting:
            print(f"Nothing new to send: {len(waiting)} clips are waiting for OpenAI's answers (run again later).")
        else:
            print(
                "Nothing to read: those clips already have a reading with this model and prompt (--redo reads again)."
            )
    rep = G.evaluate(G.load_readings(G.results_path(args.match_id)), labels)
    versions = G.evaluate_versions(G.results_path(args.match_id), labels)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({**rep, "by_prompt": versions}, indent=1), encoding="utf-8")
    if len(labels):
        print("\n".join(_gpt_report_lines(rep)))
    else:
        print("No clip of this match is labelled, so there is nothing to score the readings against.")
    if len(versions) > 1:
        print(
            "By prompt version: "
            + " · ".join(
                f"{v}: {x['gpt']['right']} of {x['gpt']['of']} right" for v, x in versions.items() if x.get("clips")
            )
        )
    print(f"Readings: {G.results_path(args.match_id)} · report: {report_path}")
    return 0


def cmd_gpt_draw(args) -> int:
    """GPT draws the lines of readings made before on the clearest frame of each clip."""
    from pap.io.load import load_match
    from pap.review import labels as L
    from pap.video import gpt as G
    from pap.video import gpt_draw as D

    st = G.settings()
    md = load_match(args.match_id, tracking=False)
    reader = G.Reader(md, Path(args.video) if args.video else None, st=st, labels_file=L.labels_path(args.match_id))
    why = reader.unavailable()
    if why:
        print(f"STOPPED: {why}")
        return 1
    rows = G.load_readings(reader.path)
    rows = rows[rows["system"].map(G.lines_of) != G.UNCLEAR]
    if args.clip:
        rows = rows[rows["clip_id"].isin(set(args.clip))]
    if not args.redo:
        rows = rows[[not D.drawing_path(md.match_id, c).exists() for c in rows["clip_id"]]]
    rows = rows.head(args.limit) if args.limit else rows
    if rows.empty:
        print("Nothing to draw: every reading that names a system has a drawing (--redo draws again).")
        return 0
    per = D.estimate_per_drawing(st)
    print(
        f"{len(rows)} readings to draw with {st['model']}: up to ${per * len(rows):.2f} (${per:.2f} a drawing, rough)."
    )
    if not args.yes and input("Go ahead? [y/N] ").strip().lower() not in ("y", "yes", "s", "sim"):
        print("Nothing drawn.")
        return 0
    records = {r["clip_id"]: r for r in rows.to_dict("records")}
    tasks = [G.task_from_reading(md, r) for r in records.values()]

    def job(task):
        return {**records[task.clip_id], "drawing": reader.draw(task, records[task.clip_id])}

    def progress(i, row):
        d = row["drawing"]
        head = f"[{i}/{len(tasks)}] {md.team_name(int(row['team_id']))} {row['moment'].replace('_', '-')} {G.display(G.lines_of(row['system']))}"
        if d.get("error"):
            print(f"{head}: no drawing, {d['error']}")
            return
        shows = "" if d["system_in_frame"] == d["system"] else f", the frame shows {G.display(d['system_in_frame'])}"
        print(
            f"{head}: drawn at {d['frame_clip_s']:g} s ({len(d['players'])} players marked{shows}) · ${d['cost_usd']:.2f}"
        )

    out = reader.read_many(tasks, progress, job=job)
    spent = sum(float(r["drawing"].get("cost_usd") or 0) for r in out)
    print(f"Drew {sum(1 for r in out if not r['drawing'].get('error'))} of {len(out)} · about ${spent:.2f}")
    print(f"Drawings: {D.drawings_dir(md.match_id)} · they show under each clip on the review page")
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
    r.add_argument("--blind", action="store_true", help="label blind: hide the suggestions, GPT and earlier labels")
    r.add_argument("--relabel", action="store_true", help="label again, blind, the clips you labelled before")
    r.set_defaults(func=cmd_review)

    g = sub.add_parser("gpt-check", help="check that the OpenAI key in .env works (a free call)")
    g.set_defaults(func=cmd_gpt_check)
    g = sub.add_parser(
        "gpt-systems",
        help="GPT reads the system of clips from the video (uses OpenAI credit) and is compared with your labels",
    )
    g.add_argument("match_id", type=int)
    g.add_argument("--clips", choices=("labelled", "all"), default="labelled", help="which clips (default: labelled)")
    g.add_argument("--clip", action="append", help="only this clip id (repeat for more)")
    g.add_argument("--limit", type=int, help="read at most this many clips")
    g.add_argument("--redo", action="store_true", help="read again clips read before with the same model and prompt")
    g.add_argument(
        "--effort", choices=("low", "medium", "high", "xhigh", "max"), help="reasoning effort (default: settings)"
    )
    g.add_argument("--video", help="the match video, if it is not in data/video/<match>/")
    g.add_argument("--yes", action="store_true", help="do not ask before reading")
    g.add_argument(
        "--report", action="store_true", help="only compare the readings so far with the labels (no API calls)"
    )
    g.add_argument("--no-examples", action="store_true", help="read without your labelled clips as examples")
    g.add_argument(
        "--mode",
        choices=("quick", "agent"),
        help="quick: one request per clip, reading and drawing together; agent: the model asks for frames (default: settings)",
    )
    g.add_argument(
        "--batch",
        action="store_true",
        help="send the clips to OpenAI's Batch API (half price, answers within 24 h); run it again to save the answers",
    )
    g.add_argument(
        "--sample", type=int, help="read a sample of this many clips over teams and moments (from all clips)"
    )
    g.add_argument("--team", help="only this team's clips (name or id), e.g. the next opponent")
    g.add_argument(
        "--no-skip", action="store_true", help="with --clips all, also read clips where most positions are off camera"
    )
    g.set_defaults(func=cmd_gpt_systems)
    g = sub.add_parser(
        "gpt-draw", help="GPT draws the lines of its readings on the clearest frame (uses OpenAI credit)"
    )
    g.add_argument("match_id", type=int)
    g.add_argument("--clip", action="append", help="only this clip id (repeat for more)")
    g.add_argument("--limit", type=int, help="draw at most this many readings")
    g.add_argument("--redo", action="store_true", help="draw again readings that have a drawing")
    g.add_argument("--video", help="the match video, if it is not in data/video/<match>/")
    g.add_argument("--yes", action="store_true", help="do not ask before drawing")
    g.set_defaults(func=cmd_gpt_draw)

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
