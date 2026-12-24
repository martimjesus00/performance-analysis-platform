"""Local review page: every clip with its suggested system and a selector to correct it.

`python -m pap.cli review <match_id>` starts a small web server on this computer only (127.0.0.1)
and opens the page in the browser. The clips play straight from the match video on disk (HTTP range
requests: nothing is cut or copied), and each label is appended to data/labels/<match>_systems.csv.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from pap import config
from pap.analysis import formations as F
from pap.review import labels as L

PAGE = Path(__file__).with_name("page.html")
PARTS_PAGE = Path(__file__).with_name("parts.html")
DEFAULT_PORT = 8765
MAX_BODY = 10_000
CHUNK = 1 << 20
CLIENT_HEADER = "X-PAP-Review"  # a custom header: other web pages cannot post labels here


def systems(n_players: int) -> List[Dict]:
    """Systems offered for a clip with `n_players` outfield players: in-possession structures first."""
    names, _, _ = F.templates(n_players)
    ip = {"".join(map(str, x)) for x in F.in_possession_structures(n_players)}
    order = sorted(names, key=lambda k: (k not in ip, F.display(k)))
    return [{"name": k, "display": F.display(k), "in_possession": k in ip} for k in order]


class ReviewApp:
    """Clips, systems and labels of one match, independent of the web layer."""

    page = PAGE

    def __init__(
        self,
        clips: pd.DataFrame,
        labels_file: Path,
        video: Optional[Path],
        title: str,
        rules: str = "",
        extensions_file: Optional[Path] = None,
        gpt=None,
        blind: bool = False,
    ):
        self.clips = clips.set_index("clip_id", drop=False)
        self.gpt = gpt  # pap.video.gpt.Reader (or None): reads a clip's system from the video
        # Blind labelling: the page hides the tracking suggestion, GPT's reading, earlier labels and the
        # agreement, so that the analyst labels from the video alone; it shows the labels of this session.
        self.blind = bool(blind)
        self.session: Dict[str, str] = {}
        self.rules = rules
        self.labels_file = Path(labels_file)
        self.extensions_file = (
            Path(extensions_file)
            if extensions_file
            else self.labels_file.with_name(self.labels_file.stem.replace("_systems", "") + "_extensions.csv")
        )
        self.video = Path(video) if video else None
        self.title = title
        self.systems = {int(n): systems(int(n)) for n in sorted(set(clips["n_players"]))}
        self.lock = threading.Lock()

    def summary(self) -> Dict:
        """Agreement over the labels of the current clips, and how many labels belong to clips cut by
        earlier settings (they stay in the file for training, by their time window)."""
        labels = L.load_labels(self.labels_file)
        current = labels["clip_id"].isin(self.clips.index)
        out = L.agreement(labels[current])
        out["earlier"] = int((~current).sum())
        return out

    def blind_summary(self) -> Dict:
        return {"blind": True, "reviewed": len(self.session), "clips": int(len(self.clips))}

    def payload(self) -> Dict:
        labels = L.load_labels(self.labels_file)
        labels = labels[labels["clip_id"].isin(self.clips.index)]  # labels of clips that still exist
        clips = self.clips.copy()
        if self.blind:
            clips["suggested_share"] = 0.0
            clips["alternatives"] = [[] for _ in range(len(clips))]
            clips["estimated_share"] = 0.0
            return {
                "title": self.title,
                "blind": True,
                "video": self.video is not None and self.video.exists(),
                "pre_s": config.get("clips", "pre_s"),
                "post_s": config.get("clips", "post_s"),
                "clips": json.loads(clips.to_json(orient="records")),
                "labels": dict(self.session),
                "systems": {str(n): s for n, s in self.systems.items()},
                "display": {s["name"]: s["display"] for v in self.systems.values() for s in v},
                "summary": self.blind_summary(),
                "gpt": {"available": False, "why": "hidden while labelling blind", "readings": {}, "summary": {}},
                **_extension_payload(self.extensions_file, self.clips.index),
            }
        clips["alternatives"] = clips["alternatives"].map(lambda a: [[k, s] for k, s in a])
        return {
            "title": self.title,
            "video": self.video is not None and self.video.exists(),
            "pre_s": config.get("clips", "pre_s"),
            "post_s": config.get("clips", "post_s"),
            "clips": json.loads(clips.to_json(orient="records")),
            "labels": dict(zip(labels["clip_id"], labels["label"])),
            "systems": {str(n): s for n, s in self.systems.items()},
            "display": {s["name"]: s["display"] for v in self.systems.values() for s in v},
            "summary": self.summary(),
            "gpt": self.gpt_payload(labels),
            **_extension_payload(self.extensions_file, self.clips.index),
        }

    def gpt_reading(self, row: Dict) -> Dict:
        """A reading as the page shows it, with the system's name in the clip's list (to pick it)."""
        from pap.video import gpt as G

        clip = self.clips.loc[row["clip_id"]]
        names = [s["name"] for s in self.systems[int(clip["n_players"])]]
        num = lambda v: None if pd.isna(pd.to_numeric(v, errors="coerce")) else float(v)  # noqa: E731
        text = lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)  # noqa: E731

        def name_of(system: str):
            same = [k for k in names if G.lines_of(k) == system]
            return system if system in names else (same[0] if same else None)

        try:
            items = json.loads(row.get("structures") or "[]") if isinstance(row.get("structures"), str) else []
        except ValueError:
            items = []
        if not items:  # readings made before structures were asked for
            items = [{"system": str(row["system"]), "from_s": None, "to_s": None, "note": ""}]
        system = str(row["system"])
        return {
            "system": system,
            "display": G.display(system),
            "name": name_of(system),
            "structures": [
                {
                    "system": str(it["system"]),
                    "display": G.display(str(it["system"])),
                    "name": name_of(str(it["system"])),
                    "from_s": num(it.get("from_s")),
                    "to_s": num(it.get("to_s")),
                    "note": text(it.get("note")),
                }
                for it in items
            ],
            "confidence": num(row.get("confidence")),
            "players_seen": num(row.get("players_seen")),
            "inferred_players": num(row.get("inferred_players")),
            "examples": len([x for x in str(row.get("examples") or "").split(";") if x and x != "nan"]),
            "reason": text(row.get("reason")),
            "model": text(row.get("model")),
            "cost_usd": num(row.get("cost_usd")),
            "read_at": text(row.get("read_at")),
            "drawing": self.drawing_info(str(row["clip_id"])),
        }

    def drawing_info(self, clip_id: str) -> Optional[Dict]:
        """What the page shows of a clip's drawing (None without one)."""
        md = getattr(self.gpt, "md", None)
        if md is None:
            return None
        from pap.video import gpt_draw as D

        match_id = md.match_id
        rec = D.load_points(match_id, clip_id)
        if rec is None:
            return None
        if rec.get("error"):
            return {"error": str(rec["error"])}
        if not D.drawing_path(match_id, clip_id).exists():
            return None
        return {
            "url": f"/gpt-drawing?clip={clip_id}&v={rec.get('drawn_at', '')}",
            "frame_clip_s": rec.get("frame_clip_s"),
            "system_in_frame": _shown_system(rec.get("system_in_frame", "")),
            "off_screen": rec.get("off_screen", 0),
            "note": rec.get("note", ""),
            "cost_usd": rec.get("cost_usd"),
        }

    def gpt_payload(self, labels: pd.DataFrame) -> Dict:
        if self.gpt is None:
            return {"available": False, "why": "not set up", "readings": {}, "summary": {}}
        from pap.video import gpt as G

        readings = G.load_readings(self.gpt.path)
        readings = readings[readings["clip_id"].isin(self.clips.index)]
        why = self.gpt.unavailable()
        return {
            "available": why is None,
            "why": why or "",
            "model": self.gpt.st["model"],
            "readings": {r["clip_id"]: self.gpt_reading(r) for r in readings.to_dict("records")},
            "summary": G.evaluate(readings, labels),
        }

    def gpt_read(self, clip_id: str) -> Dict:
        """GPT watches one clip (its window with the analyst's extension) and names the system."""
        if clip_id not in self.clips.index:
            raise ValueError("unknown clip")
        if self.gpt is None or self.gpt.unavailable():
            raise ValueError(f"GPT is off: {self.gpt.unavailable() if self.gpt else 'not set up'}")
        ext = L.load_extensions(self.extensions_file).get(clip_id, (0.0, 0.0))
        row = self.gpt.read_and_draw(self.gpt.task(self.clips.loc[clip_id].to_dict(), ext))
        if row.get("error"):
            raise RuntimeError(row["error"])
        return {"ok": True, "reading": self.gpt_reading(row), "gpt_summary": self.gpt_summary()}

    def extend(self, clip_id: str, before_s: float, after_s: float) -> Dict:
        if clip_id not in self.clips.index:
            raise ValueError("unknown clip")
        clip = self.clips.loc[clip_id]
        with self.lock:
            row = L.save_extension(
                self.extensions_file,
                clip_id,
                clip.get("match_id"),
                before_s,
                after_s,
                clip["start_video_s"],
                clip["end_video_s"],
            )
        return {"ok": True, "before_s": row["before_s"], "after_s": row["after_s"]}

    def label(self, clip_id: str, label: str) -> Dict:
        if clip_id not in self.clips.index:
            raise ValueError("unknown clip")
        clip = self.clips.loc[clip_id].to_dict()
        allowed = {s["name"] for s in self.systems[int(clip["n_players"])]} | {L.UNCLEAR}
        if label not in allowed:
            raise ValueError("unknown system for this number of players")
        with self.lock:
            row = L.save_label(self.labels_file, clip, label, rules=self.rules)
            self.session[clip_id] = label
            if self.blind:
                return {
                    "ok": True,
                    "status": "unclear" if label == L.UNCLEAR else "saved",
                    "summary": self.blind_summary(),
                }
            summary = self.summary()
        return {"ok": True, "status": row["status"], "summary": summary, "gpt_summary": self.gpt_summary()}

    def gpt_summary(self) -> Dict:
        """GPT readings against the labels of the current clips (empty without a reader)."""
        if self.gpt is None:
            return {}
        from pap.video import gpt as G

        labels = L.load_labels(self.labels_file)
        return G.evaluate(G.load_readings(self.gpt.path), labels[labels["clip_id"].isin(self.clips.index)])


def _extension_payload(path: Optional[Path], ids) -> Dict:
    """The analyst's extensions of the listed clips, and the step and limit of the extend buttons."""
    ext = L.load_extensions(path) if path else {}
    keep = set(ids)
    return {
        "extensions": {k: v for k, v in ext.items() if k in keep},
        "extend_step_s": config.get("clips", "extend_step_s"),
        "max_extend_s": config.get("clips", "max_extend_s"),
    }


class PartsApp:
    """The match cut into the moments of the game (pap.analysis.parts), to browse with the video."""

    page = PARTS_PAGE

    def __init__(
        self,
        parts: pd.DataFrame,
        video: Optional[Path],
        title: str,
        rules: str = "",
        extensions_file: Optional[Path] = None,
        match_id=None,
    ):
        self.parts = parts.reset_index(drop=True)
        self.by_id = self.parts.set_index("part_id", drop=False)
        self.video = Path(video) if video else None
        self.title = title
        self.rules = rules
        self.match_id = match_id
        self.extensions_file = Path(extensions_file) if extensions_file else None
        self.lock = threading.Lock()

    def payload(self) -> Dict:
        from pap.analysis.parts import summary

        p = self.parts.copy()
        p.insert(0, "clip_id", p["part_id"])
        return {
            "title": self.title,
            "rules": self.rules,
            "video": self.video is not None and self.video.exists(),
            "pre_s": 0.0,
            "post_s": 0.0,
            "clips": json.loads(p.to_json(orient="records")),
            "summary": summary(self.parts),
            **_extension_payload(self.extensions_file, self.by_id.index),
        }

    def label(self, clip_id: str, label: str) -> Dict:
        raise ValueError("parts have no labels")

    def extend(self, clip_id: str, before_s: float, after_s: float) -> Dict:
        if clip_id not in self.by_id.index or self.extensions_file is None:
            raise ValueError("unknown part")
        part = self.by_id.loc[clip_id]
        with self.lock:
            row = L.save_extension(
                self.extensions_file,
                clip_id,
                self.match_id,
                before_s,
                after_s,
                part["start_video_s"],
                part["end_video_s"],
            )
        return {"ok": True, "before_s": row["before_s"], "after_s": row["after_s"]}


def _handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "pap-review"
        protocol_version = "HTTP/1.1"  # keep-alive and byte ranges as browsers expect for video

        def log_message(self, *args):  # quiet console
            pass

        def _common_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")

        def _send(self, status: int, body: bytes, ctype: str, head: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self._common_headers()
            self.end_headers()
            if not head:
                self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

        def _local(self) -> bool:
            """Only pages of this server may talk to it (defence against DNS rebinding)."""
            port = self.server.server_address[1]
            if self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return True
            self.close_connection = True
            self._json(403, {"error": "forbidden host"})
            return False

        def _get(self, head: bool) -> None:
            if not self._local():
                return
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, app.page.read_bytes(), "text/html; charset=utf-8", head)
            elif path == "/api/clips":
                self._send(200, json.dumps(app.payload()).encode("utf-8"), "application/json", head)
            elif path == "/video":
                self._video(head)
            elif path == "/gpt-drawing":
                self._drawing(head)
            else:
                self._send(404, b'{"error": "not found"}', "application/json", head)

        def do_GET(self):  # noqa: N802 (http.server naming)
            self._get(head=False)

        def do_HEAD(self):  # noqa: N802
            self._get(head=True)

        def do_POST(self):  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                self.close_connection = True  # the body is not read: do not reuse the connection
                return self._json(413 if length > MAX_BODY else 400, {"error": "bad request"})
            raw = self.rfile.read(length)  # always read, so the connection stays usable
            if not self._local():
                return
            if self.path not in ("/api/label", "/api/extend", "/api/gpt") or self.headers.get(CLIENT_HEADER) != "1":
                return self._json(403, {"error": "forbidden"})
            if self.path == "/api/gpt":
                return self._gpt(raw)
            try:
                body = json.loads(raw)
                if self.path == "/api/label":
                    self._json(200, app.label(str(body["clip_id"]), str(body["label"])))
                else:
                    self._json(200, app.extend(str(body["clip_id"]), float(body["before_s"]), float(body["after_s"])))
            except (ValueError, KeyError, TypeError) as e:
                self._json(400, {"error": str(e)})

        def _drawing(self, head: bool) -> None:
            from urllib.parse import parse_qs, urlsplit

            clip_id = (parse_qs(urlsplit(self.path).query).get("clip") or [""])[0]
            md = getattr(getattr(app, "gpt", None), "md", None)
            clips = getattr(app, "clips", None)
            if md is None or clips is None or clip_id not in clips.index:
                return self._send(404, b'{"error": "no drawing"}', "application/json", head)
            from pap.video import gpt_draw as D

            path = D.drawing_path(md.match_id, clip_id)
            if not path.exists():
                return self._send(404, b'{"error": "no drawing"}', "application/json", head)
            self._send(200, path.read_bytes(), "image/jpeg", head)

        def _gpt(self, raw: bytes) -> None:
            from pap.video.gpt import safe

            try:
                clip_id = str(json.loads(raw)["clip_id"])
            except (ValueError, KeyError, TypeError):
                return self._json(400, {"error": "bad request"})
            gpt_read = getattr(app, "gpt_read", None)
            if gpt_read is None:
                return self._json(400, {"error": "this page has no GPT reading"})
            try:
                self._json(200, gpt_read(clip_id))
            except ValueError as e:
                self._json(400, {"error": safe(e)})
            except Exception as e:  # noqa: BLE001 (the API's own errors, shown on the page)
                self._json(502, {"error": safe(e)})

        @staticmethod
        def _range(header: Optional[str], size: int):
            """(start, end) of a single byte range, None to send the whole file (no, malformed or
            multiple ranges are ignored, as HTTP allows), or 'unsatisfiable'."""
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
            if not m or not (m.group(1) or m.group(2)):
                return None
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                if m.group(2) and int(m.group(2)) < start:
                    return None
                return "unsatisfiable" if start >= size else (start, end)
            n = int(m.group(2))
            return "unsatisfiable" if n == 0 else (max(0, size - n), size - 1)

        def _video(self, head: bool = False) -> None:
            if app.video is None or not app.video.exists():
                return self._send(404, b'{"error": "no video for this match"}', "application/json", head)
            size = app.video.stat().st_size
            rng = self._range(self.headers.get("Range"), size)
            if rng == "unsatisfiable":
                return self._range_error(size)
            start, end, status = (0, size - 1, 200) if rng is None else (rng[0], rng[1], 206)
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self._common_headers()
            self.end_headers()
            if head:
                return
            try:
                with app.video.open("rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(CHUNK, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser stopped reading (seek or pause)

        def _range_error(self, size: int) -> None:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self._common_headers()
            self.end_headers()

    return Handler


def _shown_system(system: str) -> str:
    from pap.video.gpt import display, lines_of

    return display(lines_of(system)) if system else ""


DROPPED = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class LocalServer(ThreadingHTTPServer):
    """Threaded server on this computer. A browser that closes a connection in the middle of a request
    (a video it seeks or pauses, a tab it closes) is normal and is not printed as an error."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], DROPPED):
            return
        super().handle_error(request, client_address)


def make_server(app: ReviewApp, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """A server for `app` on this computer only (port 0 picks a free port)."""
    return LocalServer(("127.0.0.1", port), _handler(app))


def labelled_clips(md, clips: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """The clips the analyst labelled: their rows in `clips`, and rows rebuilt from the labels file
    for clips cut by earlier settings (same window, team, moment and suggestion; no frame shares)."""
    from pap.analysis.clips import CLIP_COLUMNS
    from pap.video.gpt import lines_of, period_at

    current = clips[clips["clip_id"].isin(labels["clip_id"])]
    ev = md.events[["video_s", "minute", "second"]].dropna().sort_values("video_s")
    rows = []
    for r in labels[~labels["clip_id"].isin(clips["clip_id"])].to_dict("records"):
        start, end = float(r["start_video_s"]), float(r["end_video_s"])
        before = ev[ev["video_s"] <= start]
        clock = f"{int(before['minute'].iloc[-1])}:{int(before['second'].iloc[-1]):02d}" if len(before) else ""
        digits = [int(c) for c in lines_of(r.get("suggested", "")) if c.isdigit()]
        parts = str(r["clip_id"]).split("-")
        rows.append(
            {
                "clip_id": r["clip_id"],
                "match_id": md.match_id,
                "team_id": int(r["team_id"]),
                "team": md.team_name(int(r["team_id"])),
                "phase": r.get("phase", "offensive"),
                "moment": r["moment"],
                "possession_id": parts[3] if len(parts) > 3 else None,
                "period": period_at(md, start),
                "clock": clock,
                "start_video_s": start,
                "end_video_s": end,
                "start_file_s": round(float(md.file_time(start)), 3),
                "end_file_s": round(float(md.file_time(end)), 3),
                "seconds": round(end - start, 2),
                "frames": 0,
                "n_players": sum(digits) or F.OUTFIELD_MAX,
                "suggested": str(r.get("suggested", "")),
                "suggested_share": 0.0,
                "alternatives": [],
                "estimated_share": 0.0,
            }
        )
    return pd.concat([current, pd.DataFrame(rows, columns=CLIP_COLUMNS)], ignore_index=True)


def serve(
    md,
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
    phases=("offensive",),
    video: Optional[Path] = None,
    labels_file: Optional[Path] = None,
    per_match: Optional[int] = None,
    blind: bool = False,
    relabel: bool = False,
) -> None:
    """Build the clips of `md`, start the review page and keep serving until Ctrl+C. By default the
    page offers a random sample of `clips.review_per_match` clips (already labelled ones included);
    `per_match=0` offers every clip, in video order. `blind` hides the suggestions; `relabel` offers
    blind exactly the clips labelled before (those cut by earlier settings included), to label them
    again."""
    import numpy as np

    from pap.analysis.clips import match_clips, review_sample

    clips = match_clips(md, phases)
    video = Path(video) if video else (Path(md.video_path) if md.video_path else None)
    labels_file = Path(labels_file) if labels_file else L.labels_path(md.match_id)
    n = config.get("clips", "review_per_match") if per_match is None else per_match
    if relabel:
        clips = labelled_clips(md, clips, L.load_labels(labels_file))
        clips = clips.iloc[np.random.default_rng(md.match_id).permutation(len(clips))].reset_index(drop=True)
        blind = True
    elif n:
        clips = review_sample(clips, n, seed=md.match_id, keep=L.load_labels(labels_file)["clip_id"])
    from pap.video.gpt import Reader

    app = ReviewApp(
        clips,
        labels_file,
        video,
        md.label,
        rules=str(md.set_piece_rules),
        extensions_file=L.extensions_path(md.match_id),
        gpt=Reader(md, video, labels_file=labels_file),
        blind=blind,
    )
    server = make_server(app, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"{len(clips)} clips · labels in {app.labels_file} · open {url} · stop with Ctrl+C")
    if not app.payload()["video"]:
        print("No video file for this match: the clips are listed without playback.")
    if blind:
        print("Blind labelling: the suggestions, GPT's readings and your earlier labels are hidden.")
    else:
        why = app.gpt.unavailable()
        state = "off, " + why if why else "on (" + app.gpt.st["model"] + "; each reading uses OpenAI credit)"
        print(f"GPT reading: {state}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def serve_parts(md, port: int = DEFAULT_PORT, open_browser: bool = True, video: Optional[Path] = None) -> None:
    """Cut `md` into the moments of the game and serve the page to browse them until Ctrl+C."""
    from pap.analysis.parts import parts

    video = Path(video) if video else (Path(md.video_path) if md.video_path else None)
    app = PartsApp(
        parts(md),
        video,
        md.label,
        rules=str(md.set_piece_rules),
        extensions_file=L.extensions_path(md.match_id),
        match_id=md.match_id,
    )
    server = make_server(app, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"{len(app.parts)} parts · open {url} · stop with Ctrl+C")
    if not app.payload()["video"]:
        print("No video file for this match: the parts are listed without playback.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
