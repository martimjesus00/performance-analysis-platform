"""Local review page: every clip with its suggested system and a selector to correct it.

`python -m pap.cli review <match_id>` starts a small web server on this computer only (127.0.0.1)
and opens the page in the browser. The clips play straight from the match video on disk (HTTP range
requests: nothing is cut or copied), and each label is appended to data/labels/<match>_systems.csv.
"""

from __future__ import annotations

import json
import re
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
    ):
        self.clips = clips.set_index("clip_id", drop=False)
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

    def payload(self) -> Dict:
        labels = L.load_labels(self.labels_file)
        labels = labels[labels["clip_id"].isin(self.clips.index)]  # labels of clips that still exist
        clips = self.clips.copy()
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
            **_extension_payload(self.extensions_file, self.clips.index),
        }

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
            summary = self.summary()
        return {"ok": True, "status": row["status"], "summary": summary}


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
            if self.path not in ("/api/label", "/api/extend") or self.headers.get(CLIENT_HEADER) != "1":
                return self._json(403, {"error": "forbidden"})
            try:
                body = json.loads(raw)
                if self.path == "/api/label":
                    self._json(200, app.label(str(body["clip_id"]), str(body["label"])))
                else:
                    self._json(200, app.extend(str(body["clip_id"]), float(body["before_s"]), float(body["after_s"])))
            except (ValueError, KeyError, TypeError) as e:
                self._json(400, {"error": str(e)})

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


def make_server(app: ReviewApp, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """A server for `app` on this computer only (port 0 picks a free port)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), _handler(app))
    server.daemon_threads = True
    return server


def serve(
    md,
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
    phases=("offensive",),
    video: Optional[Path] = None,
    labels_file: Optional[Path] = None,
    per_match: Optional[int] = None,
) -> None:
    """Build the clips of `md`, start the review page and keep serving until Ctrl+C. By default the
    page offers a random sample of `clips.review_per_match` clips (already labelled ones included);
    `per_match=0` offers every clip, in video order."""
    from pap.analysis.clips import match_clips, review_sample

    clips = match_clips(md, phases)
    video = Path(video) if video else (Path(md.video_path) if md.video_path else None)
    labels_file = Path(labels_file) if labels_file else L.labels_path(md.match_id)
    n = config.get("clips", "review_per_match") if per_match is None else per_match
    if n:
        clips = review_sample(clips, n, seed=md.match_id, keep=L.load_labels(labels_file)["clip_id"])
    app = ReviewApp(
        clips,
        labels_file,
        video,
        md.label,
        rules=str(md.set_piece_rules),
        extensions_file=L.extensions_path(md.match_id),
    )
    server = make_server(app, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"{len(clips)} clips · labels in {app.labels_file} · open {url} · stop with Ctrl+C")
    if not app.payload()["video"]:
        print("No video file for this match: the clips are listed without playback.")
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
