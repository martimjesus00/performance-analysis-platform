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

    def __init__(self, clips: pd.DataFrame, labels_file: Path, video: Optional[Path], title: str):
        self.clips = clips.set_index("clip_id", drop=False)
        self.labels_file = Path(labels_file)
        self.video = Path(video) if video else None
        self.title = title
        self.systems = {int(n): systems(int(n)) for n in sorted(set(clips["n_players"]))}
        self.lock = threading.Lock()

    def payload(self) -> Dict:
        labels = L.load_labels(self.labels_file)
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
            "summary": L.agreement(labels),
        }

    def label(self, clip_id: str, label: str) -> Dict:
        if clip_id not in self.clips.index:
            raise ValueError("unknown clip")
        clip = self.clips.loc[clip_id].to_dict()
        allowed = {s["name"] for s in self.systems[int(clip["n_players"])]} | {L.UNCLEAR}
        if label not in allowed:
            raise ValueError("unknown system for this number of players")
        with self.lock:
            row = L.save_label(self.labels_file, clip, label)
            summary = L.agreement(L.load_labels(self.labels_file))
        return {"ok": True, "status": row["status"], "summary": summary}


def _handler(app: ReviewApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "pap-review"

        def log_message(self, *args):  # quiet console
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self):  # noqa: N802 (http.server naming)
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/clips":
                self._json(200, app.payload())
            elif path == "/video":
                self._video()
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/api/label" or self.headers.get(CLIENT_HEADER) != "1":
                return self._json(403, {"error": "forbidden"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                return self._json(400, {"error": "bad request"})
            try:
                body = json.loads(self.rfile.read(length))
                self._json(200, app.label(str(body["clip_id"]), str(body["label"])))
            except (ValueError, KeyError, TypeError) as e:
                self._json(400, {"error": str(e)})

        def _video(self) -> None:
            if app.video is None or not app.video.exists():
                return self._json(404, {"error": "no video for this match"})
            size = app.video.stat().st_size
            start, end, status = 0, size - 1, 200
            rng = self.headers.get("Range")
            if rng:
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
                if not m or not (m.group(1) or m.group(2)):
                    return self._range_error(size)
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:  # the last N bytes
                    start = max(0, size - int(m.group(2)))
                if start > end:
                    return self._range_error(size)
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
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
            self.end_headers()

    return Handler


def make_server(app: ReviewApp, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """A server for `app` on this computer only (port 0 picks a free port)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), _handler(app))
    server.daemon_threads = True
    return server


def serve(md, port: int = DEFAULT_PORT, open_browser: bool = True, phases=("offensive",)) -> None:
    """Build the clips of `md`, start the review page and keep serving until Ctrl+C."""
    from pap.analysis.clips import match_clips

    clips = match_clips(md, phases)
    app = ReviewApp(clips, L.labels_path(md.match_id), Path(md.video_path) if md.video_path else None, md.label)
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
