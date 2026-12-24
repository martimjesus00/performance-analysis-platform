"""GPT justifies its readings with a drawing of the lines on a frame (D-020), without calling OpenAI."""

import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import ARGENTINA, SPAIN

from pap import config
from pap.video import gpt as G
from pap.video import gpt_draw as D

ST = {
    **G.settings(),
    "draw_frames": 3,
    "draw_width": 160,
    "grid_step_px": 40,
    "workers": 1,
    "max_frames_per_clip": 10,
    "max_fps": 2,
    "mode": "agent",
}


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path_factory.mktemp("video") / "match.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25", "-t", "12"]
        + ["-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return tmp_path


class Match:
    match_id = 77
    video_path = None
    teams = {SPAIN: {}, ARGENTINA: {}}
    competition = "Test Cup (id 1)"
    tracking = None
    directions = {"1H": SPAIN}
    events = pd.DataFrame({"period": ["1H"], "video_s": [0.0], "minute": [0], "second": [0]})

    @staticmethod
    def team_name(t):
        return {SPAIN: "Spain", ARGENTINA: "Argentina"}[int(t)]

    @staticmethod
    def file_time(v):
        return v - 0.5

    @staticmethod
    def tracking_time(f):
        return f + 0.5


def _task(**kw):
    base = dict(
        clip_id="c1",
        match_id=77,
        team_id=SPAIN,
        team="Spain",
        match="Spain vs Argentina",
        moment="build_up",
        n_players=10,
        start_file_s=2.0,
        end_file_s=8.0,
        attacks_right=True,
    )
    base.update(kw)
    return G.ClipTask(**base)


def _reading(**kw):
    row = {
        **{k: "" for k in G.COLUMNS},
        "clip_id": "c1",
        "team_id": SPAIN,
        "moment": "build_up",
        "start_file_s": 2.0,
        "end_file_s": 8.0,
        "system": "325",
        "prompt": G.PROMPT_VERSION,
        "structures": json.dumps(
            [{"system": "325", "from_s": 1.0, "to_s": 5.0}, {"system": "226", "from_s": 5.0, "to_s": 6.0}]
        ),
    }
    row.update(kw)
    return row


ANSWER = {
    "frame": 2,
    "system_in_frame": "3-2-5",
    "players": [
        {"line": 1, "x": 20, "y": 30},
        {"line": 1, "x": 22, "y": 60},
        {"line": 1, "x": 25, "y": 80},
        {"line": 2, "x": 60, "y": 40},
        {"line": 2, "x": 62, "y": 70},
        {"line": 3, "x": 120, "y": 10},
        {"line": 3, "x": 125, "y": 30},
        {"line": 3, "x": 130, "y": 50},
        {"line": 3, "x": 135, "y": 70},
        {"line": 3, "x": 140, "y": 85},
        {"line": 4, "x": 10, "y": 10},
        {"line": 1, "x": 999, "y": 10},
    ],
    "off_screen": 0,
    "note": "Three behind the ball, two pivots, five high.",
}


class Client:
    def __init__(self, answer=ANSWER):
        self.requests = []
        self.answer = answer
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kw):
        self.requests.append(kw)
        usage = SimpleNamespace(
            input_tokens=4000,
            output_tokens=500,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
            output_tokens_details=SimpleNamespace(reasoning_tokens=100),
        )
        return SimpleNamespace(id="d1", output=[], output_text=json.dumps(self.answer), status="completed", usage=usage)


def test_frames_come_from_the_main_structure_and_get_a_grid(video):
    assert D.main_interval(_reading(), 6.0) == (1.0, 5.0)
    assert D.main_interval(_reading(structures=""), 6.0) == (0.0, 6.0)  # readings without times: the whole clip
    assert D.candidate_times(1.0, 5.0, 3) == [2.0, 3.0, 4.0]
    from pap.video.clip_video import JPEG_START, still

    jpeg = still(video, 3.0, 160, 3, 30)
    grid, size = D.with_grid(jpeg, 40)
    assert size == (160, 90) and grid[:2] == JPEG_START and grid != jpeg


def test_points_are_kept_inside_the_frame_and_the_structure_and_linked_in_order():
    kept = D.clean_points(ANSWER["players"], (160, 90), 3)
    assert len(kept) == 10 and max(p["line"] for p in kept) == 3  # line 4 and the point outside are dropped
    line = np.array([[50.0, 80.0], [40.0, 10.0], [45.0, 45.0]])
    assert D.ordered(line)[:, 1].tolist() in (
        [10.0, 45.0, 80.0],
        [80.0, 45.0, 10.0],
    )  # along the line, not by input order


def test_a_reading_is_drawn_on_the_full_frame_with_the_models_points(data_dir, video):
    client = Client()
    rec = D.draw_reading(client, video, _task(), _reading(), ST)
    req = client.requests[0]
    images = [c for c in req["input"][0]["content"] if c["type"] == "input_image"]
    assert len(images) == 3 and req["store"] is False and "first line is defined by function" in req["instructions"]
    assert (
        "examples of his criterion" not in req["instructions"]
        and "Frames at 2, 3, 4 s" in req["input"][0]["content"][0]["text"]
    )
    assert rec["frame_clip_s"] == 3.0 and rec["frame_file_s"] == 5.0 and len(rec["players"]) == 10
    assert rec["system_in_frame"] == "325" and rec["version"] == D.DRAW_VERSION and rec["cost_usd"] > 0
    from PIL import Image

    img = Image.open(D.drawing_path(77, "c1"))
    assert img.size == (320, 180)  # drawn on the full-size frame (the model saw it at 160 pixels)
    assert json.loads(D.points_path(77, "c1").read_text())["image"] == "c1.jpg"


def test_a_failed_drawing_is_kept_with_its_reason(data_dir, video):
    def boom(**kw):
        raise RuntimeError("Incorrect API key provided: sk-" + "proj-" + "Q" * 30)

    reader = G.Reader(Match(), video=video, client=SimpleNamespace(responses=SimpleNamespace(create=boom)), st=ST)
    rec = reader.draw(_task(clip_id="c2"), _reading(clip_id="c2"))
    saved = json.loads(D.points_path(77, "c2").read_text())
    assert rec["error"].startswith("RuntimeError") and "sk-…" in saved["error"] and "QQQQ" not in saved["error"]
    assert not D.drawing_path(77, "c2").exists()
    marks_nobody = Client({**ANSWER, "players": [{"line": 9, "x": 1, "y": 1}]})
    with pytest.raises(G.ReadingError, match="marks no player"):
        D.draw_reading(marks_nobody, video, _task(clip_id="c5"), _reading(clip_id="c5"), ST)


def test_read_and_draw_draws_only_named_systems(data_dir, video, monkeypatch):
    reader = G.Reader(Match(), video=video, client=Client(), st={**ST, "examples_per_request": 0})
    monkeypatch.setattr(reader, "read", lambda task: _reading(clip_id=task.clip_id))
    assert reader.read_and_draw(_task())["drawing"]["system"] == "325"
    monkeypatch.setattr(reader, "read", lambda task: _reading(clip_id=task.clip_id, system="unclear"))
    assert "drawing" not in reader.read_and_draw(_task(clip_id="c3"))
    reader.st = {**reader.st, "draw": False}
    monkeypatch.setattr(reader, "read", lambda task: _reading(clip_id=task.clip_id))
    assert "drawing" not in reader.read_and_draw(_task(clip_id="c4"))


def test_the_command_draws_readings_made_before(data_dir, video, monkeypatch, capsys):
    from pap import cli

    G.save_reading(G.results_path(77), _reading(clip_id="a"))
    G.save_reading(G.results_path(77), _reading(clip_id="b", system="unclear"))
    real = G.Reader

    class Reader(real):
        def __init__(self, md, video_path=None, client=None, st=None, labels_file=None, examples=True):
            super().__init__(md, video, Client(), {**ST, "examples_per_request": 0}, labels_file, examples)

    monkeypatch.setattr(G, "Reader", Reader)
    monkeypatch.setattr("pap.io.load.load_match", lambda match_id, tracking=False: Match())
    assert cli.main(["gpt-draw", "77", "--yes"]) == 0
    out = capsys.readouterr().out
    assert (
        "1 readings to draw" in out and "drawn at 3 s (10 players marked)" in out and D.drawing_path(77, "a").exists()
    )
    assert not D.points_path(77, "b").exists()  # an unclear reading has nothing to draw
    assert cli.main(["gpt-draw", "77", "--yes"]) == 0 and "Nothing to draw" in capsys.readouterr().out


def test_the_review_page_shows_and_serves_the_drawing(data_dir, video):
    import threading
    import urllib.error
    import urllib.request

    from pap.review import server as S

    clip = {
        "clip_id": "c1",
        "match_id": 77,
        "team_id": SPAIN,
        "team": "Spain",
        "phase": "offensive",
        "moment": "build_up",
        "possession_id": 3,
        "period": "1H",
        "clock": "1:40",
        "start_video_s": 2.5,
        "end_video_s": 8.5,
        "start_file_s": 2.0,
        "end_file_s": 8.0,
        "seconds": 6.0,
        "frames": 30,
        "n_players": 10,
        "suggested": "235",
        "suggested_share": 0.8,
        "alternatives": [],
        "estimated_share": 0.3,
    }
    reader = G.Reader(Match(), video=video, client=Client(), st={**ST, "examples_per_request": 0})
    G.save_reading(reader.path, _reading())
    D.draw_reading(Client(), video, _task(), _reading(), ST)
    app = S.ReviewApp(pd.DataFrame([clip]), data_dir / "labels.csv", video, "Test", gpt=reader)
    reading = app.payload()["gpt"]["readings"]["c1"]
    assert reading["reason"] == "" and reading["model"] == ""  # empty cells are empty text, never "nan"
    drawing = reading["drawing"]
    assert drawing["url"].startswith("/gpt-drawing?clip=c1") and drawing["system_in_frame"] == "3-2-5"
    server = S.make_server(app, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + drawing["url"], timeout=10) as r:
            assert r.headers["Content-Type"] == "image/jpeg" and r.read()[:2] == b"\xff\xd8"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/gpt-drawing?clip=nope", timeout=10)
        assert e.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
    assert "img" in app.page.read_text() and "Open the drawing full size" in app.page.read_text()
