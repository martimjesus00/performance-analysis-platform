"""The cheaper GPT reading (D-020): one request per clip with the reading and its drawing, and the
Batch API, without calling OpenAI. The model's side is played by fake clients."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from conftest import ARGENTINA, SPAIN

from pap import config
from pap.review import labels as L
from pap.video import gpt as G
from pap.video import gpt_draw as D
from pap.video import gpt_quick as Q

ST = {
    **G.settings(),
    "mode": "quick",
    "quick_frames": 4,
    "quick_example_frames": 1,
    "examples_per_request": 3,
    "draw_width": 160,
    "frame_max_width": 160,
    "grid_step_px": 40,
    "workers": 1,
}


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path_factory.mktemp("video") / "match.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25", "-t", "40"]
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
    events = pd.DataFrame({"period": ["1H"], "video_s": [0.0]})

    @staticmethod
    def team_name(t):
        return {SPAIN: "Spain", ARGENTINA: "Argentina"}[int(t)]

    @staticmethod
    def file_time(v):
        return v - 0.5

    @staticmethod
    def tracking_time(f):
        return f + 0.5


def _labels(path):
    for cid, moment, start, lab in (
        ("e1", "build_up", 2.0, "325"),
        ("e2", "progression", 8.0, "2323"),
        ("e3", "finishing", 14.0, "235"),
        ("u1", "build_up", 20.0, L.UNCLEAR),
    ):
        clip = {
            "clip_id": cid,
            "match_id": 77,
            "team_id": SPAIN,
            "phase": "offensive",
            "moment": moment,
            "start_video_s": start,
            "end_video_s": start + 4,
            "suggested": "325",
        }
        L.save_label(path, clip, lab)
    return L.load_labels(path)


def _task(cid="new1", start=24.0, end=30.0, **kw):
    base = dict(
        clip_id=cid,
        match_id=77,
        team_id=SPAIN,
        team="Spain",
        match="Spain vs Argentina",
        moment="build_up",
        n_players=10,
        start_file_s=start,
        end_file_s=end,
        attacks_right=True,
    )
    base.update(kw)
    return G.ClipTask(**base)


ANSWER = {
    "structures": [
        {"system": "3-2-5", "from_s": 0.0, "to_s": 4.0, "note": "three behind the ball"},
        {"system": "2-3-5", "from_s": 4.0, "to_s": 6.0, "note": "a centre-back steps in"},
    ],
    "confidence": 0.8,
    "players_seen": 9,
    "inferred_players": 1,
    "reason": "Three hold the first line, two pivots, five high.",
    "drawing": {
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
            {"line": 9, "x": 135, "y": 70},
        ],
        "off_screen": 1,
        "note": "The first line of three is clear in the second frame.",
    },
}
USAGE = {
    "input_tokens": 20000,
    "output_tokens": 1500,
    "input_tokens_details": {"cached_tokens": 8000},
    "output_tokens_details": {"reasoning_tokens": 900},
}


class Client:
    """Plays the model and the Batch API."""

    def __init__(self, answer=ANSWER):
        self.answer, self.requests = answer, []
        self.files_sent, self.batches_made, self.deleted, self.status = {}, [], [], {}
        self.contents, self.mime_types = {}, []
        self.refuse_batch = self.refuse_mime = self.upload_error = None
        self.responses = SimpleNamespace(create=self.create)
        self.files = SimpleNamespace(content=self.content, delete=self.deleted.append)
        self.uploads = SimpleNamespace(upload_file_chunked=self.upload)
        self.batches = SimpleNamespace(create=self.make_batch, retrieve=self.retrieve)

    def create(self, **kw):
        self.requests.append(kw)
        return SimpleNamespace(output=[], output_text=json.dumps(self.answer), status="completed", usage=USAGE)

    def upload(self, file, mime_type, purpose, part_size):
        self.mime_types.append(mime_type)
        if self.upload_error is not None:
            raise self.upload_error
        if mime_type == self.refuse_mime:
            raise type("BadRequestError", (Exception,), {"status_code": 400})(f"Invalid mime type {mime_type}")
        fid = f"file-{len(self.files_sent) + 1}"
        lines = [json.loads(x) for x in open(file, "rb").read().splitlines()]
        self.files_sent[fid] = {"purpose": purpose, "lines": lines, "part_size": part_size}
        return SimpleNamespace(status="completed", file=SimpleNamespace(id=fid))

    def make_batch(self, **kw):
        if self.refuse_batch is not None and len(self.batches_made) == self.refuse_batch:
            raise RuntimeError("Enqueued token limit reached for this model")
        self.batches_made.append(kw)
        return SimpleNamespace(id=f"batch-{len(self.batches_made)}")

    def retrieve(self, bid):
        return self.status[bid]

    def content(self, fid):
        return SimpleNamespace(text=self.contents[fid])


def _answer_line(cid, answer=ANSWER):
    body = {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}],
        "usage": USAGE,
    }
    return json.dumps({"custom_id": cid, "response": {"status_code": 200, "body": body}, "error": None})


def test_one_request_has_the_rules_the_examples_and_the_clips_frames(data_dir, video):
    from openai.types.responses import ResponseInputItemParam
    from pydantic import TypeAdapter

    labels_file = data_dir / "labels" / "77_systems.csv"
    _labels(labels_file)
    client = Client()
    reader = G.Reader(Match(), video=video, client=client, st=ST, labels_file=labels_file)
    row = reader.read_and_draw(_task())
    assert len(client.requests) == 1  # the reading and the drawing in one request
    req = client.requests[0]
    TypeAdapter(ResponseInputItemParam).validate_python(req["input"][0])
    content = req["input"][0]["content"]
    assert (
        "first line is defined by function" in req["instructions"]
        and "examples of his criterion" in req["instructions"]
    )
    assert "drawing" in req["text"]["format"]["schema"]["required"] and req["store"] is False
    assert content[0] == {"type": "input_text", "text": G.EXAMPLES_INTRO}
    assert [c["type"] for c in content[1:3]] == ["input_text", "input_image"]  # one frame per example here
    clip_text = next(i for i, c in enumerate(content) if c.get("text", "").startswith("The clip to read"))
    assert clip_text == 7 and "frames below are at 1.2, 2.4, 3.6, 4.8 s, 160x90 pixels" in content[clip_text]["text"]
    assert [c.get("text") for c in content[clip_text + 1 :: 2]] == [
        f"Frame {i} ({t} s):" for i, t in enumerate(("1.2", "2.4", "3.6", "4.8"), 1)
    ]
    assert all(c["image_url"].startswith("data:image/jpeg;base64,") for c in content[clip_text + 2 :: 2])
    assert row["error"] == "" and row["prompt"] == Q.QUICK_VERSION and row["turns"] == 1 and row["frames_read"] == 4
    assert row["system"] == "325" and json.loads(row["structures"])[1]["system"] == "235"
    assert row["examples"] == "e1;e2;u1" and row["cached_tokens"] == 8000 and row["cache_write_tokens"] == 0
    assert req["prompt_cache_options"]["mode"] == "explicit" and "prompt_cache_breakpoint" in content[6]
    assert row["cost_usd"] == round((12000 * 8 + 8000 * 0.4 + 1500 * 40) / 1e6, 4)
    rec = row["drawing"]
    assert rec["frame_clip_s"] == 2.4 and rec["version"] == Q.QUICK_VERSION and rec["cost_usd"] == 0.0
    assert len(rec["players"]) == 8 and rec["off_screen"] == 1  # line 9 is dropped
    from PIL import Image

    assert Image.open(D.drawing_path(77, "new1")).size == (320, 180)  # drawn on the full frame
    saved = G.load_readings(reader.path)
    assert list(saved["clip_id"]) == ["new1"] and saved.iloc[0]["prompt"] == Q.QUICK_VERSION


def test_unclear_readings_get_no_drawing_and_a_bad_drawing_keeps_the_reading(data_dir, video):
    unclear = {**ANSWER, "structures": [{"system": "unclear", "from_s": 0, "to_s": 6, "note": "too few players"}]}
    reader = G.Reader(Match(), video=video, client=Client(unclear), st={**ST, "examples_per_request": 0})
    row = reader.read_and_draw(_task())
    assert row["system"] == G.UNCLEAR and "drawing" not in row and not D.points_path(77, "new1").exists()
    nobody = {**ANSWER, "drawing": {**ANSWER["drawing"], "players": [{"line": 7, "x": 1, "y": 1}]}}
    reader = G.Reader(Match(), video=video, client=Client(nobody), st={**ST, "examples_per_request": 0})
    row = reader.read_and_draw(_task(cid="new2"))
    assert row["error"] == "" and row["system"] == "325" and "marks no player" in row["drawing"]["error"]
    garbled = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(output_text="{oops", status="completed", usage=USAGE)
        )
    )
    row = G.Reader(Match(), video=video, client=garbled, st={**ST, "examples_per_request": 0}).read_and_draw(
        _task(cid="new3")
    )
    assert "not the JSON" in row["error"] and row["prompt"] == Q.QUICK_VERSION


def test_batches_are_split_under_the_size_limit_and_their_answers_saved(data_dir, video):
    labels_file = data_dir / "labels" / "77_systems.csv"
    _labels(labels_file)
    client = Client()
    st = {**ST, "batch_max_mb": 0.01, "workers": 3}  # every request is larger: one clip per file
    reader = G.Reader(Match(), video=video, client=client, st=st, labels_file=labels_file)
    tasks = [_task("n1", 24.0, 30.0), _task("n2", 30.0, 36.0), _task("n3", 34.0, 39.0, moment="finishing")]
    job = Q.submit(reader, tasks, st)
    assert [b["clip_ids"] for b in job["batches"]] == [["n1"], ["n2"], ["n3"]] and job["notes"] == []
    assert all(u["purpose"] == "batch" for u in client.files_sent.values())
    line = client.files_sent["file-1"]["lines"][0]
    assert line["custom_id"] == "n1" and line["method"] == "POST" and line["url"] == "/v1/responses"
    assert line["body"]["model"] == st["model"] and line["body"]["store"] is False
    images = [c for c in line["body"]["input"][0]["content"] if c["type"] == "input_image"]
    assert len(images) == 3 + 4 and all(c["image_url"].startswith("data:image/jpeg;base64,") for c in images)
    assert [b["endpoint"] for b in client.batches_made] == ["/v1/responses"] * 3
    assert all(b["completion_window"] == "24h" for b in client.batches_made)
    assert Q.pending(77) == [Path(job["path"])] and Q.in_flight(77) == {"n1", "n2", "n3"}

    error_line = json.dumps(
        {
            "custom_id": "n2",
            "response": {"status_code": 400, "body": {"error": {"message": "Invalid image"}}},
            "error": None,
        }
    )
    client.contents = {"out-1": _answer_line("n1"), "err-2": error_line}
    client.status = {
        "batch-1": SimpleNamespace(status="completed", output_file_id="out-1", error_file_id=None),
        "batch-2": SimpleNamespace(status="completed", output_file_id=None, error_file_id="err-2"),
        "batch-3": SimpleNamespace(status="in_progress", request_counts=SimpleNamespace(completed=0)),
    }
    seen = []
    res = Q.collect(reader, job["path"], st, seen.append)
    assert [r["clip_id"] for r in seen] == ["n1", "n2"] and not res["done"]
    assert res["notes"][2] == "part 3 of 3: in progress, 0 of 1 answered so far"
    first, failed = res["rows"]
    assert first["prompt"] == Q.QUICK_VERSION and first["system"] == "325" and first["drawing"]["frame_clip_s"] > 0
    assert first["cost_usd"] == round((12000 * 8 + 8000 * 0.4 + 1500 * 40) / 1e6 * 0.5, 4)  # half price
    assert "Invalid image" in failed["error"] and failed["prompt"] == Q.QUICK_VERSION
    assert Q.in_flight(77) == {"n3"} and client.deleted == []

    errors = SimpleNamespace(
        data=[SimpleNamespace(code="token_limit_exceeded", message="Enqueued token limit reached")]
    )
    client.status["batch-3"] = SimpleNamespace(status="failed", output_file_id=None, error_file_id=None, errors=errors)
    res = Q.collect(reader, job["path"], st)
    assert res["done"] and res["rows"] == [] and "OpenAI refused it (token_limit_exceeded Enqueued" in res["notes"][0]
    assert "1 clips got no answer and go again" in res["notes"][0]
    assert sorted(client.deleted) == ["file-1", "file-2", "file-3"] and Q.pending(77) == [] and Q.in_flight(77) == set()
    readings = G.load_readings(reader.path, successful=False)
    assert set(readings["clip_id"]) == {"n1", "n2"}  # n3 has no row: it goes again next time


def test_a_batch_file_goes_up_in_parts_and_a_failed_upload_sends_nothing(data_dir, video):
    client = Client()
    st = {**ST, "examples_per_request": 0}
    reader = G.Reader(Match(), video=video, client=client, st=st)
    said = []
    client.refuse_mime = "text/jsonl"  # the first MIME type refused: the second is tried
    job = Q.submit(reader, [_task("n1", 24.0, 30.0), _task("n2", 30.0, 36.0)], st, None, said.append)
    assert client.mime_types == ["text/jsonl", "application/jsonl"] and job["batches"][0]["input_file_id"] == "file-1"
    assert client.files_sent["file-1"]["part_size"] == 1024 * 1024  # gpt.upload_part_mb
    assert said[0].startswith("Uploading part 1 (2 clips,")
    try:
        raise RuntimeError("Server disconnected without sending a response.")
    except RuntimeError as cause:
        error = RuntimeError("Connection error.")
        error.__cause__ = cause
    client.upload_error = error
    job = Q.submit(reader, [_task("n3", 34.0, 39.0)], st)
    assert job["batches"] == [] and job["done"] and len(client.batches_made) == 1
    assert "(Connection error. (Server disconnected without sending a response.))" in job["notes"][0]
    assert "nothing is charged" in job["notes"][0]
    assert Q.in_flight(77) == {"n1", "n2"}  # the clip that did not go up is not waiting for an answer


def test_a_part_openai_does_not_take_stops_the_sending_and_keeps_what_went(data_dir, video):
    client = Client()
    client.refuse_batch = 1  # the second part is refused
    st = {**ST, "batch_max_mb": 0.01, "examples_per_request": 0}
    reader = G.Reader(Match(), video=video, client=client, st=st)
    job = Q.submit(reader, [_task("n1", 24.0, 30.0), _task("n2", 30.0, 36.0), _task("n3", 34.0, 39.0)], st)
    assert [b["clip_ids"] for b in job["batches"]] == [["n1"]] and set(job["clips"]) == {"n1"}
    assert "did not take part 2" in job["notes"][0] and "1 clips prepared and the ones after them" in job["notes"][0]
    assert Q.in_flight(77) == {"n1"} and json.loads(Path(job["path"]).read_text())["batches"][0]["id"] == "batch-1"


def test_a_clip_whose_frames_cannot_be_cut_is_kept_as_failed_and_the_others_go(data_dir, video, monkeypatch):
    client = Client()
    st = {**ST, "examples_per_request": 0}
    reader = G.Reader(Match(), video=video, client=client, st=st)
    real = Q.frames_for

    def frames_for(video_path, task, st_):
        if task.clip_id == "n2":
            raise RuntimeError("ffmpeg could not cut the frame")
        return real(video_path, task, st_)

    monkeypatch.setattr(Q, "frames_for", frames_for)
    job = Q.submit(reader, [_task("n1", 24.0, 30.0), _task("n2", 30.0, 36.0), _task("n3", 34.0, 39.0)], st)
    assert [b["clip_ids"] for b in job["batches"]] == [["n1", "n3"]] and "clip n2 was not sent" in job["notes"][0]
    failed = G.load_readings(reader.path, successful=False)
    assert list(failed["clip_id"]) == ["n2"] and "ffmpeg could not cut" in failed.iloc[0]["error"]


def test_quick_estimates_count_the_cache_and_halve_in_batches():
    rough = Q.estimate(10, ST, 3)
    assert "rough" in rough["basis"] and rough["per_clip"] < rough["per_clip_max"]
    batch = Q.estimate(10, ST, 3, batch=True)
    assert batch["per_clip"] == pytest.approx(rough["per_clip"] / 2, abs=0.001)
    no_examples = Q.estimate(10, ST, 0)
    assert no_examples["per_clip"] == no_examples["per_clip_max"]  # nothing to cache
    measured = pd.DataFrame(
        {
            "input_tokens": [20000] * 2,
            "cached_tokens": [8000] * 2,
            "cache_write_tokens": [0] * 2,
            "output_tokens": [1500] * 2,
        }
    )
    sync = Q.estimate(10, ST, 3, measured)
    assert (
        sync["per_clip"] == round((12000 * 8 + 8000 * 0.4 + 1500 * 40) / 1e6, 3) and "2 earlier quick" in sync["basis"]
    )
    assert sync["per_clip_max"] == round(
        (12000 * 8 + 8000 * 10 + 1500 * 40) / 1e6, 3
    )  # the shared part written each time
    half = Q.estimate(10, ST, 3, measured, batch=True)
    assert half["per_clip"] == round(sync["per_clip"] / 2, 3) and "Batch API" in half["basis"]


def test_the_shared_part_ends_with_a_cache_breakpoint_and_the_clips_frames_are_not_cached(data_dir, video):
    from openai.types.responses import ResponseInputItemParam
    from pydantic import TypeAdapter

    labels_file = data_dir / "labels" / "77_systems.csv"
    _labels(labels_file)
    reader = G.Reader(Match(), video=video, client=Client(), st=ST, labels_file=labels_file)
    task = _task()
    times, frames, size = Q.frames_for(video, task, ST)
    examples, _ = reader.example_items(task.clip_id, n_frames=1)
    req = Q.body(task, times, frames, size, examples, ST)
    TypeAdapter(ResponseInputItemParam).validate_python(req["input"][0])
    content = req["input"][0]["content"]
    marked = [i for i, c in enumerate(content) if "prompt_cache_breakpoint" in c]
    assert marked == [len(examples)] and content[len(examples)]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert content[len(examples) + 1]["text"].startswith("The clip to read")  # the clip comes after the breakpoint
    assert req["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}  # no implicit write of the clip's frames
    other = Q.body(_task("new2", 30.0, 36.0), times, frames, size, reader.example_items("new2", n_frames=1)[0], ST)
    assert req["prompt_cache_key"] == other["prompt_cache_key"] and req["prompt_cache_key"].startswith("pap-")
    assert not any("prompt_cache_breakpoint" in c for c in examples)  # the reader's own items are left as they were
    alone = Q.body(task, times, frames, size, [], {**ST, "cache_ttl": "12h"})
    assert "prompt_cache_key" not in alone and not any(
        "prompt_cache_breakpoint" in c for c in alone["input"][0]["content"]
    )
    assert alone["prompt_cache_options"] == {"mode": "explicit", "ttl": "12h"}  # explicit without breakpoints: no cache


def test_cache_writes_are_billed_at_their_own_price():
    usage = G.Usage()
    usage.add(
        {
            "input_tokens": 20000,
            "output_tokens": 1000,
            "input_tokens_details": {
                "cached_tokens": 0,
                "cache_write_tokens": 10000,
                "cache_write_tokens_details": {"ttl_12h_tokens": 4000, "ttl_30m_tokens": 6000},
            },
        }
    )
    assert usage.written == 10000 and usage.written_12h == 4000
    assert usage.cost(ST) == pytest.approx((10000 * 8 + 6000 * 10 + 4000 * 20 + 1000 * 40) / 1e6)


def test_the_command_sends_a_batch_and_saves_its_answers_the_next_time(data_dir, video, monkeypatch, capsys):
    from pap import cli

    labels_file = data_dir / "labels" / "77_systems.csv"
    _labels(labels_file)
    client = Client()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(G, "make_client", lambda st: client)
    monkeypatch.setattr("pap.io.load.load_match", lambda match_id, tracking=False: Match())
    args = ["gpt-systems", "77", "--batch", "--yes", "--video", str(video), "--clip", "e1", "--clip", "e2"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "2 clips (8 s of video)" in out and "sent to OpenAI's Batch API" in out and "Sent 2 clips" in out
    assert len(client.files_sent["file-1"]["lines"]) == 2 and Q.in_flight(77) == {"e1", "e2"}
    client.status = {"batch-1": SimpleNamespace(status="validating", request_counts=SimpleNamespace(completed=0))}
    assert cli.main(args) == 0  # nothing has come yet: nothing is sent twice
    out = capsys.readouterr().out
    assert "waiting for OpenAI's answers" in out and len(client.batches_made) == 1
    client.contents = {"out-1": "\n".join((_answer_line("e1"), _answer_line("e2")))}
    client.status = {"batch-1": SimpleNamespace(status="completed", output_file_id="out-1", error_file_id=None)}
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "[batch] Spain build-up: GPT 3-2-5 → 2-3-5 (80% sure) · yours 3-2-5 ✓" in out
    assert "yours 2-3-2-3 ✗" in out and "part 1 of 1: completed, 2 answers saved" in out
    assert "Nothing to read" in out and "GPT right in 1 of 2 (50%) labelled clips" in out
    assert client.deleted == ["file-1"] and client.requests == []  # no synchronous request was made


def test_one_team_can_be_read_alone(data_dir, video, monkeypatch, capsys):
    from pap import cli

    labels_file = data_dir / "labels" / "77_systems.csv"
    _labels(labels_file)
    row = {
        "clip_id": "a1",
        "match_id": 77,
        "team_id": ARGENTINA,
        "phase": "offensive",
        "moment": "build_up",
        "start_video_s": 26.0,
        "end_video_s": 30.0,
        "suggested": "325",
    }
    L.save_label(labels_file, row, "2323")
    client = Client()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(G, "make_client", lambda st: client)
    monkeypatch.setattr("pap.io.load.load_match", lambda match_id, tracking=False: Match())
    assert cli.main(["gpt-systems", "77", "--batch", "--yes", "--video", str(video), "--team", "argentina"]) == 0
    assert [ln["custom_id"] for ln in client.files_sent["file-1"]["lines"]] == ["a1"]
    assert cli.main(["gpt-systems", "77", "--batch", "--yes", "--video", str(video), "--team", "Brazil"]) == 1
    assert "no single team of this match is called 'Brazil' (teams: Spain, Argentina)" in capsys.readouterr().out


def test_the_batch_needs_the_quick_mode(capsys):
    from pap import cli

    assert cli.main(["gpt-systems", "77", "--batch", "--mode", "agent"]) == 1
    assert "quick mode" in capsys.readouterr().out
