"""GPT reading of a clip's system from the video (D-020), without calling OpenAI.

The model's side is played by a fake client whose output items are the OpenAI SDK's own models, so
the code reads them as it will read the real ones; the frames are cut by ffmpeg from a small video
made for the test.
"""

import base64
import json
import shutil
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest
from conftest import ARGENTINA, SPAIN, requires_final

from pap.review import labels as L
from pap.video import clip_video as CV
from pap.video import gpt as G

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
ST = {**G.settings(), "max_frames_per_clip": 10, "max_fps": 2, "frame_max_width": 160, "workers": 2, "mode": "agent"}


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


def clip(video, start=2.0, end=8.0, **kw):
    args = dict(source_size=(320, 180), source_fps=25.0, max_width=160, max_frames=10, max_fps=2.0)
    args.update(kw)
    return CV.ClipVideo(
        video,
        start,
        end,
        args["source_size"],
        args["source_fps"],
        args["max_width"],
        args["max_frames"],
        args["max_fps"],
        4,
        60,
    )


# ----------------------------------------------------------------------------- the clip as a video
@needs_ffmpeg
def test_the_clip_is_a_small_silent_video_of_its_own(video):
    cv = clip(video)
    assert cv.metadata() == {
        "duration_seconds": 6.0,
        "has_audio": False,
        "width": 160,
        "height": 90,
        "source_fps": 25.0,
    }
    out = cv.read(0, 6, 1.0)
    assert [f["timestamp_seconds"] for f in out["frames"]] == [0, 1, 2, 3, 4, 5]
    img = base64.b64decode(out["frames"][0]["image_url"].split(",", 1)[1])
    assert img[:2] == CV.JPEG_START and img[-2:] == CV.JPEG_END
    assert cv.frames_read == 6 and cv.frames_left == 4
    assert CV.probe(video, 30) == (320, 180, 25.0)


@needs_ffmpeg
def test_reads_beyond_the_limits_get_a_reason_instead_of_frames(video):
    cv = clip(video)
    assert "at most 2 frames per second" in cv.read(0, 6, 5)
    assert "inside the clip" in cv.read(6, 7, 1)
    assert "no audio" in cv.read(0, 1, 1, modalities=["audio"])
    assert "only 10 of this clip's 10 frames" in cv.read(0, 6, 2)  # 12 frames asked, 10 allowed
    assert "inside the 160x90 picture" in cv.read(0, 1, 1, crop={"x": 100, "y": 0, "width": 100, "height": 50})
    assert cv.frames_read == 0  # nothing was spent
    small = cv.read(1.0, 2.0, 2, size={"width": 400, "height": 400}, crop={"x": 40, "y": 20, "width": 80, "height": 46})
    assert len(small["frames"]) == 2 and cv.reads[-1]["size"] == [80, 46]  # never larger than the region asked for
    assert cv.read(5.5, 6.0, 2)["frames"][0]["timestamp_seconds"] == 5.5  # the end of the clip is capped


def test_jpeg_stream_is_split_into_images():
    a, b = CV.JPEG_START + b"one" + CV.JPEG_END, CV.JPEG_START + b"two" + CV.JPEG_END
    assert CV.split_jpegs(b"junk" + a + b + CV.JPEG_START + b"cut") == [a, b]


# ----------------------------------------------------------------------------- structures and prompt
def test_structures_follow_the_review_page_and_merge_shape_variants():
    s10 = G.structures(10)
    assert s10[:4] == ["2-3-5", "3-2-5", "3-2-2-3", "2-3-2-3"]  # in-possession structures first
    assert len(s10) == len(set(s10)) and "3-4-1-2" in s10 and not any("flat" in k for k in s10)
    assert all(sum(map(int, k.split("-"))) == 9 for k in G.structures(9))
    sch = G.schema(s10)
    phase = sch["properties"]["structures"]["items"]
    assert phase["properties"]["system"]["enum"][-1] == "unclear" and phase["additionalProperties"] is False
    assert set(sch["required"]) == set(sch["properties"]) and set(phase["required"]) == set(phase["properties"])
    assert G.lines_of("3412flat") == G.lines_of("3-4-1-2") == "3412" and G.lines_of("unclear") == "unclear"


def _task(**kw):
    base = dict(
        clip_id="c1",
        match_id=1,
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


@needs_ffmpeg
def test_the_prompt_restates_the_analysts_rules(video):
    rules = G.RULES
    assert "without the goalkeeper" in rules and "3-2-5 means three players in the first line" in rules
    assert "clearly alone between two lines" in rules and "belongs to the\nnearest line" not in rules
    assert "The first line is defined by function, not by height" in rules and "rest defence" in rules
    assert "place them from the context" in rules and 'Answer "unclear" when too many players are off screen' in rules
    assert G.PROMPT_VERSION.startswith("v3-")
    assert "give both structures in time order" in rules and "examples of his criterion" in rules
    text = G.clip_text(_task(), clip(video), G.structures(10))
    assert "the ball is in their own third" in text and "towards the right side of the screen" in text
    assert "at most 10 frames" in text and "lasts 6 s" in text and "2-3-5, 3-2-5" in text
    assert "side of the screen" not in G.clip_text(_task(attacks_right=None), clip(video), G.structures(10))


# ----------------------------------------------------------------------------- the reading loop
class FakeClient:
    """Plays the model: asks for the metadata, then for frames, then answers."""

    def __init__(self, steps):
        self.steps, self.requests = list(steps), []
        self.responses = SimpleNamespace(create=self.create)
        self.models = SimpleNamespace(retrieve=lambda m: SimpleNamespace(id=m))

    def create(self, **kw):
        self.requests.append(kw)
        return self.steps.pop(0)(kw)


def _resp(i, output=(), text="", status="completed", inp=1000, cached=0, out=200):
    usage = SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        input_tokens_details=SimpleNamespace(cached_tokens=cached),
        output_tokens_details=SimpleNamespace(reasoning_tokens=out // 2),
    )
    return SimpleNamespace(
        id=f"r{i}", output=list(output), output_text=text, status=status, usage=usage, incomplete_details=None
    )


def _meta_call(cid="c-meta"):
    from openai.types.responses import ResponseVideoMetadataCall

    return ResponseVideoMetadataCall.model_validate(
        {"id": "vm", "call_id": cid, "execution": "client", "type": "video_metadata_call", "video_id": G.VIDEO_ID}
    )


def _read_call(cid="c-read", start=0.0, end=6.0, fps=1.0, size=None, crop=None):
    from openai.types.responses import ResponseVideoReadCall

    frames = {"fps": fps, **({"size": size} if size else {}), **({"crop": crop} if crop else {})}
    return ResponseVideoReadCall.model_validate(
        {
            "id": "vr",
            "call_id": cid,
            "status": "completed",
            "type": "video_read_call",
            "execution": "client",
            "video_id": G.VIDEO_ID,
            "start_seconds": start,
            "end_seconds": end,
            "modalities": ["frames"],
            "frames": frames,
        }
    )


ANSWER = {
    "structures": [{"system": "3-2-5", "from_s": 0.0, "to_s": 6.0, "note": "Three centre-backs, two pivots."}],
    "confidence": 0.7,
    "players_seen": 9,
    "inferred_players": 1,
    "reason": "Three centre-backs, two pivots, five in the last line.",
}
UNCLEAR_ANSWER = {**ANSWER, "structures": [{"system": "unclear", "from_s": 0.0, "to_s": 6.0, "note": "Too few seen."}]}


def _check_items(items):
    from pydantic import TypeAdapter
    from openai.types.responses import ResponseInputItemParam

    ta = TypeAdapter(ResponseInputItemParam)
    for item in items:
        ta.validate_python(item)
        if item.get("type") == "video_read_call_output" and isinstance(item["output"], dict):
            times = [f["timestamp_seconds"] for f in item["output"]["frames"]]
            assert times == sorted(times) and all(
                f["image_url"].startswith("data:image/jpeg;base64,") for f in item["output"]["frames"]
            )


@needs_ffmpeg
def test_the_model_reads_metadata_and_frames_then_answers(video):
    seen = {}

    def first(kw):
        _check_items(kw["input"])
        assert kw["tools"] == [{"type": "video_read", "execution": "client"}] and kw["store"] is True
        assert kw["text"]["format"]["strict"] is True and kw["model"] == ST["model"]
        assert kw["instructions"] == G.RULES and kw["input"][0]["content"][0]["type"] == "input_video_reference"
        return _resp(1, [_meta_call()])

    def second(kw):
        _check_items(kw["input"])
        assert kw["previous_response_id"] == "r1" and kw["input"][0]["output"]["width"] == 160
        assert kw["instructions"] == G.RULES  # instructions are not carried over: sent again
        return _resp(2, [_read_call(fps=1.0)], inp=1500, cached=1000)

    def third(kw):
        _check_items(kw["input"])
        seen["frames"] = len(kw["input"][0]["output"]["frames"])
        return _resp(3, text=json.dumps(ANSWER), inp=8000, cached=1500, out=900)

    client = FakeClient([first, second, third])
    row = G.read_clip(client, _task(), clip(video), ST)
    assert seen["frames"] == 6 and row["frames_read"] == 6 and row["turns"] == 3
    assert row["system"] == "325" and row["second_choice"] == "" and row["error"] == "" and row["inferred_players"] == 1
    assert json.loads(row["structures"])[0]["system"] == "325" and row["examples"] == ""
    assert (row["input_tokens"], row["cached_tokens"], row["output_tokens"]) == (10500, 2500, 1300)
    expected = (
        8000 * ST["price_input_per_m"] + 2500 * ST["price_cached_input_per_m"] + 1300 * ST["price_output_per_m"]
    ) / 1e6
    assert row["cost_usd"] == pytest.approx(round(expected, 4)) and row["prompt"] == G.PROMPT_VERSION


@needs_ffmpeg
def test_a_read_over_budget_is_answered_with_a_reason_and_the_model_asks_again(video):
    outputs = []

    def ask(call):
        def step(kw):
            if kw.get("input") and kw["input"][0].get("type") == "video_read_call_output":
                outputs.append(kw["input"][0]["output"])
            return _resp(len(outputs) + 1, [call])

        return step

    def done(kw):
        outputs.append(kw["input"][0]["output"])
        return _resp(9, text=json.dumps(UNCLEAR_ANSWER))

    client = FakeClient([ask(_read_call("a", fps=2.0)), ask(_read_call("b", fps=1.0, end=3.0)), done])
    row = G.read_clip(client, _task(), clip(video), ST)
    assert isinstance(outputs[0], str) and "frames are left" in outputs[0]
    assert len(outputs[1]["frames"]) == 3 and row["system"] == "unclear"


@needs_ffmpeg
def test_unusable_answers_are_errors(video):
    bad = {**ANSWER, "structures": [{"system": "9-9", "from_s": 0, "to_s": 6, "note": ""}]}
    off_list = FakeClient([lambda kw: _resp(1, text=json.dumps(bad))])
    with pytest.raises(G.ReadingError, match="outside the list"):
        G.read_clip(off_list, _task(), clip(video), ST)
    empty = FakeClient([lambda kw: _resp(1, text=json.dumps({**ANSWER, "structures": []}))])
    with pytest.raises(G.ReadingError, match="no structure"):
        G.read_clip(empty, _task(), clip(video), ST)
    not_json = FakeClient([lambda kw: _resp(1, text="I think 3-2-5")])
    with pytest.raises(G.ReadingError, match="not the JSON"):
        G.read_clip(not_json, _task(), clip(video), ST)
    cut = FakeClient([lambda kw: _resp(1, status="incomplete")])
    with pytest.raises(G.ReadingError, match="incomplete"):
        G.read_clip(cut, _task(), clip(video), ST)
    endless = FakeClient([lambda kw: _resp(i, [_meta_call(f"m{i}")]) for i in range(ST["max_turns"] + 1)])
    with pytest.raises(G.ReadingError, match="still reading"):
        G.read_clip(endless, _task(), clip(video), ST)


# ----------------------------------------------------------------------------- results and comparison
class FakeMatch:
    match_id = 77
    video_path = None
    teams = {SPAIN: {}, ARGENTINA: {}}
    competition = "Test Cup (id 1)"
    tracking = None
    directions = {"1H": SPAIN, "2H": ARGENTINA}
    events = pd.DataFrame({"period": ["1H", "1H", "2H"], "video_s": [1.0, 50.0, 3000.0]})

    @staticmethod
    def team_name(t):
        return {SPAIN: "Spain", ARGENTINA: "Argentina"}[int(t)]

    @staticmethod
    def file_time(v):
        return v - 0.5


def test_failed_readings_are_kept_with_the_key_masked(tmp_path, monkeypatch, video):
    fake_key = "sk-" + "proj-" + "A1b2C3d4E5f6G7h8"
    reader = G.Reader(FakeMatch(), video=video, client=SimpleNamespace(), st=ST)
    reader.path = tmp_path / "77_gpt_systems.csv"

    def boom(*a, **k):
        raise RuntimeError(f"Incorrect API key provided: {fake_key}")

    monkeypatch.setattr(G, "read_clip", boom)
    row = reader.read(_task(match_id=77))
    assert row["error"].startswith("RuntimeError") and fake_key not in row["error"] and "sk-…" in row["error"]
    assert fake_key not in reader.path.read_text()
    assert G.load_readings(reader.path).empty and len(G.load_readings(reader.path, successful=False)) == 1
    monkeypatch.setattr(
        G, "read_clip", lambda c, t, v, st, *a: {**{k: "" for k in G.COLUMNS}, "clip_id": t.clip_id, "system": "325"}
    )
    rows = reader.read_many([_task(match_id=77), _task(clip_id="c2", match_id=77)])
    assert len(rows) == 2 and set(G.load_readings(reader.path)["clip_id"]) == {"c1", "c2"}


def test_tasks_take_the_window_direction_and_players_of_a_labelled_clip():
    row = {
        "clip_id": "x",
        "team_id": ARGENTINA,
        "moment": "progression",
        "start_video_s": 3010.0,
        "end_video_s": 3020.0,
        "suggested": "3412flat",
    }
    t = G.make_task(FakeMatch(), row, (2.0, 1.0))
    assert (t.start_file_s, t.end_file_s) == (3007.5, 3020.5)  # file times, then the analyst's extension
    assert (
        t.attacks_right is True
        and t.n_players == 10
        and t.team == "Argentina"
        and t.match == "Spain vs Argentina, Test Cup"
    )
    early = G.make_task(FakeMatch(), {**row, "start_video_s": 20.0, "end_video_s": 30.0}, (0.0, 0.0))
    assert early.attacks_right is False  # first half: Spain attack left to right


def test_readings_are_compared_with_labels_and_the_tracking_suggestion():
    labels = pd.DataFrame(
        {
            "clip_id": list("abcde"),
            "moment": ["build_up", "build_up", "finishing", "finishing", "progression"],
            "suggested": ["325", "244", "3412flat", "235", "325"],
            "label": ["325", "3412flat", "3412", L.UNCLEAR, "2323"],
        }
    )
    readings = pd.DataFrame(
        {"clip_id": list("abcd"), "system": ["325", "3412", "unclear", "unclear"], "cost_usd": [0.1, 0.2, 0.3, 0.4]}
    )
    rep = G.evaluate(readings, labels)
    assert rep["clips"] == 4 and rep["gpt"] == {"right": 2, "of": 3, "rate": 0.667}
    assert rep["gpt_when_it_answers"] == {"right": 2, "of": 2, "rate": 1.0}
    assert rep["tracking"] == {"right": 2, "of": 3, "rate": 0.667}  # 3412flat is 3-4-1-2
    assert rep["unclear_labels"] == {"clips": 1, "gpt_unclear_too": 1} and rep["gpt_unclear_on_labelled_systems"] == 1
    assert rep["by_moment"]["build_up"]["gpt"]["right"] == 2 and rep["cost_usd"] == 1.0
    assert G.evaluate(readings.iloc[0:0], labels) == {"clips": 0}


def test_cost_estimates_prefer_measured_readings():
    rough = G.estimate(10, 80.0, ST)
    assert rough["total"] > 0 and "rough" in rough["basis"]
    measured = G.estimate(10, 80.0, ST, pd.Series([0.2, 0.4]))
    assert measured == {"per_clip": 0.3, "total": 3.0, "basis": "mean of 2 earlier readings"}


def test_check_and_missing_key(monkeypatch):
    assert G.check(FakeClient([]), ST) == ST["model"]
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(G.GptUnavailable, match="OPENAI_API_KEY"):
        G.make_client(ST)
    reader = G.Reader(FakeMatch(), video=None, st=ST)
    assert "no video" in reader.unavailable()


@requires_final
def test_labelled_clip_of_the_final_attacks_the_right_way(final_events):
    second_half = {
        "clip_id": "y",
        "team_id": ARGENTINA,
        "moment": "progression",
        "start_video_s": 7902.44,
        "end_video_s": 7918.44,
        "suggested": "3232",
    }
    t = G.make_task(final_events, second_half)
    assert t.attacks_right is True  # Argentina attack left to right in the second period of extra time
    assert t.start_file_s == pytest.approx(final_events.file_time(7902.44), abs=1e-3)
    first = G.make_task(
        final_events, {**second_half, "team_id": SPAIN, "start_video_s": 2744.04, "end_video_s": 2750.24}
    )
    assert first.attacks_right is True and first.team == "Spain"


# ----------------------------------------------------------------------------- review page
def _clip_row(**kw):
    base = {
        "clip_id": "1-2-offensive-3-build_up-10",
        "match_id": 1,
        "team_id": 2,
        "team": "Team",
        "phase": "offensive",
        "moment": "build_up",
        "possession_id": 3,
        "period": "1H",
        "clock": "1:40",
        "start_video_s": 10.0,
        "end_video_s": 16.0,
        "start_file_s": 10.6,
        "end_file_s": 16.6,
        "seconds": 6.0,
        "frames": 30,
        "n_players": 10,
        "suggested": "235",
        "suggested_share": 0.8,
        "alternatives": [("2323", 0.2)],
        "estimated_share": 0.3,
    }
    base.update(kw)
    return base


class FakeReader:
    def __init__(self, path, why=None, fail=None):
        self.path, self.st, self.why, self.fail, self.tasks = path, ST, why, fail, []

    def unavailable(self):
        return self.why

    def task(self, clip, extension):
        return _task(
            clip_id=clip["clip_id"],
            start_file_s=clip["start_file_s"] - extension[0],
            end_file_s=clip["end_file_s"] + extension[1],
        )

    def read(self, task):
        self.tasks.append(task)
        row = {
            **{k: "" for k in G.COLUMNS},
            "clip_id": task.clip_id,
            "system": "3412",
            "structures": json.dumps(
                [
                    {"system": "3412", "from_s": 0.0, "to_s": 4.0, "note": "set"},
                    {"system": "325", "from_s": 4.0, "to_s": 6.0, "note": "the full-back goes up"},
                ]
            ),
            "inferred_players": 1,
            "examples": "a;b",
            "confidence": 0.8,
            "players_seen": 9,
            "best_moment_s": 2.5,
            "reason": "Seen.",
            "model": ST["model"],
            "cost_usd": 0.12,
            "error": self.fail or "",
        }
        G.save_reading(self.path, row)
        return row

    def read_and_draw(self, task):  # the page asks for a reading and its drawing
        return self.read(task)


@pytest.fixture()
def page(tmp_path):
    import threading

    from pap.review import server as S

    video = tmp_path / "match.mp4"
    video.write_bytes(b"\0" * 1000)
    clips = pd.DataFrame([_clip_row(), _clip_row(clip_id="1-2-offensive-4-finishing-90", moment="finishing")])
    reader = FakeReader(tmp_path / "gpt.csv")
    app = S.ReviewApp(clips, tmp_path / "labels.csv", video, "Test match", gpt=reader)
    server = S.make_server(app, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", app, reader
    server.shutdown()
    server.server_close()


def _call(url, body=None, header=True):
    import urllib.error
    import urllib.request

    headers = {"Content-Type": "application/json", **({"X-PAP-Review": "1"} if header else {})}
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_the_review_page_asks_gpt_and_shows_its_reading(page):
    base, app, reader = page
    status, data = _call(base + "/api/clips")
    assert status == 200 and data["gpt"]["available"] and data["gpt"]["readings"] == {}
    cid = "1-2-offensive-3-build_up-10"
    L.save_extension(app.extensions_file, cid, 1, 2.0, 0.0, 10.0, 16.0)
    status, out = _call(base + "/api/gpt", {"clip_id": cid})
    assert status == 200 and out["reading"]["display"] == "3-4-1-2" and out["reading"]["name"] == "3412"
    second = out["reading"]["structures"][1]
    assert (second["display"], second["name"], second["from_s"]) == ("3-2-5", "325", 4.0)
    assert out["reading"]["confidence"] == 0.8 and out["reading"]["examples"] == 2
    assert reader.tasks[-1].start_file_s == pytest.approx(8.6)  # the analyst's extension is part of the window
    L.save_label(app.labels_file, app.clips.loc[cid].to_dict(), "3412flat")
    status, data = _call(base + "/api/clips")
    assert cid in data["gpt"]["readings"] and data["gpt"]["summary"]["gpt"] == {"right": 1, "of": 1, "rate": 1.0}
    assert _call(base + "/api/gpt", {"clip_id": cid}, header=False)[0] == 403
    assert _call(base + "/api/gpt", {"clip_id": "nope"})[0] == 400
    page_html = app.page.read_text()
    assert "Ask GPT" in page_html and "/api/gpt" in page_html
    for part in (
        "function player(clip)",
        "async function save(",
        "async function saveExtension(",
        "function card(clip)",
    ):
        assert part in page_html  # the clip cards keep their player, labels and extend buttons


def test_gpt_errors_reach_the_page_with_the_key_masked(page):
    base, app, reader = page
    reader.fail = "AuthenticationError: Incorrect API key provided: sk-…"
    status, out = _call(base + "/api/gpt", {"clip_id": "1-2-offensive-3-build_up-10"})
    assert status == 502 and "Incorrect API key" in out["error"]
    reader.why = "OPENAI_API_KEY is not set (run scripts/set_openai_key.sh)"
    status, out = _call(base + "/api/gpt", {"clip_id": "1-2-offensive-3-build_up-10"})
    assert status == 400 and "OPENAI_API_KEY" in out["error"]
    assert _call(base + "/api/clips")[1]["gpt"]["available"] is False


# ----------------------------------------------------------------------------- command line
def test_the_command_reads_new_labelled_clips_and_reports(tmp_path, monkeypatch, capsys):
    from pap import cli, config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    labels = tmp_path / "labels" / "77_systems.csv"
    for cid, start, lab in (("a", 20.0, "325"), ("b", 40.0, "2323"), ("c", 3010.0, L.UNCLEAR)):
        row = {
            "clip_id": cid,
            "match_id": 77,
            "team_id": SPAIN,
            "phase": "offensive",
            "moment": "build_up",
            "start_video_s": start,
            "end_video_s": start + 6,
            "suggested": "325",
        }
        L.save_label(labels, row, lab)
    read = []

    class Reader:
        def __init__(self, md, video=None, client=None, st=None, labels_file=None, examples=True):
            self.md, self.st, self.path, self.use_examples = md, st, G.results_path(77), False

        def unavailable(self):
            return None

        def task(self, clip, extension):
            return G.make_task(self.md, clip, extension)

        def read_many(self, tasks, progress=None):
            rows = []
            for i, t in enumerate(tasks, 1):
                read.append(t.clip_id)
                row = {
                    **{k: "" for k in G.COLUMNS},
                    "clip_id": t.clip_id,
                    "team_id": t.team_id,
                    "moment": t.moment,
                    "system": "325",
                    "confidence": 0.9,
                    "frames_read": 8,
                    "cost_usd": 0.25,
                    "model": self.st["model"],
                    "prompt": G.PROMPT_VERSION,
                }
                G.save_reading(self.path, row)
                rows.append(row)
                progress(i, row)
            return rows

    monkeypatch.setattr(G, "Reader", Reader)
    monkeypatch.setattr("pap.io.load.load_match", lambda match_id, tracking=False: FakeMatch())
    assert cli.main(["gpt-systems", "77", "--limit", "1", "--yes", "--mode", "agent"]) == 0
    out = capsys.readouterr().out
    assert read == ["a"] and "1 clips" in out and "GPT 3-2-5 (90% sure) · yours 3-2-5 ✓" in out
    assert cli.main(["gpt-systems", "77", "--yes", "--mode", "agent"]) == 0  # the clip read before is not read again
    out = capsys.readouterr().out
    assert read == ["a", "b", "c"] and "mean of 1 earlier readings" in out
    assert "GPT right in 1 of 2 (50%) labelled clips" in out and "also unclear in 0" in out
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert cli.main(["gpt-systems", "77", "--redo", "--clip", "b", "--mode", "agent"]) == 0 and read == ["a", "b", "c"]
    assert "Nothing read." in capsys.readouterr().out
    assert cli.main(["gpt-systems", "77", "--report"]) == 0
    rep = json.loads((tmp_path / "labels" / "77_gpt_report.json").read_text())
    assert rep["gpt"] == {"right": 1, "of": 2, "rate": 0.5} and rep["cost_usd"] == 0.75


# ----------------------------------------------------------------------------- the analyst's rules (2026-12-24)
def test_two_structures_keep_their_times_and_the_longest_is_the_main_one():
    choices = G.structures(10)
    two = {
        "structures": [
            {"system": "3-2-5", "from_s": 0.0, "to_s": 4.5, "note": "settled"},
            {"system": "2-2-6", "from_s": 4.5, "to_s": 9.0, "note": "the left-back joins"},
        ]
    }
    items = G.parse_structures(two, choices, 6.0)
    assert [(i["system"], i["from_s"], i["to_s"]) for i in items] == [("325", 0.0, 4.5), ("226", 4.5, 6.0)]
    assert G.main_structure(items)["system"] == "325"
    three = {
        "structures": [
            {"system": "3-2-5", "from_s": 0, "to_s": 2, "note": ""},
            {"system": "2-3-2-3", "from_s": 2, "to_s": 5, "note": ""},
            {"system": "2-2-6", "from_s": 5, "to_s": 6, "note": ""},
        ]
    }
    kept = G.parse_structures(three, choices, 6.0)
    assert [i["system"] for i in kept] == ["325", "2323"] and G.main_structure(kept)["system"] == "2323"


def _labelled(path):
    rows = [
        ("e1", "build_up", 1.0, "325"),
        ("e2", "build_up", 2.0, "2323"),
        ("e3", "progression", 3.0, "334"),
        ("e4", "progression", 4.0, "325"),
        ("e5", "finishing", 5.0, "235"),
        ("e6", "finishing", 6.0, "226"),
        ("u1", "build_up", 7.0, L.UNCLEAR),
        ("u2", "finishing", 8.0, L.UNCLEAR),
    ]
    for cid, moment, start, lab in rows:
        clip = {
            "clip_id": cid,
            "match_id": 77,
            "team_id": SPAIN,
            "phase": "offensive",
            "moment": moment,
            "start_video_s": start,
            "end_video_s": start + 3,
            "suggested": "325",
        }
        L.save_label(path, clip, lab)
    return L.load_labels(path)


def test_examples_are_never_the_clip_and_come_from_the_other_half(tmp_path):
    labels = _labelled(tmp_path / "77_systems.csv")
    half = G.folds(labels)
    assert half["e1"] != half["e2"] and half["e3"] != half["e4"] and half["u1"] != half["u2"]
    for cid in half:
        ex = G.pick_examples(labels, cid, 6)
        assert cid not in set(ex["clip_id"]) and all(half[c] != half[cid] for c in ex["clip_id"])
    assert list(G.pick_examples(labels, "e1", 6)["clip_id"]) == ["e2", "e4", "e6", "u2"]
    assert list(G.pick_examples(labels, "new", 6)["clip_id"]) == ["e1", "e3", "e5", "e2", "e4", "u1"]
    assert list(G.pick_examples(labels, "new", 3)["clip_id"]) == ["e1", "e3", "u1"]  # one unclear clip at most
    assert G.pick_examples(labels, "new", 0).empty and G.pick_examples(labels.iloc[0:0], "new", 6).empty


@needs_ffmpeg
def test_the_examples_go_before_the_clip_with_their_frames_and_labels(tmp_path, video):
    from pydantic import TypeAdapter
    from openai.types.responses import ResponseInputItemParam

    labels_file = tmp_path / "77_systems.csv"
    labels = _labelled(labels_file)
    seen = {}

    def answer(kw):
        seen["content"] = kw["input"][0]["content"]
        TypeAdapter(ResponseInputItemParam).validate_python(kw["input"][0])
        return _resp(1, text=json.dumps(ANSWER))

    st = {**ST, "examples_per_request": 3, "example_frames": 2}
    reader = G.Reader(FakeMatch(), video=video, client=FakeClient([answer]), st=st, labels_file=labels_file)
    reader.path = tmp_path / "77_gpt_systems.csv"
    row = reader.read(reader.task(labels[labels["clip_id"] == "e1"].iloc[0].to_dict()))
    content = seen["content"]
    assert row["error"] == "" and row["examples"] == "e2;e4;u2"
    assert content[0] == {"type": "input_text", "text": G.EXAMPLES_INTRO}
    assert [c["type"] for c in content[1:4]] == ["input_text", "input_image", "input_image"]
    assert (
        "The analyst's reading: 2-3-2-3." in content[1]["text"]
        and "frames at 0.8, 2.2 s of a 3 s clip" in content[1]["text"]
    )
    assert G.UNCLEAR_EXAMPLE in content[7]["text"]
    assert content[2]["detail"] == "high" and content[2]["image_url"].startswith("data:image/jpeg;base64,")
    assert [c["type"] for c in content[-2:]] == ["input_video_reference", "input_text"]
    assert (
        reader.clip_video(reader.task(labels.iloc[0].to_dict())).frames_left == ST["max_frames_per_clip"]
    )  # examples are not the clip's frames
    no_ex = G.Reader(FakeMatch(), video=video, client=FakeClient([]), st=st, labels_file=labels_file, examples=False)
    assert no_ex.example_items("e1") == ([], ())


def test_an_older_results_file_gets_the_new_columns(tmp_path):
    import csv

    path = tmp_path / "77_gpt_systems.csv"
    old = G.COLUMNS[: G.COLUMNS.index("structures")]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=old)
        w.writeheader()
        w.writerow({**{k: "" for k in old}, "clip_id": "a", "system": "325", "prompt": "v1-x"})
    G.save_reading(path, {"clip_id": "b", "system": "2323", "prompt": "v2-y", "structures": '[{"system": "2323"}]'})
    rows = G.load_readings(path)
    assert path.read_text().splitlines()[0] == ",".join(G.COLUMNS) and list(rows["clip_id"]) == ["a", "b"]
    assert G.structure_lines(rows.iloc[0]) == ["325"] and G.structure_lines(rows.iloc[1]) == ["2323"]


def test_any_of_the_structures_and_each_prompt_version_are_scored(tmp_path):
    labels = pd.DataFrame(
        {
            "clip_id": ["a", "b"],
            "moment": ["finishing", "build_up"],
            "suggested": ["325", "244"],
            "label": ["325", "244"],
        }
    )
    path = tmp_path / "r.csv"
    G.save_reading(path, {"clip_id": "a", "system": "226", "prompt": "v1", "cost_usd": 0.1})
    G.save_reading(path, {"clip_id": "b", "system": "2413", "prompt": "v1", "cost_usd": 0.1})
    two = json.dumps([{"system": "226", "from_s": 5, "to_s": 9}, {"system": "325", "from_s": 0, "to_s": 5}])
    G.save_reading(path, {"clip_id": "a", "system": "226", "prompt": "v2", "structures": two, "cost_usd": 0.2})
    G.save_reading(path, {"clip_id": "b", "system": "244", "prompt": "v2", "cost_usd": 0.2})
    rep = G.evaluate(G.load_readings(path), labels)
    assert rep["gpt"] == {"right": 1, "of": 2, "rate": 0.5} and rep["gpt_any"] == {"right": 2, "of": 2, "rate": 1.0}
    versions = G.evaluate_versions(path, labels)
    assert (
        versions["v1"]["gpt"]["right"] == 0
        and versions["v2"]["gpt"]["right"] == 1
        and versions["v2"]["cost_usd"] == 0.4
    )


def test_the_estimate_adds_the_example_frames_to_earlier_readings():
    plain = G.estimate(10, 80.0, ST, pd.Series([0.1]))
    more = G.estimate(10, 80.0, ST, pd.Series([0.1]), extra_frames_per_clip=18)
    assert more["per_clip"] > plain["per_clip"] == 0.1 and "plus the example frames" in more["basis"]


def test_the_estimate_adds_more_reasoning_when_the_effort_goes_up():
    more = G.estimate(10, 80.0, ST, pd.Series([0.2]), extra_output_tokens_per_clip=4000)
    assert more["per_clip"] == pytest.approx(0.2 + 4000 * ST["price_output_per_m"] / 1e6, abs=1e-3)
    assert "plus more reasoning" in more["basis"]


# ----------------------------------------------------------------------------- blind labelling
class BlindMatch(FakeMatch):
    events = pd.DataFrame({"period": ["1H", "1H"], "video_s": [1.0, 60.0], "minute": [0, 1], "second": [1, 0]})


def test_blind_labelling_hides_suggestions_gpt_and_earlier_labels(tmp_path):
    from pap.review import server as S

    clips = pd.DataFrame([_clip_row(), _clip_row(clip_id="1-2-offensive-4-finishing-90", moment="finishing")])
    labels_file = tmp_path / "labels.csv"
    L.save_label(labels_file, clips.iloc[0].to_dict(), "2323")  # an earlier label
    app = S.ReviewApp(clips, labels_file, None, "Test match", gpt=FakeReader(tmp_path / "gpt.csv"), blind=True)
    data = app.payload()
    assert data["blind"] and data["labels"] == {} and data["gpt"]["available"] is False
    assert all(c["suggested_share"] == 0.0 and c["alternatives"] == [] for c in data["clips"])
    assert data["summary"] == {"blind": True, "reviewed": 0, "clips": 2}
    out = app.label("1-2-offensive-3-build_up-10", "325")
    assert out["status"] == "saved" and "agreement" not in out["summary"] and "gpt_summary" not in out
    assert app.label("1-2-offensive-4-finishing-90", L.UNCLEAR)["status"] == "unclear"
    assert app.payload()["labels"] == {"1-2-offensive-3-build_up-10": "325", "1-2-offensive-4-finishing-90": L.UNCLEAR}
    assert L.load_labels(labels_file).set_index("clip_id")["label"]["1-2-offensive-3-build_up-10"] == "325"
    page_html = app.page.read_text()
    assert "function blindCard" in page_html and "Choose the system…" in page_html


def test_relabelling_offers_every_labelled_clip_even_those_cut_before(tmp_path):
    from pap import cli
    from pap.review import server as S

    clips = pd.DataFrame([_clip_row(), _clip_row(clip_id="1-2-offensive-4-finishing-90", moment="finishing")])
    labels_file = tmp_path / "labels.csv"
    L.save_label(labels_file, clips.iloc[0].to_dict(), "325")
    old = {
        "clip_id": "77-1598-offensive-555-progression-30.0",
        "match_id": 77,
        "team_id": SPAIN,
        "phase": "offensive",
        "moment": "progression",
        "start_video_s": 61.0,
        "end_video_s": 65.5,
        "suggested": "3412flat",
    }
    L.save_label(labels_file, old, L.UNCLEAR)
    rows = S.labelled_clips(BlindMatch(), clips, L.load_labels(labels_file))
    assert list(rows["clip_id"]) == ["1-2-offensive-3-build_up-10", old["clip_id"]]
    earlier = rows.iloc[1]
    assert (earlier["team"], earlier["period"], earlier["clock"], earlier["n_players"]) == ("Spain", "1H", "1:00", 10)
    assert (earlier["start_file_s"], earlier["end_file_s"], earlier["seconds"]) == (60.5, 65.0, 4.5)
    assert earlier["possession_id"] == "555" and earlier["suggested"] == "3412flat"
    app = S.ReviewApp(rows, labels_file, None, "Test match", blind=True)
    assert app.label(old["clip_id"], "325")["status"] == "saved"  # a clip cut before can be labelled again
    args = cli.build_parser().parse_args(["review", "77", "--relabel"])
    assert args.relabel and not args.blind
