"""Clips by moment (pap.analysis.clips), labels and the local review page (pap.review)."""

import json
import urllib.error
import urllib.request
from pathlib import Path
from threading import Thread

import numpy as np
import pandas as pd
import pytest
from conftest import SPAIN, requires_tracking

from pap import config
from pap.analysis import clips as C
from pap.model.phases import moment_of
from pap.analysis import formations as F
from pap.review import labels as L
from pap.review import server as S


def _frames(rows):
    cols = ["video_s", "possession_id", "moment", "formation", "n_players", "n_estimated"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


def test_runs_split_at_possession_moment_and_long_gaps():
    rows = [(10.0 + 0.2 * i, 1, "build_up", "235", 10, 0) for i in range(5)]  # 10.0-10.8
    rows += [(11.6, 1, "build_up", "235", 10, 0)]  # 0.8 s gap: bridged
    rows += [(11.8, 1, "progression", "235", 10, 0), (12.0, 2, "progression", "235", 10, 0)]
    rows += [(14.0, 2, "progression", "235", 10, 0)]  # 2 s gap: new run
    assert C.runs(_frames(rows), bridge_gap_s=1.0).tolist() == [1, 1, 1, 1, 1, 1, 2, 3, 4]


def test_short_moments_join_their_longer_neighbour():
    t = 0.2 * np.arange(50)  # 10 s at 5 Hz
    m = np.array(["build_up"] * 15 + ["progression"] * 3 + ["build_up"] * 12 + ["progression"] * 20)
    out = C.smooth_moments(m, t, min_s=3.0)  # the 0.6 s excursion joins the build-up around it
    assert list(out[:30]) == ["build_up"] * 30 and list(out[30:]) == ["progression"] * 20
    short_end = C.smooth_moments(m[:40], t[:40], min_s=3.0)  # a 2 s progression at the end joins too
    assert set(short_end) == {"build_up"}
    assert list(C.smooth_moments(m[:15], t[:15], 3.0)) == list(m[:15])  # one moment: unchanged


def test_suggestion_is_the_most_frequent_system():
    system, share, alts = C.suggest(pd.Series(["2323"] * 6 + ["235"] * 3 + ["244"]))
    assert system == "2323" and share == pytest.approx(0.6) and alts == [("235", 0.3), ("244", 0.1)]


def test_clip_ids_are_stable_and_readable():
    assert C.clip_id(5, 7, "offensive", 3.0, "finishing", 12.34) == "5-7-offensive-3-finishing-12.3"


@requires_tracking
def test_offensive_clips_of_the_reference_match(final):
    cl = C.offensive_clips(final, SPAIN)
    assert list(cl.columns) == C.CLIP_COLUMNS and len(cl) > 100 and cl["clip_id"].is_unique
    assert set(cl["moment"]) == set(F.MOMENTS) and (cl["seconds"] >= config.get("clips", "min_seconds")).all()
    assert (cl["start_file_s"] == np.round(final.file_time(cl["start_video_s"].to_numpy()), 3)).all()
    # each clip shows its own third of the pitch: the ball is there on (almost) all of its frames
    tr = final.tracking.frames
    d, _ = final.tracking.team_frame(SPAIN, tr["ball_X"].to_numpy(), tr["ball_Y"].to_numpy(), tr["period"].to_numpy())
    third = pd.Series(moment_of(d), index=tr["video_s"].to_numpy())
    share = [(third.loc[c.start_video_s : c.end_video_s - 1e-6].dropna() == c.moment).mean() for c in cl.itertuples()]
    assert np.mean(share) > 0.97 and np.mean(np.array(share) < 0.9) < 0.03
    assert (
        cl["start_video_s"].iloc[1:].to_numpy() >= cl["end_video_s"].iloc[:-1].to_numpy() - 1e-6
    ).all()  # no overlap
    names = set(F.templates(10)[0]) | set(F.templates(9)[0]) | set(F.templates(8)[0])
    assert set(cl["suggested"]) <= names and cl["suggested_share"].between(0, 1).all()
    per = cl.groupby(["possession_id", "moment"]).size()
    assert per.max() <= config.get("clips", "max_per_moment")  # one or two clips per moment and possession
    both = C.match_clips(final)
    assert set(both["team_id"]) == set(final.teams) and both["start_video_s"].is_monotonic_increasing


def _clip(**kw):
    base = {
        "clip_id": "1-2-offensive-3-build_up-100",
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


def test_labels_keep_the_latest_and_measure_agreement(tmp_path):
    path = tmp_path / "labels.csv"
    a, b = _clip(), _clip(clip_id="1-2-offensive-4-finishing-200", moment="finishing")
    assert L.save_label(path, a, "2323")["status"] == "corrected"
    assert L.save_label(path, a, "235")["status"] == "confirmed"  # changed mind: the latest wins
    assert L.save_label(path, b, L.UNCLEAR)["status"] == L.UNCLEAR
    current = L.load_labels(path)
    assert len(current) == 2 and set(current["label"]) == {"235", L.UNCLEAR}
    s = L.agreement(current)
    assert s["reviewed"] == 2 and s["confirmed"] == 1 and s["unclear"] == 1 and s["agreement"] == 1.0
    assert L.agreement(L.load_labels(tmp_path / "none.csv"))["agreement"] is None


@pytest.fixture()
def running(tmp_path):
    video = tmp_path / "match.mp4"
    video.write_bytes(bytes(range(256)) * 40)  # 10,240 bytes
    clips = pd.DataFrame([_clip(), _clip(clip_id="1-2-offensive-5-finishing-300", n_players=9, suggested="234")])
    app = S.ReviewApp(clips, tmp_path / "labels.csv", video, "Test match")
    server = S.make_server(app, port=0)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", app, server
    server.shutdown()
    server.server_close()


def _get(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=10) as r:
        return r.status, dict(r.headers), r.read()


def _post(url, body, header=True):
    headers = {"Content-Type": "application/json"}
    if header:
        headers[S.CLIENT_HEADER] = "1"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_the_page_lists_the_clips_with_their_systems(running):
    base, _, _ = running
    status, _, page = _get(base + "/")
    assert status == 200 and b"Clip review" in page
    assert b"<video controls" not in page and b"Play clip" in page  # each clip has its own window controls
    status, _, body = _get(base + "/api/clips")
    data = json.loads(body)
    assert data["video"] and len(data["clips"]) == 2 and data["labels"] == {}
    assert {"10", "9"} <= set(data["systems"]) and data["display"]["2323"] == "2-3-2-3"
    first = data["systems"]["10"][0]
    assert first["in_possession"]  # in-possession structures are offered first


def test_the_video_is_served_in_ranges(running):
    base, _, _ = running
    status, headers, body = _get(base + "/video", {"Range": "bytes=100-199"})
    assert status == 206 and headers["Content-Range"] == "bytes 100-199/10240" and body == bytes(range(100, 200))
    status, headers, body = _get(base + "/video", {"Range": "bytes=-16"})
    assert status == 206 and len(body) == 16
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base + "/video", {"Range": "bytes=20000-"})
    assert e.value.code == 416


def test_labels_are_saved_only_when_valid(running, tmp_path):
    base, app, _ = running
    cid = "1-2-offensive-5-finishing-300"
    assert _post(base + "/api/label", {"clip_id": cid, "label": "2323"})[0] == 400  # a ten-player system for nine
    assert _post(base + "/api/label", {"clip_id": "nope", "label": "234"})[0] == 400
    assert _post(base + "/api/label", {"clip_id": cid, "label": "234"}, header=False)[0] == 403
    status, out = _post(base + "/api/label", {"clip_id": cid, "label": "234"})
    assert status == 200 and out["status"] == "confirmed" and out["summary"]["reviewed"] == 1
    assert L.load_labels(app.labels_file)["label"].tolist() == ["234"]


def test_the_server_listens_on_this_computer_only(running):
    base, _, server = running
    assert server.server_address[0] == "127.0.0.1"
    with pytest.raises(urllib.error.HTTPError) as e:  # a page served under another name (DNS rebinding)
        _get(base + "/api/clips", {"Host": "evil.example"})
    assert e.value.code == 403


def test_range_edge_cases(running):
    base, _, _ = running
    status, headers, body = _get(base + "/video", {"Range": "bytes=10000-20000"})  # end beyond the file
    assert status == 206 and headers["Content-Range"] == "bytes 10000-10239/10240" and len(body) == 240
    for ignored in ("bytes=200-100", "bytes=0-1,5-9", "items=0-1"):  # served whole, as HTTP allows
        status, _, body = _get(base + "/video", {"Range": ignored})
        assert status == 200 and len(body) == 10240
    req = urllib.request.Request(base + "/video", method="HEAD")
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200 and r.headers["Content-Length"] == "10240" and r.read() == b""


def test_labels_of_clips_that_no_longer_exist_do_not_count(running):
    base, app, _ = running
    L.save_label(app.labels_file, _clip(clip_id="old-clip"), "235")
    _, _, body = _get(base + "/api/clips")
    data = json.loads(body)
    assert data["labels"] == {} and data["summary"]["reviewed"] == 0
    assert data["summary"]["earlier"] == 1  # kept in the file (training uses its time window), shown as such
    status, out = _post(base + "/api/label", {"clip_id": "1-2-offensive-5-finishing-300", "label": L.UNCLEAR})
    assert status == 200 and out["status"] == L.UNCLEAR and out["summary"]["earlier"] == 1
    assert L.load_labels(app.labels_file)["clip_id"].tolist() == ["old-clip", "1-2-offensive-5-finishing-300"]


def test_clips_can_be_extended_before_and_after(running):
    base, app, _ = running
    cid = "1-2-offensive-5-finishing-300"

    def extend(before, after, header=True):
        headers = {"Content-Type": "application/json"}
        if header:
            headers[S.CLIENT_HEADER] = "1"
        body = json.dumps({"clip_id": cid, "before_s": before, "after_s": after}).encode()
        req = urllib.request.Request(base + "/api/extend", data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    assert extend(2, 0, header=False) == 403
    assert extend(-2, 0) == 400 and extend(0, config.get("clips", "max_extend_s") + 1) == 400
    assert extend(2, 0) == 200 and extend(4, 2) == 200  # the latest extension of a clip wins
    _, _, body = _get(base + "/api/clips")
    data = json.loads(body)
    assert data["extensions"] == {cid: [4.0, 2.0]} and data["extend_step_s"] == config.get("clips", "extend_step_s")
    assert L.load_extensions(app.extensions_file) == {cid: [4.0, 2.0]}
    assert L.load_labels(app.labels_file).empty  # extending is not labelling


def test_the_pages_have_the_extend_buttons():
    for name in ("page.html", "parts.html"):
        page = (Path(S.__file__).parent / name).read_text(encoding="utf-8")
        assert "s earlier" in page and "s later" in page and '"/api/extend"' in page, name


def test_the_page_has_a_button_for_clips_without_a_system():
    page = (Path(S.__file__).parent / "page.html").read_text(encoding="utf-8")
    assert '"Impossible to identify")' in page and 'save(clip, "unclear", st, all)' in page


@requires_tracking
def test_sportscode_export_of_the_reviewed_clips(final, tmp_path):
    import subprocess
    import sys

    from pap.video import sportscode as sc

    clips = C.match_clips(final)
    first = clips.iloc[0].to_dict()
    labels = tmp_path / "labels.csv"
    L.save_label(labels, first, L.UNCLEAR)
    out = tmp_path / "clips.xml"
    cmd = [sys.executable, "-m", "pap.cli", "review", str(final.match_id), "--labels", str(labels), "--xml", str(out)]
    p = subprocess.run(cmd, cwd=config.ROOT, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    inst = sc.read_xml(out)
    assert len(inst) == len(clips)
    pre = config.get("clips", "pre_s")
    assert inst[0].start == pytest.approx(max(0.0, first["start_file_s"] - pre), abs=0.002)
    assert inst[0].labels["System"] == "No clear system" and inst[0].labels["Reviewed"] == "yes"
    assert all(i.labels["Reviewed"] == "no" for i in inst[1:])


def _many_clips():
    rows = []
    for i in range(60):
        team, moment = (1, 2)[i % 2], ("build_up", "progression", "finishing")[(i // 2) % 3]
        rows.append(_clip(clip_id=f"c{i}", team_id=team, moment=moment, estimated_share=0.9 if i % 10 == 0 else 0.3))
    return pd.DataFrame(rows)


def test_review_sample_is_balanced_random_and_keeps_labelled_clips():
    clips = _many_clips()
    s = C.review_sample(clips, 24, seed=7, keep=["c0"])  # c0 has 90 % estimated positions but is labelled
    assert len(s) == 24 and "c0" in set(s["clip_id"]) and s["clip_id"].is_unique
    assert not (s[s["clip_id"] != "c0"]["estimated_share"] > config.get("clips", "review_max_estimated_share")).any()
    counts = s[s["clip_id"] != "c0"].groupby(["team_id", "moment"]).size()
    assert len(counts) == 6 and counts.max() - counts.min() <= 1  # equal shares over teams and moments
    again = C.review_sample(clips, 24, seed=7, keep=["c0"])
    assert s["clip_id"].tolist() == again["clip_id"].tolist()  # the order is fixed by the seed
    assert s["clip_id"].tolist() != C.review_sample(clips, 24, seed=8, keep=["c0"])["clip_id"].tolist()
    assert len(C.review_sample(clips, 500, seed=7)) == int((clips["estimated_share"] <= 0.6).sum())  # all there is


def test_a_browser_dropping_a_connection_is_not_reported(capsys):
    server = S.make_server(S.ReviewApp(pd.DataFrame([_clip()]), Path("/nonexistent/labels.csv"), None, "T"), port=0)
    try:
        try:
            raise ConnectionResetError(54, "Connection reset by peer")
        except ConnectionResetError:
            server.handle_error(None, ("127.0.0.1", 1))
        assert capsys.readouterr().err == ""  # a video seek or a closed tab: nothing to print
        try:
            raise ValueError("a real problem")
        except ValueError:
            server.handle_error(None, ("127.0.0.1", 1))
        assert "a real problem" in capsys.readouterr().err
    finally:
        server.server_close()
