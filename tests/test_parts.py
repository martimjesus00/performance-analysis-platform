"""The match cut into the moments of the game (pap.analysis.parts), its timeline and its page."""

import json
import urllib.error
import urllib.request
from threading import Thread

import numpy as np
import pytest
from conftest import ARGENTINA, FINAL_ID, SPAIN, requires_final, requires_tracking

from pap import config
from pap.analysis import parts as P
from pap.io import manifest as mf
from pap.review import server as S
from pap.video import sportscode as sc

MIRROR = {
    "organised_attack": "organised_defence",
    "attacking_transition": "defensive_transition",
    "attacking_set_piece": "defending_set_piece",
}


@requires_final
def test_every_instant_of_play_has_one_moment_per_team_and_the_teams_mirror(final_events):
    tl = P.timeline(final_events)
    spain = tl[tl["team_id"] == SPAIN].reset_index(drop=True)
    argentina = tl[tl["team_id"] == ARGENTINA].reset_index(drop=True)
    assert (spain["video_s"].to_numpy() == argentina["video_s"].to_numpy()).all()
    both = {**MIRROR, **{v: k for k, v in MIRROR.items()}}
    mine, theirs = spain["moment"].to_numpy(dtype=object), argentina["moment"].to_numpy(dtype=object)
    known = np.array([m is not None and m == m for m in mine])
    assert known.mean() > 0.4  # in-play time; the rest is dead ball (and a little play without a possession)
    assert all(both[m] == t for m, t in zip(mine[known], theirs[known]))
    assert set(mine[known]) == set(P.MOMENTS)  # the reference match has every moment


@requires_final
def test_parts_of_the_reference_match(final_events):
    p = P.parts(final_events)
    assert list(p.columns) == P.PART_COLUMNS and len(p) > 500
    minutes = P.summary(p)
    for att, dfn in MIRROR.items():  # one team's organised attack is the other's organised defence, etc.
        assert minutes["Spain"][P.NAMES[att]] == pytest.approx(minutes["Argentina"][P.NAMES[dfn]], abs=0.05)
    assert minutes["Spain"]["Organised attack"] > minutes["Argentina"]["Organised attack"]  # Spain had the ball
    for _, g in p.groupby("team_id"):
        g = g.sort_values("start_video_s")
        assert (g["start_video_s"].to_numpy()[1:] >= g["end_video_s"].to_numpy()[:-1] - 1e-6).all(), "no overlap"
    assert (p["seconds"] >= config.get("parts", "min_seconds")).all()
    step = 1.0 / config.get("parts", "grid_hz")
    tr = p[p["moment"].isin(["attacking_transition", "defensive_transition"])]
    assert tr["seconds"].max() <= config.get("phases", "transition_s") + step + 1e-6  # D-016
    oa, od = p[p["moment"] == "organised_attack"], p[p["moment"] == "organised_defence"]
    assert set(oa["third_name"]) == set(P.ATTACK_THIRDS.values())
    assert set(od["third_name"]) == set(P.DEFENCE_THIRDS.values())
    assert p.loc[~p["moment"].isin(P.WITH_THIRD), "third_name"].isna().all()
    assert (p["start_file_s"] == np.round(final_events.file_time(p["start_video_s"].to_numpy()), 3)).all()
    assert p["part_id"].is_unique
    first = p.iloc[0]
    widened = P.instances(p.head(1), extensions={first["part_id"]: [3.0, 5.0]})[0]
    assert widened.start == pytest.approx(max(0.0, first["start_file_s"] - 3.0), abs=1e-3)
    assert widened.end == pytest.approx(first["end_file_s"] + 5.0, abs=1e-3)


@requires_tracking
def test_events_alone_give_the_same_moments_and_nearly_the_same_thirds(final, final_events):
    with_tracking, events_only = P.timeline(final), P.timeline(final_events)
    assert (with_tracking["moment"].fillna("-") == events_only["moment"].fillna("-")).all()
    both = with_tracking["third"].notna() & events_only["third"].notna()
    agree = (with_tracking.loc[both, "third"] == events_only.loc[both, "third"]).mean()
    assert agree > 0.85  # the events place the ball well enough for a match without tracking (0.89)


@requires_final
def test_cli_writes_the_timeline(tmp_path, capsys):
    from pap.cli import main

    out = tmp_path / "parts.xml"
    assert main(["parts", str(FINAL_ID), "--xml", str(out), "--no-page"]) == 0
    report = json.loads(capsys.readouterr().out)
    inst = [i for i in sc.read_xml(out) if i.code != "Video start"]
    assert {i.code for i in inst} == {f"{t} · {n}" for t in ("Spain", "Argentina") for n in P.NAMES.values()}
    assert len(inst) == report["parts"] and report["offset_status"] == "verified_frame"
    oa = [i for i in inst if i.code == "Spain · Organised attack"]
    assert oa and all(i.labels["Third"] in P.ATTACK_THIRDS.values() for i in oa)


def test_private_matches_keep_their_manifest_out_of_the_public_folder(tmp_path, monkeypatch):
    assert mf.PRIVATE_MANIFEST_DIR == config.ROOT / "private" / "manifests"
    ignored = (config.ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert "private/" in ignored  # never versioned
    monkeypatch.setattr(mf, "MANIFEST_DIR", tmp_path / "public")
    monkeypatch.setattr(mf, "PRIVATE_MANIFEST_DIR", tmp_path / "private")
    assert mf.manifest_path(7) == tmp_path / "public" / "7.json"
    assert mf.manifest_path(7, private=True) == tmp_path / "private" / "7.json"
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "7.json").write_text("{}")
    assert mf.manifest_path(7) == tmp_path / "private" / "7.json"  # found where it is


@requires_final
def test_the_parts_page_lists_the_parts_and_takes_no_labels(final_events, tmp_path):
    app = S.PartsApp(P.parts(final_events), None, final_events.label, extensions_file=tmp_path / "ext.csv", match_id=1)
    server = S.make_server(app, port=0)
    Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/", timeout=10) as r:
            assert b"Match parts" in r.read()
        with urllib.request.urlopen(base + "/api/clips", timeout=10) as r:
            data = json.loads(r.read())
        assert len(data["clips"]) == len(app.parts) and set(data["summary"]) == {"Spain", "Argentina"}
        req = urllib.request.Request(
            base + "/api/label",
            data=json.dumps({"clip_id": "part-0", "label": "x"}).encode(),
            headers={"Content-Type": "application/json", S.CLIENT_HEADER: "1"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 400
        part = data["clips"][0]["clip_id"]
        assert part == app.parts["part_id"].iloc[0]
        assert app.extend(part, 4.0, 0.0)["before_s"] == 4.0  # a corner cut too early: start 4 s before
        with urllib.request.urlopen(base + "/api/clips", timeout=10) as r:
            assert json.loads(r.read())["extensions"] == {part: [4.0, 0.0]}
    finally:
        server.shutdown()
        server.server_close()
