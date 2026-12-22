"""Part 1: data layer, phases and moments. Reference: World Cup 2026 final (Spain 1-0 Argentina)."""

import numpy as np
import pandas as pd

from pap import config
from tests.conftest import ARGENTINA, SPAIN, requires_final, requires_tracking


# ---------------------------------------------------------------- events
@requires_final
def test_match_metadata(final_events):
    md = final_events
    assert md.match_id == 5828004
    assert md.team_name(SPAIN) == "Spain" and md.team_name(ARGENTINA) == "Argentina"
    assert md.teams[SPAIN]["score_total"] == 1 and md.teams[ARGENTINA]["score_total"] == 0
    assert len(md.events) == 2178
    assert set(md.events["period"].unique()) == {"1H", "2H", "1E", "2E"}


@requires_final
def test_known_facts(final_events):
    ev = final_events.events
    shots = ev[ev["type"] == "shot"]
    arg_90 = shots[(shots.team_id == ARGENTINA) & (shots.period.isin(["1H", "2H"]))]
    assert len(arg_90) == 0, "Argentina had no shots in regular time"
    assert len(shots[shots.team_id == SPAIN]) >= 15
    red = ev[ev["red_card"]]
    assert len(red) == 1 and red.iloc[0].player_name == "E. Fernández" and red.iloc[0].period == "2H"
    assert 92 <= red.iloc[0].match_s / 60 < 93
    goal = ev[ev["shot_goal"] == True]  # noqa: E712
    assert len(goal) == 1 and goal.iloc[0].player_name == "Ferrán Torres" and goal.iloc[0].period == "2E"


@requires_final
def test_players_table(final_events):
    pl = final_events.players
    assert (pl.player_id > 0).all()
    starters = pl[pl.starter]
    assert len(starters) == 22
    assert starters.groupby("team_id").size().to_dict() == {SPAIN: 11, ARGENTINA: 11}
    assert set(pl[pl.wy_position == "gk"].name) >= {"Unai Simón", "E. Martínez"}
    assert pl.shirt.notna().all()


@requires_final
def test_events_sorted_and_timeline(final_events):
    ev = final_events.events
    assert ev["match_s"].is_monotonic_increasing
    v = ev.dropna(subset=["video_s"])
    # within each period the video clock grows with the match clock (stoppage time makes
    # periods overlap on the match clock, so the check is per period)
    for _, g in v.groupby("period"):
        assert np.corrcoef(g.match_s, g.video_s)[0, 1] > 0.999
    # and the periods follow each other on the video clock
    order = v.groupby("period").video_s.min().sort_values().index.tolist()
    assert order == ["1H", "2H", "1E", "2E"]


# ---------------------------------------------------------------- phases & moments
@requires_final
def test_moments_follow_thirds(final_events):
    ev = final_events.events
    m = ev.dropna(subset=["x"])
    assert (m[m.x < 33.0].moment == "build_up").all()
    assert (m[(m.x > 34.0) & (m.x < 66.0)].moment == "progression").all()
    assert (m[m.x > 67.0].moment == "finishing").all()


@requires_final
def test_channels(final_events):
    from pap.model.phases import channel_of, lane_of

    assert list(channel_of([5, 34, 60])) == ["left", "central", "right"]
    assert list(lane_of([5, 20, 34, 50, 64])) == [
        "left_wide",
        "left_half_space",
        "centre",
        "right_half_space",
        "right_wide",
    ]


@requires_final
def test_phase_segmentation(final_events):
    ev = final_events.events
    corners = ev[ev["type"] == "corner"]
    assert (corners.phase == "set_piece").all(), "corners are set pieces"
    gk = ev[ev["type"] == "goal_kick"]
    assert (gk.static_build_up).all() and (gk.phase == "offensive").all(), "goal kicks start a static build-up"
    tr = ev[ev.phase == "transition"]
    assert len(tr) > 0 and (tr.t_in_poss < config.get("phases", "transition_s")).all()
    share = ev.phase.value_counts(normalize=True)
    assert share["offensive"] > 0.4  # 0.47: the first 10 s of every possession won in open play are transition (D-016)
    # every possession keeps a single phase start type
    assert ev.dropna(subset=["possession_id"]).groupby("possession_id")["poss_start_type"].nunique().max() == 1


@requires_final
def test_offensive_events_filter(final_events):
    from pap.model.phases import offensive_events

    off = offensive_events(final_events, SPAIN, moments=["build_up"])
    assert len(off) > 50
    assert (off.team_id == SPAIN).all() and (off.phase == "offensive").all() and (off.moment == "build_up").all()


# ---------------------------------------------------------------- tracking
@requires_tracking
def test_tracking_alignment(final):
    tr = final.tracking
    assert tr.fps == 25.0
    assert tr.l2r == {"1H": SPAIN, "2H": ARGENTINA, "1E": SPAIN, "2E": ARGENTINA}
    assert tr.players["player_id"].notna().mean() > 0.999
    # tracking covers the event video clock
    v = final.events.video_s.dropna()
    assert tr.frames.video_s.min() <= v.min() + 1 and tr.frames.video_s.max() >= v.max() - 1


@requires_tracking
def test_events_match_ball_position(final):
    """Pass locations (Wyscout) and the tracked ball agree once both are in metres."""
    tr = final.tracking
    fr = tr.frames.set_index("frame")
    ev = final.events[(final.events.type == "pass")].dropna(subset=["video_s", "x"])
    errs = []
    for team, g in ev.groupby("team_id"):
        f = np.round(g.video_s.to_numpy() * 25).astype(int)
        ok = np.isin(f, fr.index)
        g, f = g[ok], f[ok]
        bx, by = fr.loc[f, "ball_X"].to_numpy(), fr.loc[f, "ball_Y"].to_numpy()
        has = ~np.isnan(bx)
        bd, bw = tr.team_frame(team, bx[has], by[has], g.period.to_numpy()[has])
        errs.extend(np.hypot(bd - g.x.to_numpy()[has] * 1.05, bw - g.y.to_numpy()[has] * 0.68))
    assert len(errs) > 1000
    assert np.median(errs) < 6.0


@requires_tracking
def test_frame_phase_labels(final):
    from pap.analysis.common import frames_view
    from pap.model.phases import frame_phase
    import json
    from tests.conftest import ROOT

    fr = frames_view(final)
    ph = frame_phase(final, SPAIN, fr)
    dt = float(np.median(np.diff(fr.video_s)))
    spain_s = ph.isin(["offensive", "set_piece", "transition"]).sum() * dt
    argentina_s = (ph == "out_of_possession").sum() * dt
    adv = json.load(open(ROOT / "data/raw/5828004/v5/advancedstats.json"))["possession"]
    to_s = lambda t: int(t.split(":")[0]) * 60 + int(t.split(":")[1])
    # possession time from our frame labels agrees with Wyscout's pure possession time (42:58 / 23:22)
    assert abs(spain_s / to_s(adv["1598"]["purePossessionTime"]) - 1) < 0.20
    assert abs(argentina_s / to_s(adv["12274"]["purePossessionTime"]) - 1) < 0.20
    ph_arg = frame_phase(final, ARGENTINA, fr)
    # each in-play frame belongs to exactly one team
    both = (ph == "offensive") & (ph_arg == "offensive")
    assert not both.any()


# ---------------------------------------------------------------- ClickHouse mapping (offline)
@requires_final
def test_clickhouse_mapping_roundtrip(final_events):
    """A frame shaped like the provider's ClickHouse events table maps onto the same schema as the files."""
    from pap.io.clickhouse import match_from_raw

    ev = final_events.events
    raw = pd.DataFrame(
        {
            "id": ev.event_id,
            "match_id": ev.match_id,
            "match_period": ev.period,
            "minute": ev.minute,
            "second": ev.second,
            "video_timestamp": ev.video_s,
            "team_id": ev.team_id,
            "team_name": ev.team_name,
            "player_id": ev.player_id,
            "player_name": ev.player_name,
            "player_position": ev.player_position,
            "primary_type": ev["type"],
            "secondary_types": ev.secondary,
            "x": ev.x,
            "y": ev.y,
            "pass_end_location_x": ev.end_x,
            "pass_end_location_y": ev.end_y,
            "pass_accurate": ev.pass_accurate,
            "shot_xg": ev.shot_xg,
            "shot_is_goal": ev.shot_goal,
            "possession_id": ev.possession_id,
            "possession_team_id": ev.possession_team_id,
            "possession_types": ev.possession_types,
        }
    )
    md = match_from_raw(raw, 5828004, {"home_team_id": SPAIN, "away_team_id": ARGENTINA})
    assert len(md.events) == len(ev)
    assert md.teams[SPAIN]["score_total"] == 1
    assert md.events["period"].isin(["1H", "2H", "1E", "2E"]).all()
    # match clock rebuilt from minute/second when match_timestamp is absent
    assert abs(md.events.match_s.max() - ev.match_s.max()) < 61


def test_clickhouse_names_come_from_env(monkeypatch):
    """Database and table names are deployment settings (.env); the code has no defaults."""
    import pytest

    from pap.io.clickhouse import ClickHouseSource

    for k in ("CLICKHOUSE_DATABASE", "CLICKHOUSE_EVENTS_TABLE", "CLICKHOUSE_MATCHES_TABLE"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError, match="CLICKHOUSE_DATABASE, CLICKHOUSE_EVENTS_TABLE"):
        ClickHouseSource().table("events")
    monkeypatch.setenv("CLICKHOUSE_DATABASE", "db")
    monkeypatch.setenv("CLICKHOUSE_EVENTS_TABLE", "ev")
    with pytest.raises(RuntimeError, match="CLICKHOUSE_MATCHES_TABLE"):
        ClickHouseSource().table("matches")
    monkeypatch.setenv("CLICKHOUSE_MATCHES_TABLE", "ma")
    src = ClickHouseSource()
    assert src.table("events") == "db.ev" and src.table("matches") == "db.ma"
    assert ClickHouseSource(database="x", tables={"events": "y"}).table("events") == "x.y"


def test_clickhouse_queries_use_the_configured_tables():
    """Queries name the configured tables; a match query is bounded by match_id."""
    import pytest

    from pap.io.clickhouse import ClickHouseSource

    seen = []

    class FakeClient:
        def query_df(self, sql, parameters=None):
            seen.append(sql)
            return pd.DataFrame({"name": ["label", "date_utc"]}) if sql.startswith("DESCRIBE") else pd.DataFrame()

    src = ClickHouseSource(client=FakeClient(), database="db", tables={"events": "ev", "matches": "ma"})
    src.find_matches(team="Spain", limit=5)
    assert seen[0] == "DESCRIBE TABLE db.ma"
    assert seen[1].startswith("SELECT * FROM db.ma WHERE") and seen[1].endswith("LIMIT 5")
    with pytest.raises(LookupError, match="db.ev"):
        src.load_match(1)
    assert seen[2] == "DESCRIBE TABLE db.ev" and "FROM db.ev WHERE match_id = {mid:Int64}" in seen[3]
    assert " LIMIT " in seen[3] and "SELECT *" not in seen[3]
