"""P1: players on the pitch come from lineups, substitutions and dismissals, not from tracking presence."""

import re

import numpy as np
import pandas as pd
import pytest
from conftest import ARGENTINA, SPAIN, requires_final, requires_tracking

from pap.model import availability as av
from pap.model.match import MatchData

FERNANDEZ = 600184
CARD_S = 5798.659


# ------------------------------------------------------------------ synthetic match
def _seg(team, start, end, players):
    return {
        "team_id": team,
        "scheme": "x",
        "start_video_s": float(start),
        "end_video_s": float(end),
        "period_start": "1H",
        "period_end": "2H",
        "players_on_field": len(players),
        "players": [{"playerId": p, "position": "gk" if i == 0 else "cb"} for i, p in enumerate(players)],
    }


def _event(team, player, t, red=False, secondary=()):
    return {
        "team_id": team,
        "player_id": player,
        "video_s": t,
        "period": "2H",
        "red_card": red,
        "secondary": list(secondary),
        "type": "infraction",
    }


HOME = list(range(101, 112))  # 101 = GK, 111 is substituted at 100 s by 112
AWAY = list(range(201, 212))  # 201 = GK


@pytest.fixture()
def synthetic():
    home_b = HOME[:-1] + [112]
    formations = pd.DataFrame(
        [
            _seg(1, 1, 100, HOME),
            _seg(1, 100, 300, home_b),
            _seg(2, 1, 280, AWAY),
            _seg(2, 280, 300, AWAY),  # the provider keeps listing dismissed players
        ]
    )
    events = pd.DataFrame(
        [
            _event(2, 250, 50.0, red=True),  # bench player: no effect on the pitch
            _event(2, 205, 150.0, red=True),  # straight red
            _event(2, 206, 200.0, red=False, secondary=("foul", "second_yellow_card")),
            _event(2, 205, 160.0, red=True),  # duplicate card event, ignored
            _event(1, 112, 250.0, red=True),  # substitute sent off
        ]
    )
    return MatchData(
        match_id=1,
        label="synthetic",
        date="",
        competition="",
        teams={1: {"name": "Home", "side": "home"}, 2: {"name": "Away", "side": "away"}},
        players=pd.DataFrame(columns=["player_id", "team_id", "starter", "minute_in", "minute_out"]),
        events=events,
        formations=formations,
    )


def test_dismissals_from_flags_and_tags(synthetic):
    d = av.dismissals(synthetic)
    assert list(zip(d.team_id, d.player_id, d.video_s)) == [
        (2, 250, 50.0),
        (2, 205, 150.0),
        (2, 206, 200.0),
        (1, 112, 250.0),
    ]


def test_stints_cut_at_substitution_and_dismissal(synthetic):
    st = av.stints(synthetic).set_index(["team_id", "player_id"])
    assert st.loc[(1, 111), ["start_s", "end_s", "end_reason"]].tolist() == [0.0, 100.0, "sub_out"]
    assert st.loc[(1, 112), ["start_s", "end_s", "start_reason", "end_reason"]].tolist() == [
        100.0,
        250.0,
        "sub_in",
        "red_card",
    ]
    assert st.loc[(2, 205), ["end_s", "end_reason"]].tolist() == [150.0, "red_card"]
    assert st.loc[(2, 206), ["end_s", "end_reason"]].tolist() == [200.0, "red_card"]
    assert st.loc[(1, 101), "end_s"] == np.inf and st.loc[(1, 101), "end_reason"] == "end"
    # the later segment that still lists 205/206 must not bring them back
    assert (st.index == (2, 205)).sum() == 1 and (st.index == (2, 206)).sum() == 1
    assert av.source(synthetic) == "formations"


@pytest.mark.parametrize(
    "team, t, expected",
    [
        (1, 0.5, 11),
        (1, 99.9, 11),
        (1, 100.0, 11),
        (1, 249.9, 11),
        (1, 250.0, 10),
        (1, 299.0, 10),
        (2, 50.0, 11),
        (2, 149.9, 11),
        (2, 150.0, 10),
        (2, 199.9, 10),
        (2, 200.0, 9),
        (2, 290.0, 9),
    ],
)
def test_count_on_pitch(synthetic, team, t, expected):
    assert av.count_on_pitch(synthetic, team, np.array([t]))[0] == expected


def test_on_pitch_mask_vectorised(synthetic):
    team = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    player = np.array([111, 111, 112, 112, 205, 205, 201, np.nan])
    t = np.array([99.0, 100.0, 99.0, 100.0, 149.0, 151.0, 299.0, 10.0])
    assert av.on_pitch_mask(synthetic, team, player, t).tolist() == [True, False, False, True, True, False, True, False]


def test_players_on_pitch_at_instant(synthetic):
    assert sorted(av.players_on_pitch(synthetic, 2, 175.0)) == [p for p in AWAY if p != 205]


def test_fallback_without_lineup_segments_is_flagged(synthetic):
    md = synthetic
    md.formations = pd.DataFrame(columns=md.formations.columns)
    md.events = md.events[md.events.team_id == 2]  # team 1 has no dismissal in this scenario
    md.cache.clear()
    md.players = pd.DataFrame(
        {
            "player_id": HOME + [112],
            "team_id": [1] * 12,
            "starter": [True] * 11 + [False],
            "minute_in": [np.nan] * 11 + [30.0],
            "minute_out": [np.nan] * 10 + [30.0, np.nan],
        }
    )
    md.events = pd.concat(
        [
            md.events,
            pd.DataFrame(
                [
                    {
                        "team_id": 1,
                        "player_id": 101,
                        "video_s": 1830.0,
                        "minute": 30,
                        "period": "1H",
                        "red_card": False,
                        "secondary": [],
                        "type": "pass",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    assert av.source(md) == "lineups_approximate"
    assert av.count_on_pitch(md, 1, np.array([10.0, 2000.0])).tolist() == [11, 11]
    assert 111 not in av.players_on_pitch(md, 1, 2000.0) and 112 in av.players_on_pitch(md, 1, 2000.0)


# ------------------------------------------------------------------ reference match (World Cup 2026 final)
@requires_final
def test_reference_dismissal(final_events):
    d = av.dismissals(final_events)
    assert d[["team_id", "player_id"]].values.tolist() == [[ARGENTINA, FERNANDEZ]]
    assert d.video_s.iloc[0] == pytest.approx(CARD_S)


@requires_final
@pytest.mark.parametrize(
    "t, spain, argentina",
    [
        (1.0, 11, 11),
        (2670.5, 11, 11),
        (CARD_S - 1, 11, 11),
        (CARD_S + 1, 11, 10),
        (6500.0, 11, 10),
        (7100.0, 11, 10),
        (8000.0, 11, 10),
        (8452.0, 11, 10),
    ],
)
def test_reference_counts(final_events, t, spain, argentina):
    assert av.count_on_pitch(final_events, SPAIN, np.array([t]))[0] == spain
    assert av.count_on_pitch(final_events, ARGENTINA, np.array([t]))[0] == argentina


@requires_final
def test_reference_substitution_and_card_boundaries(final_events):
    on = lambda pid, t: pid in av.players_on_pitch(final_events, ARGENTINA, t)  # noqa: E731
    assert on(488453, 2670.5) and not on(488453, 2671.5)  # substituted at 2671 s (44')
    assert not on(70086, 2670.5) and on(70086, 2671.5)
    assert on(FERNANDEZ, CARD_S - 0.5) and not on(FERNANDEZ, CARD_S + 0.5) and not on(FERNANDEZ, 8000.0)
    st = av.stints(final_events)
    assert len(st[st.player_id == FERNANDEZ]) == 1, "later lineup segments must not re-open his stint"


@requires_tracking
def test_tracking_mask_removes_phantom_player(final):
    pl = final.tracking.players.merge(final.tracking.frames[["frame", "video_s"]], on="frame")
    mask = av.on_pitch_mask(final, pl.team_id.to_numpy(), pl.player_id.to_numpy(), pl.video_s.to_numpy())
    kept = pl[mask]
    after = kept[(kept.team_id == ARGENTINA) & (kept.video_s > CARD_S)]
    assert after.groupby("frame").size().max() == 10
    assert not (kept.player_id == FERNANDEZ).loc[kept.video_s > CARD_S].any()
    before = kept[(kept.team_id == ARGENTINA) & (kept.video_s < CARD_S - 1)]
    assert before.groupby("frame").size().max() == 11
    # the raw tracking really contained the phantom (the test would be vacuous otherwise)
    raw_after = pl[(pl.player_id == FERNANDEZ) & (pl.video_s > CARD_S)]
    assert len(raw_after) > 60000


@requires_tracking
def test_team_positions_respect_availability(final):
    from pap.analysis.common import team_positions

    pos = team_positions(final, ARGENTINA, outfield_only=True)
    et = pos[pos.period.isin(["1E", "2E"])]
    assert FERNANDEZ not in set(et.player_id)
    assert et.groupby("frame").player_id.nunique().max() == 9


@requires_tracking
def test_extra_time_structures_have_nine_outfield_players(final):
    from pap.analysis.structure import team_structures

    structs = team_structures(final, ARGENTINA, split="period")
    et = [s for s in structs if s.context.split("|")[1] in ("1E", "2E")]
    assert et, "expected structures in extra time"
    for s in et:
        assert sum(int(x) for x in re.findall(r"\d+", s.label)) == 9, (s.context, s.label)
        assert FERNANDEZ not in set(s.players.player_id)


@requires_tracking
def test_lineup_segments_split_at_the_dismissal(final):
    from pap.analysis.structure import lineup_segments, team_structures

    segs = lineup_segments(final, ARGENTINA)
    after = segs[segs.start_video_s > CARD_S]
    assert not after.empty and set(after.n_players) == {10}
    assert any(abs(s - CARD_S) < 0.5 for s in segs.start_video_s), "a segment must start at the red card"
    for s in team_structures(final, ARGENTINA, split="lineup"):
        if "(10 players)" in s.context:
            assert sum(int(x) for x in re.findall(r"\d+", s.label)) <= 9, (s.context, s.label)


@requires_tracking
def test_audit_reports_phantom_rows(final):
    a = av.audit(final)
    assert a["source"] == "formations"
    assert a["dismissals"][0]["player_id"] == FERNANDEZ
    assert a["on_pitch_at_end"] == {str(SPAIN): 11, str(ARGENTINA): 10}
    assert a["tracking_rows_off_pitch"][str(ARGENTINA)] > 60000
    assert a["tracking_rows_off_pitch"][str(SPAIN)] == 0  # substitutions line up with the tracking lists
    assert a["tracking_rows_unidentified"] == {str(SPAIN): 108, str(ARGENTINA): 108}  # empty placeholder rows


# ------------------------------------------------------------------ review follow-ups (P1 review notes)
def _md(formations, events, players=None, teams=(1, 2)):
    return MatchData(
        match_id=2,
        label="synthetic",
        date="",
        competition="",
        teams={t: {"name": f"T{t}", "side": "home" if i == 0 else "away"} for i, t in enumerate(teams)},
        players=players
        if players is not None
        else pd.DataFrame(columns=["player_id", "team_id", "starter", "minute_in", "minute_out"]),
        events=pd.DataFrame(events),
        formations=pd.DataFrame(formations),
    )


def test_dismissed_player_relisted_after_a_gap_stays_off():
    base = list(range(301, 312))
    formations = [_seg(3, 1, 100, base), _seg(3, 100, 200, base[:-1] + [312]), _seg(3, 200, 300, base)]
    md = _md(formations, [_event(3, 311, 50.0, red=True)], teams=(3,))
    st = av.stints(md)
    assert st[st.player_id == 311][["start_s", "end_s", "end_reason"]].values.tolist() == [[0.0, 50.0, "red_card"]]
    assert 311 not in av.players_on_pitch(md, 3, 250.0)


def test_same_player_id_in_both_teams_is_kept_apart():
    formations = [_seg(1, 1, 300, list(range(990, 1001))), _seg(2, 1, 300, list(range(990, 1001)))]
    md = _md(formations, [_event(2, 999, 150.0, red=True)])
    team = np.array([1, 2])
    assert av.on_pitch_mask(md, team, np.array([999, 999]), np.array([175.0, 175.0])).tolist() == [True, False]
    assert av.count_on_pitch(md, 1, np.array([175.0]))[0] == 11 and av.count_on_pitch(md, 2, np.array([175.0]))[0] == 10


def _timeline_events():
    """1H minutes 0-47 at video 1 + 60 m; 2H minutes 45-95 from 2955 s; 1E minutes 90-106 from 6159 s."""
    rows = []
    for period, start, first, last in (("1H", 1.0, 0, 47), ("2H", 2955.0, 45, 95), ("1E", 6159.0, 90, 106)):
        for m in range(first, last + 1):
            rows.append(
                {
                    "team_id": 1,
                    "player_id": 101,
                    "video_s": start + (m - first) * 60.0,
                    "minute": m,
                    "period": period,
                    "red_card": False,
                    "secondary": [],
                    "type": "pass",
                }
            )
    return rows


@pytest.mark.parametrize("minute, expected_s", [(20, 1201.0), (45, 2955.0), (46, 3015.0), (61, 3915.0), (90, 6159.0)])
def test_fallback_substitution_minutes_are_period_aware(minute, expected_s):
    players = pd.DataFrame(
        {
            "player_id": list(range(101, 113)),
            "team_id": [1] * 12,
            "starter": [True] * 11 + [False],
            "minute_in": [np.nan] * 11 + [float(minute)],
            "minute_out": [np.nan] * 10 + [float(minute), np.nan],
        }
    )
    md = _md([], _timeline_events(), players=players, teams=(1,))
    st = av.stints(md).set_index("player_id")
    assert st.loc[112, "start_s"] == pytest.approx(expected_s, abs=60.0)
    assert st.loc[111, "end_s"] == st.loc[112, "start_s"]
    assert any("approximate" in n for n in md.notes)


def test_fallback_is_per_team_when_one_team_has_no_lineup_segments():
    players = pd.DataFrame(
        {
            "player_id": list(range(201, 212)),
            "team_id": [2] * 11,
            "starter": [True] * 11,
            "minute_in": [np.nan] * 11,
            "minute_out": [np.nan] * 11,
        }
    )
    md = _md([_seg(1, 1, 300, HOME)], _timeline_events(), players=players)
    assert av.count_on_pitch(md, 1, np.array([100.0]))[0] == 11
    assert av.count_on_pitch(md, 2, np.array([100.0]))[0] == 11, "team 2 must fall back to its lineup"
    assert av.source(md) == "mixed"


def test_invalid_inputs_are_reported():
    formations = [_seg(1, 1, 100, HOME), dict(_seg(1, 100, 300, HOME), start_video_s=float("nan"))]
    events = [_event(1, 105, float("nan"), red=True)]
    md = _md(formations, events, teams=(1,))
    assert av.count_on_pitch(md, 1, np.array([200.0]))[0] == 11, "a segment without a start time is ignored"
    assert any("without a start time" in n for n in md.notes)
    assert any("without a video time" in n for n in md.notes)


def test_short_segment_is_not_merged_across_a_dismissal(synthetic):
    from pap.analysis.structure import _merge_short_segments

    segs = pd.DataFrame(
        {
            "start_video_s": [0.0, 150.0, 190.0],
            "end_video_s": [149.8, 189.8, 300.0],
            "start_clock_s": [0.0, 150.0, 190.0],
            "end_clock_s": [149.8, 189.8, 300.0],
            "n": [750, 200, 550],
            "players": [frozenset(range(11)), frozenset(range(10)), frozenset(list(range(9)) + [20])],
        }
    )
    out = _merge_short_segments(segs, min_seconds=120.0)
    assert out["n_players"].tolist() == [11, 10], "the 40 s 10-man segment must not merge into the 11-man one"
