"""P3: one possession-level phase representation shared by events and tracking frames."""

import numpy as np
import pandas as pd
import pytest
from conftest import ARGENTINA, SPAIN, requires_final, requires_tracking

from pap import config
from pap.model import phases
from pap.model.possessions import label_video_times

# Event-level phase counts on 5828004 (public set-piece rule). P3 changed no event label; the owner's
# transition rule of 2026-12-22 (D-016: the first 10 s of every possession won in open play) did, on
# purpose: before it Spain had 847 offensive / 100 transition events and Argentina 517 / 97. Kick-offs
# (not tagged by Wyscout) were then found and made restarts, as D-016 says (before: Spain 639 / 308,
# Argentina 354 / 260).
EVENT_COUNTS = {
    SPAIN: {"offensive": 656, "set_piece": 323, "transition": 291, None: 39},
    ARGENTINA: {"offensive": 368, "set_piece": 217, "transition": 246, None: 38},
}
# Frame-level seconds at 5 Hz under the same rules (before D-016: transition 186.6 s and 150.2 s;
# before the kick-offs were found: transition 525.6 s and 429.6 s, offensive 1438.2 s and 715.0 s).
FRAME_SECONDS = {
    SPAIN: {"set_piece": 739.2, "transition": 505.6, "offensive": 1458.2},
    ARGENTINA: {"set_piece": 378.0, "transition": 402.2, "offensive": 742.4},
}
UNASSIGNED_S = 70.0  # in-play time without a Wyscout possession: unassigned for both teams (P3)


# ------------------------------------------------------------------ synthetic
def _table():
    return pd.DataFrame(
        {
            "possession_key": [1, 2, 3, -99],
            "team_id": [10, 20, 10, 20],
            "start_video_s": [0.0, 20.0, 40.0, 60.0],
            "end_video_s": [15.0, 35.0, 55.0, 60.0],
            "origin": ["set_piece", "transition", "open_play", "open_play"],
            "transition_end_s": [0.0, 26.0, 40.0, 60.0],
        }
    ).set_index("possession_key")


@pytest.mark.parametrize(
    "key, t, expected",
    [
        (1, 3.0, "set_piece"),
        (1, 14.0, "set_piece"),
        (2, 20.0, "transition"),
        (2, 25.9, "transition"),
        (2, 26.0, "offensive"),
        (3, 41.0, "offensive"),
        (-99, 60.0, "offensive"),
        (7, 1.0, None),
        (np.nan, 1.0, None),
    ],
)
def test_phase_at(key, t, expected):
    assert phases.phase_at(_table(), np.array([key], dtype=float), np.array([t]))[0] == expected


def test_phase_at_is_vectorised():
    out = phases.phase_at(_table(), np.array([1, 2, 2, 3.0]), np.array([1.0, 21.0, 30.0, 50.0]))
    assert out.tolist() == ["set_piece", "transition", "offensive", "offensive"]


# ------------------------------------------------------------------ reference match
@requires_final
def test_one_row_per_possession(final_events):
    ev = final_events.events
    table = phases.possession_phases(final_events)
    n_real = ev["possession_id"].dropna().nunique()
    lone_gk = int((ev["possession_id"].isna() & (ev["type"] == "goal_kick")).sum())
    assert table.index.is_unique and len(table) == n_real + lone_gk
    assert set(table["origin"]) <= {"set_piece", "transition", "open_play"}
    assert (table["transition_end_s"] >= table["start_video_s"]).all()
    tr = table[table["origin"] == "transition"]
    assert np.allclose(tr["transition_end_s"] - tr["start_video_s"], config.get("phases", "transition_s"))


@requires_final
def test_event_labels_unchanged(final_events):
    import hashlib
    import json
    from pathlib import Path

    ev = final_events.events
    for team, expected in EVENT_COUNTS.items():
        got = (
            ev.loc[ev.team_id == team, "phase"]
            .map(lambda p: p if isinstance(p, str) else None)
            .value_counts(dropna=False)
        )
        got = {(k if isinstance(k, str) else None): int(v) for k, v in got.items()}
        assert got == expected
    # every single event keeps its label (golden hash, updated only by the owner's rule changes: D-016)
    golden = json.loads((Path(__file__).parent / "golden" / "5828004_reference.json").read_text(encoding="utf-8"))
    ordered = ev.sort_values("event_id")
    lines = "\n".join(
        f"{int(e)}:{p if isinstance(p, str) else 'None'}" for e, p in zip(ordered.event_id, ordered.phase)
    )
    assert hashlib.sha256(lines.encode()).hexdigest() == golden["event_phase_sha256"]


@requires_final
def test_lone_goal_kicks_are_static_build_up(final_events):
    ev = final_events.events
    lone = ev[ev["possession_id"].isna() & (ev["type"] == "goal_kick")]
    assert len(lone) == 3
    assert (lone["phase"] == "offensive").all() and lone["static_build_up"].all()
    assert (lone["possession_key"] < 0).all() and (lone["poss_start_type"] == "goal_kick").all()


@requires_final
def test_kick_offs_are_restarts(final_events):
    """Wyscout does not tag kick-offs: the four period starts and the kick-off after the goal are
    found (a pass from the centre spot opening a period or following a goal) and begin no transition."""
    table = phases.possession_phases(final_events)
    kick = table[table["start_type"] == "kick_off"]
    assert kick["period"].tolist() == ["1H", "2H", "1E", "2E", "2E"]
    assert (kick["origin"] == "open_play").all()
    assert (kick["transition_end_s"] == kick["start_video_s"]).all()
    # a recovery near the centre spot in the middle of a half is not a kick-off
    assert not ((table["period"] == "2H") & (table["start_type"] == "kick_off") & (table["start_video_s"] > 3000)).any()


@requires_final
def test_a_lone_penalty_is_a_set_piece_of_its_own(final_events):
    """A penalty Wyscout leaves without a possession (e.g. straight out of play) keeps its phase."""
    from pap.model.match import EVENT_COLUMNS, MatchData

    md = final_events
    raw = md.events[EVENT_COLUMNS].copy()
    lone = raw.index[raw["possession_id"].isna() & (raw["type"] == "goal_kick")][0]
    raw.loc[lone, "type"] = "penalty"
    raw.loc[lone, "possession_team_id"] = np.nan
    fresh = MatchData(
        match_id=md.match_id,
        label=md.label,
        date=md.date,
        competition=md.competition,
        teams=md.teams,
        players=md.players,
        events=raw,
        formations=md.formations,
    )
    e = phases.annotate_events(fresh).loc[lone]
    assert e["possession_key"] == -e["event_id"]
    assert e["poss_start_type"] == "penalty" and not e["static_build_up"]
    assert e["possession_team_id"] == e["team_id"]
    assert e["phase"] == "set_piece"  # provisional rule A in the tests: penalties are set pieces


@requires_final
def test_annotation_is_reproducible(final_events):
    """Recomputing the phases from the raw event columns gives the same labels (no hidden state)."""
    from pap.model.match import MatchData

    derived = [
        "d",
        "w",
        "end_d",
        "end_w",
        "moment",
        "channel",
        "lane",
        "end_moment",
        "end_channel",
        "possession_key",
        "poss_start_s",
        "poss_start_type",
        "t_in_poss",
        "phase",
        "in_possession",
        "static_build_up",
    ]
    md = final_events
    raw = md.events.drop(columns=derived).copy()
    lone = raw["possession_id"].isna() & (raw["type"] == "goal_kick")
    raw.loc[lone, "possession_team_id"] = np.nan  # undo the lone-goal-kick attribution
    fresh = MatchData(
        match_id=md.match_id,
        label=md.label,
        date=md.date,
        competition=md.competition,
        teams=md.teams,
        players=md.players,
        events=raw,
        formations=md.formations,
    )
    phases.annotate_events(fresh)
    pd.testing.assert_series_equal(fresh.events["phase"], md.events["phase"])
    assert fresh.events.columns.is_unique


@requires_final
def test_clock_offset_constant_within_periods(final_events):
    """Moving the transition window from the match clock to the video clock changes nothing."""
    ev = final_events.events.dropna(subset=["video_s", "match_s"])
    spread = (ev["video_s"] - ev["match_s"]).groupby(ev["period"]).agg(lambda s: s.max() - s.min())
    assert (spread < 0.5).all(), spread.to_dict()


@requires_final
def test_events_and_frames_agree(final_events):
    """At every in-play event instant both teams' frame labels follow the event's possession and phase."""
    md = final_events
    ev = md.events
    sel = ev[~ev["type"].isin(config.get("possessions", "dead_ball_after")) & ev["video_s"].notna()]
    t = sel["video_s"].to_numpy() + 1e-3
    labels = label_video_times(t, ev)
    frames = labels.assign(video_s=t)
    own = (labels["possession_id"].to_numpy() == sel["possession_key"].to_numpy()) & sel["possession_key"].notna()
    none = labels["possession_id"].isna().to_numpy() & labels["in_play"].to_numpy()
    assert own.mean() > 0.9 and none.sum() > 10
    views = {team: phases.frame_phase(md, team, frames).to_numpy() for team in (SPAIN, ARGENTINA)}
    for team, other in ((SPAIN, ARGENTINA), (ARGENTINA, SPAIN)):
        mine = own & (sel["possession_team_id"].to_numpy() == team)
        assert mine.sum() > 300
        assert (views[team][mine] == sel["phase"].to_numpy()[mine]).all(), "possession team's view"
        assert (views[other][mine] == "out_of_possession").all(), "opponent's view"
    for team in (SPAIN, ARGENTINA):
        assert (views[team][none] == "unassigned").all(), "no possession: unassigned for both teams"


@requires_tracking
def test_frame_phase_seconds_of_the_reference_match(final):
    """Frame labels at 5 Hz: set pieces as before, transitions as the owner's rule gives them (D-016),
    and in-play time without a Wyscout possession unassigned for both teams (P3)."""
    from pap.analysis.common import frames_view

    fr = frames_view(final, 5)
    sec = {team: phases.frame_phase(final, team, fr).value_counts() / 5.0 for team in FRAME_SECONDS}
    for team, expected in FRAME_SECONDS.items():
        for phase, seconds in expected.items():
            assert sec[team].get(phase, 0) == pytest.approx(seconds, abs=0.01), (team, phase)
        assert sec[team]["unassigned"] == pytest.approx(UNASSIGNED_S, abs=0.01)


def test_phase_at_empty_table_and_untimed_transitions():
    empty = _table().iloc[0:0]
    assert phases.phase_at(empty, np.array([1.0, np.nan]), np.array([1.0, 2.0])).tolist() == [None, None]
    assert phases.phase_at(_table(), np.array([2.0]), np.array([np.nan]))[0] is None
