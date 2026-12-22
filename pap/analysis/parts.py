"""The match cut into the moments of the game, for both teams (works from the events alone).

Moments, from the point of view of each team:
* organised attack / organised defence: the team's / the opponent's organised offensive phase;
* attacking transition / defensive transition: the team's / the opponent's defence-to-attack
  transition (the first `phases.transition_s` seconds of a possession won in open play, D-016);
* attacking set piece / defending set piece: inside a set-piece situation taken by the team / by
  the opponent (pap.model.set_pieces: the confidential definition when installed, otherwise rule A);
* a phase of its own that the set-piece rules give some restarts, "for" and "against".

Organised attack and organised defence also carry the third where the ball is: for organised attack
the owner's moments (own third build-up, middle third progression, last third finishing); for
organised defence the same thirds seen by the defending team (the opponent's third, the middle
third, its own third). The ball's place comes from the tracking when the match has it, otherwise
from the events: the locations of consecutive events, joined by straight lines on the video clock.

Every instant of play belongs to exactly one moment of each team, and one team's organised attack
is the other's organised defence (same for transitions and set pieces). Instances are cut at every
change of moment, third or possession; a gap without a possession shorter than
`parts.bridge_gap_s` is bridged and instances shorter than `parts.min_seconds` are dropped.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from pap import config
from pap.analysis.clips import smooth_moments
from pap.model import set_pieces
from pap.model.match import MatchData, match_clock_label
from pap.model.phases import annotate_events, frame_phase, moment_of
from pap.model.possessions import label_video_times

MOMENTS = (
    "organised_attack",
    "organised_defence",
    "attacking_transition",
    "defensive_transition",
    "attacking_set_piece",
    "defending_set_piece",
)
NAMES = {
    "organised_attack": "Organised attack",
    "organised_defence": "Organised defence",
    "attacking_transition": "Attacking transition",
    "defensive_transition": "Defensive transition",
    "attacking_set_piece": "Attacking set piece",
    "defending_set_piece": "Defending set piece",
}
# thirds are named from the point of view of the team in the row (the ball's third in the attacking team's frame)
ATTACK_THIRDS = {"build_up": "Build-up", "progression": "Progression", "finishing": "Finishing"}
DEFENCE_THIRDS = {"build_up": "Opponent's third", "progression": "Middle third", "finishing": "Own third"}
WITH_THIRD = ("organised_attack", "organised_defence")
PART_COLUMNS = [
    "part_id",
    "team_id",
    "team",
    "moment",
    "name",
    "third",
    "third_name",
    "possession_key",
    "started_from",
    "period",
    "clock",
    "start_video_s",
    "end_video_s",
    "start_file_s",
    "end_file_s",
    "seconds",
]


def _grid(md: MatchData, ev: pd.DataFrame) -> pd.DataFrame:
    """Instants every 1/parts.grid_hz s through each period, from its first event to its last."""
    hz = float(config.get("parts", "grid_hz"))
    hold = float(config.get("possessions", "last_event_hold_s"))
    timed = ev.dropna(subset=["video_s"])
    parts = []
    for period, g in timed.groupby("period", sort=False):
        t = np.arange(float(g["video_s"].min()), float(g["video_s"].max()) + hold, 1.0 / hz)
        parts.append(pd.DataFrame({"video_s": t, "period": period}))
    grid = pd.concat(parts, ignore_index=True).sort_values("video_s", kind="mergesort").reset_index(drop=True)
    return grid.join(label_video_times(grid["video_s"].to_numpy(), ev))


def _ball_d(md: MatchData, ev: pd.DataFrame, grid: pd.DataFrame, ref_team: int) -> np.ndarray:
    """The ball's distance from `ref_team`'s goal line (m) at every grid instant: tracking if any,
    otherwise straight lines between the locations of consecutive events."""
    length = float(config.get("pitch", "length"))
    t = grid["video_s"].to_numpy(dtype=float)
    out = np.full(len(t), np.nan)
    tr = md.tracking
    if tr is not None and len(tr.frames):
        f = tr.frames
        d, _ = tr.team_frame(ref_team, f["ball_X"].to_numpy(), f["ball_Y"].to_numpy(), f["period"].to_numpy())
        ok = np.isfinite(d)
        if ok.any():
            out = np.interp(t, f["video_s"].to_numpy(dtype=float)[ok], d[ok])
    if np.isfinite(out).all():
        return out
    loc = ev.dropna(subset=["video_s", "d"]).sort_values("video_s", kind="mergesort")
    d_ref = np.where(
        loc["team_id"].to_numpy() == ref_team, loc["d"].to_numpy(dtype=float), length - loc["d"].to_numpy()
    )
    from_events = np.interp(t, loc["video_s"].to_numpy(dtype=float), d_ref) if len(loc) else np.full(len(t), np.nan)
    return np.where(np.isfinite(out), out, from_events)


def timeline(md: MatchData) -> pd.DataFrame:
    """One row per grid instant and team: the team's moment of the game (None when the ball is out
    of play or nobody has it) and, for organised attack and defence, the ball's third."""
    ev = annotate_events(md)
    grid = _grid(md, ev)
    teams = [int(t) for t in md.teams]
    views = {team: frame_phase(md, team, grid).to_numpy() for team in teams}
    sit = set_pieces.situations(md)
    win = sit[["start_video_s", "end_video_s"]].to_numpy(dtype=float) if len(sit) else None
    t = grid["video_s"].to_numpy(dtype=float)
    in_sit = set_pieces.in_windows(win, t)
    sit_team = np.zeros(len(t), dtype="int64")
    if in_sit.any():
        idx = np.searchsorted(win[:, 0], t[in_sit], side="right") - 1
        sit_team[in_sit] = sit["team_id"].to_numpy(dtype="int64")[idx]
    own = {str(v) for v in set_pieces.own_phases(md).values()}
    ball_ref = _ball_d(md, ev, grid, teams[0])
    length = float(config.get("pitch", "length"))
    poss_team = grid["poss_team"].to_numpy(dtype="int64")
    third = np.full(len(t), None, dtype=object)
    for team in teams:  # the ball's third in the attacking (possession) team's frame
        mine = poss_team == team
        d = ball_ref if team == teams[0] else length - ball_ref
        third[mine] = moment_of(d[mine])
    rows = []
    for team in teams:
        opp = next(o for o in teams if o != team)
        me, them = views[team], views[opp]
        moment = np.full(len(t), None, dtype=object)
        moment[me == "offensive"] = "organised_attack"
        moment[me == "transition"] = "attacking_transition"
        moment[(me == "out_of_possession") & (them == "offensive")] = "organised_defence"
        moment[(me == "out_of_possession") & (them == "transition")] = "defensive_transition"
        moment[me == "set_piece"] = "attacking_set_piece"
        moment[(me == "out_of_possession") & (them == "set_piece")] = "defending_set_piece"
        for label in own:
            moment[me == label] = f"{label}_for"
            moment[(me == "out_of_possession") & (them == label)] = f"{label}_against"
        # inside a set-piece situation the set piece belongs to the team that took it, whoever has the ball
        moment[in_sit & (sit_team == team) & (me != "dead")] = "attacking_set_piece"
        moment[in_sit & (sit_team == opp) & (me != "dead")] = "defending_set_piece"
        rows.append(
            pd.DataFrame(
                {
                    "team_id": team,
                    "video_s": t,
                    "period": grid["period"].to_numpy(),
                    "moment": moment,
                    "third": np.where(np.isin(moment, WITH_THIRD), third, None),
                    "possession_key": grid["possession_id"].to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _clock(ev: pd.DataFrame) -> Dict[str, float]:
    """Video time minus match clock, per period (constant within a period)."""
    ok = ev.dropna(subset=["video_s", "match_s"])
    return (ok["video_s"] - ok["match_s"]).groupby(ok["period"]).median().to_dict()


def parts(md: MatchData) -> pd.DataFrame:
    """The match cut into the moments of the game, one row per part (see the module doc)."""
    key = "parts"
    if key in md.cache:
        return md.cache[key].copy()
    tl = timeline(md)
    tl = tl[tl["moment"].notna()].reset_index(drop=True)
    dt = 1.0 / float(config.get("parts", "grid_hz"))
    min_third = float(config.get("parts", "min_third_s"))
    bridge = float(config.get("parts", "bridge_gap_s"))
    min_s = float(config.get("parts", "min_seconds"))
    ev = annotate_events(md)
    starts = ev.dropna(subset=["possession_key"]).groupby("possession_key")["poss_start_type"].first()
    offset = _clock(ev)
    rows: List[dict] = []
    for team, g in tl.groupby("team_id", sort=False):
        g = g.sort_values("video_s", kind="mergesort").reset_index(drop=True)
        t = g["video_s"].to_numpy(dtype=float)
        # stretches of one moment inside one possession: smooth the third against flicker at a line
        poss = g["possession_key"].fillna(-1)  # missing values never compare equal: give them one value
        run = ((g["moment"] != g["moment"].shift()) | (poss != poss.shift())).cumsum()
        third = g["third"].to_numpy(dtype=object).copy()
        for _, r in g.groupby(run, sort=False):
            if r["moment"].iloc[0] in WITH_THIRD:
                third[r.index] = smooth_moments(r["third"].to_numpy(dtype=object), r["video_s"].to_numpy(), min_third)
        g["third"] = third
        third_key = pd.Series([x if isinstance(x, str) else "" for x in third], index=g.index)
        new = (
            (g["moment"] != g["moment"].shift())
            | (third_key != third_key.shift())
            | (poss != poss.shift())
            | (np.r_[np.inf, np.diff(t)] > bridge + dt)  # a gap longer than parts.bridge_gap_s
        )
        for _, s in g.groupby(new.cumsum(), sort=True):
            start, end = float(s["video_s"].iloc[0]), float(s["video_s"].iloc[-1]) + dt
            if end - start < min_s:
                continue
            moment, th = str(s["moment"].iloc[0]), s["third"].iloc[0]
            pk = s["possession_key"].iloc[0]
            period = s["period"].iloc[0]
            thirds = ATTACK_THIRDS if moment == "organised_attack" else DEFENCE_THIRDS
            rows.append(
                {
                    "part_id": f"{int(team)}-{moment}-{start:.1f}",
                    "team_id": int(team),
                    "team": md.team_name(int(team)),
                    "moment": moment,
                    "name": NAMES.get(moment, moment.replace("_", " ").capitalize()),
                    "third": th if moment in WITH_THIRD else None,
                    "third_name": thirds.get(th) if moment in WITH_THIRD else None,
                    "possession_key": None if pd.isna(pk) else int(pk),
                    "started_from": None if pd.isna(pk) else starts.get(pk),
                    "period": period,
                    "clock": match_clock_label(start - offset.get(period, np.nan)),
                    "start_video_s": round(start, 3),
                    "end_video_s": round(end, 3),
                    "start_file_s": round(md.file_time(start), 3),
                    "end_file_s": round(md.file_time(end), 3),
                    "seconds": round(end - start, 2),
                }
            )
    out = pd.DataFrame(rows, columns=PART_COLUMNS)
    out = out.sort_values(["start_video_s", "team_id"], kind="mergesort").reset_index(drop=True)
    md.cache[key] = out
    return out.copy()


def summary(p: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Minutes of each moment per team."""
    s = p.groupby(["team", "name"])["seconds"].sum() / 60.0
    return {team: {name: round(float(v), 1) for name, v in g.droplevel(0).items()} for team, g in s.groupby(level=0)}


def instances(p: pd.DataFrame, duration_s: Optional[float] = None, extensions: Optional[Dict[str, list]] = None):
    """The parts as Sportscode instances: one row per team and moment, labelled with the third,
    the period, the match clock and how the possession started; `extensions` (part_id -> [s before,
    s after], from the page's extend buttons) widen the parts the analyst extended."""
    from pap.video.sportscode import Instance

    extensions = extensions or {}
    out = []
    for r in p.itertuples():
        before, after = extensions.get(r.part_id, (0.0, 0.0))
        start, end = max(0.0, float(r.start_file_s) - float(before)), float(r.end_file_s) + float(after)
        if duration_s is not None:
            end = min(end, float(duration_s))
        if end <= start:
            continue
        labels = {"Period": str(r.period), "Clock": str(r.clock)}
        if r.third_name:
            labels["Third"] = str(r.third_name)
        if r.started_from:
            labels["Possession started from"] = str(r.started_from).replace("_", " ")
        out.append(Instance(round(start, 3), round(end, 3), f"{r.team} · {r.name}", labels))
    return out
