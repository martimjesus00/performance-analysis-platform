"""Phases and moments of the game for events and tracking frames.

* phase: offensive (organised attack), transition (defence-to-attack: the first
  `phases.transition_s` seconds of every possession won in open play, i.e. not started by a
  restart), set_piece (inside a set-piece situation of pap.model.set_pieces: the confidential
  definition when installed, otherwise provisional rule A - corners, free kicks of any kind and
  penalties, whole possession); the confidential rules can also give some restarts a phase of their
  own (pap.model.set_pieces.own_phases).
* moment: build_up / progression / finishing, from the third where the ball is.
* channel (3) and lane (5): vertical corridors used to describe routes.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from pap import config
from pap.model import set_pieces
from pap.model.match import MatchData, wyscout_to_team_m

MOMENTS = ("build_up", "progression", "finishing")
# Start types (see _start_type) of a possession won in open play: a recovery (duel, interception,
# loose ball, goalkeeper) rather than a restart. Such a possession begins with a transition.
WON_IN_OPEN_PLAY = ("recovery", "open_play")


# ----------------------------------------------------------------------------- geometry


def moment_of(d) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    b = config.get("moments", "build_up_max_m")
    p = config.get("moments", "progression_max_m")
    out = np.where(d < b, "build_up", np.where(d < p, "progression", "finishing")).astype(object)
    out[np.isnan(d)] = None
    return out


def channel_of(w) -> np.ndarray:
    """Channels: 'left' / 'central' / 'right' (attacking direction)."""
    w = np.asarray(w, dtype=float)
    lo = config.get("channels", "central_min_m")
    hi = config.get("channels", "central_max_m")
    out = np.where(w < lo, "left", np.where(w <= hi, "central", "right")).astype(object)
    out[np.isnan(w)] = None
    return out


LANE_NAMES = ("left_wide", "left_half_space", "centre", "right_half_space", "right_wide")


def lane_of(w) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    cuts = config.get("channels", "lanes_m")
    idx = np.searchsorted(np.asarray(cuts), w, side="right")
    out = np.array(LANE_NAMES, dtype=object)[np.clip(idx, 0, len(LANE_NAMES) - 1)]
    out[np.isnan(w)] = None
    return out


def side_group(channel: Optional[str]) -> Optional[str]:
    if channel is None or (isinstance(channel, float) and np.isnan(channel)):
        return None
    return "inside" if channel == "central" else "outside"


# ----------------------------------------------------------------------------- events


def _start_type(types: Iterable[str], first_type: Optional[str]) -> str:
    types = set(types or [])
    if first_type == "goal_kick":
        return "goal_kick"
    for t in config.get("phases", "set_piece_possession_tags"):
        if t in types:
            return t
    if first_type == "throw_in" or "throw_in" in types:
        return "throw_in"
    if first_type == "free_kick" or "free_kick" in types:
        return "free_kick"
    if types & set(config.get("phases", "transition_start_types")):
        return "recovery"
    if first_type in ("pass",) and "set_piece_attack" in types:
        return "kick_off_or_restart"
    return "open_play"


def _kick_offs(ev: pd.DataFrame, first: pd.DataFrame, clock: str) -> np.ndarray:
    """Possessions that start with a kick-off, which Wyscout does not tag: the first possession of a
    period or the first after a goal, when it starts with a pass from the centre spot
    (`phases.kick_off_spot` +- `phases.kick_off_spot_tolerance`, Wyscout units)."""
    cx, cy = (float(v) for v in config.get("phases", "kick_off_spot"))
    tol = float(config.get("phases", "kick_off_spot_tolerance"))
    start = pd.to_numeric(first[clock], errors="coerce")
    candidates = {starts.idxmin() for _, starts in start.groupby(first["period"]) if starts.notna().any()}
    goal = ev["shot_goal"].eq(True) | ev["secondary"].map(
        lambda s: "own_goal" in s if isinstance(s, (list, tuple, np.ndarray)) else False
    )
    for period, t in zip(ev.loc[goal, "period"], pd.to_numeric(ev.loc[goal, clock], errors="coerce")):
        later = start[(first["period"] == period) & (start > t)]
        if len(later):
            candidates.add(later.idxmin())
    x, y = pd.to_numeric(first["x"], errors="coerce"), pd.to_numeric(first["y"], errors="coerce")
    at_spot = first["type"].eq("pass") & ((x - cx).abs() <= tol) & ((y - cy).abs() <= tol)
    return first.index.isin(list(candidates)) & at_spot.to_numpy(dtype=bool)


PHASE_TABLE_COLUMNS = [
    "team_id",
    "period",
    "start_video_s",
    "end_video_s",
    "start_type",
    "start_d",
    "origin",
    "transition_end_s",
    "static_build_up",
]


def _note(md: MatchData, text: str) -> None:
    if text not in md.notes:
        md.notes.append(text)


# Restarts Wyscout can leave without a possession of their own: a goal kick won straight away by
# the opponent, a penalty that goes straight out of play.
LONE_RESTARTS = ("goal_kick", "penalty")


def _lone_restarts(ev: pd.DataFrame) -> pd.Series:
    """Goal kicks and penalties without a Wyscout possession (see LONE_RESTARTS)."""
    return ev["possession_id"].isna() & ev["type"].isin(LONE_RESTARTS)


def _possession_keys(ev: pd.DataFrame) -> pd.Series:
    """Wyscout possession id, or a negative pseudo key (-event_id) for a lone restart."""
    key = pd.to_numeric(ev["possession_id"], errors="coerce")
    lone = _lone_restarts(ev)
    return key.where(~lone, -pd.to_numeric(ev["event_id"], errors="coerce"))


def possession_phases(md: MatchData) -> pd.DataFrame:
    """One row per possession (index possession_key): who, when (video clock), how it started, phase rule.

    origin: 'set_piece' if it starts from a set piece (`phases.set_piece_types`) or contains a corner,
    free-kick cross, direct free kick or penalty; 'transition' if it was won in open play (start
    type in WON_IN_OPEN_PLAY: Wyscout's transition types or no restart at all, e.g. a duel won or an
    interception): its first `phases.transition_s` seconds are the defence-to-attack transition
    (until transition_end_s); otherwise 'open_play' (a restart: goal kick, throw-in, free kick, kick-off).
    Kick-offs are not tagged by Wyscout: they are found by `_kick_offs` (start type 'kick_off').
    Lone restarts (a goal kick or a penalty with no Wyscout possession) are pseudo-possessions of the
    kicking team that start with that restart (a lone goal kick is a static build-up).
    This table is the only place where the phase rules live; events and frames both read it.
    """
    set_piece_types = set(config.get("phases", "set_piece_types"))
    tags = set(config.get("phases", "set_piece_possession_tags"))
    trans_types = set(config.get("phases", "transition_start_types"))
    transition_s = float(config.get("phases", "transition_s"))
    mode = set_pieces.mode_of(md)
    key = f"possession_phases:{mode}:{transition_s}:{sorted(set_piece_types)}:{sorted(tags)}:{sorted(trans_types)}"
    if key in md.cache:
        return md.cache[key]
    ev = md.events
    keyed = ev.assign(possession_key=_possession_keys(ev)).dropna(subset=["possession_key"])
    # order events inside each possession; video_s and match_s differ by a constant within a period
    clock = "video_s" if keyed["video_s"].notna().all() else "match_s"
    if clock == "match_s":
        _note(
            md,
            f"{int(keyed['video_s'].isna().sum())} events without video time: possession order from the "
            "match clock; transitions of untimed possessions have no phase.",
        )
    keyed = keyed.sort_values([clock, "event_id"], kind="mergesort")
    g = keyed.groupby("possession_key", sort=False)
    first = g.first()
    table = pd.DataFrame(index=first.index)
    lone = first["possession_id"].isna()
    table["team_id"] = first["possession_team_id"].where(~lone, first["team_id"])
    table["period"] = first["period"]
    table["start_video_s"] = g["video_s"].min()
    table["end_video_s"] = g["video_s"].max()
    types = first["possession_types"].map(lambda t: set(t) if isinstance(t, (list, tuple, np.ndarray)) else set())
    table["start_type"] = [_start_type(t, f) for t, f in zip(types, first["type"])]
    table.loc[lone, "start_type"] = first.loc[lone, "type"]
    table.loc[_kick_offs(ev, first, clock), "start_type"] = "kick_off"
    table["start_d"] = wyscout_to_team_m(first["x"].astype(float), first["y"].astype(float))[0]
    is_tr = pd.Series(
        table["start_type"].isin(WON_IN_OPEN_PLAY).to_numpy() | types.map(lambda t: bool(t & trans_types)).to_numpy(),
        index=table.index,
    )
    if mode == "confidential":
        # set pieces come from the situations (time windows); the rules may give restarts a phase of their own
        origin = np.where(is_tr, "transition", "open_play").astype(object)
        for restart, label in set_pieces.own_phases(md).items():
            own = ((table["start_type"] == restart) | types.map(lambda t, r=restart: r in t)).to_numpy(dtype=bool)
            origin = np.where(own, label, origin)
        table["origin"] = origin
    else:
        is_sp = table["start_type"].isin(set_piece_types) | types.map(lambda t: bool(t & tags))
        table["origin"] = np.where(is_sp, "set_piece", np.where(is_tr, "transition", "open_play"))
    table["transition_end_s"] = np.where(
        table["origin"] == "transition", table["start_video_s"] + transition_s, table["start_video_s"]
    )
    table["static_build_up"] = table["start_type"] == "goal_kick"
    table.index = table.index.astype("int64")
    table.index.name = "possession_key"
    md.cache[key] = table[PHASE_TABLE_COLUMNS]
    return md.cache[key]


def _rows(table: pd.DataFrame, keys: np.ndarray) -> np.ndarray:
    """Row position of each possession key in `table` (-1 when missing or NaN)."""
    pos = np.full(keys.shape, -1)
    finite = np.isfinite(keys)
    if len(table) and finite.any():
        pos[finite] = pd.Index(table.index.astype("int64")).get_indexer(keys[finite].astype("int64"))
    return pos


def phase_at(table: pd.DataFrame, possession_key, video_s, windows: Optional[np.ndarray] = None) -> np.ndarray:
    """Phase of possession `possession_key` at `video_s` (vectorised): 'set_piece', 'transition',
    'offensive' or a phase of its own named by the confidential rules (set_pieces.own_phases); None
    when the key is unknown or missing, or for an untimed transition.

    `windows` ([start, end) video times of set-piece situations, see pap.model.set_pieces.windows)
    turns every known instant inside a situation into 'set_piece', whoever has the ball."""
    keys = np.asarray(possession_key, dtype=float)
    t = np.asarray(video_s, dtype=float)
    pos = _rows(table, keys)
    found = pos >= 0
    out = np.full(keys.shape, None, dtype=object)
    if not found.any():
        return out
    take = np.clip(pos, 0, None)
    origin = np.where(found, table["origin"].to_numpy()[take], "")
    t_end = np.where(found, table["transition_end_s"].to_numpy(dtype=float)[take], np.nan)
    transition = origin == "transition"
    timed = np.isfinite(t) & np.isfinite(t_end)
    own = ~np.isin(origin, ["set_piece", "transition", "open_play", ""])
    phase = np.where(
        origin == "set_piece",
        "set_piece",
        np.where(own, origin, np.where(transition & timed & (t < t_end), "transition", "offensive")),
    )
    if windows is not None:
        phase = np.where(set_pieces.in_windows(windows, t), "set_piece", phase)
    ok = found & ~(transition & ~timed)
    out[ok] = phase[ok]
    return out


def possession_team(table: pd.DataFrame, possession_key) -> np.ndarray:
    """Team in possession for each key (0 when the key is unknown)."""
    keys = np.asarray(possession_key, dtype=float)
    pos = _rows(table, keys)
    teams = table["team_id"].to_numpy() if len(table) else np.zeros(0)
    return np.where(pos >= 0, teams[np.clip(pos, 0, None)] if len(table) else 0, 0).astype("int64")


def annotate_events(md: MatchData) -> pd.DataFrame:
    """Add geometry and phase columns to md.events (idempotent) and return it.

    The phase of every event comes from `possession_phases` (same rules as the tracking frames).
    """
    ev = md.events
    if "phase" in ev.columns:
        return ev
    ev["d"], ev["w"] = wyscout_to_team_m(ev["x"], ev["y"])
    ev["end_d"], ev["end_w"] = wyscout_to_team_m(ev["end_x"], ev["end_y"])
    ev["moment"] = moment_of(ev["d"])
    ev["channel"] = channel_of(ev["w"])
    ev["lane"] = lane_of(ev["w"])
    ev["end_moment"] = moment_of(ev["end_d"])
    ev["end_channel"] = channel_of(ev["end_w"])

    table = possession_phases(md)
    ev["possession_key"] = _possession_keys(ev)
    lone = _lone_restarts(ev)
    ev.loc[lone, "possession_team_id"] = ev.loc[lone, "team_id"]
    starts = ev["possession_key"].map(table["start_video_s"])
    ev["poss_start_s"] = starts
    ev["poss_start_type"] = ev["possession_key"].map(table["start_type"])
    ev["t_in_poss"] = ev["video_s"] - starts  # video clock (D-008)
    ev["phase"] = phase_at(table, ev["possession_key"].to_numpy(), ev["video_s"].to_numpy(), set_pieces.windows(md))
    ev["in_possession"] = ev["team_id"] == ev["possession_team_id"]
    ev["static_build_up"] = (ev["poss_start_type"] == "goal_kick") | (ev["type"] == "goal_kick")
    return ev


def offensive_events(md: MatchData, team_id: int, moments: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Events performed by `team_id` while it is in its organised offensive phase."""
    ev = annotate_events(md)
    m = (ev["team_id"] == team_id) & (ev["possession_team_id"] == team_id) & (ev["phase"] == "offensive")
    if moments is not None:
        m &= ev["moment"].isin(list(moments))
    return ev[m]


# ----------------------------------------------------------------------------- tracking frames


def frame_phase(md: MatchData, team_id: int, frames: pd.DataFrame) -> pd.Series:
    """Phase of each frame from the point of view of `team_id`.

    `frames` needs video_s and the labels of `pap.model.possessions.label_video_times`
    (possession_id = possession key or NaN, in_play). Values: 'dead'; 'unassigned' when the ball
    is in play but no possession (or no timed phase) is known, for both teams alike;
    'out_of_possession' when the possession belongs to the opponent; otherwise the possession
    phase ('offensive', 'set_piece', 'transition') from `possession_phases`, as for events.
    """
    annotate_events(md)
    table = possession_phases(md)
    keys = frames["possession_id"].to_numpy(dtype=float)
    phase = phase_at(table, keys, frames["video_s"].to_numpy(), set_pieces.windows(md))
    known = pd.notna(phase)
    team = possession_team(table, keys)
    in_play = frames["in_play"].to_numpy().astype(bool)
    out = np.where(
        ~in_play,
        "dead",
        np.where(~known, "unassigned", np.where(team != team_id, "out_of_possession", phase)),
    )
    return pd.Series(out, index=frames.index)
