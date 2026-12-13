"""Who is on the pitch at every instant of the video clock: lineups, substitutions, dismissals.

Tracking presence is not evidence of being on the pitch: the provider builds its player lists
from the same lineup segments as Wyscout, and those segments do not drop a dismissed player
(reference match 5828004: E. Fernandez stays in the tracking for 99.8 % of the frames after his
red card, some even labelled visible). Availability is therefore derived from:

1. Lineup segments (Wyscout `formations.json`, `startSec`/`endSec` on the video clock): the
   players listed in a segment are on the pitch from its start until the next segment starts.
   Consecutive segments are merged into one stint per player. The first segment is extended
   back to the start of the video and the last one to the end (`end_s = inf`).
2. Dismissals (red card or second yellow, from the events): the stint ends at the card's
   `video_s`; later segments that still list the player are ignored.
3. Without lineup segments for a team: its starters plus substitution minutes from the lineups.
   A minute is placed in its period (0-44 first half, 45-89 second half, 90-104 and 105-119
   extra time when played) and measured from that period's first event, so half-time
   substitutions start the second half. Wyscout lists extra-time substitutions as minute 90,
   so they are placed at the start of extra time: approximate, flagged in md.notes and by
   `source(md)` ('lineups_approximate', or 'mixed' when only one team has segments).

Intervals are half-open: a player is on the pitch for start_s <= t < end_s.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from pap.model.match import MatchData

STINT_COLUMNS = ["team_id", "player_id", "start_s", "end_s", "start_reason", "end_reason"]
DISMISSAL_TAGS = frozenset({"red_card", "second_yellow_card"})
_CACHE_KEY = "availability"


def dismissals(md: MatchData) -> pd.DataFrame:
    """First dismissal of each player: team_id, player_id, video_s, period."""
    ev = md.events
    if ev.empty:
        return pd.DataFrame(columns=["team_id", "player_id", "video_s", "period"])
    tagged = ev["secondary"].apply(lambda s: isinstance(s, (list, tuple, np.ndarray)) and bool(DISMISSAL_TAGS & set(s)))
    flagged = ev["red_card"].eq(True) if "red_card" in ev else pd.Series(False, index=ev.index)
    cards = ev[(tagged | flagged) & ev["player_id"].notna()]
    for r in cards[cards["video_s"].isna()].itertuples():
        _note(
            md,
            f"Red card without a video time (team {r.team_id}, player {int(r.player_id)}): "
            "availability cannot end his stint.",
        )
    d = cards[cards["video_s"].notna()]
    d = d.sort_values("video_s", kind="mergesort").drop_duplicates(["team_id", "player_id"], keep="first")
    return pd.DataFrame(
        {
            "team_id": d["team_id"].astype(int).to_numpy(),
            "player_id": d["player_id"].astype(int).to_numpy(),
            "video_s": d["video_s"].astype(float).to_numpy(),
            "period": d["period"].to_numpy(),
        }
    )


def _note(md: MatchData, text: str) -> None:
    if text not in md.notes:
        md.notes.append(text)


def _segment_stints(md: MatchData, formations: pd.DataFrame) -> pd.DataFrame:
    bad = formations["start_video_s"].isna()
    if bad.any():
        _note(md, f"{int(bad.sum())} lineup segment(s) without a start time ignored (availability).")
        formations = formations[~bad]
    rows = []
    for team_id, g in formations.groupby("team_id"):
        g = g.sort_values("start_video_s", kind="mergesort").reset_index(drop=True)
        open_stints: Dict[int, tuple] = {}
        previous: set = set()
        for i, seg in g.iterrows():
            current = {int(p["playerId"]) for p in (seg["players"] or [])}
            start = 0.0 if i == 0 else float(seg["start_video_s"])
            for pid in sorted(current - previous):
                open_stints[pid] = (start, "starter" if i == 0 else "sub_in")
            for pid in sorted(previous - current):
                s, reason = open_stints.pop(pid)
                rows.append((int(team_id), pid, s, start, reason, "sub_out"))
            previous = current
        for pid in sorted(previous):
            s, reason = open_stints.pop(pid)
            rows.append((int(team_id), pid, s, np.inf, reason, "end"))
    return pd.DataFrame(rows, columns=STINT_COLUMNS)


PERIOD_FIRST_MINUTE = {"1H": 0, "2H": 45, "1E": 90, "2E": 105}


def _minute_to_video_s(events: pd.DataFrame, minute: float) -> float:
    """Approximate video time of a lineup minute: its period's first event + elapsed minutes."""
    ev = events.dropna(subset=["video_s"])
    if ev.empty or "period" not in ev:
        return np.inf
    bounds = ev.groupby("period")["video_s"].agg(["min", "max"])
    has = set(bounds.index)
    first = PERIOD_FIRST_MINUTE
    if minute < first["2H"]:
        period = "1H"
    elif minute < first["1E"]:
        period = "2H"
    elif minute < first["2E"]:
        period = "1E" if "1E" in has else "2H"
    else:
        period = "2E" if "2E" in has else ("1E" if "1E" in has else "2H")
    if period not in has:
        return np.inf
    start, end = bounds.loc[period, "min"], bounds.loc[period, "max"]
    return float(min(start + (minute - PERIOD_FIRST_MINUTE[period]) * 60.0, end))


def _lineup_stints(md: MatchData, team_ids) -> pd.DataFrame:
    pl = md.players[md.players["team_id"].isin(list(team_ids))] if len(md.players) else md.players
    rows = []
    for r in pl.itertuples():
        team_id, pid = int(r.team_id), int(r.player_id)
        minute_in = getattr(r, "minute_in", np.nan)
        minute_out = getattr(r, "minute_out", np.nan)
        if bool(getattr(r, "starter", False)):
            start, start_reason = 0.0, "starter"
        elif pd.notna(minute_in):
            start, start_reason = _minute_to_video_s(md.events, float(minute_in)), "sub_in"
        else:
            continue
        if pd.notna(minute_out):
            end, end_reason = _minute_to_video_s(md.events, float(minute_out)), "sub_out"
        else:
            end, end_reason = np.inf, "end"
        if end > start:
            rows.append((team_id, pid, start, end, start_reason, end_reason))
    return pd.DataFrame(rows, columns=STINT_COLUMNS)


def _apply_dismissals(st: pd.DataFrame, cards: pd.DataFrame) -> pd.DataFrame:
    st = st.copy()
    for c in cards.itertuples():
        same = (st["team_id"] == c.team_id) & (st["player_id"] == c.player_id)
        active = same & (st["start_s"] <= c.video_s) & (c.video_s < st["end_s"])
        st.loc[active, "end_s"] = c.video_s
        st.loc[active, "end_reason"] = "red_card"
        st = st[~(same & (st["start_s"] > c.video_s))]  # segments that still list a dismissed player
    return st.sort_values(["team_id", "start_s", "player_id"], kind="mergesort").reset_index(drop=True)


def _compute(md: MatchData) -> dict:
    fm = md.formations
    usable = fm is not None and not fm.empty and "players" in fm
    with_segments = set(fm["team_id"].astype(int)) if usable else set()
    teams = {int(t) for t in md.teams}
    fallback = sorted(teams - with_segments)
    parts = []
    if with_segments:
        parts.append(_segment_stints(md, fm[fm["team_id"].astype(int).isin(with_segments)]))
    if fallback:
        parts.append(_lineup_stints(md, fallback))
        _note(md, f"Availability approximate for team(s) {fallback}: no lineup segments, substitution minutes used.")
    base = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=STINT_COLUMNS)
    cards = dismissals(md)
    src = "formations" if not fallback else ("lineups_approximate" if not with_segments else "mixed")
    return {"source": src, "stints": _apply_dismissals(base, cards), "dismissals": cards}


def _state(md: MatchData) -> dict:
    if _CACHE_KEY not in md.cache:
        md.cache[_CACHE_KEY] = _compute(md)
    return md.cache[_CACHE_KEY]


def stints(md: MatchData) -> pd.DataFrame:
    """One row per continuous spell on the pitch (video clock, half-open intervals)."""
    return _state(md)["stints"]


def source(md: MatchData) -> str:
    """'formations' (lineup segments for every team), 'lineups_approximate' (none) or 'mixed'."""
    return _state(md)["source"]


def on_pitch_mask(md: MatchData, team_id, player_id, video_s) -> np.ndarray:
    """Vectorised: is player `player_id` of `team_id` on the pitch at `video_s`? (unknown player -> False)."""
    team = np.broadcast_to(np.asarray(team_id, dtype=float), np.shape(video_s))
    player = np.asarray(player_id, dtype=float)
    t = np.asarray(video_s, dtype=float)
    mask = np.zeros(t.shape, dtype=bool)
    for st in stints(md).itertuples():
        mask |= (player == st.player_id) & (team == st.team_id) & (t >= st.start_s) & (t < st.end_s)
    return mask


def players_on_pitch(md: MatchData, team_id: int, video_s: float) -> List[int]:
    st = stints(md)
    m = (st["team_id"] == int(team_id)) & (st["start_s"] <= video_s) & (video_s < st["end_s"])
    return sorted(st.loc[m, "player_id"].astype(int).tolist())


def count_on_pitch(md: MatchData, team_id: int, video_s) -> np.ndarray:
    """Number of players of `team_id` on the pitch at each time in `video_s`."""
    st = stints(md)
    st = st[st["team_id"] == int(team_id)]
    t = np.asarray(video_s, dtype=float)[:, None]
    return ((st["start_s"].to_numpy()[None, :] <= t) & (t < st["end_s"].to_numpy()[None, :])).sum(axis=1)


def audit(md: MatchData) -> dict:
    """Compact summary for `pap.cli audit`: source, dismissals, counts, tracking rows of players off the pitch."""
    state = _state(md)
    st = state["stints"]
    end_t = float(md.events["video_s"].max()) if not md.events.empty else 0.0
    out = {
        "source": state["source"],
        "dismissals": [
            {
                "team_id": int(r.team_id),
                "player_id": int(r.player_id),
                "video_s": round(float(r.video_s), 3),
                "period": r.period,
                "was_on_pitch": bool(((st.player_id == r.player_id) & (st.end_reason == "red_card")).any()),
            }
            for r in state["dismissals"].itertuples()
        ],
        "on_pitch_at_end": {str(int(t)): int(count_on_pitch(md, int(t), np.array([end_t]))[0]) for t in md.teams},
        "max_on_pitch": {
            str(int(t)): int(count_on_pitch(md, int(t), st.loc[st.team_id == int(t), "start_s"]).max())
            if (st.team_id == int(t)).any()
            else 0
            for t in md.teams
        },
    }
    if md.tracking is not None:
        pl = md.tracking.players
        t = pl["frame"].map(md.tracking.frames.set_index("frame")["video_s"]).to_numpy()
        mask = on_pitch_mask(md, pl["team_id"].to_numpy(), pl["player_id"].to_numpy(), t)
        known = pl["player_id"].notna().to_numpy()
        team = pl["team_id"].to_numpy()
        # rows of identified players who are not on the pitch (e.g. a dismissed player kept by the provider)
        out["tracking_rows_off_pitch"] = {str(int(k)): int((~mask & known & (team == k)).sum()) for k in md.teams}
        # placeholder rows without a jersey (no position either)
        out["tracking_rows_unidentified"] = {str(int(k)): int((~known & (team == k)).sum()) for k in md.teams}
    return out
