"""Possessions from event data and their projection onto the tracking/video timeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pap import config


def possessions_table(events: pd.DataFrame) -> pd.DataFrame:
    ev = events.dropna(subset=["possession_id"]).copy()
    if ev.empty:
        return pd.DataFrame()
    ev["possession_id"] = ev["possession_id"].astype("int64")
    g = ev.groupby("possession_id", sort=False)
    out = g.agg(
        team_id=("possession_team_id", "first"),
        period=("period", "first"),
        start_video_s=("video_s", "min"),
        end_video_s=("video_s", "max"),
        start_match_s=("match_s", "min"),
        end_match_s=("match_s", "max"),
        types=("possession_types", "first"),
        start_x=("possession_start_x", "first"),
        start_y=("possession_start_y", "first"),
        end_x=("possession_end_x", "first"),
        end_y=("possession_end_y", "first"),
        n_events=("event_id", "count"),
        xg=("possession_xg", "max"),
        with_shot=("possession_with_shot", "max"),
        flank=("possession_flank", "first"),
        first_type=("type", "first"),
    ).reset_index()
    out["team_id"] = out["team_id"].astype("Int64")
    out["goal"] = (
        out["possession_id"].map(ev[ev["shot_goal"] == True].groupby("possession_id").size()).fillna(0).astype(int) > 0
    )  # noqa: E712
    passes = ev[(ev["type"] == "pass") & (ev["team_id"] == ev["possession_team_id"])]
    out["n_passes"] = out["possession_id"].map(passes.groupby("possession_id").size()).fillna(0).astype(int)
    out["duration_s"] = (out["end_video_s"] - out["start_video_s"]).clip(lower=0)
    out["with_shot"] = out["with_shot"].fillna(False).astype(bool)
    return out.sort_values("start_video_s").reset_index(drop=True)


def event_intervals(events: pd.DataFrame) -> pd.DataFrame:
    """One interval per event on the video clock: who has the ball and whether it is in play."""
    ev = events.dropna(subset=["video_s"]).sort_values("video_s").reset_index(drop=True)
    start = ev["video_s"].to_numpy(dtype=float)
    nxt = np.append(start[1:], start[-1] + config.get("possessions", "last_event_hold_s"))
    end = np.minimum(nxt, start + config.get("possessions", "max_event_gap_s"))
    in_play = ~ev["type"].isin(config.get("possessions", "dead_ball_after")).to_numpy()
    team = ev["possession_team_id"].fillna(ev["team_id"]).fillna(0).astype("int64").to_numpy()
    key = ev["possession_key"] if "possession_key" in ev else ev["possession_id"]  # see phases.possession_phases
    poss = pd.to_numeric(key, errors="coerce").to_numpy(dtype=float)  # NaN = no possession
    return pd.DataFrame(
        {
            "start": start,
            "end": end,
            "in_play": in_play,
            "team_id": team,
            "possession_id": poss,
            "period": ev["period"].to_numpy(),
        }
    )


def label_video_times(
    video_s: np.ndarray, events: pd.DataFrame, possessions: pd.DataFrame | None = None
) -> pd.DataFrame:
    """For each video time: possession team, possession key (NaN when none), in-play flag and time
    since the possession started."""
    iv = event_intervals(events)
    video_s = np.asarray(video_s, dtype=float)
    idx = np.searchsorted(iv["start"].to_numpy(), video_s, side="right") - 1
    valid = idx >= 0
    idx_c = np.clip(idx, 0, len(iv) - 1)
    inside = valid & (video_s < iv["end"].to_numpy()[idx_c])
    in_play = inside & iv["in_play"].to_numpy()[idx_c]
    team = np.where(in_play, iv["team_id"].to_numpy()[idx_c], 0)
    poss = np.where(in_play, iv["possession_id"].to_numpy(dtype=float)[idx_c], np.nan)
    if possessions is None:
        possessions = possessions_table(events)
    start_map = dict(zip(possessions["possession_id"], possessions["start_video_s"])) if not possessions.empty else {}
    p_start = np.array([start_map.get(p, np.nan) for p in poss], dtype=float)
    t_in = video_s - p_start
    return pd.DataFrame({"poss_team": team, "possession_id": poss, "in_play": in_play, "t_in_poss": t_in})
