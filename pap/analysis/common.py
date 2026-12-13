"""Shared helpers: tracking positions in the team frame, phases of play, sectors."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from pap import config
from pap.model import availability
from pap.model.match import MatchData
from pap.model.phases import possession_phases
from pap.model.possessions import label_video_times, possessions_table


def possessions(md: MatchData) -> pd.DataFrame:
    key = "possessions"
    if key not in md.cache:
        md.cache[key] = possessions_table(md.events)
    return md.cache[key]


def goalkeepers(md: MatchData) -> set:
    gk = md.players[md.players["wy_position"].astype(str).str.lower() == "gk"]["player_id"].dropna().astype(int)
    return set(gk.tolist())


def _view_step(fps: float, hz: float) -> int:
    """Whole number of kept tracking frames between two frames of the view (at least 1)."""
    return max(1, int(round(fps / hz)))


def view_hz(md: MatchData, hz: Optional[float] = None) -> float:
    """Actual sampling rate (frames per second) of `frames_view(md, hz)`.

    The view keeps one kept tracking frame in every whole-number step, so its rate is the kept rate
    `md.tracking.fps` divided by that step; it equals the requested `hz` (default
    `tracking.analysis_hz`) only when `fps / hz` is a whole number. Each view frame stands for
    1 / view_hz seconds of play.
    """
    if md.tracking is None:
        raise ValueError("This analysis needs tracking data.")
    hz = hz or config.get("tracking", "analysis_hz")
    return float(md.tracking.fps) / _view_step(md.tracking.fps, hz)


def frames_view(md: MatchData, hz: Optional[float] = None) -> pd.DataFrame:
    """Sub-sampled frames with possession labels and ball in raw coordinates (rate: `view_hz`)."""
    if md.tracking is None:
        raise ValueError("This analysis needs tracking data.")
    hz = hz or config.get("tracking", "analysis_hz")
    cache_key = f"frames_view:{hz}"
    if cache_key in md.cache:
        return md.cache[cache_key]
    tr = md.tracking
    step = _view_step(tr.fps, hz)
    fr = tr.frames.iloc[::step].reset_index(drop=True)
    labels = label_video_times(fr["video_s"].to_numpy(), md.events, possessions(md))
    starts = possession_phases(md)["start_video_s"].to_dict()  # one table for events and frames (D-008)
    labels["t_in_poss"] = fr["video_s"].to_numpy() - labels["possession_id"].map(starts).to_numpy(dtype=float)
    fr = pd.concat([fr, labels], axis=1)
    md.cache[cache_key] = fr
    return fr


def team_positions(md: MatchData, team_id: int, hz: Optional[float] = None, outfield_only: bool = True) -> pd.DataFrame:
    """Long table of one team's players on the pitch at `hz`, in its own team frame (d, w in metres).

    Only players on the pitch at each frame are kept (`pap.model.availability`): substituted and
    dismissed players are removed even when the tracking still lists them.
    """
    cache_key = f"team_positions:{team_id}:{hz}:{outfield_only}"
    if cache_key in md.cache:
        return md.cache[cache_key]
    fr = frames_view(md, hz)
    tr = md.tracking
    p = tr.players[tr.players["team_id"] == team_id]
    p = p[p["frame"].isin(fr["frame"])]
    if outfield_only:
        p = p[~p["player_id"].isin(goalkeepers(md))]
    p = p.merge(
        fr[
            [
                "frame",
                "video_s",
                "period",
                "period_s",
                "clock_s",
                "poss_team",
                "possession_id",
                "in_play",
                "t_in_poss",
                "ball_X",
                "ball_Y",
            ]
        ],
        on="frame",
        how="inner",
    )
    p = p[availability.on_pitch_mask(md, team_id, p["player_id"].to_numpy(), p["video_s"].to_numpy())]
    d, w = tr.team_frame(team_id, p["X"].to_numpy(), p["Y"].to_numpy(), p["period"].to_numpy())
    p = p.assign(d=d.astype("float32"), w=w.astype("float32"))
    bd, bw = tr.team_frame(team_id, p["ball_X"].to_numpy(), p["ball_Y"].to_numpy(), p["period"].to_numpy())
    p = p.assign(ball_d=bd.astype("float32"), ball_w=bw.astype("float32"))
    opp = md.opponent_of(team_id)
    p["phase"] = np.select([p["poss_team"] == team_id, p["poss_team"] == opp], ["in", "out"], default="dead")
    md.cache[cache_key] = p
    return p
