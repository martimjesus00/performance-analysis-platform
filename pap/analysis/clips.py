"""Clips of the game by phase and moment, each with a suggested system (input of the review tool).

Phase 'offensive' (implemented): the team's organised offensive phase, cut into one clip per moment
(build-up, progression, finishing) inside each possession. A clip is a run of frames of one moment in
one possession; it continues over gaps up to `clips.bridge_gap_s` (frames whose moment is unknown
because the ball is not tracked, or frames skipped by the formation detection) and is dropped when
shorter than `clips.min_seconds`. Its suggested system is the formation in use (D-012) on most of its
frames, with that share, the next alternatives and the share of estimated positions, so that the
analyst can judge how firm the suggestion is.

Other phases (defensive, transition) plug into PHASES with the same columns.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd

from pap import config
from pap.analysis import formations as F
from pap.model.match import MatchData, match_clock_label

CLIP_COLUMNS = [
    "clip_id",
    "match_id",
    "team_id",
    "team",
    "phase",
    "moment",
    "possession_id",
    "period",
    "clock",
    "start_video_s",
    "end_video_s",
    "start_file_s",
    "end_file_s",
    "seconds",
    "frames",
    "n_players",
    "suggested",
    "suggested_share",
    "alternatives",
    "estimated_share",
]
ALTERNATIVES = 2  # systems listed after the suggestion, by share of the clip's frames


def clip_id(match_id: int, team_id: int, phase: str, possession_id, moment: str, start_video_s: float) -> str:
    """Stable identifier of a clip (labels refer to it)."""
    if isinstance(possession_id, (float, np.floating)) and float(possession_id).is_integer():
        possession_id = int(possession_id)
    return f"{match_id}-{team_id}-{phase}-{possession_id}-{moment}-{start_video_s:.1f}"


def runs(frames: pd.DataFrame, bridge_gap_s: float) -> pd.Series:
    """Run number of each frame (sorted by time): a new run starts when the possession or the moment
    changes, or after a gap longer than `bridge_gap_s`."""
    t = frames["video_s"].to_numpy(float)
    new = (
        (frames["possession_id"] != frames["possession_id"].shift())
        | (frames["moment"] != frames["moment"].shift())
        | (np.r_[np.inf, np.diff(t)] > bridge_gap_s)
    )
    return new.cumsum()


def suggest(formations: pd.Series):
    """(suggested system, its share of the frames, [(alternative, share), ...])."""
    shares = formations.value_counts(normalize=True, sort=True)
    alts = [(str(k), round(float(v), 3)) for k, v in shares.iloc[1 : 1 + ALTERNATIVES].items()]
    return str(shares.index[0]), round(float(shares.iloc[0]), 3), alts


def offensive_clips(md: MatchData, team_id: int) -> pd.DataFrame:
    """One clip per moment inside each possession of the team's organised offensive phase."""
    fr = F.formation_frames(md, team_id)
    fr = fr[fr["moment"].isin(F.MOMENTS)].sort_values("video_s")
    if fr.empty:
        return pd.DataFrame(columns=CLIP_COLUMNS)
    min_s = config.get("clips", "min_seconds")
    dt = float(np.median(np.diff(fr["video_s"]))) if len(fr) > 1 else 0.0
    clock = md.tracking.frames.set_index("frame")["clock_s"]
    rows = []
    for _, g in fr.groupby(runs(fr, config.get("clips", "bridge_gap_s")), sort=True):
        start, end = float(g["video_s"].iloc[0]), float(g["video_s"].iloc[-1]) + dt
        if end - start < min_s:
            continue
        system, share, alts = suggest(g["formation"])
        poss, moment = g["possession_id"].iloc[0], str(g["moment"].iloc[0])
        rows.append(
            {
                "clip_id": clip_id(md.match_id, team_id, "offensive", poss, moment, start),
                "match_id": md.match_id,
                "team_id": team_id,
                "team": md.team_name(team_id),
                "phase": "offensive",
                "moment": moment,
                "possession_id": poss,
                "period": g["period"].iloc[0],
                "clock": match_clock_label(clock.get(int(g["frame"].iloc[0]), np.nan)),
                "start_video_s": round(start, 3),
                "end_video_s": round(end, 3),
                "start_file_s": round(start - md.video_offset_s, 3),
                "end_file_s": round(end - md.video_offset_s, 3),
                "seconds": round(end - start, 2),
                "frames": len(g),
                "n_players": int(g["n_players"].mode().iloc[0]),
                "suggested": system,
                "suggested_share": share,
                "alternatives": alts,
                "estimated_share": round(float(g["n_estimated"].sum() / g["n_players"].sum()), 3),
            }
        )
    return pd.DataFrame(rows, columns=CLIP_COLUMNS)


PHASES: Dict[str, Callable[[MatchData, int], pd.DataFrame]] = {"offensive": offensive_clips}


def match_clips(md: MatchData, phases=("offensive",)) -> pd.DataFrame:
    """Clips of both teams for the given phases, in video order."""
    parts = [PHASES[p](md, int(t)) for p in phases for t in md.teams]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=CLIP_COLUMNS)
    return pd.concat(parts, ignore_index=True).sort_values(["start_video_s", "team_id"]).reset_index(drop=True)
