"""Clips of the game by phase and moment, each with a suggested system (input of the review tool).

Phase 'offensive' (implemented): the team's organised offensive phase, cut into clips by moment
inside each possession. The moment of a frame is the third where the ball is (own third build-up,
middle third progression, last third finishing; pap.model.phases.moment_of). It is first smoothed
inside the possession, only against flicker at a line: a stretch shorter than `clips.min_moment_s`
(the ball touching a line and coming back) joins the longer neighbouring stretch, so that a clip keeps
to its third. A clip is then a run of frames of one
moment in one possession; it continues over gaps up to `clips.bridge_gap_s` (frames whose moment is
unknown because the ball is not tracked, or frames skipped by the formation detection) and is
dropped when shorter than `clips.min_seconds`. A possession gives at most `clips.max_per_moment`
clips of each moment (the longest). Its suggested system is the formation in use (D-012) on most of its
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


def smooth_moments(moments: np.ndarray, times: np.ndarray, min_s: float) -> np.ndarray:
    """Moments of one possession's frames (in time order) after absorbing every stretch shorter than
    `min_s` into the longer of its neighbouring stretches, shortest first."""
    m = np.asarray(moments, dtype=object).copy()
    t = np.asarray(times, float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    while True:
        starts = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
        if len(starts) <= 1:
            return m
        ends = np.r_[starts[1:], len(m)] - 1
        dur = t[ends] - t[starts] + dt
        i = int(np.argmin(dur))
        if dur[i] >= min_s:
            return m
        if i == 0:
            j = 1
        elif i == len(starts) - 1:
            j = i - 1
        else:
            j = i - 1 if dur[i - 1] >= dur[i + 1] else i + 1
        m[starts[i] : ends[i] + 1] = m[starts[j]]


def suggest(formations: pd.Series):
    """(suggested system, its share of the frames, [(alternative, share), ...])."""
    shares = formations.value_counts(normalize=True, sort=True)
    alts = [(str(k), round(float(v), 3)) for k, v in shares.iloc[1 : 1 + ALTERNATIVES].items()]
    return str(shares.index[0]), round(float(shares.iloc[0]), 3), alts


def offensive_clips(md: MatchData, team_id: int) -> pd.DataFrame:
    """One clip per moment inside each possession of the team's organised offensive phase."""
    fr = F.formation_frames(md, team_id)
    fr = fr[fr["moment"].isin(F.MOMENTS)].sort_values("video_s").reset_index(drop=True)
    if fr.empty:
        return pd.DataFrame(columns=CLIP_COLUMNS)
    min_moment = config.get("clips", "min_moment_s")
    for _, g in fr.groupby("possession_id", sort=False):
        fr.loc[g.index, "moment"] = smooth_moments(g["moment"].to_numpy(), g["video_s"].to_numpy(), min_moment)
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
                "start_file_s": round(md.file_time(start), 3),
                "end_file_s": round(md.file_time(end), 3),
                "seconds": round(end - start, 2),
                "frames": len(g),
                "n_players": int(g["n_players"].mode().iloc[0]),
                "suggested": system,
                "suggested_share": share,
                "alternatives": alts,
                "estimated_share": round(float(g["n_estimated"].sum() / g["n_players"].sum()), 3),
            }
        )
    out = pd.DataFrame(rows, columns=CLIP_COLUMNS)
    if out.empty:
        return out
    # at most max_per_moment clips of each moment in a possession: the longest, kept in time order
    rank = out.groupby(["possession_id", "moment"])["seconds"].rank(method="first", ascending=False)
    out = out[rank <= config.get("clips", "max_per_moment")]
    return out.sort_values("start_video_s").reset_index(drop=True)


def review_sample(clips: pd.DataFrame, n: int, seed: int, keep=()) -> pd.DataFrame:
    """A random sample of `n` clips to review, in a random order fixed by `seed`.

    Teams and moments get equal shares where they have enough clips (the rest goes to the others).
    Clips where more than `clips.review_max_estimated_share` of the positions are estimates are left
    out: most players are off camera, so the system cannot be judged from the video either. Clips
    in `keep` (already labelled) are always in the sample."""
    rng = np.random.default_rng(seed)
    keep = set(keep)
    kept = clips[clips["clip_id"].isin(keep)]
    pool = clips[
        ~clips["clip_id"].isin(keep) & (clips["estimated_share"] <= config.get("clips", "review_max_estimated_share"))
    ]
    queues = [list(rng.permutation(g.index.to_numpy())) for _, g in pool.groupby(["team_id", "moment"], sort=True)]
    picked = []
    while len(picked) < max(0, int(n) - len(kept)) and any(queues):
        for q in queues:  # one from each team and moment in turn: equal shares while they last
            if q and len(picked) < int(n) - len(kept):
                picked.append(q.pop(0))
    sample = pd.concat([kept, clips.loc[picked]])
    return sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)


PHASES: Dict[str, Callable[[MatchData, int], pd.DataFrame]] = {"offensive": offensive_clips}


def match_clips(md: MatchData, phases=("offensive",)) -> pd.DataFrame:
    """Clips of both teams for the given phases, in video order."""
    parts = [PHASES[p](md, int(t)) for p in phases for t in md.teams]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=CLIP_COLUMNS)
    return pd.concat(parts, ignore_index=True).sort_values(["start_video_s", "team_id"]).reset_index(drop=True)
