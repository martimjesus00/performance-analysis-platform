"""Load Hudl/Wyscout broadcast tracking ("fulltracking") into the common model.

The parquet holds one row per video frame (25 fps) with lists of home/away players, balls
and referees. `videoTimeMs` is on the same clock as the Wyscout `videoTimestamp` of the
events, so events, tracking and the match video share one timeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pap import config
from pap.model.match import MatchData, TrackingData

PERIOD_MAP = {1: "1H", 2: "2H", 3: "1E", 4: "2E", 5: "P"}


def _flatten_players(tbl: pa.Table, column: str) -> pd.DataFrame:
    col = tbl.column(column).combine_chunks()
    parent = pc.list_parent_indices(col).to_numpy(zero_copy_only=False)
    flat = col.flatten()

    def field(name, dtype):
        arr = flat.field(name)
        if dtype is str:
            return np.array(arr.to_pylist(), dtype=object)
        return arr.to_numpy(zero_copy_only=False).astype(dtype)

    jersey = field("jerseyNum", str)
    jersey_num = pd.to_numeric(pd.Series(jersey), errors="coerce").to_numpy()
    vis = np.array(flat.field("visibility").to_pylist(), dtype=object)
    return pd.DataFrame(
        {
            "row": parent.astype(np.int64),
            "jersey": jersey_num.astype("float32"),
            "X": field("x", np.float32),
            "Y": field("y", np.float32),
            "speed": field("speed", np.float32),
            "visible": vis == "VISIBLE",
        }
    )


def _on_pitch_rows(md: Optional[MatchData], frames: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Rows of players on the pitch (pap.model.availability); all rows when availability is unknown."""
    if md is None or md.events is None or md.events.empty:
        return players
    from pap.model import availability

    t = players["frame"].map(frames.set_index("frame")["video_s"]).to_numpy()
    mask = availability.on_pitch_mask(md, players["team_id"].to_numpy(), players["player_id"].to_numpy(), t)
    return players[mask] if mask.mean() >= config.get("tracking", "min_on_pitch_share") else players


def infer_l2r(frames: pd.DataFrame, players: pd.DataFrame, team_ids) -> Dict[str, int]:
    """Which team attacks left->right in each period, from where the teams stand at kick-off."""
    out = {}
    merged = players.merge(frames[["frame", "period", "period_s"]], on="frame", how="left")
    for period, g in merged.groupby("period"):
        early = g[g["period_s"] < config.get("tracking", "direction_window_s")]
        if early.empty:
            early = g
        mean_x = early.groupby("team_id")["X"].mean()
        if len(mean_x) < 2:
            continue
        # The team standing on the left half defends the left goal -> attacks left to right
        out[period] = int(mean_x.idxmin())
    return out


FPS_SAMPLE_FRAMES = 2000  # leading frames used to measure the provider rate
MS_PER_S = 1000.0


def measured_fps(video_ms: np.ndarray) -> float:
    """Frame rate from the median spacing of the timestamps (before sub-sampling)."""
    dt = np.diff(np.asarray(video_ms, dtype=float)[:FPS_SAMPLE_FRAMES]) / MS_PER_S
    dt = dt[np.isfinite(dt) & (dt > 0)]
    return float(round(1.0 / np.median(dt), 3)) if len(dt) else float("nan")


def load_tracking_parquet(
    path, md: Optional[MatchData] = None, step: int = 1, fps: Optional[float] = None
) -> TrackingData:
    """Load the fulltracking parquet. `step` keeps one frame in every `step`.

    `fps` is the provider frame rate (from the match manifest); when None it is measured from the
    timestamps before sub-sampling. A value that disagrees with the timestamps by more than
    `tracking.fps_tolerance` is an error (frame-based windows would be wrong).
    """
    path = Path(path)
    cols = [
        "videoTimeMs",
        "frameNum",
        "period",
        "periodElapsedTime",
        "periodGameClockTime",
        "homePlayers",
        "awayPlayers",
        "balls",
    ]
    tbl = pq.read_table(path, columns=cols)
    tbl = tbl.filter(pc.is_valid(tbl.column("frameNum")))
    measured = measured_fps(tbl.column("videoTimeMs").to_numpy(zero_copy_only=False))  # provider rate
    if fps is None:
        if not np.isfinite(measured):
            raise ValueError(f"{path}: cannot measure the frame rate (fewer than two timed frames)")
        fps = measured
    elif not np.isfinite(measured) or abs(float(fps) - measured) > config.get("tracking", "fps_tolerance"):
        raise ValueError(f"{path}: manifest fps {fps} but the timestamps give {measured:.3f} frames per second")
    if step > 1:
        idx = np.arange(0, tbl.num_rows, step)
        tbl = tbl.take(pa.array(idx))

    frame = tbl.column("frameNum").to_numpy(zero_copy_only=False).astype(np.int64)
    video_ms = tbl.column("videoTimeMs").to_numpy(zero_copy_only=False)
    period_raw = tbl.column("period").to_numpy(zero_copy_only=False).astype(int)
    frames = pd.DataFrame(
        {
            "frame": frame,
            "video_s": video_ms / MS_PER_S,
            "period": [PERIOD_MAP.get(p, str(p)) for p in period_raw],
            "period_s": tbl.column("periodElapsedTime").to_numpy(zero_copy_only=False),
            "clock_s": tbl.column("periodGameClockTime").to_numpy(zero_copy_only=False),
        }
    )

    # Ball: first ball entry of each frame
    balls = tbl.column("balls").combine_chunks()
    lens = pc.list_value_length(balls).to_numpy(zero_copy_only=False)
    lens = np.nan_to_num(lens.astype(float), nan=0).astype(int)
    bflat = balls.flatten()
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    has_ball = lens > 0
    bx = np.full(len(frames), np.nan, dtype=np.float32)
    by = np.full(len(frames), np.nan, dtype=np.float32)
    bz = np.full(len(frames), np.nan, dtype=np.float32)
    bvis = np.zeros(len(frames), dtype=bool)
    if len(bflat):
        fx = bflat.field("x").to_numpy(zero_copy_only=False)
        fy = bflat.field("y").to_numpy(zero_copy_only=False)
        fz = bflat.field("z").to_numpy(zero_copy_only=False)
        fv = np.array(bflat.field("visibility").to_pylist(), dtype=object) == "VISIBLE"
        sel = starts[has_ball]
        bx[has_ball], by[has_ball], bz[has_ball], bvis[has_ball] = fx[sel], fy[sel], fz[sel], fv[sel]
    frames["ball_X"], frames["ball_Y"], frames["ball_Z"], frames["ball_visible"] = bx, by, bz, bvis

    home_id = away_id = None
    if md is not None:
        for tid, info in md.teams.items():
            if info.get("side") == "home":
                home_id = int(tid)
            elif info.get("side") == "away":
                away_id = int(tid)
    home_id = home_id if home_id is not None else 1
    away_id = away_id if away_id is not None else 2

    parts = []
    for column, tid in (("homePlayers", home_id), ("awayPlayers", away_id)):
        p = _flatten_players(tbl, column)
        p["frame"] = frame[p["row"].to_numpy()]
        p["team_id"] = tid
        parts.append(p.drop(columns="row"))
    players = pd.concat(parts, ignore_index=True)

    # jersey -> player_id from the lineups
    players["player_id"] = np.nan
    if md is not None and "shirt" in md.players:
        lut = md.players.dropna(subset=["shirt"])
        key = dict(zip(zip(lut.team_id.astype(int), lut.shirt.astype(float)), lut.player_id.astype(int)))
        players["player_id"] = [key.get((t, j)) for t, j in zip(players.team_id, players.jersey)]
    players["player_id"] = pd.to_numeric(players["player_id"], errors="coerce")

    l2r = {}
    if md is not None and md.directions:
        l2r = dict(md.directions)
    inferred = infer_l2r(frames, _on_pitch_rows(md, frames, players), [home_id, away_id])
    for per, tid in inferred.items():
        l2r.setdefault(per, tid)
    td = TrackingData(fps=float(fps) / step, frames=frames, players=players, l2r=l2r, source=str(path), step=step)
    if md is not None and md.directions:
        mismatch = {
            p: (md.directions.get(p), inferred.get(p))
            for p in inferred
            if md.directions.get(p) not in (None, inferred.get(p))
        }
        if mismatch:
            md.notes.append(f"Direction file disagrees with tracking for periods {mismatch}; tracking kept.")
            td.l2r.update(inferred)
    return td


def attach_tracking(md: MatchData, path, step: int = 1, fps: Optional[float] = None) -> MatchData:
    md.tracking = load_tracking_parquet(path, md, step=step, fps=fps)
    md.cache.clear()  # frame views and positions depend on the tracking
    return md
