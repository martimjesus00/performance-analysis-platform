"""Structure of a team in each moment of the offensive phase.

Structure = spatial organisation of the players and the relationship between lines; it is
not the nominal formation. Lines are found from the players' median depths with an optimal
1-D partition (minimum within-line variance) plus a penalty for every extra line, so a new
line only appears when the depth gap is real (about 5 m or more with the default penalty).

Notation: GK-3-2-5 (goalkeeper behind three lines); GK+2-3-5 when the goalkeeper stands in
the first line with two outfield players.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from pap import config
from pap.analysis import visibility
from pap.analysis.common import frames_view, goalkeepers, view_hz
from pap.model import availability
from pap.model.match import MatchData
from pap.model.phases import channel_of, frame_phase, lane_of, moment_of


# ----------------------------------------------------------------------------- core maths


def partition_lines(
    depths: Sequence[float], penalty_m2: Optional[float] = None, kmin: Optional[int] = None, kmax: Optional[int] = None
):
    """Split players into lines by depth.

    Returns (line index for each input player in input order, number of lines, SSE).
    Line 0 is the deepest line. The partition is contiguous in depth and minimises
    SSE + penalty * k, where SSE is the within-line sum of squared depth deviations (m^2).
    """
    d = np.asarray(depths, dtype=float)
    n = len(d)
    if n == 0:
        return np.array([], dtype=int), 0, 0.0
    penalty = config.get("structure", "line_penalty_m2") if penalty_m2 is None else penalty_m2
    kmin = config.get("structure", "min_lines") if kmin is None else kmin
    kmax = config.get("structure", "max_lines") if kmax is None else kmax
    kmin = max(1, min(kmin, n))
    kmax = max(kmin, min(kmax, n))
    order = np.argsort(d, kind="mergesort")
    s = d[order]
    pre = np.concatenate([[0.0], np.cumsum(s)])
    pre2 = np.concatenate([[0.0], np.cumsum(s * s)])

    def cost(i, j):  # SSE of s[i:j]
        m = j - i
        tot = pre[j] - pre[i]
        return (pre2[j] - pre2[i]) - tot * tot / m

    INF = float("inf")
    # dp[k][j] = best SSE splitting first j sorted players into k lines
    dp = np.full((kmax + 1, n + 1), INF)
    back = np.zeros((kmax + 1, n + 1), dtype=int)
    dp[0][0] = 0.0
    for k in range(1, kmax + 1):
        for j in range(k, n + 1):
            best, arg = INF, -1
            for i in range(k - 1, j):
                v = dp[k - 1][i] + cost(i, j)
                if v < best:
                    best, arg = v, i
            dp[k][j], back[k][j] = best, arg
    scores = {k: dp[k][n] + penalty * k for k in range(kmin, kmax + 1)}
    k_best = min(scores, key=lambda k: (scores[k], k))
    # recover boundaries
    bounds = []
    j = n
    for k in range(k_best, 0, -1):
        i = back[k][j]
        bounds.append((i, j))
        j = i
    bounds = bounds[::-1]
    line_sorted = np.zeros(n, dtype=int)
    for li, (i, j) in enumerate(bounds):
        line_sorted[i:j] = li
    lines = np.empty(n, dtype=int)
    lines[order] = line_sorted
    return lines, k_best, float(dp[k_best][n])


def label_from_lines(lines: np.ndarray, gk_in_first_line: bool = False) -> str:
    counts = [int((lines == i).sum()) for i in range(lines.max() + 1)] if len(lines) else []
    if gk_in_first_line and counts:
        return "GK+" + "-".join(str(c) for c in counts)
    return "GK-" + "-".join(str(c) for c in counts)


# ----------------------------------------------------------------------------- results


@dataclass
class Structure:
    team_id: int
    context: str
    label: str
    counts: List[int]
    n_frames: int
    seconds: float
    players: pd.DataFrame  # player_id, name, position, shirt, d, w, line, channel, lane, presence
    gk_in_first_line: bool = False
    occupation: Dict[str, int] = field(default_factory=dict)  # players per channel
    nominal_formation: Optional[str] = None  # Wyscout tag for contrast
    confidence: Dict = field(default_factory=dict)  # pap.analysis.visibility.confidence(), label lowered if not robust
    policy: str = "all"  # positions used: 'all' (observed + estimated) or 'observed_only'
    robust: Optional[bool] = None  # same label in every visibility variant with enough frames (None: not assessable)
    variants: Dict[str, str] = field(default_factory=dict)  # label per visibility variant ('policy@threshold')

    def summary(self) -> dict:
        return {
            "team_id": self.team_id,
            "context": self.context,
            "structure": self.label,
            "lines": "-".join(map(str, self.counts)),
            "frames": self.n_frames,
            "seconds": round(self.seconds, 1),
            "gk_in_first_line": self.gk_in_first_line,
            "inside": self.occupation.get("central", 0),
            "outside": self.occupation.get("left", 0) + self.occupation.get("right", 0),
            "nominal_formation": self.nominal_formation,
            "confidence": self.confidence.get("label"),
            "observed_share": self.confidence.get("observed_share"),
            "policy": self.policy,
            "robust": self.robust,
            "variant_labels": self.variants,
        }


# ----------------------------------------------------------------------------- frames


def context_frames(md: MatchData, team_id: int) -> pd.DataFrame:
    """Frames of `frames_view` (sampled at `view_hz(md)`) with the phase (team's point of view) and the ball moment."""
    key = f"context_frames:{team_id}"
    if key in md.cache:
        return md.cache[key]
    fr = frames_view(md).copy()
    fr["phase"] = frame_phase(md, team_id, fr).to_numpy()
    bd, bw = md.tracking.team_frame(team_id, fr["ball_X"].to_numpy(), fr["ball_Y"].to_numpy(), fr["period"].to_numpy())
    fr["ball_d"], fr["ball_w"] = bd, bw
    fr["moment"] = moment_of(bd)
    md.cache[key] = fr
    return fr


def positions_at(md: MatchData, team_id: int, frames: Sequence[int]) -> pd.DataFrame:
    """Players of `team_id` on the pitch (GK included) at the given frames, in the team frame.

    Substituted and dismissed players are removed (`pap.model.availability`), even when the
    tracking still lists them.
    """
    tr = md.tracking
    p = tr.players[(tr.players["team_id"] == team_id) & (tr.players["frame"].isin(frames))]
    times = tr.frames.set_index("frame").loc[p["frame"], "video_s"].to_numpy()
    p = p[availability.on_pitch_mask(md, team_id, p["player_id"].to_numpy(), times)]
    per = tr.frames.set_index("frame").loc[p["frame"], "period"].to_numpy()
    d, w = tr.team_frame(team_id, p["X"].to_numpy(), p["Y"].to_numpy(), per)
    return p.assign(d=d, w=w)


def select_players(
    md: MatchData, team_id: int, summary: pd.DataFrame, frames: Sequence[int], min_presence: Optional[float] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Players of a structure, as (placed, eligible).

    eligible: present in >= `min_presence` of the frames, one goalkeeper and never more outfield
    players than were on the pitch at once (dismissals). placed: eligible players who have a
    position under the policy of `summary` (with 'observed_only' a player never observed has none).
    """
    min_presence = config.get("structure", "min_presence") if min_presence is None else min_presence
    n = max(1, len(set(frames)))
    avg = summary.copy()
    avg["presence"] = avg["n_frames"] / n
    avg = avg[avg["presence"] >= min_presence].sort_values("presence", ascending=False, kind="mergesort")
    gks = goalkeepers(md)
    gk = avg[avg.player_id.isin(gks)].head(1)
    # never more outfield players than were on the pitch at once in these frames (dismissals)
    times = md.tracking.frames.set_index("frame").loc[list(set(frames)), "video_s"].to_numpy()
    max_outfield = int(availability.count_on_pitch(md, team_id, times).max()) - 1 if len(times) else 0
    out = avg[~avg.player_id.isin(gks)].head(max(max_outfield, 0))
    eligible = pd.concat([gk, out])
    meta = md.players.set_index("player_id")
    eligible["name"] = eligible["player_id"].map(meta["name"])
    eligible["position"] = eligible["player_id"].map(meta["wy_position"])
    eligible["is_gk"] = eligible["player_id"].isin(gks)
    eligible = eligible.reset_index(drop=True)
    return eligible.dropna(subset=["d", "w"]).reset_index(drop=True), eligible


def _player_tables(
    md: MatchData,
    team_id: int,
    frame_ids: List[int],
    policy: str = "all",
    min_presence: Optional[float] = None,
    pos: Optional[pd.DataFrame] = None,
    hz: Optional[float] = None,
):
    """(positions, placed players, eligible players) for one set of frames sampled at `hz`."""
    pos = positions_at(md, team_id, frame_ids) if pos is None else pos
    summary = visibility.player_summary(pos, policy, hz)
    jersey = pos.dropna(subset=["player_id"]).groupby("player_id")["jersey"].first()
    summary["jersey"] = summary["player_id"].map(jersey)
    summary["n"] = summary["n_frames"]
    placed, eligible = select_players(md, team_id, summary, frame_ids, min_presence)
    return pos, placed, eligible


def average_positions(
    md: MatchData, team_id: int, frames: Sequence[int], min_presence: Optional[float] = None, policy: str = "all"
) -> pd.DataFrame:
    """Median position of each structure player over `frames`, with coverage, shift and basis.

    policy='all' uses observed and estimated positions, 'observed_only' only observed ones
    (see pap.analysis.visibility); players without a position under the policy are left out.
    """
    return _player_tables(md, team_id, list(frames), policy, min_presence)[1]


def structure_from_positions(
    avg: pd.DataFrame, team_id: int, context: str, n_frames: int, seconds: float, nominal: Optional[str] = None
) -> Optional[Structure]:
    out = avg[~avg["is_gk"]].copy()
    if len(out) < config.get("structure", "min_outfield_players"):
        return None
    lines, k, _ = partition_lines(out["d"].to_numpy())
    out["line"] = lines
    gk = avg[avg["is_gk"]]
    gk_in = False
    if not gk.empty:
        first = out[out.line == 0]
        gap = float(first["d"].mean() - gk["d"].iloc[0])
        gk_in = gap <= config.get("structure", "gk_joins_line_m")
    out["channel"] = channel_of(out["w"])
    out["lane"] = lane_of(out["w"])
    counts = [int((lines == i).sum()) for i in range(k)]
    players = pd.concat([gk.assign(line=-1, channel=None, lane=None), out]).reset_index(drop=True)
    occ = out["channel"].value_counts().to_dict()
    return Structure(
        team_id=team_id,
        context=context,
        label=label_from_lines(lines, gk_in),
        counts=counts,
        n_frames=n_frames,
        seconds=seconds,
        players=players,
        gk_in_first_line=gk_in,
        occupation={k: int(v) for k, v in occ.items()},
        nominal_formation=nominal,
    )


def nominal_formation(md: MatchData, team_id: int, video_s: Sequence[float]) -> Optional[str]:
    """Most frequent Wyscout formation tag of the team over the given video times."""
    ev = md.events[(md.events.team_id == team_id)].dropna(subset=["video_s", "team_formation"])
    if ev.empty or len(video_s) == 0:
        return None
    lo, hi = float(np.min(video_s)), float(np.max(video_s))
    sub = ev[(ev.video_s >= lo) & (ev.video_s <= hi)]
    if sub.empty:
        return None
    return sub["team_formation"].mode().iat[0]


# ----------------------------------------------------------------------------- public API


def _sensitivity_table(
    md: MatchData, team_id: int, pos: pd.DataFrame, min_presence: Optional[float], hz: float
) -> pd.DataFrame:
    def label(summary: pd.DataFrame, variant_frames: list):
        placed, eligible = select_players(md, team_id, summary, variant_frames, min_presence)
        if len(placed) < len(eligible):  # a player on the pitch has no position under this policy
            return None, []
        st = structure_from_positions(placed, team_id, "sensitivity", 0, 0.0)
        return (None, []) if st is None else (st.label, list(placed["player_id"]))

    return visibility.sensitivity(pos, label, min_s=config.get("tracking", "min_structure_s"), hz=hz)


def _attach_reliability(
    md: MatchData,
    team_id: int,
    st: Structure,
    pos: pd.DataFrame,
    eligible: pd.DataFrame,
    duration_s: float,
    min_presence: Optional[float],
    hz: float,
) -> Structure:
    """Confidence (data quality) and robustness (same label in every visibility variant).

    The confidence label is lowered to 'low' when the label is not robust or robustness cannot be
    assessed: structures are never reported above 'low' unless they survive the sensitivity check.
    """
    st.confidence = visibility.confidence(eligible, duration_s)
    table = _sensitivity_table(md, team_id, pos, min_presence, hz)
    rob = visibility.robustness(table)
    st.robust, st.variants = rob["robust"], rob["variants"]
    if st.robust is not True:
        st.confidence["label"] = "low"
        st.confidence["reason"] = rob["reason"]
    return st


def structure_in_frames(
    md: MatchData, team_id: int, frames: pd.DataFrame, context: str, policy: str = "all"
) -> Optional[Structure]:
    """Structure over `frames` (rows of `context_frames`). None with less than `tracking.min_structure_s`
    seconds of play or, with policy 'observed_only', when a structure player was never observed.

    Each context frame stands for 1 / `view_hz(md)` seconds of play (the rate the frames were sampled
    at), however the frames are spread in time: isolated frames are not stretched to the gaps between them.
    """
    hz = view_hz(md)
    dt = 1.0 / hz
    if len(frames) * dt < config.get("tracking", "min_structure_s"):
        return None
    frame_ids = frames["frame"].tolist()
    pos, placed, eligible = _player_tables(md, team_id, frame_ids, policy, hz=hz)
    if len(placed) < len(eligible):
        return None
    st = structure_from_positions(
        placed,
        team_id,
        context,
        len(frames),
        len(frames) * dt,
        nominal_formation(md, team_id, frames["video_s"].to_numpy()),
    )
    if st is not None:
        st.policy = policy
        _attach_reliability(md, team_id, st, pos, eligible, len(frames) * dt, None, hz)
    return st


def structure_sensitivity(
    md: MatchData, team_id: int, frames: pd.DataFrame, min_presence: Optional[float] = None
) -> pd.DataFrame:
    """Structure label under each visibility threshold and policy (pap.analysis.visibility.sensitivity).
    `frames` are rows of `context_frames`, sampled at `view_hz(md)`."""
    pos = positions_at(md, team_id, frames["frame"].tolist())
    return _sensitivity_table(md, team_id, pos, min_presence, view_hz(md))


def lineup_segments(md: MatchData, team_id: int, min_seconds: Optional[float] = None) -> pd.DataFrame:
    """Periods of the match with the same players on the pitch.

    Change points are substitutions and dismissals from `pap.model.availability` (not tracking
    presence). Segments shorter than `min_seconds` are merged into the previous segment.
    """
    min_seconds = config.get("structure", "min_lineup_segment_s") if min_seconds is None else min_seconds
    fr = frames_view(md)
    st = availability.stints(md)
    st = st[st["team_id"] == team_id]
    cuts = np.array(sorted({float(x) for x in np.r_[st["start_s"], st["end_s"]] if np.isfinite(x) and x > 0}))
    t = fr["video_s"].to_numpy()
    seg_id = np.searchsorted(cuts, t, side="right")
    df = pd.DataFrame(
        {
            "frame": fr["frame"].to_numpy(),
            "video_s": t,
            "clock_s": fr["clock_s"].to_numpy(),
            "seg": seg_id,
        }
    )
    segs = (
        df.groupby("seg")
        .agg(
            start_video_s=("video_s", "min"),
            end_video_s=("video_s", "max"),
            start_clock_s=("clock_s", "min"),
            end_clock_s=("clock_s", "max"),
            n=("frame", "count"),
        )
        .reset_index(drop=True)
    )
    segs["players"] = [frozenset(availability.players_on_pitch(md, team_id, s)) for s in segs["start_video_s"]]
    return _merge_short_segments(segs, min_seconds)


def _merge_short_segments(segs: pd.DataFrame, min_seconds: float) -> pd.DataFrame:
    """Merge a segment into the previous one if it has the same players, or if it is shorter than
    `min_seconds` and has the same number of players (never across a dismissal)."""
    keep = []
    for _, r in segs.iterrows():
        dur = r.end_video_s - r.start_video_s
        if keep and (
            r.players == keep[-1]["players"] or (dur < min_seconds and len(r.players) == len(keep[-1]["players"]))
        ):
            keep[-1]["end_video_s"] = r.end_video_s
            keep[-1]["end_clock_s"] = r.end_clock_s
            keep[-1]["n"] += r.n
            continue
        keep.append(r.to_dict())
    out = pd.DataFrame(keep)
    out["n_players"] = out["players"].map(len)
    return out


def team_structures(
    md: MatchData,
    team_id: int,
    split: Optional[str] = None,
    moments: Sequence[str] = ("build_up", "progression", "finishing"),
) -> List[Structure]:
    """Structure of `team_id` in each moment of its organised offensive phase.

    split=None      -> one structure per moment for the whole match
    split="period"  -> per moment and period (1H, 2H, 1E, 2E)
    split="lineup"  -> per moment and lineup segment (substitutions, red cards)
    """
    fr = context_frames(md, team_id)
    off = fr[fr["phase"] == "offensive"]
    results = []
    if split is None:
        groups = [("match", off)]
    elif split == "period":
        groups = [(p, g) for p, g in off.groupby("period", sort=False)]
    elif split == "lineup":
        segs = lineup_segments(md, team_id)
        groups = []
        for _, s in segs.iterrows():
            g = off[(off.video_s >= s.start_video_s) & (off.video_s <= s.end_video_s)]
            groups.append((f"{int(s.start_clock_s // 60)}'-{int(s.end_clock_s // 60)}' ({s.n_players} players)", g))
    else:
        raise ValueError(split)
    for name, g in groups:
        for m in moments:
            sub = g[g["moment"] == m]
            st = structure_in_frames(md, team_id, sub, f"{m}|{name}")
            if st is not None:
                results.append(st)
    return results


def static_build_up_structure(md: MatchData, team_id: int, before_s: Optional[float] = None) -> Optional[Structure]:
    """Structure at the team's goal kicks (static build-up): positions at the moment of the kick."""
    before_s = config.get("structure", "static_before_s") if before_s is None else before_s
    ev = md.events
    gk = ev[(ev.team_id == team_id) & (ev.type == "goal_kick")].dropna(subset=["video_s"])
    if gk.empty:
        return None
    fps = md.tracking.fps
    provider_fps = fps * md.tracking.step  # frame numbers count provider frames (frame = round(video_s * rate))
    frames = []
    for t in gk["video_s"]:
        f0 = int(round((t - before_s) * provider_fps))
        frames.extend(range(f0, int(round(t * provider_fps)) + 1))
    avail = set(md.tracking.frames["frame"])
    frames = [f for f in frames if f in avail]
    if not frames:
        return None
    min_presence = config.get("structure", "static_min_presence")
    frames = sorted(set(frames))
    pos, placed, eligible = _player_tables(md, team_id, frames, "all", min_presence, hz=fps)  # kept frames: fps
    st = structure_from_positions(
        placed,
        team_id,
        f"build_up_static|goal kicks (n={len(gk)})",
        len(frames),
        len(frames) / fps,
        nominal_formation(md, team_id, gk["video_s"].to_numpy()),
    )
    if st is not None:
        _attach_reliability(md, team_id, st, pos, eligible, len(frames) / fps, min_presence, fps)
    return st


def structures_table(structs: List[Structure]) -> pd.DataFrame:
    return pd.DataFrame([s.summary() for s in structs])
