"""Team formations in the organised offensive phase, frame by frame (D-012).

Method: EFPI, Elastic Formation and Position Identification (Bekkers 2025, arXiv:2506.23843;
unravelsports, MPL-2.0), with the formation templates of mplsoccer (MIT). At every sampled frame of
the team's organised offensive phase, the exact positions of its outfield players (visible, or
estimated by the provider when off camera; never averaged) are compared with every template for that
number of players: the templates are stretched onto the players' bounding box, each one is matched
to the players by a minimum-cost assignment (Hungarian method), and the cheapest template is the
frame's shape; it also gives every player a position label (LB, CM, ...).

Templates: every mplsoccer formation (aliases with identical positions, such as '433' and '41221',
are kept once, under the shorter name) plus the in-possession structures that list lacks
(IN_POSSESSION; with fewer outfield players after a dismissal, the same structures with one player
fewer in a line, `in_possession_structures`). Scaling (`formations.scaling`): 'joint' (default) is EFPI as published, all templates
stretched with the same factors; 'per_template' stretches each template on its own (kept for
comparison: no advantage was measured on shapes not built from it).

Stability: the formation in use changes only when another template is cheaper than it by more than
`formations.change_threshold` of its cost at that frame; the rule restarts at each possession and
when the number of outfield players changes. EFPI instead compares with the cost stored at the last
change, relative to the new cost; re-evaluating the formation in use at every frame is our choice.
Frames where the tracking does not have every outfield player on the pitch (a substitution in
progress) are skipped. Thresholds: `config/settings.json` -> `formations`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pap import config
from pap.analysis.structure import context_frames, positions_at
from pap.model.availability import count_on_pitch
from pap.model.match import MatchData

MOMENTS = ("build_up", "progression", "finishing")
NO_MOMENT = "unknown"  # offensive-phase frames whose moment needs the ball and the ball is not tracked
SCALINGS = ("joint", "per_template")
OUTFIELD_MAX = 10  # outfield players of a full team
OUTFIELD_MIN = 8  # fewest outfield players with templates (two dismissals)
# In-possession structures that the mplsoccer list (lineup formations) lacks, from tactical sources
# (see docs/METHODOLOGY.md, formations): players per line, from the back line to the front line.
# Names that mplsoccer already has (3-2-4-1, 4-2-4, 4-2-2-2) keep the mplsoccer shape.
IN_POSSESSION = (
    (2, 3, 5),
    (3, 2, 5),
    (3, 2, 2, 3),
    (2, 3, 2, 3),
    (2, 3, 4, 1),
    (3, 1, 6),
    (3, 1, 5, 1),
    (3, 6, 1),
    (2, 1, 4, 3),
    (3, 3, 1, 3),
    (3, 2, 1, 4),
    (2, 2, 6),
    (4, 1, 5),
    (3, 3, 4),
    (2, 4, 4),
)
# template-frame geometry (m), as in the mplsoccer templates: lanes, centre-back spacing, line depths
_WIDE = 27.2
_HALF = 13.6
_CB_PAIR = 8.5
_CB_THREE = 17.0
_FULL_BACK = 25.5
_PIVOT_PAIR = 6.0
_DEPTH = (-24.9, 41.5)


def _line(n: int, role: str):
    """(y positions, labels) of a line of `n` players; role: back, pivot, middle or front."""
    if n == 1:
        return [0.0], {"back": ["CB"], "pivot": ["DM"], "middle": ["AM"], "front": ["ST"]}[role]
    if role == "back":
        ys = {
            2: [_CB_PAIR, -_CB_PAIR],
            3: [_CB_THREE, 0.0, -_CB_THREE],
            4: [_FULL_BACK, _CB_PAIR, -_CB_PAIR, -_FULL_BACK],
        }[n]
        return ys, {2: ["LCB", "RCB"], 3: ["LCB", "CB", "RCB"], 4: ["LB", "LCB", "RCB", "RB"]}[n]
    if n == 2:
        ys = [_PIVOT_PAIR, -_PIVOT_PAIR] if role == "pivot" else [_HALF, -_HALF]
        return ys, (["LDM", "RDM"] if role == "pivot" else ["LAM", "RAM"] if role == "middle" else ["LST", "RST"])
    if n == 3:
        ys = [_WIDE, 0.0, -_WIDE] if role == "front" else [_HALF, 0.0, -_HALF]
        return ys, {"front": ["LW", "ST", "RW"], "pivot": ["LCM", "DM", "RCM"]}.get(role, ["LCM", "CM", "RCM"])
    ys = list(np.linspace(_WIDE, -_WIDE, n))
    names = {
        4: ["LW", "LIF", "RIF", "RW"] if role == "front" else ["LWB", "LAM", "RAM", "RWB"],
        5: ["LW", "LIF", "ST", "RIF", "RW"] if role == "front" else ["LWB", "LAM", "CAM", "RAM", "RWB"],
        6: ["LW", "LIF", "LCF", "RCF", "RIF", "RW"] if role == "front" else ["LWB", "LM", "LCM", "RCM", "RM", "RWB"],
    }[n]
    return ys, names


def in_possession_template(lines: Sequence[int]):
    """Template-frame coordinates and labels of an in-possession structure (lines back to front)."""
    xs = np.linspace(_DEPTH[0], _DEPTH[1], len(lines))  # the mplsoccer back line and striker depths
    coords, labels = [], []
    for i, (n, x) in enumerate(zip(lines, xs)):
        role = "back" if i == 0 else "front" if i == len(lines) - 1 else "pivot" if i == 1 else "middle"
        ys, names = _line(n, role)
        coords += [(float(x), float(y)) for y in ys]
        labels += names
    return np.array(coords), np.array(labels)


def in_possession_structures(n_players: int) -> List[Tuple[int, ...]]:
    """In-possession structures with `n_players` outfield players: IN_POSSESSION for ten; with fewer
    (a player sent off), each structure of one more player minus one player from a line of two or
    more, so that a ten-player structure keeps its lines (2-3-5 gives 1-3-5, 2-2-5 and 2-3-4)."""
    if n_players >= OUTFIELD_MAX:
        return [lines for lines in IN_POSSESSION if sum(lines) == n_players]
    out: List[Tuple[int, ...]] = []
    for lines in in_possession_structures(n_players + 1):
        for i, n in enumerate(lines):
            if n >= 2:
                fewer = lines[:i] + (n - 1,) + lines[i + 1 :]
                if fewer not in out:
                    out.append(fewer)
    return out


def same_shape(a: np.ndarray, b: np.ndarray) -> bool:
    """Do two templates have the same set of positions (in any slot order)?"""
    ka, kb = np.round(np.asarray(a, float), 3), np.round(np.asarray(b, float), 3)
    if ka.shape != kb.shape:
        return False
    return bool(np.allclose(ka[np.lexsort((ka[:, 1], ka[:, 0]))], kb[np.lexsort((kb[:, 1], kb[:, 0]))]))


@lru_cache(maxsize=None)
def templates(n_players: int):
    """(names, coordinates (k, n, 2), position labels (k, n)) of every template with `n_players`
    outfield players, for a team attacking towards +x (mplsoccer 'secondspectrum' frame, metres)."""
    from unravel.soccer.models.formations.detection import Formations

    forms = Formations(pitch_length=config.get("pitch", "length"), pitch_width=config.get("pitch", "width"))
    coords = dict(forms.get_formation_positions_left_to_right()[n_players])
    labels = dict(forms.get_formation_labels_left_to_right()[n_players])
    for lines in in_possession_structures(n_players):
        name = "".join(map(str, lines))
        if name not in coords:
            coords[name], labels[name] = in_possession_template(lines)
    names = []
    # mplsoccer has aliases with identical positions (e.g. '433' and '41221'): keep the shorter name
    for k in sorted(coords, key=lambda k: (len(k), k)):
        if not any(same_shape(coords[k], coords[j]) for j in names):
            names.append(k)
    names.sort()
    return names, np.stack([coords[k] for k in names]).astype(float), np.stack([labels[k] for k in names])


def display(name: str) -> str:
    """mplsoccer formation name for people: '4231' -> '4-2-3-1', '343flat' -> '3-4-3 flat'."""
    digits = "".join(c for c in name if c.isdigit())
    rest = name[len(digits) :]
    return "-".join(digits) + (f" {rest}" if rest else "")


def to_template_frame(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Team frame (d from own goal line, w from the attacking-left touchline) -> template frame
    (x towards the goal attacked, y positive on the attacking-left side, origin at the centre)."""
    half_l, half_w = config.get("pitch", "length") / 2, config.get("pitch", "width") / 2
    return np.column_stack([np.asarray(d, float) - half_l, half_w - np.asarray(w, float)])


def _costs(xy: np.ndarray):
    """(cost of every template, best slot of every player per template) for players at `xy`."""
    names, tmpl, _ = templates(len(xy))
    scaling = config.get("formations", "scaling")
    if scaling not in SCALINGS:
        raise ValueError(f"formations.scaling must be one of {SCALINGS}")
    joint = scaling == "joint"
    lo = tmpl.min(axis=(0, 1)) if joint else tmpl.min(axis=1, keepdims=True)
    hi = tmpl.max(axis=(0, 1)) if joint else tmpl.max(axis=1, keepdims=True)
    span = np.where(hi > lo, hi - lo, 1.0)
    # templates stretched onto the players' bounding box: together (EFPI) or each on its own
    scaled = (tmpl - lo) * ((xy.max(axis=0) - xy.min(axis=0)) / span) + xy.min(axis=0)
    dist = np.linalg.norm(xy[None, :, None, :] - scaled[:, None, :, :], axis=-1)  # (k, players, slots)
    costs = np.empty(len(names))
    slots = np.empty((len(names), len(xy)), dtype=int)
    for k in range(len(names)):
        rows, cols = linear_sum_assignment(dist[k])
        costs[k] = dist[k][rows, cols].sum()
        slots[k] = cols
    return costs, slots


def match_formation(xy: np.ndarray) -> Dict:
    """Best formation for the outfield players at `xy` (n x 2, template frame; OUTFIELD_MIN..OUTFIELD_MAX)."""
    xy = np.asarray(xy, float)
    names, _, labels = templates(len(xy))
    costs, slots = _costs(xy)
    order = np.argsort(costs, kind="stable")
    best, second = order[0], order[1]
    return {
        "formation": names[best],
        "second": names[second],
        "cost": float(costs[best]),
        "margin": float((costs[second] - costs[best]) / costs[best]) if costs[best] > 0 else float("inf"),
        "labels": [str(labels[best][j]) for j in slots[best]],
    }


def goalkeepers(md: MatchData, team_id: int) -> set:
    """Player ids of the team's goalkeepers (lineup position 'GK' or Wyscout position 'gk')."""
    p = md.players[md.players["team_id"] == team_id]
    is_gk = p["position"].astype(str).str.upper().eq("GK") | p["wy_position"].astype(str).str.lower().eq("gk")
    return set(p.loc[is_gk, "player_id"])


FRAME_COLUMNS = [
    "team_id",
    "frame",
    "video_s",
    "period",
    "moment",
    "possession_id",
    "n_players",
    "n_estimated",
    "best",
    "formation",
    "second",
    "margin",
    "positions",
]


def stability_step(current: Optional[int], best: int, costs: np.ndarray, threshold: float, restart: bool) -> int:
    """Template index in use after one frame: the cheapest one at a restart, otherwise the one in use
    unless the cheapest is cheaper than it by more than `threshold` of its cost (see module doc)."""
    if restart or current is None:
        return int(best)
    if best != current and costs[best] < costs[current] * (1.0 - threshold):
        return int(best)
    return int(current)


def formation_frames(md: MatchData, team_id: int, moments: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Formation of `team_id` at every sampled frame of its organised offensive phase, from the exact
    positions of that frame (visible or estimated by the provider; never averaged).

    'best' is the cheapest template of the frame and 'formation' the one in use after the stability
    rule (module doc); 'second' is the cheapest other template and 'margin' its relative extra cost
    over the formation in use (negative while the rule keeps a formation that is no longer the
    cheapest). `moments` (default: all) keeps only those moments; frames whose moment is unknown
    (ball not tracked) are kept only with all moments, as NO_MOMENT. Cached in `md.cache`."""
    threshold = config.get("formations", "change_threshold")
    scaling = config.get("formations", "scaling")
    key = ("formation_frames", int(team_id), tuple(moments) if moments is not None else None, threshold, scaling)
    if key in md.cache:
        return md.cache[key].copy()
    fr = context_frames(md, team_id)
    fr = fr[fr["phase"] == "offensive"].copy()
    fr["moment"] = fr["moment"].where(fr["moment"].notna(), NO_MOMENT)
    if moments is not None:
        fr = fr[fr["moment"].isin(moments)]
    if fr.empty:
        return pd.DataFrame(columns=FRAME_COLUMNS)
    # outfield players on the pitch (one goalkeeper): fewer in the tracking = substitution in progress
    expected = dict(zip(fr["frame"], count_on_pitch(md, team_id, fr["video_s"].to_numpy(float)) - 1))
    pos = positions_at(md, team_id, fr["frame"].to_numpy())
    pos = pos[~pos["player_id"].isin(goalkeepers(md, team_id))].sort_values(["frame", "player_id"])
    info = fr.set_index("frame")
    rows, used, last_n, last_poss = [], None, None, None
    for frame, g in pos.groupby("frame", sort=True):
        n = len(g)
        if not OUTFIELD_MIN <= n <= OUTFIELD_MAX or n != expected.get(frame, n):
            continue
        xy = to_template_frame(g["d"].to_numpy(), g["w"].to_numpy())
        names, _, labels = templates(n)
        costs, slots = _costs(xy)
        order = np.argsort(costs, kind="stable")
        f = info.loc[frame]
        used = stability_step(used, order[0], costs, threshold, f["possession_id"] != last_poss or n != last_n)
        last_n, last_poss = n, f["possession_id"]
        other = order[1] if order[0] == used else order[0]
        rows.append(
            {
                "team_id": team_id,
                "frame": int(frame),
                "video_s": float(f["video_s"]),
                "period": f["period"],
                "moment": f["moment"],
                "possession_id": f["possession_id"],
                "n_players": n,
                "n_estimated": int((~g["visible"].to_numpy(bool)).sum()),
                "best": names[order[0]],
                "formation": names[used],
                "second": names[other],
                "margin": float((costs[other] - costs[used]) / costs[used]) if costs[used] > 0 else float("inf"),
                "positions": dict(zip(map(int, g["player_id"]), (str(labels[used][j]) for j in slots[used]))),
            }
        )
    out = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    skipped = int(pos["frame"].nunique()) - len(out)
    if skipped:
        md.notes.append(
            f"Formations of {md.team_name(team_id)}: {skipped} frames skipped (players missing from the tracking, "
            "or a number of outfield players outside the templates)."
        )
    md.cache[key] = out
    return out.copy()


TIMELINE_COLUMNS = [
    "team_id",
    "period",
    "possession_id",
    "start_video_s",
    "end_video_s",
    "seconds",
    "formation",
    "moments",
    "frames",
    "estimated_share",
]


def formation_timeline(frames: pd.DataFrame) -> pd.DataFrame:
    """Consecutive frames with the same formation (within one possession) merged into segments."""
    if frames.empty:
        return pd.DataFrame(columns=TIMELINE_COLUMNS)
    f = frames.sort_values("video_s").reset_index(drop=True)
    dt = float(np.median(np.diff(f["video_s"]))) if len(f) > 1 else 0.0
    gap = config.get("formations", "timeline_gap_steps") * dt
    new = (
        (f["formation"] != f["formation"].shift())
        | (f["possession_id"] != f["possession_id"].shift())
        | (f["video_s"].diff() > gap)
    )
    rows = []
    for _, g in f.groupby(new.cumsum(), sort=True):
        rows.append(
            {
                "team_id": int(g["team_id"].iloc[0]),
                "period": g["period"].iloc[0],
                "possession_id": g["possession_id"].iloc[0],
                "start_video_s": float(g["video_s"].iloc[0]),
                "end_video_s": float(g["video_s"].iloc[-1] + dt),
                "seconds": float(len(g) * dt),
                "formation": g["formation"].iloc[0],
                "moments": "/".join(dict.fromkeys(g["moment"])),
                "frames": len(g),
                "estimated_share": float(g["n_estimated"].sum() / g["n_players"].sum()),
            }
        )
    return pd.DataFrame(rows, columns=TIMELINE_COLUMNS)
