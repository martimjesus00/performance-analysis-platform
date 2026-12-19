"""Tactical view of one exact frame: the team's lines linked, as an analyst draws them (D-012).

For a team and a video time, the team's formation at the frame of its organised offensive phase
closest to that time (at most `formations.max_gap_s` away, otherwise the view is refused) comes from
`pap.analysis.formations.formation_frames` (exact positions, stability rule); the players are
assigned to the formation's template, and the template's lines (the digits of the formation, back to
front) group the players. Each line is drawn as a link between its players from one touchline to the
other. Positions that are the provider's estimate (off camera) are drawn hollow, for both teams.
Optionally the broadcast image of that instant is placed beside the pitch.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from pap import config
from pap.analysis import formations as F
from pap.analysis.structure import positions_at
from pap.model.match import MatchData

LINE_COLOURS = ("#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#17becf")  # one per line (max 6)


def line_counts(formation: str) -> List[int]:
    """Players per line, back to front: '4231' -> [4, 2, 3, 1]; '343flat' -> [3, 4, 3]."""
    return [int(c) for c in re.match(r"\d+", formation).group(0)]


def template_lines(formation: str, n_players: int) -> List[List[int]]:
    """Template slots of each line: slots sorted by depth, split by the formation's line counts.

    Slots at the same depth are ordered central first, so when such a group spans two lines the
    central slots go to the deeper line (in '31213' the CAM is the '1' and the wingers join the
    striker). Within a line, slots are left to right."""
    names, tmpl, _ = F.templates(n_players)
    xy = np.round(tmpl[names.index(formation)], 3)
    order = np.lexsort((-xy[:, 1], np.abs(xy[:, 1]), xy[:, 0]))  # depth, then central first
    counts = line_counts(formation)
    if sum(counts) != n_players:
        raise ValueError(f"formation {formation} does not have {n_players} outfield players")
    out, i = [], 0
    for c in counts:
        line = order[i : i + c]
        out.append([int(s) for s in line[np.argsort(-xy[line, 1], kind="stable")]])  # left to right
        i += c
    return out


def plot_xy(d, w):
    """Team frame (d from own goal, w from the attacking-left touchline) -> plot coordinates: the team
    attacks left to right and its attacking-left touchline (w = 0) is at the top (y = pitch width)."""
    width = config.get("pitch", "width")
    return np.asarray(d, float), width - np.asarray(w, float)


def opponent_xy(d, w):
    """Opponents' own team frame -> the same plot coordinates (their direction of attack reversed)."""
    length, width = config.get("pitch", "length"), config.get("pitch", "width")
    return plot_xy(length - np.asarray(d, float), width - np.asarray(w, float))


def frame_lines(md: MatchData, team_id: int, video_s: float) -> Dict:
    """Players, formation and lines of `team_id` at the frame of its offensive phase nearest `video_s`."""
    frames = F.formation_frames(md, team_id)
    if frames.empty:
        raise ValueError("no frame of the organised offensive phase for this team")
    row = frames.iloc[int(np.argmin(np.abs(frames["video_s"].to_numpy() - video_s)))]
    gap = abs(float(row["video_s"]) - float(video_s))
    step = float(np.median(np.diff(frames["video_s"]))) if len(frames) > 1 else 0.0
    if gap > max(config.get("formations", "max_gap_s"), step / 2):  # never refuse an instant between two frames
        raise ValueError(
            f"{md.team_name(team_id)} is not in its organised offensive phase at {video_s:.2f}s "
            f"(the nearest such frame is {gap:.1f}s away)"
        )
    pos = positions_at(md, team_id, [int(row["frame"])])
    keepers = F.goalkeepers(md, team_id)
    gk = pos[pos["player_id"].isin(keepers)]
    out = pos[~pos["player_id"].isin(keepers)].sort_values("player_id")
    xy = F.to_template_frame(out["d"].to_numpy(), out["w"].to_numpy())
    names, _, labels = F.templates(len(out))
    _, slots = F._costs(xy)
    k = names.index(row["formation"])
    slot_of = dict(zip(out["player_id"].astype(int), slots[k]))
    lines = []
    for line in template_lines(row["formation"], len(out)):
        members = [p for p, s in slot_of.items() if s in line]
        members.sort(key=lambda p: float(out.loc[out["player_id"] == p, "w"].iloc[0]))
        lines.append(members)
    return {
        "row": row,
        "players": out,
        "goalkeeper": gk,
        "labels": {p: str(labels[k][s]) for p, s in slot_of.items()},
        "lines": lines,
    }


def draw(md: MatchData, team_id: int, video_s: float, out: Path, image: Optional[Path] = None) -> Path:
    """PNG with the tactical view at `video_s` (and the broadcast image beside it, if given)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mplsoccer import Pitch

    info = frame_lines(md, team_id, video_s)
    row, players = info["row"], info["players"]
    length, width = config.get("pitch", "length"), config.get("pitch", "width")
    frame = int(row["frame"])
    opp = [t for t in md.teams if t != team_id][0]
    others = positions_at(md, opp, [frame])
    names = md.players.set_index("player_id")["shirt"].to_dict()

    fig = plt.figure(figsize=(16, 5.4) if image else (9, 6.2))
    if image:
        ax_img = fig.add_axes([0.0, 0.0, 0.5, 0.92])
        ax_img.imshow(plt.imread(str(image)))
        ax_img.axis("off")
        ax = fig.add_axes([0.51, 0.02, 0.48, 0.88])
    else:
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.88])
    pitch = Pitch(pitch_type="custom", pitch_length=length, pitch_width=width, line_color="#888888")
    pitch.draw(ax=ax)

    def dots(x, y, seen, colour, size):
        """Filled where the tracking saw the player, hollow where the position is estimated."""
        seen = np.asarray(seen, bool)
        ax.scatter(x[seen], y[seen], s=size, color=colour, edgecolors="white", zorder=5)
        ax.scatter(x[~seen], y[~seen], s=size, facecolors="white", edgecolors=colour, linewidths=2, zorder=5)

    ox, oy = opponent_xy(others["d"].to_numpy(), others["w"].to_numpy())
    dots(ox, oy, others["visible"].to_numpy(bool), "#9a9a9a", 70)
    for i, line in enumerate(info["lines"]):
        sel = players.set_index("player_id").loc[line]
        x, y = plot_xy(sel["d"], sel["w"])
        ax.plot(x, y, color=LINE_COLOURS[i % len(LINE_COLOURS)], lw=2.5, zorder=4)
    x, y = plot_xy(players["d"], players["w"])
    dots(x, y, players["visible"].to_numpy(bool), "#c8102e", 220)
    for pid, d, w in players[["player_id", "d", "w"]].itertuples(index=False):
        px, py = plot_xy(d, w)
        ax.text(float(px), float(py), str(names.get(pid, "")), ha="center", va="center", fontsize=8, zorder=6)
    gk = info["goalkeeper"]
    if not gk.empty:
        gx, gy = plot_xy(gk["d"], gk["w"])
        dots(gx, gy, gk["visible"].to_numpy(bool), "#333333", 160)
    ball = md.tracking.frames.set_index("frame").loc[frame]
    bd, bw = md.tracking.team_frame(
        team_id, np.array([ball["ball_X"]]), np.array([ball["ball_Y"]]), np.array([ball["period"]])
    )
    bx, by = plot_xy(bd, bw)
    # above the dots but below the shirt numbers, so the number of the player on the ball stays readable
    ax.scatter(bx, by, s=22, color="black", edgecolors="white", linewidths=0.8, zorder=5.5)

    team_names = md.events.drop_duplicates("team_id").set_index("team_id")["team_name"].to_dict()
    team = str(team_names.get(team_id, team_id))
    clock = md.tracking.frames.set_index("frame").loc[frame]
    match_s = (
        int(clock["clock_s"]) if "clock_s" in clock and clock["clock_s"] == clock["clock_s"] else int(row["video_s"])
    )
    title = (
        f"{team} - {F.display(row['formation'])} ({row['moment'].replace('_', ' ')}) - {row['period']} {match_s // 60}:{match_s % 60:02d} - "
        f"hollow = estimated position ({int(row['n_estimated'])} of {int(row['n_players'])})"
    )
    fig.suptitle(title, fontsize=11)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
