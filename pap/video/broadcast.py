"""A team's formation lines drawn on the broadcast frame itself (Phase 1.4).

With a calibration of the frame (`pap.video.camera`), the players' tracking positions at that instant
are projected onto the image and each line of the formation in use (`pap.video.tactical.frame_lines`)
is linked from one touchline to the other, as an analyst links players in a telestration tool. A
ring is drawn on the pitch at each player's feet: solid when the tracking saw the player, dashed when
the position is the provider's estimate.

Video and tracking are synchronised by the match's video offset (`video_s = file_s + offset`, with
the offset's drift: MatchData.tracking_time, see pap.io.manifest); `estimate_offset` measures it on a
calibrated frame: the projected feet of the players the tracking saw should stand under a player in
the image.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from pap import config
from pap.analysis import formations as F
from pap.model.match import MatchData, match_clock_label
from pap.video import camera
from pap.video.tactical import LINE_COLOURS, frame_lines

RING_RADIUS_M = 0.8  # ring drawn on the pitch at each player's feet
RING_POINTS = 48
# Sync check: the window just above a player's projected feet should be filled by player pixels
# (not grass, not line); the score is the mean filled share over the players seen by the tracking.
FEET_WINDOW_PX = (28, 7)  # (height above the feet, half width): image geometry, not a threshold
FFMPEG_TIMEOUT_S = 120


def tracking_time(md: MatchData, file_s: float, offset_s: Optional[float] = None) -> float:
    """Tracking clock (video_s) of the instant shown `file_s` seconds into the video file (a given
    `offset_s` replaces the match's offset and its drift)."""
    if offset_s is not None:
        return float(file_s) + float(offset_s)
    return md.tracking_time(file_s)


def extract_frame(video: Path, file_s: float, out: Path) -> Path:
    """Write the video frame at `file_s` as an image (needs ffmpeg)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found: extract the frame yourself and pass it as the image")
    cmd = [ffmpeg, "-v", "error", "-y", "-ss", f"{file_s:.3f}", "-i", str(video), "-frames:v", "1", str(out)]
    subprocess.run(cmd, check=True, timeout=FFMPEG_TIMEOUT_S)
    return Path(out)


def _players_at(md: MatchData, video_s: float):
    frames = md.tracking.frames
    row = frames.iloc[int(np.argmin(np.abs(frames["video_s"].to_numpy() - video_s)))]
    p = md.tracking.players
    return row, p[p["frame"] == row["frame"]]


def player_pixels(rgb: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Mask of pixels on the pitch that are neither grass nor line (players, referees, ball)."""
    h, w = rgb.shape[:2]
    mask = ~camera.grass_pixels(rgb, close=False) & ~camera.line_pixels(rgb)
    vv, uu = np.mgrid[0:h, 0:w]
    xy = camera.to_pitch(H, np.c_[uu.ravel(), vv.ravel()])
    hl, hw = camera._half()
    on_pitch = ((np.abs(xy[:, 0]) <= hl) & (np.abs(xy[:, 1]) <= hw)).reshape(h, w)
    return ndimage.binary_opening(mask & on_pitch)


def feet_score(md: MatchData, H: np.ndarray, blobs: np.ndarray, video_s: float) -> Tuple[float, int]:
    """Mean share of player pixels just above the projected feet of the players seen by the tracking."""
    h, w = blobs.shape
    _, p = _players_at(md, video_s)
    p = p[p["visible"].astype(bool)]
    uv, front = camera.project(H, np.c_[p["X"].to_numpy(float), p["Y"].to_numpy(float)])
    up, half = FEET_WINDOW_PX
    fills = [
        float(blobs[int(v) - up : int(v) + 2, int(u) - half : int(u) + half + 1].mean())
        for (u, v), ok in zip(uv, front)
        if ok and half <= u < w - half and up <= v < h - 1
    ]
    return (float(np.mean(fills)) if fills else 0.0), len(fills)


def estimate_offset(
    md: MatchData, cal: camera.Calibration, rgb: np.ndarray, file_s: float, search_s: Optional[float] = None
) -> Dict:
    """Video offset (video_s - file_s) that best puts the tracked players' feet under players in the
    frame, searched within `search_s` of the match's current offset."""
    H = cal.matrix
    search_s = config.get("calibration", "sync_search_s") if search_s is None else search_s
    blobs = player_pixels(rgb, H)
    times = md.tracking.frames["video_s"].to_numpy(float)
    centre = md.tracking_time(file_s)  # the instant the match's offset (and drift) assigns to this frame
    near = np.sort(times[np.abs(times - centre) <= search_s])
    if not len(near):
        raise ValueError("no tracking frame near this instant")
    raw = np.array([feet_score(md, H, blobs, t)[0] for t in near])
    k = min(int(config.get("calibration", "sync_smooth_steps")), len(raw))
    window = np.ones(k)
    smooth = np.convolve(raw, window, mode="same") / np.convolve(np.ones_like(raw), window, mode="same")
    best = int(np.argmax(smooth))
    current = int(np.argmin(np.abs(near - centre)))
    return {
        "best_offset_s": round(float(near[best] - file_s), 3),
        "best_score": round(float(smooth[best]), 3),
        "current_offset_s": round(centre - float(file_s), 3),
        "current_score": round(float(smooth[current]), 3),
        "players": feet_score(md, H, blobs, float(near[best]))[1],
    }


def _ring(H: np.ndarray, x: float, y: float) -> np.ndarray:
    th = np.linspace(0.0, 2 * np.pi, RING_POINTS)
    uv, _ = camera.project(H, np.c_[x + RING_RADIUS_M * np.cos(th), y + RING_RADIUS_M * np.sin(th)])
    return uv


def draw(
    md: MatchData,
    team_id: int,
    file_s: float,
    image: Path,
    cal: camera.Calibration,
    out: Path,
    offset_s: Optional[float] = None,
) -> Path:
    """Draw the formation lines of `team_id` on the broadcast frame `image` shown at `file_s`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from PIL import Image

    rgb = np.asarray(Image.open(image).convert("RGB"))
    h, w = rgb.shape[:2]
    if (w, h) != (cal.width, cal.height):
        raise ValueError(f"the calibration is for {cal.width}x{cal.height} frames, the image is {w}x{h}")
    video_s = tracking_time(md, file_s, offset_s)
    fl = frame_lines(md, team_id, video_s)  # refuses instants outside the organised offensive phase
    row = fl["row"]
    H = cal.matrix
    players = fl["players"].set_index("player_id")
    shirts = md.players.set_index("player_id")["shirt"].to_dict()

    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    halo = [pe.withStroke(linewidth=6, foreground="white", alpha=0.55)]
    for i, members in enumerate(fl["lines"]):
        colour = LINE_COLOURS[i % len(LINE_COLOURS)]
        xy = players.loc[members, ["X", "Y"]].to_numpy(float)
        uv, front = camera.project(H, xy)
        if front.all() and len(members) > 1:
            ax.plot(uv[:, 0], uv[:, 1], color=colour, lw=3.2, alpha=0.95, path_effects=halo, zorder=3)
        for pid, (x, y), (u, v), ok in zip(members, xy, uv, front):
            if not ok:
                continue
            seen = bool(players.loc[pid, "visible"])
            ring = _ring(H, x, y)
            ax.plot(ring[:, 0], ring[:, 1], color=colour, lw=2.2, ls="-" if seen else "--", zorder=4)
            ax.text(
                u,
                v + 14,
                str(shirts.get(pid, "")),
                color="white",
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="top",
                zorder=5,
                path_effects=[pe.withStroke(linewidth=2.5, foreground=colour)],
            )
    clock = md.tracking.frames.set_index("frame").loc[int(row["frame"])]
    clock_s = clock.get("clock_s", np.nan)
    estimated = int(row.get("n_estimated", 0))
    title = (
        f"{md.team_name(team_id)}  {F.display(row['formation'])}  ·  {str(row['moment']).replace('_', ' ')}  ·  "
        f"{row['period']} {match_clock_label(clock_s)}"
        + (f"  ·  {estimated} position(s) estimated (dashed)" if estimated else "")
    )
    ax.text(
        12,
        12,
        title,
        color="white",
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="black", alpha=0.6, edgecolor="none"),
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out
