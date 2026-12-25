"""GPT justifies its reading with a drawing, as a performance analyst would on a frozen frame (D-020).

After a reading, the model gets a few frames of the clip from inside the main structure's interval,
each with a pixel grid. It picks the frame where the structure is clearest and marks each outfield
player of the team in possession that it can see: where his feet touch the grass, and which line
he is in. The lines are counted with the same rules as the reading (the conventions part of
`pap.video.gpt.RULES`). The platform then draws those lines on the full-size frame in the style of
the broadcast lines (pap.video.broadcast): a ring at each player's feet, the players of each line
linked, one colour per line, and a title with the team, the system and the moment.

The drawing (JPEG) and the points the model gave (JSON, with the tokens and the estimated cost) go
to data/processed/gpt_drawings/<match>/ (never versioned). A clip's drawing is the file of that
name, so readings made before can get one later (`pap.cli gpt-draw`).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pap import config
from pap.video import gpt as G
from pap.video.clip_video import still
from pap.video.tactical import LINE_COLOURS

CONVENTIONS = "\n".join(
    ln for ln in G.RULES.split("\n\nTell the two teams apart")[0].splitlines() if "examples of his criterion" not in ln
)
DRAW_TASK = """Tell the two teams apart by their kits.

Justify a reading of a structure with a drawing, as a performance analyst would on a frozen frame. \
The images are frames of the clip, in time order, each with a grid every {step} pixels (the numbers \
on the edges are pixel coordinates of that frame). Choose the frame where the team's structure is \
clearest. For each outfield player of the team in possession visible in it (not the goalkeeper, not \
the opponents, not the referee), give the point where his feet touch the grass, in pixels of that \
frame, and his line: 1 for the first line, then 2, 3 and so on towards the goal they attack, \
counted with the rules above.

Answer with the JSON object only: frame (its number, from 1), system_in_frame (the structure that \
frame shows, from the list, or "unclear"), players (line, x and y for each player you mark), \
off_screen (players of the team not visible in that frame) and note (one sentence on what the \
drawing shows)."""
DRAW_TEXT = """Match: {match}. {team} have the ball in their organised attack, in the {moment} ({rule}). \
{direction}The reading of this clip is {system}. Frames at {times} s of the clip, {width}x{height} pixels.

Structures to choose from: {choices}."""
DRAW_VERSION = "d1-" + hashlib.sha256((CONVENTIONS + DRAW_TASK + DRAW_TEXT).encode()).hexdigest()[:8]
DPI = 100  # figure dots per inch: the drawing keeps the frame's pixel size


def drawings_dir(match_id: int) -> Path:
    return config.DATA_DIR / "processed" / "gpt_drawings" / str(match_id)


def drawing_path(match_id: int, clip_id: str) -> Path:
    return drawings_dir(match_id) / f"{_safe_name(clip_id)}.jpg"


def points_path(match_id: int, clip_id: str) -> Path:
    return drawings_dir(match_id) / f"{_safe_name(clip_id)}.json"


def _safe_name(clip_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(clip_id))


def load_points(match_id: int, clip_id: str) -> Optional[Dict]:
    path = points_path(match_id, clip_id)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, ValueError):
        return None


def schema(choices: List[str]) -> Dict:
    player = {
        "type": "object",
        "properties": {"line": {"type": "integer"}, "x": {"type": "number"}, "y": {"type": "number"}},
        "required": ["line", "x", "y"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "frame": {"type": "integer"},
            "system_in_frame": {"type": "string", "enum": choices + [G.UNCLEAR]},
            "players": {"type": "array", "items": player},
            "off_screen": {"type": "integer"},
            "note": {"type": "string"},
        },
        "required": ["frame", "system_in_frame", "players", "off_screen", "note"],
        "additionalProperties": False,
    }


def main_interval(row: Dict, duration: float) -> Tuple[float, float]:
    """Clip times (s) where the reading's main structure holds (the whole clip for readings that
    give no times)."""
    raw = row.get("structures")
    try:
        items = json.loads(raw) if isinstance(raw, str) and raw.strip() else []
    except ValueError:
        items = []
    same = [it for it in items if G.lines_of(it.get("system", "")) == G.lines_of(row.get("system", ""))]
    if same:
        it = max(same, key=lambda it: float(it.get("to_s") or 0) - float(it.get("from_s") or 0))
        a, b = float(it.get("from_s") or 0.0), float(it.get("to_s") or duration)
        if b > a:
            return max(0.0, a), min(duration, b)
    return 0.0, duration


def candidate_times(a: float, b: float, n: int) -> List[float]:
    """`n` clip times evenly inside [a, b] (never at its edges)."""
    return [round(a + (b - a) * (j + 1) / (n + 1), 2) for j in range(int(n))]


def with_grid(jpeg: bytes, step: int) -> Tuple[bytes, Tuple[int, int]]:
    """The frame with a labelled pixel grid every `step` pixels (JPEG), and its size."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:  # Pillow before 10.1
        font = ImageFont.load_default()
    w, h = img.size
    for x in range(step, w, step):
        d.line([(x, 0), (x, h)], fill=(255, 255, 255, 70), width=1)
        d.rectangle([x + 2, 1, x + 34, 17], fill=(0, 0, 0, 150))
        d.text((x + 4, 2), str(x), fill=(255, 255, 255, 230), font=font)
    for y in range(step, h, step):
        d.line([(0, y), (w, y)], fill=(255, 255, 255, 70), width=1)
        d.rectangle([1, y + 2, 34, y + 18], fill=(0, 0, 0, 150))
        d.text((3, y + 3), str(y), fill=(255, 255, 255, 230), font=font)
    out = io.BytesIO()
    Image.alpha_composite(img.convert("RGBA"), over).convert("RGB").save(out, format="JPEG", quality=90)
    return out.getvalue(), (w, h)


def ordered(points: np.ndarray) -> np.ndarray:
    """The points of one line in order along it (its principal direction), to be linked."""
    if len(points) < 3:
        return points[np.lexsort((points[:, 0], points[:, 1]))] if len(points) == 2 else points
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return points[np.argsort(centred @ vt[0])]


def draw(jpeg: bytes, players: List[Dict], title: str, out: Path) -> Path:
    """Draw the lines of `players` (line, x, y in the frame's pixels) on the frame; save as JPEG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from PIL import Image

    rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    h, w = rgb.shape[:2]
    unit = w / 1920.0  # sizes are set for a 1920-pixel frame
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    halo = [pe.withStroke(linewidth=7 * unit, foreground="white", alpha=0.55)]
    lines = sorted({int(p["line"]) for p in players})
    legend = []
    for k in lines:
        colour = LINE_COLOURS[(k - 1) % len(LINE_COLOURS)]
        pts = np.array([[float(p["x"]), float(p["y"])] for p in players if int(p["line"]) == k])
        legend.append((k, len(pts), colour))
        path = ordered(pts)
        if len(path) > 1:
            ax.plot(path[:, 0], path[:, 1], color=colour, lw=3.6 * unit, alpha=0.95, path_effects=halo, zorder=3)
        for x, y in pts:
            ax.add_patch(Ellipse((x, y), 40 * unit, 14 * unit, fill=False, lw=2.6 * unit, color=colour, zorder=4))
    box = dict(boxstyle="round,pad=0.4", facecolor="black", alpha=0.6, edgecolor="none")
    ax.text(
        14 * unit, 14 * unit, title, color="white", fontsize=13 * unit, fontweight="bold", va="top", zorder=6, bbox=box
    )
    x0, renderer = 14 * unit, fig.canvas.get_renderer()
    for k, n, colour in legend:
        chip = dict(boxstyle="round,pad=0.35", facecolor=colour, alpha=0.85, edgecolor="none")
        t = ax.text(
            x0,
            h - 14 * unit,
            f"line {k}: {n}",
            color="white",
            fontsize=11 * unit,
            fontweight="bold",
            va="bottom",
            zorder=6,
            bbox=chip,
        )
        x0 += t.get_window_extent(renderer=renderer).width + 16 * unit
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, pil_kwargs={"quality": 90})
    plt.close(fig)
    return out


def clean_points(players: List[Dict], size: Tuple[int, int], n_lines: int) -> List[Dict]:
    """Points inside the frame, with a line between 1 and the number of lines of the structure."""
    w, h = size
    out = []
    for p in players or []:
        try:
            x, y, k = float(p["x"]), float(p["y"]), int(p["line"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= x <= w and 0 <= y <= h and 1 <= k <= max(1, n_lines):
            out.append({"line": k, "x": round(x, 1), "y": round(y, 1)})
    return out


def draw_reading(client, video_path: Path, task: G.ClipTask, row: Dict, st: Dict) -> Dict:
    """Ask the model for the drawing of one reading and draw it; returns what was saved."""
    t0 = time.time()
    system = G.lines_of(row["system"])
    duration = task.end_file_s - task.start_file_s
    a, b = main_interval(row, duration)
    times = candidate_times(a, b, int(st["draw_frames"]))
    timeout = float(st["ffmpeg_timeout_s"])
    frames = []
    for t in times:
        grid, size = with_grid(
            still(video_path, task.start_file_s + t, int(st["draw_width"]), st["jpeg_quality"], timeout),
            int(st["grid_step_px"]),
        )
        frames.append(grid)
    choices = G.structures(task.n_players)
    moment, rule = G.MOMENT_RULES.get(task.moment, (task.moment.replace("_", "-"), "organised attack"))
    direction = (
        ""
        if task.attacks_right is None
        else f"They attack towards the {'right' if task.attacks_right else 'left'} side of the screen. "
    )
    text = DRAW_TEXT.format(
        match=task.match,
        team=task.team,
        moment=moment,
        rule=rule,
        direction=direction,
        system=G.display(system),
        times=", ".join(f"{t:g}" for t in times),
        width=size[0],
        height=size[1],
        choices=", ".join(choices),
    )
    content = [{"type": "input_text", "text": text}]
    for i, f in enumerate(frames, 1):
        content.append({"type": "input_text", "text": f"Frame {i} ({times[i - 1]:g} s):"})
        content.append(
            {
                "type": "input_image",
                "detail": "high",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(f).decode(),
            }
        )
    resp = client.responses.create(
        model=st["model"],
        instructions=CONVENTIONS + "\n\n" + DRAW_TASK.format(step=int(st["grid_step_px"])),
        input=[{"role": "user", "content": content}],
        text={
            "format": {"type": "json_schema", "name": "structure_drawing", "schema": schema(choices), "strict": True}
        },
        reasoning={"effort": st["draw_effort"]},
        max_output_tokens=int(st["max_output_tokens"]),
        store=False,
    )
    usage = G.Usage()
    usage.add(G._get(resp, "usage"))
    if G._get(resp, "status") not in (None, "completed"):
        raise G.ReadingError("the drawing answer is incomplete")
    try:
        data = json.loads(G._get(resp, "output_text") or "")
    except json.JSONDecodeError:
        raise G.ReadingError("the drawing answer is not the JSON asked for") from None
    k = min(max(1, int(data.get("frame") or 1)), len(frames))
    n_lines = len(system) if system.isdigit() else 0
    players = clean_points(data.get("players"), size, n_lines)
    if not players:
        raise G.ReadingError("the drawing marks no player")
    full = still(video_path, task.start_file_s + times[k - 1], None, 2, timeout)
    from PIL import Image

    fw, fh = Image.open(io.BytesIO(full)).size
    sx, sy = fw / size[0], fh / size[1]
    scaled = [{"line": p["line"], "x": p["x"] * sx, "y": p["y"] * sy} for p in players]
    shown = G.lines_of(data.get("system_in_frame", G.UNCLEAR))
    off = int(data.get("off_screen") or 0)
    title = f"{task.team}  {G.display(system)}  ·  {moment}  ·  GPT drawing at {times[k - 1]:g} s of the clip"
    if shown != system:
        title += f"  ·  frame shows {G.display(shown)}"
    if off:
        title += f"  ·  {off} off screen"
    out = draw(full, scaled, title, drawing_path(task.match_id, task.clip_id))
    record = {
        "clip_id": task.clip_id,
        "system": system,
        "system_in_frame": shown,
        "frame_clip_s": times[k - 1],
        "frame_file_s": round(task.start_file_s + times[k - 1], 3),
        "players": players,
        "frame_size": list(size),
        "off_screen": off,
        "note": str(data.get("note", "")).strip(),
        "model": st["model"],
        "effort": st["draw_effort"],
        "version": DRAW_VERSION,
        "reading_prompt": row.get("prompt", ""),
        "input_tokens": usage.input,
        "cached_tokens": usage.cached,
        "cache_write_tokens": usage.written,
        "output_tokens": usage.output,
        "cost_usd": round(usage.cost(st), 4),
        "seconds": round(time.time() - t0, 1),
        "drawn_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image": out.name,
    }
    points_path(task.match_id, task.clip_id).write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def estimate_per_drawing(st: Dict) -> float:
    """Rough cost of one drawing: the frames at their size plus a short answer."""
    w = int(st["draw_width"])
    tokens_in = int(st["draw_frames"]) * w * (w * 9 / 16) / 1e6 * float(st["frame_tokens_per_megapixel"]) + 1500
    tokens_out = 1500
    return (tokens_in * st["price_input_per_m"] + tokens_out * st["price_output_per_m"]) / 1e6
