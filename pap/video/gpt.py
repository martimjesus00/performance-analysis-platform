"""The system of a clip read from the video by an OpenAI model (D-020).

This complements the system suggested from tracking (pap.analysis.clips). GPT-6.3 Astra watches the
clip itself through the Responses API `video_read` tool, with client execution: nothing is uploaded,
and pap.video.clip_video cuts the frames the model asks for from the match video on disk.

How a structure is read follows the analyst's rules (`RULES`). A system counts the outfield players,
without the goalkeeper, line by line from the team's own goal. The moment is the third where the
ball is. The analyst gave the next rules on 2026-12-24:
- the first line is defined by function: the players who stay behind the ball to build up or as
  balance (rest defence), a full-back or midfielder doing that job included, even a little higher;
- a player forms a line of his own only when he is clearly alone between two lines;
- players off screen are placed from the context, and 'unclear' is kept for clips where too many
  are off screen to place them;
- when the structure changes during the clip (a full-back joining the front line as the ball goes
  into the box), both structures are given, each with the clip times when it holds.

The structures offered are those of the review page, with shape variants of the same lines merged.
Clips the analyst labelled come first as examples of his criterion: a few frames of each and his
label. A clip is never its own example. A labelled clip only gets examples from the other half of
the labelled clips (`folds`), so accuracy is always measured on clips that were not examples.

Every reading is appended to data/labels/<match>_gpt_systems.csv (git-ignored). Each row keeps the
model, the prompt version, the examples, the frames read, the tokens used and their estimated cost
(at the prices in the 'gpt' settings; the OpenAI dashboard has the billed amount). The latest
successful reading of a clip is its reading. `evaluate` compares readings with the analyst's labels
and with the tracking suggestion.

The API key comes from OPENAI_API_KEY in the .env file (scripts/set_openai_key.sh), never from code,
settings or logs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from pap import config
from pap.analysis import formations as F
from pap.review import labels as L
from pap.video.clip_video import ClipVideo, probe

UNCLEAR = L.UNCLEAR
VIDEO_ID = "clip"  # the model sees one video per request
CALLS = ("video_metadata_call", "video_read_call")
MOMENTS = ("build_up", "progression", "finishing")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-*.]{6,}")
MAX_STRUCTURES = 2  # the analyst's rule: the structure, and the one it changes into
MOMENT_RULES = {
    "build_up": ("build-up", "the ball is in their own third"),
    "progression": ("progression", "the ball is in the middle third"),
    "finishing": ("finishing", "the ball is in the final third, the one they attack"),
}
RULES = """You assist a football performance analyst by reading, from TV broadcast footage, the \
structure (system) of the team in possession during its organised attack.

How the analyst reads a structure:
- Count the team's outfield players, without the goalkeeper, line by line from their own goal \
towards the goal they attack: 3-2-5 means three players in the first line, two in the second and \
five in the last.
- The first line is defined by function, not by height: it holds the players who stay behind the \
ball to build up or as balance (rest defence), that is the centre-backs and any full-back or \
midfielder doing that job, even when he stands a little higher than them.
- A player forms a line of his own only when he is clearly alone between two lines, for example a \
No. 10 well ahead of the midfielders. A player slightly ahead of or behind a line belongs to the \
nearest line.
- Players off screen: place them from the context (the visible players, the ball, the phase of play, \
where they must be), as the analyst does. Answer "unclear" when too many players are off screen to \
place them from the context.
- If the structure changes during the clip, for example a full-back or a midfielder joins the front \
line as the ball goes into the box, give both structures in time order, each with the clip times \
(in seconds) when it holds. Otherwise give one structure for the whole clip.
- Readings by the analyst of other clips may come first, as examples of his criterion: follow it.

Tell the two teams apart by their kits. Use the video_read tool to watch the clip: look at the \
whole clip sparsely first, then look closer (a shorter interval, a higher rate or a crop) where it \
helps.

Answer with the JSON object only: structures (one, or two in time order, each with system, a \
structure from the list or "unclear", from_s, to_s and a short note on what defines it), \
confidence (0 to 1), players_seen (the most outfield players of the team visible at the same time), \
inferred_players (how many you placed from the context) and reason (one or two sentences)."""
EXAMPLES_INTRO = "Examples of the analyst's readings (other clips of this match):"
EXAMPLE_TEXT = (
    "Example {i}: {team}, {moment} ({rule}), attacking towards the {side} side of the screen; frames at {times} s "
    "of a {seconds} s clip. The analyst's reading: {label}."
)
UNCLEAR_EXAMPLE = "unclear (the structure cannot be told, even from the context)"
CLIP_TEXT = """The clip to read is the video. Match: {match}. {team} have the ball in their organised \
attack, in the {moment} ({rule}). {direction}{team} have {players} outfield players on the pitch. The clip \
lasts {seconds} s; you can read at most {frames} frames in total, at no more than {fps} frames per second.

Structures to choose from: {choices}."""
PROMPT_VERSION = (
    "v3-" + hashlib.sha256("\n".join((RULES, EXAMPLES_INTRO, EXAMPLE_TEXT, CLIP_TEXT)).encode()).hexdigest()[:8]
)
COLUMNS = [
    "clip_id",
    "match_id",
    "team_id",
    "moment",
    "start_file_s",
    "end_file_s",
    "system",
    "second_choice",
    "confidence",
    "players_seen",
    "best_moment_s",
    "reason",
    "model",
    "effort",
    "prompt",
    "frames_read",
    "turns",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
    "seconds",
    "error",
    "read_at",
    "structures",
    "inferred_players",
    "examples",
    "cache_write_tokens",
]


class GptUnavailable(RuntimeError):
    """The OpenAI client cannot be made (no key, no SDK)."""


class ReadingError(RuntimeError):
    """The model did not give a usable answer."""


def settings() -> Dict:
    """The 'gpt' settings, as a copy (a run may ask for another reasoning effort)."""
    return {
        "model": config.get("gpt", "model"),
        "reasoning_effort": config.get("gpt", "reasoning_effort"),
        "max_frames_per_clip": config.get("gpt", "max_frames_per_clip"),
        "max_fps": config.get("gpt", "max_fps"),
        "frame_max_width": config.get("gpt", "frame_max_width"),
        "jpeg_quality": config.get("gpt", "jpeg_quality"),
        "max_turns": config.get("gpt", "max_turns"),
        "max_output_tokens": config.get("gpt", "max_output_tokens"),
        "timeout_s": config.get("gpt", "timeout_s"),
        "max_retries": config.get("gpt", "max_retries"),
        "workers": config.get("gpt", "workers"),
        "ffmpeg_timeout_s": config.get("gpt", "ffmpeg_timeout_s"),
        "examples_per_request": config.get("gpt", "examples_per_request"),
        "example_frames": config.get("gpt", "example_frames"),
        "draw": config.get("gpt", "draw"),
        "draw_frames": config.get("gpt", "draw_frames"),
        "draw_width": config.get("gpt", "draw_width"),
        "grid_step_px": config.get("gpt", "grid_step_px"),
        "draw_effort": config.get("gpt", "draw_effort"),
        "mode": config.get("gpt", "mode"),
        "quick_frames": config.get("gpt", "quick_frames"),
        "quick_example_frames": config.get("gpt", "quick_example_frames"),
        "batch_discount": config.get("gpt", "batch_discount"),
        "batch_max_mb": config.get("gpt", "batch_max_mb"),
        "cache_ttl": config.get("gpt", "cache_ttl"),
        "upload_part_mb": config.get("gpt", "upload_part_mb"),
        "price_input_per_m": config.get("gpt", "price_input_per_m"),
        "price_cached_input_per_m": config.get("gpt", "price_cached_input_per_m"),
        "price_cache_write_30m_per_m": config.get("gpt", "price_cache_write_30m_per_m"),
        "price_cache_write_12h_per_m": config.get("gpt", "price_cache_write_12h_per_m"),
        "price_output_per_m": config.get("gpt", "price_output_per_m"),
        "frame_tokens_per_megapixel": config.get("gpt", "frame_tokens_per_megapixel"),
    }


def safe(text) -> str:
    """`text` with anything that looks like an API key masked (for messages and logs)."""
    return KEY_RE.sub("sk-…", str(text))


def lines_of(name) -> str:
    """The line counts of a system name or display ('3412flat', '3-4-1-2' -> '3412'); 'unclear' stays."""
    name = str(name)
    digits = "".join(c for c in name if c.isdigit())
    return digits if digits else name.strip().lower()


def display(lines: str) -> str:
    return "-".join(lines) if lines.isdigit() else lines


def structures(n_players: int) -> List[str]:
    """Structures offered for `n_players` outfield players, as '3-2-5': in-possession ones first,
    then the line-up formations; shape variants with the same lines ('flat') are one structure."""
    names, _, _ = F.templates(int(n_players))
    ip = ["".join(map(str, x)) for x in F.in_possession_structures(int(n_players))]
    rest = sorted({lines_of(k) for k in names} - set(ip), key=lambda k: display(k))
    return [display(k) for k in ip + rest]


def schema(choices: List[str]) -> Dict:
    phase = {
        "type": "object",
        "properties": {
            "system": {"type": "string", "enum": choices + [UNCLEAR]},
            "from_s": {"type": "number"},
            "to_s": {"type": "number"},
            "note": {"type": "string"},
        },
        "required": ["system", "from_s", "to_s", "note"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "structures": {"type": "array", "items": phase},
            "confidence": {"type": "number"},
            "players_seen": {"type": "integer"},
            "inferred_players": {"type": "integer"},
            "reason": {"type": "string"},
        },
        "required": ["structures", "confidence", "players_seen", "inferred_players", "reason"],
        "additionalProperties": False,
    }


@dataclass
class ClipTask:
    """What the model needs to know about one clip."""

    clip_id: str
    match_id: int
    team_id: int
    team: str
    match: str
    moment: str
    n_players: int
    start_file_s: float
    end_file_s: float
    attacks_right: Optional[bool] = None


def clip_text(task: ClipTask, video: ClipVideo, choices: List[str]) -> str:
    moment, rule = MOMENT_RULES.get(task.moment, (task.moment.replace("_", "-"), "organised attack"))
    direction = (
        ""
        if task.attacks_right is None
        else f"They attack towards the {'right' if task.attacks_right else 'left'} side of the screen. "
    )
    return CLIP_TEXT.format(
        match=task.match,
        team=task.team,
        moment=moment,
        rule=rule,
        direction=direction,
        players=task.n_players,
        choices=", ".join(choices),
        seconds=f"{video.duration:g}",
        frames=video.max_frames,
        fps=f"{video.max_fps:g}",
    )


def example_text(i: int, task: ClipTask, label: str, times: List[float], seconds: float) -> str:
    moment, rule = MOMENT_RULES.get(task.moment, (task.moment.replace("_", "-"), "organised attack"))
    side = "right" if task.attacks_right else "left" if task.attacks_right is not None else "unknown"
    lab = lines_of(label)
    return EXAMPLE_TEXT.format(
        i=i,
        team=task.team,
        moment=moment,
        rule=rule,
        side=side,
        times=", ".join(f"{t:.1f}" for t in times),
        seconds=f"{seconds:g}",
        label=UNCLEAR_EXAMPLE if lab == UNCLEAR else display(lab),
    )


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def answer_call(call, video: ClipVideo) -> Dict:
    """The input item that answers one metadata or read call of the model."""
    call_id = _get(call, "call_id")
    if _get(call, "type") == "video_metadata_call":
        return {
            "type": "video_metadata_call_output",
            "call_id": call_id,
            "execution": "client",
            "output": video.metadata(),
        }
    frames = _get(call, "frames") or {}
    size, crop = _get(frames, "size"), _get(frames, "crop")
    as_dict = lambda o, keys: None if o is None else {k: _get(o, k) for k in keys}  # noqa: E731
    try:
        output = video.read(
            float(_get(call, "start_seconds") or 0.0),
            float(_get(call, "end_seconds") or video.duration),
            float(_get(frames, "fps") or 0.0),
            size=as_dict(size, ("width", "height")),
            crop=as_dict(crop, ("x", "y", "width", "height")),
            modalities=_get(call, "modalities") or ["frames"],
        )
    except (RuntimeError, OSError, ValueError):
        output = "The frames of that interval could not be read."
    return {
        "type": "video_read_call_output",
        "call_id": call_id,
        "execution": "client",
        "status": "completed",
        "output": output,
    }


class Usage:
    """Tokens over the requests of one reading (each request bills its whole input). Input tokens are
    billed once each: read from the prompt cache, written to it (30-minute or 12-hour lifetime) or
    neither."""

    def __init__(self):
        self.input = self.cached = self.output = self.reasoning = 0
        self.written = self.written_12h = 0

    def add(self, usage) -> None:
        if usage is None:
            return
        details = _get(usage, "input_tokens_details")
        self.input += int(_get(usage, "input_tokens", 0) or 0)
        self.output += int(_get(usage, "output_tokens", 0) or 0)
        self.cached += int(_get(details, "cached_tokens", 0) or 0)
        self.written += int(_get(details, "cache_write_tokens", 0) or 0)
        self.written_12h += int(_get(_get(details, "cache_write_tokens_details"), "ttl_12h_tokens", 0) or 0)
        self.reasoning += int(_get(_get(usage, "output_tokens_details"), "reasoning_tokens", 0) or 0)

    def cost(self, st: Dict) -> float:
        per_m = 1e6
        written_12h = min(self.written_12h, self.written)
        fresh = max(0, self.input - self.cached - self.written)
        return (
            fresh * st["price_input_per_m"]
            + self.cached * st["price_cached_input_per_m"]
            + (self.written - written_12h) * st["price_cache_write_30m_per_m"]
            + written_12h * st["price_cache_write_12h_per_m"]
            + self.output * st["price_output_per_m"]
        ) / per_m


def parse_structures(data: Dict, choices: List[str], duration: float) -> List[Dict]:
    """The structures of an answer, checked: one or two, from the list, in time order (each clipped
    to the clip); with more than two, the two that hold longest are kept."""
    items = data.get("structures") or []
    if not items:
        raise ReadingError("the answer gives no structure")
    out = []
    for it in items:
        system = it.get("system")
        if system not in choices + [UNCLEAR]:
            raise ReadingError(f"the answer names a structure outside the list: {system!r}")
        a = min(max(0.0, float(it.get("from_s") or 0.0)), duration)
        b = min(max(a, float(it.get("to_s") if it.get("to_s") is not None else duration)), duration)
        out.append(
            {
                "system": lines_of(system),
                "from_s": round(a, 2),
                "to_s": round(b, 2),
                "note": str(it.get("note", "")).strip(),
            }
        )
    if len(out) > MAX_STRUCTURES:
        keep = sorted(sorted(range(len(out)), key=lambda i: out[i]["from_s"] - out[i]["to_s"])[:MAX_STRUCTURES])
        out = [out[i] for i in keep]
    return out


def main_structure(items: List[Dict]) -> Dict:
    """The structure that holds longest (the first one on a tie)."""
    return max(items, key=lambda it: (it["to_s"] - it["from_s"], -items.index(it)))


def read_clip(
    client,
    task: ClipTask,
    video: ClipVideo,
    st: Optional[Dict] = None,
    examples: Optional[List[Dict]] = None,
    example_ids: Tuple[str, ...] = (),
) -> Dict:
    """Let the model watch `video` (after the analyst's `examples`, input items) and return the
    reading as a results row (no `error`)."""
    st = st or settings()
    t0 = time.time()
    choices = structures(task.n_players)
    common = {
        "model": st["model"],
        "instructions": RULES,  # not carried over by previous_response_id: sent with every request
        "tools": [{"type": "video_read", "execution": "client"}],
        "text": {
            "format": {"type": "json_schema", "name": "system_reading", "schema": schema(choices), "strict": True}
        },
        "reasoning": {"effort": st["reasoning_effort"]},
        "max_output_tokens": int(st["max_output_tokens"]),
        "store": True,  # client reads continue with previous_response_id
    }
    content = ([{"type": "input_text", "text": EXAMPLES_INTRO}] + list(examples)) if examples else []
    content += [
        {"type": "input_video_reference", "execution": "client", "video_id": VIDEO_ID},
        {"type": "input_text", "text": clip_text(task, video, choices)},
    ]
    usage = Usage()
    resp = client.responses.create(input=[{"role": "user", "content": content}], **common)
    usage.add(_get(resp, "usage"))
    turns = 1
    while True:
        calls = [
            it for it in (_get(resp, "output") or []) if _get(it, "type") in CALLS and _get(it, "execution") != "server"
        ]
        if not calls:
            break
        if turns >= int(st["max_turns"]):
            raise ReadingError(f"the model was still reading the video after {turns} requests")
        outputs = [answer_call(c, video) for c in calls]
        resp = client.responses.create(previous_response_id=_get(resp, "id"), input=outputs, **common)
        usage.add(_get(resp, "usage"))
        turns += 1
    status = _get(resp, "status")
    if status not in (None, "completed"):
        why = _get(_get(resp, "incomplete_details"), "reason") or status
        raise ReadingError(f"the answer is incomplete ({why})")
    try:
        data = json.loads(_get(resp, "output_text") or "")
    except json.JSONDecodeError:
        raise ReadingError("the answer is not the JSON asked for") from None
    items = parse_structures(data, choices, video.duration)
    main = main_structure(items)
    return {
        "clip_id": task.clip_id,
        "match_id": task.match_id,
        "team_id": task.team_id,
        "moment": task.moment,
        "start_file_s": round(task.start_file_s, 3),
        "end_file_s": round(task.end_file_s, 3),
        "system": main["system"],
        "second_choice": "",
        "confidence": data.get("confidence"),
        "players_seen": data.get("players_seen"),
        "best_moment_s": main["from_s"],
        "reason": str(data.get("reason", "")).strip(),
        "model": st["model"],
        "effort": st["reasoning_effort"],
        "prompt": PROMPT_VERSION,
        "frames_read": video.frames_read,
        "turns": turns,
        "input_tokens": usage.input,
        "cached_tokens": usage.cached,
        "cache_write_tokens": usage.written,
        "output_tokens": usage.output,
        "reasoning_tokens": usage.reasoning,
        "cost_usd": round(usage.cost(st), 4),
        "seconds": round(time.time() - t0, 1),
        "error": "",
        "read_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "structures": json.dumps(items, ensure_ascii=False),
        "inferred_players": data.get("inferred_players"),
        "examples": ";".join(example_ids),
    }


def failed_row(task: ClipTask, st: Dict, error) -> Dict:
    row = {k: "" for k in COLUMNS}
    row.update(
        {
            "clip_id": task.clip_id,
            "match_id": task.match_id,
            "team_id": task.team_id,
            "moment": task.moment,
            "start_file_s": round(task.start_file_s, 3),
            "end_file_s": round(task.end_file_s, 3),
            "model": st["model"],
            "effort": st["reasoning_effort"],
            "prompt": PROMPT_VERSION,
            "error": safe(f"{type(error).__name__}: {error}")[:500],
            "read_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    return row


# ----------------------------------------------------------------------------- results file
def results_path(match_id: int) -> Path:
    return config.DATA_DIR / "labels" / f"{match_id}_gpt_systems.csv"


_WRITE_LOCK = threading.Lock()


def save_reading(path: Path, row: Dict) -> None:
    """Append a row; a file written with fewer columns (an earlier version) gets the new ones first."""
    path = Path(path)
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            if header != COLUMNS:
                old = pd.read_csv(path, dtype=str, keep_default_na=False)
                old.reindex(columns=COLUMNS, fill_value="").to_csv(path, index=False)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in COLUMNS})


def load_readings(path: Path, successful: bool = True, latest: bool = True) -> pd.DataFrame:
    """The latest reading of every clip (the latest successful one by default); every row with
    `latest=False`."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype={"clip_id": str, "system": str, "second_choice": str, "error": str, "prompt": str})
    df = df.reindex(columns=COLUMNS)
    df["error"] = df["error"].fillna("")
    if successful:
        df = df[df["error"] == ""]
    return df.drop_duplicates("clip_id", keep="last").reset_index(drop=True) if latest else df.reset_index(drop=True)


def structure_lines(row) -> List[str]:
    """Lines of every structure of a reading (the main system for readings without structures)."""
    raw = row.get("structures") if isinstance(row, dict) else row["structures"]
    try:
        items = json.loads(raw) if isinstance(raw, str) and raw.strip() else []
    except json.JSONDecodeError:
        items = []
    found = [lines_of(it.get("system", "")) for it in items if isinstance(it, dict)]
    return found or [lines_of(row["system"])]


# ----------------------------------------------------------------------------- comparison with labels
def evaluate(readings: pd.DataFrame, labels: pd.DataFrame) -> Dict:
    """How often the reading gives the analyst's system, beside the tracking suggestion on the
    same clips. Systems are compared by their lines ('3-4-1-2 flat' is 3-4-1-2). The main structure
    is the one that holds longest; 'any' also counts a clip where the analyst's system is the other
    structure the model saw. A clip the analyst found unclear counts apart: did the model too?"""
    readings = readings.reindex(columns=COLUMNS)
    m = labels.merge(readings, on="clip_id", how="inner", suffixes=("", "_gpt"))
    if m.empty:
        return {"clips": 0}
    lab = m["label"].map(lines_of)
    gpt = m["system"].map(lines_of)
    sug = m["suggested"].map(lines_of)
    anyof = pd.Series([lab[i] in structure_lines(r) for i, r in m.iterrows()], index=m.index)
    judged = lab != UNCLEAR

    def rate(mask_right, mask_all):
        n, k = int(mask_all.sum()), int((mask_right & mask_all).sum())
        return {"right": k, "of": n, "rate": round(k / n, 3) if n else None}

    by_moment = {}
    for moment, g in m[judged].groupby("moment"):
        idx = g.index
        by_moment[str(moment)] = {
            "gpt": rate(gpt[idx] == lab[idx], judged[idx]),
            "tracking": rate(sug[idx] == lab[idx], judged[idx]),
        }
    answered = judged & (gpt != UNCLEAR)
    wrong = m[judged & (gpt != lab)]
    pairs = (
        wrong.assign(lab=lab[wrong.index], gpt=gpt[wrong.index])
        .groupby(["lab", "gpt"])
        .size()
        .sort_values(ascending=False)
    )
    return {
        "clips": int(len(m)),
        "gpt": rate(gpt == lab, judged),
        "gpt_any": rate(anyof, judged),
        "gpt_when_it_answers": rate(gpt == lab, answered),
        "tracking": rate(sug == lab, judged),
        "unclear_labels": {"clips": int((~judged).sum()), "gpt_unclear_too": int(((gpt == UNCLEAR) & ~judged).sum())},
        "gpt_unclear_on_labelled_systems": int(((gpt == UNCLEAR) & judged).sum()),
        "by_moment": by_moment,
        "confusions": [
            {"label": display(a), "gpt": display(b), "clips": int(n)} for (a, b), n in pairs.head(10).items()
        ],
        "cost_usd": round(float(pd.to_numeric(m["cost_usd"], errors="coerce").fillna(0).sum()), 2),
    }


def evaluate_versions(path: Path, labels: pd.DataFrame) -> Dict[str, Dict]:
    """`evaluate` for each prompt version in the results file (the latest reading of each clip per version)."""
    rows = load_readings(path, latest=False)
    out = {}
    for version, g in rows.groupby("prompt", sort=False):
        out[str(version)] = evaluate(g.drop_duplicates("clip_id", keep="last"), labels)
    return out


# ----------------------------------------------------------------------------- the analyst's examples
def folds(labels: pd.DataFrame) -> Dict[str, int]:
    """Each labelled clip in one of two halves, alternating in time order within each moment (and
    within the clips found unclear), so that both halves have every moment."""
    out: Dict[str, int] = {}
    if labels is None or labels.empty:
        return out
    lab = labels.sort_values("start_video_s")
    group = lab["label"].map(lambda x: UNCLEAR if lines_of(x) == UNCLEAR else None).fillna(lab["moment"])
    for _, g in lab.groupby(group, sort=True):
        for i, cid in enumerate(g["clip_id"]):
            out[str(cid)] = i % 2
    return out


def pick_examples(labels: pd.DataFrame, clip_id: str, n: int) -> pd.DataFrame:
    """Up to `n` labelled clips as examples for `clip_id`: never the clip itself, and for a labelled
    clip only clips of the other half; clips with a system taken in turn from each moment (in time
    order), and one clip found unclear when there is one."""
    if labels is None or labels.empty or n <= 0:
        return pd.DataFrame(columns=L.LABEL_COLUMNS)
    half = folds(labels)
    pool = labels[labels["clip_id"] != clip_id]
    if clip_id in half:
        pool = pool[pool["clip_id"].map(half) != half[clip_id]]
    pool = pool.sort_values("start_video_s")
    unclear = pool[pool["label"].map(lines_of) == UNCLEAR]
    systems = pool[pool["label"].map(lines_of) != UNCLEAR]
    room = n - (1 if len(unclear) and n > 1 else 0)
    queues = [list(systems[systems["moment"] == m].index) for m in MOMENTS]
    queues.append([i for i in systems.index if systems.loc[i, "moment"] not in MOMENTS])
    picked = []
    while len(picked) < room and any(queues):
        for q in queues:
            if q and len(picked) < room:
                picked.append(q.pop(0))
    if len(unclear) and len(picked) < n:
        picked.append(unclear.index[0])
    return pool.loc[picked]


# ----------------------------------------------------------------------------- clips of a match
def period_at(md, video_s: float) -> Optional[str]:
    """The period being played at `video_s` (that of the last event at or before it)."""
    ev = md.events[["period", "video_s"]].dropna().sort_values("video_s")
    if not len(ev):
        return None
    before = ev[ev["video_s"] <= video_s]
    return str((before.iloc[-1] if len(before) else ev.iloc[0])["period"])


def attacks_right(md, team_id: int, period: Optional[str]) -> Optional[bool]:
    """Does the team attack towards the right of the broadcast picture in `period`? (None: unknown)."""
    l2r = dict(getattr(md.tracking, "l2r", None) or {}) if md.tracking is not None else {}
    l2r = l2r or dict(md.directions or {})
    if period not in l2r:
        return None
    return int(l2r[period]) == int(team_id)


def match_title(md) -> str:
    names = [md.team_name(int(t)) for t in md.teams]
    return " vs ".join(names) + (f", {md.competition.split(' (')[0]}" if md.competition else "")


def make_task(md, clip: Dict, extension=(0.0, 0.0)) -> ClipTask:
    """A task for a clip row (pap.analysis.clips columns, or a label row with its video times)."""
    team_id = int(clip["team_id"])
    before, after = extension
    start_video, end_video = float(clip["start_video_s"]), float(clip["end_video_s"])
    start_file = float(clip["start_file_s"]) if "start_file_s" in clip else float(md.file_time(start_video))
    end_file = float(clip["end_file_s"]) if "end_file_s" in clip else float(md.file_time(end_video))
    period = clip.get("period") or period_at(md, start_video)
    n = clip.get("n_players")
    if n is None or (isinstance(n, float) and math.isnan(n)):
        n = sum(int(c) for c in lines_of(clip.get("suggested", "")) if c.isdigit()) or F.OUTFIELD_MAX
    return ClipTask(
        clip_id=str(clip["clip_id"]),
        match_id=int(md.match_id),
        team_id=team_id,
        team=md.team_name(team_id),
        match=match_title(md),
        moment=str(clip["moment"]),
        n_players=int(n),
        start_file_s=max(0.0, start_file - float(before)),
        end_file_s=end_file + float(after),
        attacks_right=attacks_right(md, team_id, period),
    )


def task_from_reading(md, row: Dict) -> ClipTask:
    """The task of a reading made before (its window is in the results file), e.g. to draw it."""
    start, end = float(row["start_file_s"]), float(row["end_file_s"])
    team_id = int(row["team_id"])
    n = sum(int(c) for c in lines_of(row.get("system", "")) if c.isdigit()) or F.OUTFIELD_MAX
    period = period_at(md, float(md.tracking_time(start)))
    return ClipTask(
        clip_id=str(row["clip_id"]),
        match_id=int(md.match_id),
        team_id=team_id,
        team=md.team_name(team_id),
        match=match_title(md),
        moment=str(row["moment"]),
        n_players=int(n),
        start_file_s=start,
        end_file_s=end,
        attacks_right=attacks_right(md, team_id, period),
    )


class Reader:
    """Reads clips of one match with the model: the video, the settings, the analyst's labels (the
    examples) and the results file."""

    def __init__(
        self,
        md,
        video: Optional[Path] = None,
        client=None,
        st: Optional[Dict] = None,
        labels_file: Optional[Path] = None,
        examples: bool = True,
    ):
        self.md = md
        self.st = st or settings()
        self.video = Path(video) if video else (Path(md.video_path) if md.video_path else None)
        self.path = results_path(md.match_id)
        self.labels_file = Path(labels_file) if labels_file else L.labels_path(md.match_id)
        self.use_examples = examples and int(self.st["examples_per_request"]) > 0
        self._client = client
        self._source = None
        self._frames: Dict[Tuple, List[Dict]] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def task(self, clip: Dict, extension=(0.0, 0.0)) -> ClipTask:
        return make_task(self.md, clip, extension)

    def unavailable(self) -> Optional[str]:
        """Why clips cannot be read here (None: they can)."""
        if self.video is None or not self.video.exists():
            return "no video file for this match"
        if self._client is None and not os.environ.get("OPENAI_API_KEY", "").strip():
            return "OPENAI_API_KEY is not set (run scripts/set_openai_key.sh)"
        return None

    def client(self):
        if self._client is None:
            self._client = make_client(self.st)
        return self._client

    def _video(self, task: ClipTask, max_frames: int, max_fps: float) -> ClipVideo:
        if self._source is None:
            w, h, fps = probe(self.video, self.st["ffmpeg_timeout_s"])
            self._source = ((w, h), fps)
        size, fps = self._source
        return ClipVideo(
            self.video,
            task.start_file_s,
            task.end_file_s,
            size,
            fps,
            int(self.st["frame_max_width"]),
            int(max_frames),
            float(max_fps),
            int(self.st["jpeg_quality"]),
            float(self.st["ffmpeg_timeout_s"]),
        )

    def clip_video(self, task: ClipTask) -> ClipVideo:
        return self._video(task, self.st["max_frames_per_clip"], self.st["max_fps"])

    def example_items(self, clip_id: str, n_frames: Optional[int] = None) -> Tuple[List[Dict], Tuple[str, ...]]:
        """Input items showing the analyst's readings of other clips (text and `n_frames` frames of
        each, gpt.example_frames by default), and their ids."""
        if not self.use_examples:
            return [], ()
        labels = L.load_labels(self.labels_file)
        chosen = pick_examples(labels, clip_id, int(self.st["examples_per_request"]))
        if chosen.empty:
            return [], ()
        ext = L.load_extensions(L.extensions_path(self.md.match_id))
        items, ids = [], []
        k = int(n_frames or self.st["example_frames"])
        for i, row in enumerate(chosen.to_dict("records"), 1):
            task = self.task(row, ext.get(row["clip_id"], (0.0, 0.0)))
            key = (task.clip_id, task.start_file_s, task.end_file_s, k)
            with self._guard:
                frames = self._frames.get(key)
            if frames is None:
                video = self._video(task, k, math.inf)
                d = video.duration
                got = video.read(d / (2 * k), d, k / d)
                frames = got["frames"] if isinstance(got, dict) else []
                with self._guard:
                    self._frames[key] = frames
            if not frames:
                continue
            times = [f["timestamp_seconds"] for f in frames]
            items.append(
                {
                    "type": "input_text",
                    "text": example_text(i, task, row["label"], times, round(task.end_file_s - task.start_file_s, 1)),
                }
            )
            items += [{"type": "input_image", "detail": "high", "image_url": f["image_url"]} for f in frames]
            ids.append(task.clip_id)
        return items, tuple(ids)

    def read(self, task: ClipTask) -> Dict:
        """Read one clip, append the row (a failed reading too) and return it."""
        with self._guard:
            lock = self._locks.setdefault(task.clip_id, threading.Lock())
        with lock:
            try:
                examples, ids = self.example_items(task.clip_id)
                row = read_clip(self.client(), task, self.clip_video(task), self.st, examples, ids)
            except GptUnavailable:
                raise
            except Exception as e:  # noqa: BLE001 (API, network and model errors are kept in the file)
                row = failed_row(task, self.st, e)
            save_reading(self.path, row)
            return row

    def draw(self, task: ClipTask, row: Dict) -> Dict:
        """The model's drawing of a reading (pap.video.gpt_draw); a failure is kept in the points file."""
        from pap.video import gpt_draw as D

        try:
            return D.draw_reading(self.client(), self.video, task, row, self.st)
        except GptUnavailable:
            raise
        except Exception as e:  # noqa: BLE001 (API, network, ffmpeg and model errors are kept)
            record = {
                "clip_id": task.clip_id,
                "error": safe(f"{type(e).__name__}: {e}")[:500],
                "version": D.DRAW_VERSION,
            }
            path = D.points_path(task.match_id, task.clip_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1), encoding="utf-8")
            return record

    def read_quick(self, task: ClipTask) -> Dict:
        """Read and draw one clip in one request (pap.video.gpt_quick); the row is appended."""
        from pap.video import gpt_quick as Q

        with self._guard:
            lock = self._locks.setdefault(task.clip_id, threading.Lock())
        with lock:
            try:
                row = Q.read_quick(self.client(), self, task, self.st)
            except GptUnavailable:
                raise
            except Exception as e:  # noqa: BLE001 (API, network and model errors are kept in the file)
                row = failed_row(task, self.st, e)
                row["prompt"] = Q.QUICK_VERSION
            save_reading(self.path, row)
            return row

    def read_and_draw(self, task: ClipTask) -> Dict:
        """Read a clip and, when the reading names a system and drawings are on, draw it; the row
        gets `drawing` (the points file's record). In quick mode both come from one request."""
        if self.st.get("mode") == "quick":
            return self.read_quick(task)
        row = self.read(task)
        if self.st["draw"] and not row.get("error") and lines_of(row.get("system", UNCLEAR)) != UNCLEAR:
            row = {**row, "drawing": self.draw(task, row)}
        return row

    def read_many(
        self, tasks: List[ClipTask], progress: Optional[Callable[[int, Dict], None]] = None, job=None
    ) -> List[Dict]:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        job = job or self.read_and_draw
        rows = []
        with ThreadPoolExecutor(max_workers=max(1, int(self.st["workers"]))) as pool:
            futures = {pool.submit(job, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                rows.append(row)
                if progress:
                    progress(i, row)
        return rows


def make_client(st: Dict):
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise GptUnavailable("OPENAI_API_KEY is not set: run scripts/set_openai_key.sh")
    try:
        from openai import OpenAI
    except ImportError:
        raise GptUnavailable("the openai package is missing: pip install -r requirements.txt") from None
    return OpenAI(api_key=key, timeout=float(st["timeout_s"]), max_retries=int(st["max_retries"]))


def check(client=None, st: Optional[Dict] = None) -> str:
    """A free call that proves the key works and the model is open to this account."""
    st = st or settings()
    client = client or make_client(st)
    return str(_get(client.models.retrieve(st["model"]), "id"))


def frame_tokens_at(width: int, st: Dict) -> float:
    """Input tokens of one 16:9 frame `width` pixels wide, for estimates."""
    return int(width) * (int(width) * 9 / 16) / 1e6 * float(st["frame_tokens_per_megapixel"])


def frame_tokens(st: Dict) -> float:
    """Input tokens of one frame at the largest size the agent reading uses, for estimates."""
    return frame_tokens_at(int(st["frame_max_width"]), st)


def estimate(
    n_clips: int,
    seconds: float,
    st: Dict,
    measured: Optional[pd.Series] = None,
    extra_frames_per_clip: float = 0.0,
    extra_output_tokens_per_clip: float = 0.0,
) -> Dict:
    """Expected cost of reading `n_clips` clips of `seconds` in all. From earlier readings when there
    are some, plus what those readings did not have: `extra_frames_per_clip` (e.g. example frames,
    each sent about twice over the requests and counted at the full input price) and
    `extra_output_tokens_per_clip` (e.g. more reasoning); else from the frame budget (frames of the
    largest size, each sent about twice, plus the answer)."""
    measured = pd.to_numeric(measured, errors="coerce").dropna() if measured is not None else pd.Series(dtype=float)
    extra = (
        2 * extra_frames_per_clip * frame_tokens(st) * st["price_input_per_m"]
        + extra_output_tokens_per_clip * st["price_output_per_m"]
    ) / 1e6
    if len(measured):
        per_clip = float(measured.mean()) + extra
        added = [
            w
            for w, x in (
                ("the example frames", extra_frames_per_clip),
                ("more reasoning", extra_output_tokens_per_clip),
            )
            if x
        ]
        basis = f"mean of {len(measured)} earlier readings" + (" plus " + " and ".join(added) if added else "")
        return {"per_clip": round(per_clip, 3), "total": round(per_clip * n_clips, 2), "basis": basis}
    frames = min(float(st["max_frames_per_clip"]) * n_clips, seconds * float(st["max_fps"]))
    tokens_in = frames * frame_tokens(st) * 2
    tokens_out = n_clips * float(st["max_output_tokens"]) / 4
    total = (tokens_in * st["price_input_per_m"] + tokens_out * st["price_output_per_m"]) / 1e6 + extra * n_clips
    return {"per_clip": round(total / max(1, n_clips), 3), "total": round(total, 2), "basis": "frame budget (rough)"}
