"""The system of a clip read from the video by an OpenAI model (D-020).

This complements the system suggested from tracking (pap.analysis.clips). GPT-6.3 Astra watches the
clip itself through the Responses API `video_read` tool, with client execution: nothing is uploaded,
and pap.video.clip_video cuts the frames the model asks for from the match video on disk. The model
answers with one of the structures the review page offers, or 'unclear'.

The prompt only restates conventions already in use. The moments are the thirds of the organised
attack ('moments' settings). A system counts the outfield players, without the goalkeeper, line by
line from the team's own goal (pap.analysis.formations.in_possession_template). 'unclear' is the
analyst's own option when the footage does not show the system.

Every reading is appended to data/labels/<match>_gpt_systems.csv (git-ignored). Each row keeps the
model, the prompt version, the frames read, the tokens used and their estimated cost (at the prices
in the 'gpt' settings; the OpenAI dashboard has the billed amount). The latest successful reading of
a clip is its reading. `evaluate` compares readings with the analyst's labels and with the tracking
suggestion.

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
from typing import Callable, Dict, List, Optional

import pandas as pd

from pap import config
from pap.analysis import formations as F
from pap.review import labels as L
from pap.video.clip_video import ClipVideo, probe

UNCLEAR = L.UNCLEAR
NONE = "none"
VIDEO_ID = "clip"  # the model sees one video per request
CALLS = ("video_metadata_call", "video_read_call")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-*.]{6,}")
MOMENT_RULES = {
    "build_up": ("build-up", "the ball is in their own third"),
    "progression": ("progression", "the ball is in the middle third"),
    "finishing": ("finishing", "the ball is in the final third, the one they attack"),
}
PROMPT = """You are assisting a football performance analyst. The video is a clip of the TV broadcast \
of {match}.

In this clip {team} have the ball in their organised attack, in the {moment} ({rule}). {direction}\
Tell the two teams apart by their kits.

Identify the structure (system) of {team} in possession. Count their outfield players, without the \
goalkeeper, line by line from their own goal towards the goal they attack: 3-2-5 means three \
players in the first line, two in the second and five in the last. {team} have {players} outfield \
players on the pitch. Judge the structure from what the footage shows; if it does not show enough of \
{team} to identify it, answer "unclear".

Structures to choose from: {choices}.

Use the video_read tool to watch the clip, which lasts {seconds} s. You can read at most {frames} \
frames in total, at no more than {fps} frames per second: look at the whole clip sparsely first, then \
look closer (a shorter interval, a higher rate or a crop) where it helps.

Answer with the JSON object only: system (the closest structure from the list, or "unclear"), \
second_choice (the next most likely structure, or "none"), confidence (0 to 1), players_seen (the \
most outfield players of {team} visible at the same time), best_moment_s (the clip time, in seconds, \
where the structure is clearest) and reason (one or two sentences on what you saw)."""
PROMPT_VERSION = "v1-" + hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:8]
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
        "price_input_per_m": config.get("gpt", "price_input_per_m"),
        "price_cached_input_per_m": config.get("gpt", "price_cached_input_per_m"),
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
    return {
        "type": "object",
        "properties": {
            "system": {"type": "string", "enum": choices + [UNCLEAR]},
            "second_choice": {"type": "string", "enum": choices + [NONE]},
            "confidence": {"type": "number"},
            "players_seen": {"type": "integer"},
            "best_moment_s": {"type": "number"},
            "reason": {"type": "string"},
        },
        "required": ["system", "second_choice", "confidence", "players_seen", "best_moment_s", "reason"],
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


def prompt_text(task: ClipTask, video: ClipVideo, choices: List[str]) -> str:
    moment, rule = MOMENT_RULES.get(task.moment, (task.moment.replace("_", "-"), "organised attack"))
    direction = (
        ""
        if task.attacks_right is None
        else f"They attack towards the {'right' if task.attacks_right else 'left'} side of the screen. "
    )
    return PROMPT.format(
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
    """Tokens over the requests of one reading (each request bills its whole input)."""

    def __init__(self):
        self.input = self.cached = self.output = self.reasoning = 0

    def add(self, usage) -> None:
        if usage is None:
            return
        self.input += int(_get(usage, "input_tokens", 0) or 0)
        self.output += int(_get(usage, "output_tokens", 0) or 0)
        self.cached += int(_get(_get(usage, "input_tokens_details"), "cached_tokens", 0) or 0)
        self.reasoning += int(_get(_get(usage, "output_tokens_details"), "reasoning_tokens", 0) or 0)

    def cost(self, st: Dict) -> float:
        per_m = 1e6
        fresh = max(0, self.input - self.cached)
        return (
            fresh * st["price_input_per_m"]
            + self.cached * st["price_cached_input_per_m"]
            + self.output * st["price_output_per_m"]
        ) / per_m


def read_clip(client, task: ClipTask, video: ClipVideo, st: Optional[Dict] = None) -> Dict:
    """Let the model watch `video` and return the reading as a results row (no `error`)."""
    st = st or settings()
    t0 = time.time()
    choices = structures(task.n_players)
    common = {
        "model": st["model"],
        "tools": [{"type": "video_read", "execution": "client"}],
        "text": {
            "format": {"type": "json_schema", "name": "system_reading", "schema": schema(choices), "strict": True}
        },
        "reasoning": {"effort": st["reasoning_effort"]},
        "max_output_tokens": int(st["max_output_tokens"]),
        "store": True,  # client reads continue with previous_response_id
    }
    first = [
        {
            "role": "user",
            "content": [
                {"type": "input_video_reference", "execution": "client", "video_id": VIDEO_ID},
                {"type": "input_text", "text": prompt_text(task, video, choices)},
            ],
        }
    ]
    usage = Usage()
    resp = client.responses.create(input=first, **common)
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
    system = data.get("system")
    if system not in choices + [UNCLEAR]:
        raise ReadingError(f"the answer names a structure outside the list: {system!r}")
    return {
        "clip_id": task.clip_id,
        "match_id": task.match_id,
        "team_id": task.team_id,
        "moment": task.moment,
        "start_file_s": round(task.start_file_s, 3),
        "end_file_s": round(task.end_file_s, 3),
        "system": lines_of(system),
        "second_choice": lines_of(data.get("second_choice", NONE)),
        "confidence": data.get("confidence"),
        "players_seen": data.get("players_seen"),
        "best_moment_s": data.get("best_moment_s"),
        "reason": str(data.get("reason", "")).strip(),
        "model": st["model"],
        "effort": st["reasoning_effort"],
        "prompt": PROMPT_VERSION,
        "frames_read": video.frames_read,
        "turns": turns,
        "input_tokens": usage.input,
        "cached_tokens": usage.cached,
        "output_tokens": usage.output,
        "reasoning_tokens": usage.reasoning,
        "cost_usd": round(usage.cost(st), 4),
        "seconds": round(time.time() - t0, 1),
        "error": "",
        "read_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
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
    path = Path(path)
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in COLUMNS})


def load_readings(path: Path, successful: bool = True) -> pd.DataFrame:
    """The latest reading of every clip (the latest successful one by default)."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype={"clip_id": str, "system": str, "second_choice": str, "error": str})
    df["error"] = df["error"].fillna("")
    if successful:
        df = df[df["error"] == ""]
    return df.drop_duplicates("clip_id", keep="last").reset_index(drop=True)


# ----------------------------------------------------------------------------- comparison with labels
def evaluate(readings: pd.DataFrame, labels: pd.DataFrame) -> Dict:
    """How often the reading gives the analyst's system, beside the tracking suggestion on the
    same clips. Systems are compared by their lines ('3-4-1-2 flat' is 3-4-1-2). A clip the analyst
    found unclear counts apart: did the model also find it unclear?"""
    m = labels.merge(readings, on="clip_id", how="inner", suffixes=("", "_gpt"))
    if m.empty:
        return {"clips": 0}
    lab = m["label"].map(lines_of)
    gpt = m["system"].map(lines_of)
    sug = m["suggested"].map(lines_of)
    judged = lab != UNCLEAR

    def rate(mask_right, mask_all):
        n = int(mask_all.sum())
        return {
            "right": int((mask_right & mask_all).sum()),
            "of": n,
            "rate": round(float((mask_right & mask_all).sum()) / n, 3) if n else None,
        }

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


# ----------------------------------------------------------------------------- clips of a match
def period_at(md, video_s: float) -> Optional[str]:
    """The period being played at `video_s` (that of the last event at or before it)."""
    ev = md.events[["period", "video_s"]].dropna().sort_values("video_s")
    before = ev[ev["video_s"] <= video_s]
    return str((before if len(before) else ev).iloc[-1 if len(before) else 0]["period"]) if len(ev) else None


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
    start_file = float(clip.get("start_file_s", md.file_time(start_video)))
    end_file = float(clip.get("end_file_s", md.file_time(end_video)))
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


class Reader:
    """Reads clips of one match with the model: the video, the settings and the results file."""

    def __init__(self, md, video: Optional[Path] = None, client=None, st: Optional[Dict] = None):
        self.md = md
        self.st = st or settings()
        self.video = Path(video) if video else (Path(md.video_path) if md.video_path else None)
        self.path = results_path(md.match_id)
        self._client = client
        self._source = None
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

    def clip_video(self, task: ClipTask) -> ClipVideo:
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
            int(self.st["max_frames_per_clip"]),
            float(self.st["max_fps"]),
            int(self.st["jpeg_quality"]),
            float(self.st["ffmpeg_timeout_s"]),
        )

    def read(self, task: ClipTask) -> Dict:
        """Read one clip, append the row (a failed reading too) and return it."""
        with self._guard:
            lock = self._locks.setdefault(task.clip_id, threading.Lock())
        with lock:
            try:
                row = read_clip(self.client(), task, self.clip_video(task), self.st)
            except GptUnavailable:
                raise
            except Exception as e:  # noqa: BLE001 (API, network and model errors are kept in the file)
                row = failed_row(task, self.st, e)
            save_reading(self.path, row)
            return row

    def read_many(self, tasks: List[ClipTask], progress: Optional[Callable[[int, Dict], None]] = None) -> List[Dict]:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        rows = []
        with ThreadPoolExecutor(max_workers=max(1, int(self.st["workers"]))) as pool:
            futures = {pool.submit(self.read, t): t for t in tasks}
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


def estimate(n_clips: int, seconds: float, st: Dict, measured: Optional[pd.Series] = None) -> Dict:
    """Expected cost of reading `n_clips` clips of `seconds` in all: from earlier readings with the
    same model when there are some, else from the frame budget (frames of the largest size, each
    sent about twice over the requests, plus the answer)."""
    measured = pd.to_numeric(measured, errors="coerce").dropna() if measured is not None else pd.Series(dtype=float)
    if len(measured):
        per_clip = float(measured.mean())
        return {
            "per_clip": round(per_clip, 3),
            "total": round(per_clip * n_clips, 2),
            "basis": f"mean of {len(measured)} earlier readings",
        }
    width = int(st["frame_max_width"])
    mp = width * (width * 9 / 16) / 1e6
    frames = min(float(st["max_frames_per_clip"]) * n_clips, seconds * float(st["max_fps"]))
    tokens_in = frames * mp * float(st["frame_tokens_per_megapixel"]) * 2
    tokens_out = n_clips * float(st["max_output_tokens"]) / 4
    total = (tokens_in * st["price_input_per_m"] + tokens_out * st["price_output_per_m"]) / 1e6
    return {"per_clip": round(total / max(1, n_clips), 3), "total": round(total, 2), "basis": "frame budget (rough)"}
