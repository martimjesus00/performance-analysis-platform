"""The cheaper GPT reading: one request per clip, the reading and its drawing together (D-020).

In the agent reading (pap.video.gpt.read_clip) the model asks for frames over several requests,
and each request bills again everything the model has seen, the analyst's example frames
included; the drawing then takes a second request. Here the platform cuts `gpt.quick_frames`
frames evenly over the clip, with the pixel grid of the drawings, and the model answers in one
request: the structure or structures with their clip times, and the drawing of the clearest of
those frames (the players of each line, where their feet touch the grass). The instructions and
the examples come first and are the same for every clip of a run, so OpenAI can bill them at the
cached price after the first request.

The requests can also go to the Batch API (`submit`, then `collect` when the answers are in): half
the price, answers within 24 hours. Each request carries its frames inline, in JSONL files kept
under `gpt.batch_max_mb`; a job file in data/cache/gpt_batches/ records what was sent, so that the
answers can be saved as readings and drawings later.

The conventions, the examples (with fewer frames each: `gpt.quick_example_frames`), the results
file and the drawings are those of the agent reading and of pap.video.gpt_draw, so both kinds of
reading are scored and shown the same way (each with its own prompt version).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import pandas as pd

from pap import config
from pap.video import gpt as G
from pap.video import gpt_draw as D
from pap.video.clip_video import still

QUICK_RULES = G.RULES.split("\n\nTell the two teams apart")[0]  # how the analyst reads, examples line included
QUICK_TASK = """Tell the two teams apart by their kits.

The images after the clip's description are frames of the clip chosen evenly over it, in time \
order, each with a grid every {step} pixels (the numbers on the edges are pixel coordinates of that \
frame). Read the structure of the team in possession over the clip with the rules above. Then \
justify the reading with a drawing, as a performance analyst would on a frozen frame: choose the \
frame where the structure is clearest and, for each outfield player of the team in possession \
visible in it (not the goalkeeper, not the opponents, not the referee), give the point where his \
feet touch the grass, in pixels of that frame, and his line: 1 for the first line, then 2, 3 and so \
on towards the goal they attack.

Answer with the JSON object only: structures (one, or two in time order, each with system, a \
structure from the list or "unclear", from_s, to_s and a short note on what defines it), \
confidence (0 to 1), players_seen (the most outfield players of the team visible at the same time), \
inferred_players (how many you placed from the context), reason (one or two sentences) and drawing \
(frame, its number from 1; system_in_frame, the structure that frame shows; players, with line, x \
and y for each player you mark; off_screen, players of the team not visible in that frame; note, \
one sentence on what the drawing shows)."""
QUICK_TEXT = """The clip to read: match {match}. {team} have the ball in their organised attack, in the \
{moment} ({rule}). {direction}{team} have {players} outfield players on the pitch. The clip lasts \
{seconds} s; the frames below are at {times} s, {width}x{height} pixels.

Structures to choose from: {choices}."""
QUICK_VERSION = (
    "q1-"
    + hashlib.sha256(
        "\n".join((QUICK_RULES, QUICK_TASK, QUICK_TEXT, G.EXAMPLES_INTRO, G.EXAMPLE_TEXT)).encode()
    ).hexdigest()[:8]
)
FINISHED = ("completed", "failed", "expired", "cancelled")  # Batch API states that will not change
MB = 1024 * 1024
JSONL_TYPES = ("text/jsonl", "application/jsonl")  # MIME types tried for a batch file, in this order


def schema(choices: List[str]) -> Dict:
    """The reading's schema (pap.video.gpt.schema) plus the drawing (pap.video.gpt_draw.schema)."""
    reading = G.schema(choices)
    return {
        **reading,
        "properties": {**reading["properties"], "drawing": D.schema(choices)},
        "required": reading["required"] + ["drawing"],
    }


def instructions(st: Dict) -> str:
    return QUICK_RULES + "\n\n" + QUICK_TASK.format(step=int(st["grid_step_px"]))


def frames_for(video: Path, task: G.ClipTask, st: Dict) -> Tuple[List[float], List[bytes], Tuple[int, int]]:
    """Clip times, frames with the grid (JPEG) and frame size of what the model reads."""
    duration = task.end_file_s - task.start_file_s
    times = D.candidate_times(0.0, duration, int(st["quick_frames"]))
    timeout = float(st["ffmpeg_timeout_s"])
    frames, size = [], (0, 0)
    for t in times:
        raw = still(video, task.start_file_s + t, int(st["draw_width"]), st["jpeg_quality"], timeout)
        grid, size = D.with_grid(raw, int(st["grid_step_px"]))
        frames.append(grid)
    return times, frames, size


def body(
    task: G.ClipTask, times: List[float], frames: List[bytes], size: Tuple[int, int], examples: List[Dict], st: Dict
) -> Dict:
    """The Responses API request of one clip (a synchronous call, or the body of a Batch API line).

    The instructions and the examples go first: the part every clip of a run shares. A prompt-cache
    breakpoint ends it (`gpt.cache_ttl`), so that OpenAI writes it to its cache once and bills it at
    the cached price in the requests that follow; the request is in explicit mode, so the clip's own
    frames, which no other request repeats, are billed as plain input and never written. Without
    examples nothing is cached. The model sees the same input either way."""
    choices = G.structures(task.n_players)
    moment, rule = G.MOMENT_RULES.get(task.moment, (task.moment.replace("_", "-"), "organised attack"))
    direction = (
        ""
        if task.attacks_right is None
        else f"They attack towards the {'right' if task.attacks_right else 'left'} side of the screen. "
    )
    text = QUICK_TEXT.format(
        match=task.match,
        team=task.team,
        moment=moment,
        rule=rule,
        direction=direction,
        players=task.n_players,
        seconds=f"{task.end_file_s - task.start_file_s:.1f}",
        times=", ".join(f"{t:g}" for t in times),
        width=size[0],
        height=size[1],
        choices=", ".join(choices),
    )
    content: List[Dict] = []
    if examples:
        shared = [dict(x) for x in examples]
        shared[-1]["prompt_cache_breakpoint"] = {"mode": "explicit"}  # the end of the shared part
        content = [{"type": "input_text", "text": G.EXAMPLES_INTRO}] + shared
    content.append({"type": "input_text", "text": text})
    for i, (t, f) in enumerate(zip(times, frames), 1):
        content.append({"type": "input_text", "text": f"Frame {i} ({t:g} s):"})
        content.append(
            {
                "type": "input_image",
                "detail": "high",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(f).decode(),
            }
        )
    return {
        "model": st["model"],
        "instructions": instructions(st),
        "input": [{"role": "user", "content": content}],
        "text": {"format": {"type": "json_schema", "name": "quick_reading", "schema": schema(choices), "strict": True}},
        "reasoning": {"effort": st["reasoning_effort"]},
        "max_output_tokens": int(st["max_output_tokens"]),
        "store": False,
        "prompt_cache_options": {"mode": "explicit", "ttl": st["cache_ttl"]},
        **({"prompt_cache_key": cache_key(examples, choices, st)} if examples else {}),
    }


def cache_key(examples: List[Dict], choices: List[str], st: Dict) -> str:
    """The same key for every request that shares the instructions and examples, so that OpenAI
    routes them to where that part is cached."""
    texts = [x.get("text", "") for x in examples if x.get("type") == "input_text"]
    raw = "\n".join([QUICK_VERSION, st["model"], str(st["grid_step_px"]), ",".join(choices)] + texts)
    return "pap-" + hashlib.sha256(raw.encode()).hexdigest()[:24]


def output_text(resp) -> str:
    """The answer's text, from an SDK response or from the body of a Batch API answer (a dict)."""
    text = G._get(resp, "output_text")
    if text:
        return text
    parts = []
    for item in G._get(resp, "output") or []:
        if G._get(item, "type") == "message":
            for part in G._get(item, "content") or []:
                if G._get(part, "type") == "output_text":
                    parts.append(G._get(part, "text") or "")
    return "".join(parts)


def finish(
    resp,
    video: Path,
    task: G.ClipTask,
    times: List[float],
    size: Tuple[int, int],
    example_ids: Tuple[str, ...],
    st: Dict,
    version: str = QUICK_VERSION,
    price_factor: float = 1.0,
    seconds: float = 0.0,
) -> Dict:
    """The results row of an answer; when the reading names a system (and drawings are on) its
    drawing is saved and the row gets `drawing` (the points file's record)."""
    status = G._get(resp, "status")
    if status not in (None, "completed"):
        why = G._get(G._get(resp, "incomplete_details"), "reason") or status
        raise G.ReadingError(f"the answer is incomplete ({why})")
    try:
        data = json.loads(output_text(resp))
    except json.JSONDecodeError:
        raise G.ReadingError("the answer is not the JSON asked for") from None
    choices = G.structures(task.n_players)
    items = G.parse_structures(data, choices, task.end_file_s - task.start_file_s)
    main = G.main_structure(items)
    usage = G.Usage()
    usage.add(G._get(resp, "usage"))
    row = {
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
        "prompt": version,
        "frames_read": len(times),
        "turns": 1,
        "input_tokens": usage.input,
        "cached_tokens": usage.cached,
        "cache_write_tokens": usage.written,
        "output_tokens": usage.output,
        "reasoning_tokens": usage.reasoning,
        "cost_usd": round(usage.cost(st) * price_factor, 4),
        "seconds": round(seconds, 1),
        "error": "",
        "read_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "structures": json.dumps(items, ensure_ascii=False),
        "inferred_players": data.get("inferred_players"),
        "examples": ";".join(example_ids),
    }
    if main["system"] != G.UNCLEAR and st["draw"]:
        row["drawing"] = save_drawing(data.get("drawing") or {}, video, task, row, times, size, st, version)
    return row


def save_drawing(
    drawing: Dict,
    video: Path,
    task: G.ClipTask,
    row: Dict,
    times: List[float],
    size: Tuple[int, int],
    st: Dict,
    version: str = QUICK_VERSION,
) -> Dict:
    """Draw the lines the answer marked on the full-size frame. A drawing that cannot be made is
    kept as an error in the points file; the reading stands."""
    path = D.points_path(task.match_id, task.clip_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        system = row["system"]
        k = min(max(1, int(drawing.get("frame") or 1)), len(times))
        players = D.clean_points(drawing.get("players"), size, len(system) if system.isdigit() else 0)
        if not players:
            raise G.ReadingError("the drawing marks no player")
        full = still(video, task.start_file_s + times[k - 1], None, 2, float(st["ffmpeg_timeout_s"]))
        from PIL import Image

        fw, fh = Image.open(io.BytesIO(full)).size
        sx, sy = fw / size[0], fh / size[1]
        shown = G.lines_of(drawing.get("system_in_frame", G.UNCLEAR))
        off = int(drawing.get("off_screen") or 0)
        moment = G.MOMENT_RULES.get(task.moment, (task.moment.replace("_", "-"), ""))[0]
        title = f"{task.team}  {G.display(system)}  ·  {moment}  ·  GPT drawing at {times[k - 1]:g} s of the clip"
        if shown != system:
            title += f"  ·  frame shows {G.display(shown)}"
        if off:
            title += f"  ·  {off} off screen"
        scaled = [{"line": p["line"], "x": p["x"] * sx, "y": p["y"] * sy} for p in players]
        out = D.draw(full, scaled, title, D.drawing_path(task.match_id, task.clip_id))
        record = {
            "clip_id": task.clip_id,
            "system": system,
            "system_in_frame": shown,
            "frame_clip_s": times[k - 1],
            "frame_file_s": round(task.start_file_s + times[k - 1], 3),
            "players": players,
            "frame_size": list(size),
            "off_screen": off,
            "note": str(drawing.get("note", "")).strip(),
            "model": st["model"],
            "effort": st["reasoning_effort"],
            "version": version,
            "reading_prompt": version,
            "cost_usd": 0.0,  # made in the reading's own request: its cost is in the reading's row
            "drawn_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "image": out.name,
        }
    except Exception as e:  # noqa: BLE001 (ffmpeg, drawing or answer problems: the reading stands)
        record = {"clip_id": task.clip_id, "error": G.safe(f"{type(e).__name__}: {e}")[:500], "version": version}
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def read_quick(client, reader, task: G.ClipTask, st: Dict) -> Dict:
    """Read and draw one clip in one synchronous request (`reader` is a pap.video.gpt.Reader)."""
    t0 = time.time()
    times, frames, size = frames_for(reader.video, task, st)
    examples, ids = reader.example_items(task.clip_id, n_frames=int(st["quick_example_frames"]))
    resp = client.responses.create(**body(task, times, frames, size, examples, st))
    return finish(resp, reader.video, task, times, size, ids, st, seconds=time.time() - t0)


# ----------------------------------------------------------------------------- Batch API
def jobs_dir() -> Path:
    return config.DATA_DIR / "cache" / "gpt_batches"


def load_job(path: Path) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_job(job: Dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: v for k, v in job.items() if k != "path"}, indent=1), encoding="utf-8")
    tmp.replace(path)


def pending(match_id: int) -> List[Path]:
    """Job files of `match_id` with batches whose answers have not been collected yet."""
    out = []
    for p in sorted(jobs_dir().glob(f"{int(match_id)}_*.json")):
        try:
            if not load_job(p).get("done"):
                out.append(p)
        except (OSError, ValueError):
            continue
    return out


def in_flight(match_id: int) -> Set[str]:
    """Clips of `match_id` sent in batches whose answers have not been collected yet."""
    out: Set[str] = set()
    for p in pending(match_id):
        for b in load_job(p)["batches"]:
            if not b.get("done"):
                out.update(b["clip_ids"])
    return out


def _message(err) -> str:
    """The readable part of an error of the Batch API (a dict, an SDK object, an exception or a
    string), key masked."""
    if err is None:
        return ""
    if isinstance(err, Exception):  # with what caused it, e.g. "Connection error. (Server disconnected ...)"
        text, cause, seen = str(err), err.__cause__ or err.__context__, {id(err)}
        deepest = ""
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            deepest = str(cause) or type(cause).__name__
            cause = cause.__cause__ or cause.__context__
        if deepest and deepest not in text:
            text = f"{text} ({deepest})"
        return G.safe(text)[:300]
    if isinstance(err, str):
        return G.safe(err)[:300]
    inner = G._get(err, "error")
    msg = G._get(err, "message") or G._get(inner, "message")
    code = G._get(err, "code") or G._get(inner, "code")
    return G.safe(" ".join(str(x) for x in (code, msg) if x) or str(err))[:300]


def upload(client, path: Path, part_size: int) -> str:
    """Send a batch file to OpenAI through the Uploads API in parts of `part_size` bytes, each
    retried on its own (on a slow connection OpenAI drops a request that takes too long to send), and
    return the id of the file it makes."""
    last: Optional[Exception] = None
    for mime in JSONL_TYPES:
        try:
            up = client.uploads.upload_file_chunked(file=path, mime_type=mime, purpose="batch", part_size=part_size)
        except Exception as e:  # noqa: BLE001 (a MIME type the API refuses: try the next; anything else stops)
            if getattr(e, "status_code", None) == 400 and "mime" in str(e).lower():
                last = e
                continue
            raise
        fid = G._get(G._get(up, "file"), "id")
        if not fid:
            raise RuntimeError(f"the upload did not make a file ({G._get(up, 'status')})")
        return str(fid)
    raise last if last is not None else RuntimeError("no MIME type was accepted")


def submit(
    reader,
    tasks: List[G.ClipTask],
    st: Dict,
    progress: Optional[Callable[[int], None]] = None,
    say: Optional[Callable[[str], None]] = None,
) -> Dict:
    """Send the clips to the Batch API in JSONL files under `gpt.batch_max_mb`, and keep a job file
    (saved after each file is taken) to collect the answers later. A clip whose frames cannot be
    cut is kept as a failed reading and the others go on; a file OpenAI does not take stops the
    sending, and its clips and the ones after it stay unread, to be sent another time. The job's
    `notes` say what was not sent."""
    client = reader.client()
    match_id = tasks[0].match_id
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = jobs_dir() / f"{match_id}_{stamp}.json"
    k = 0
    while path.exists():  # two jobs sent in the same second
        k += 1
        path = jobs_dir() / f"{match_id}_{stamp}_{k}.json"
    job = {
        "match_id": match_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": st["model"],
        "effort": st["reasoning_effort"],
        "version": QUICK_VERSION,
        "video": str(reader.video),
        "batches": [],
        "clips": {},
        "notes": [],
        "done": False,
    }
    limit = int(float(st["batch_max_mb"]) * 1024 * 1024)
    prepared = 0  # clips written to a file (sent or not)

    def send(part_path: Path, ids: List[str], meta: Dict) -> bool:
        if say:
            mb = part_path.stat().st_size / 1024 / 1024
            say(f"Uploading part {len(job['batches']) + 1} ({len(ids)} clips, {mb:.0f} MB) to OpenAI...")
        try:
            fid = upload(client, part_path, int(float(st["upload_part_mb"]) * MB))
            b = client.batches.create(
                input_file_id=fid,
                endpoint="/v1/responses",
                completion_window="24h",
                metadata={"description": f"pap gpt readings, match {match_id}, part {len(job['batches']) + 1}"},
            )
        except Exception as e:  # noqa: BLE001 (the API's own message; what was taken stays in the job)
            job["notes"].append(
                f"OpenAI did not take part {len(job['batches']) + 1} ({_message(e) or type(e).__name__}): "
                f"{prepared - len(job['clips'])} clips prepared and the ones after them were not sent, so nothing "
                "is charged for them; they go the next time you run the command"
            )
            return False
        job["batches"].append({"id": str(G._get(b, "id")), "input_file_id": fid, "clip_ids": list(ids), "done": False})
        job["clips"].update(meta)
        save_job(job, path)
        return True

    def prepare(task: G.ClipTask):
        """The JSONL line of a clip and what collecting its answer needs (or the error)."""
        try:
            times, frames, size = frames_for(reader.video, task, st)
            examples, ex_ids = reader.example_items(task.clip_id, n_frames=int(st["quick_example_frames"]))
            line = json.dumps(
                {
                    "custom_id": task.clip_id,
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": body(task, times, frames, size, examples, st),
                },
                separators=(",", ":"),
            ).encode()
            return line, {"task": asdict(task), "times": times, "size": list(size), "examples": list(ex_ids)}, None
        except Exception as e:  # noqa: BLE001 (ffmpeg or file problems: this clip only)
            return None, None, e

    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, int(st["workers"]))
    window = 2 * workers  # clips prepared at once (each line holds its frames: a few MB)
    try:  # the examples are cut once, before the clips are prepared side by side
        reader.example_items(tasks[0].clip_id, n_frames=int(st["quick_example_frames"]))
    except Exception:  # noqa: BLE001 (the clips' own preparation reports it)
        pass
    with tempfile.TemporaryDirectory(prefix="pap_batch_") as tmp, ThreadPoolExecutor(max_workers=workers) as pool:
        part, ids, size_now, meta = None, [], 0, {}
        i, stopped = 0, False
        for w0 in range(0, len(tasks), window):
            chunk = tasks[w0 : w0 + window]
            for task, (line, info, err) in zip(chunk, pool.map(prepare, chunk)):
                i += 1
                if err is not None:
                    row = G.failed_row(task, st, err)
                    row["prompt"] = QUICK_VERSION
                    G.save_reading(reader.path, row)
                    job["notes"].append(f"clip {task.clip_id} was not sent: {row['error']}")
                    if progress:
                        progress(i)
                    continue
                if part is not None and size_now + len(line) + 1 > limit:
                    part.close()
                    if not send(Path(part.name), ids, meta):
                        part, stopped = None, True
                        break
                    part, ids, size_now, meta = None, [], 0, {}
                if part is None:
                    part = open(Path(tmp) / f"pap_{match_id}_part{len(job['batches']) + 1}.jsonl", "wb")
                part.write(line + b"\n")
                prepared += 1
                size_now += len(line) + 1
                ids.append(task.clip_id)
                meta[task.clip_id] = info
                if progress:
                    progress(i)
            if stopped:
                break
        if part is not None:
            part.close()
            send(Path(part.name), ids, meta)
    job["done"] = not job["batches"]
    save_job(job, path)
    return {**job, "path": str(path)}


def _line_error(line: Dict) -> str:
    """Why a line of a batch's results has no answer ('' when it has one)."""
    resp = line.get("response") or {}
    if line.get("error"):
        return _message(line["error"]) or "error"
    if resp.get("status_code") != 200 or not resp.get("body"):
        return _message((resp.get("body") or {}).get("error")) or f"status {resp.get('status_code')}"
    return ""


def collect(reader, path: Path, st: Dict, progress: Optional[Callable[[Dict], None]] = None) -> Dict:
    """Save the answers of the batches of a job that have finished: a reading (and its drawing) per
    answer, a failed reading per request OpenAI could not answer. Clips that got no line at all (a
    batch refused as a whole, or stopped before reaching them) stay unread, to be sent again.
    Once every batch is collected, the files the job sent are deleted at OpenAI. Returns the rows
    saved now, a note on each batch and whether the job is done."""
    client = reader.client()
    path = Path(path)
    job = load_job(path)
    video = Path(job["video"]) if job.get("video") and Path(job["video"]).exists() else reader.video
    st_job = {**st, "model": job["model"], "reasoning_effort": job["effort"]}
    factor = float(st["batch_discount"])
    rows, notes = [], []
    n = len(job["batches"])
    for j, b in enumerate(job["batches"], 1):
        if b.get("done"):
            continue
        info = client.batches.retrieve(b["id"])
        status = str(G._get(info, "status"))
        if status not in FINISHED:
            answered_so_far = G._get(G._get(info, "request_counts"), "completed", 0) or 0
            notes.append(
                f"part {j} of {n}: {status.replace('_', ' ')}, {answered_so_far} of {len(b['clip_ids'])} answered so far"
            )
            continue
        answered: Set[str] = set()
        for fid in (G._get(info, "output_file_id"), G._get(info, "error_file_id")):
            if not fid:
                continue
            for raw in client.files.content(fid).text.splitlines():
                if not raw.strip():
                    continue
                line = json.loads(raw)
                cid = line.get("custom_id")
                meta = job["clips"].get(cid)
                if meta is None or cid in answered or cid not in b["clip_ids"]:
                    continue
                answered.add(cid)
                task = G.ClipTask(**meta["task"])
                try:
                    why = _line_error(line)
                    if why:
                        raise G.ReadingError(f"the batch request failed: {why}")
                    row = finish(
                        line["response"]["body"],
                        video,
                        task,
                        meta["times"],
                        tuple(meta["size"]),
                        tuple(meta["examples"]),
                        st_job,
                        job["version"],
                        factor,
                    )
                except Exception as e:  # noqa: BLE001 (a request that failed is kept as a failed reading)
                    row = G.failed_row(task, st_job, e)
                    row["prompt"] = job["version"]
                G.save_reading(reader.path, row)
                rows.append(row)
                if progress:
                    progress(row)
        missing = [c for c in b["clip_ids"] if c not in answered]
        if status == "failed" and not answered:
            errors = G._get(G._get(info, "errors"), "data") or []
            reasons = "; ".join(_message(e) for e in errors[:3]) or "no reason given"
            note = f"part {j} of {n}: OpenAI refused it ({reasons})"
        else:
            note = f"part {j} of {n}: {status}, {len(answered)} answers saved"
        if missing:
            note += f"; {len(missing)} clips got no answer and go again the next time"
        notes.append(note)
        b["done"] = True
        b["status"] = status
        save_job(job, path)
    job["done"] = all(b.get("done") for b in job["batches"])
    if job["done"]:
        for b in job["batches"]:
            try:
                client.files.delete(b["input_file_id"])
            except Exception:  # noqa: BLE001 (a file already gone or expired)
                pass
    save_job(job, path)
    return {"rows": rows, "notes": notes, "done": job["done"]}


# ----------------------------------------------------------------------------- cost
def estimate(
    n_clips: int, st: Dict, n_examples: int, measured: Optional[pd.DataFrame] = None, batch: bool = False
) -> Dict:
    """Expected cost of `n_clips` quick readings, and the most they cost if OpenAI never reuses the
    cached instructions and examples (each request then writes them again). From the tokens of
    earlier quick readings when there are some, else from the frames at their size, the examples
    and an answer allowance; batches at the Batch API's price factor."""
    factor = float(st["batch_discount"]) if batch else 1.0
    pin, pcached, pout = st["price_input_per_m"], st["price_cached_input_per_m"], st["price_output_per_m"]
    pwrite = st["price_cache_write_12h_per_m"] if st["cache_ttl"] == "12h" else st["price_cache_write_30m_per_m"]
    m = measured if measured is not None else pd.DataFrame()

    def mean(col: str) -> Optional[float]:
        v = pd.to_numeric(m[col], errors="coerce").dropna() if col in m else pd.Series(dtype=float)
        return float(v.mean()) if len(v) else None

    tin, tout = mean("input_tokens"), mean("output_tokens")
    if tin is not None and tout is not None:  # as those readings were billed: cache reads and writes included
        cached, written = mean("cached_tokens") or 0.0, mean("cache_write_tokens") or 0.0
        fresh, once = max(0.0, tin - cached - written), 0.0
        per = (fresh * pin + cached * pcached + written * pwrite + tout * pout) / 1e6 * factor
        worst = (fresh * pin + (cached + written) * pwrite + tout * pout) / 1e6 * factor
        basis = f"tokens of {len(m)} earlier quick readings"
    else:
        fresh = (
            int(st["quick_frames"]) * G.frame_tokens_at(int(st["draw_width"]), st) + 700
        )  # the clip's frames and text
        shared = 1800.0  # instructions, answer format and the examples' texts
        shared += n_examples * int(st["quick_example_frames"]) * G.frame_tokens_at(int(st["frame_max_width"]), st)
        if not n_examples:  # nothing is cached without examples
            fresh, shared = fresh + shared, 0.0
        tout = float(st["max_output_tokens"]) / 8  # reasoning, the structures and the drawing's points
        once = shared * pwrite / 1e6 * factor  # the first request writes the shared part
        per = (fresh * pin + shared * pcached + tout * pout) / 1e6 * factor
        worst = (fresh * pin + shared * pwrite + tout * pout) / 1e6 * factor
        basis = "frames and examples at their size (rough)"
    if batch:
        basis += f"; Batch API at {factor:g} of the price"
    return {
        "per_clip": round(per, 3),
        "total": round(per * n_clips + once, 2),
        "per_clip_max": round(worst, 3),
        "total_max": round(worst * n_clips, 2),
        "basis": basis,
    }
