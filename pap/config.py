"""Paths and settings shared by every module.

`config/settings.json` is the only source of analytical thresholds. It is validated against
SCHEMA when this module is imported: missing keys, unknown keys and wrong types are errors
(keys starting with "_" are comments). `get(section, key)` has no default on purpose, so a
renamed or misspelt key fails loudly instead of silently falling back to a value in the code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
VIDEO_DIR = DATA_DIR / "video"
CACHE_DIR = DATA_DIR / "cache"
OUTPUT_DIR = ROOT / "outputs"
SETTINGS_PATH = ROOT / "config" / "settings.json"

NUM = (int, float)
STRS = ("list", str)  # list of strings
NUMS = ("list", NUM)  # list of numbers
SCHEMA: Dict[str, Dict[str, Tuple[tuple, str]]] = {
    "pitch": {
        "length": (NUM, "pitch length (m); Wyscout x 0-100 maps to 0-length"),
        "width": (NUM, "pitch width (m); Wyscout y 0-100 maps to 0-width"),
    },
    "moments": {
        "build_up_max_m": (NUM, "ball depth below which the team is in its build-up (first third)"),
        "progression_max_m": (NUM, "ball depth below which the team is in progression (middle third)"),
    },
    "channels": {
        "central_min_m": (NUM, "width where the central channel starts"),
        "central_max_m": (NUM, "width where the central channel ends"),
        "lanes_m": (NUMS, "four widths splitting the five lanes"),
    },
    "phases": {
        "transition_s": (NUM, "first seconds of a possession won in open play = defence-to-attack transition"),
        "transition_start_types": (STRS, "Wyscout possession types that start a transition"),
        "set_piece_types": (STRS, "possession start types treated as set pieces (provisional, D-007)"),
        "set_piece_possession_tags": (STRS, "possession types that make a possession a set piece, in priority order"),
        "kick_off_spot": (NUMS, "centre spot in Wyscout units (x, y): where a kick-off pass starts"),
        "kick_off_spot_tolerance": (NUM, "Wyscout units around the centre spot that still count as a kick-off"),
    },
    "possessions": {
        "max_event_gap_s": (NUM, "a gap between events longer than this is a stoppage"),
        "dead_ball_after": (STRS, "event types after which the ball is out of play"),
        "last_event_hold_s": (NUM, "seconds the last event of the match keeps the ball in play"),
    },
    "tracking": {
        "analysis_hz": (NUM, "rate at which tracking is sampled for analysis (frames per second)"),
        "min_structure_s": (NUM, "minimum seconds of play to compute a structure"),
        "direction_window_s": (NUM, "seconds after each period start used to infer attacking directions"),
        "fps_tolerance": (NUM, "maximum difference between manifest fps and the timestamps' rate"),
        "min_on_pitch_share": (NUM, "share of tracking rows that must map to players on the pitch to use availability"),
    },
    "structure": {
        "line_penalty_m2": (NUM, "cost of an extra line in the line partition (m^2); higher = fewer lines"),
        "min_lines": (int, "minimum number of outfield lines"),
        "max_lines": (int, "maximum number of outfield lines"),
        "gk_joins_line_m": (NUM, "goalkeeper within this depth of the first line counts in it (GK+)"),
        "min_presence": (NUM, "share of the frames a player must appear in to be part of a structure"),
        "min_outfield_players": (int, "fewer placed outfield players than this: no structure"),
        "min_lineup_segment_s": (NUM, "lineup segments shorter than this merge into the previous one"),
        "static_before_s": (NUM, "seconds before a goal kick used for the static build-up structure"),
        "static_min_presence": (NUM, "presence threshold for the static build-up structure"),
    },
    "build_up": {
        "long_pass_min_m": (NUM, "minimum length of a long build-up pass"),
        "progress_window_s": (NUM, "seconds to follow a build-up action"),
        "pressure_radius_m": (NUM, "opponent within this distance = pressure"),
        "high_press_opp_block_min_m": (NUM, "opponent block centroid beyond this = high press"),
        "low_press_opp_block_max_m": (NUM, "opponent block centroid below this = low press"),
        "second_ball_window_s": (NUM, "seconds to decide who wins the second ball"),
        "second_ball_radius_m": (NUM, "teammates within this distance of the landing spot"),
    },
    "progression": {
        "switch_min_width_m": (NUM, "minimum lateral distance of a switch of play"),
        "run_speed": (NUM, "speed (m/s) above which a movement is a run"),
        "run_min_s": (NUM, "minimum duration of a run"),
        "run_forward_min_m": (NUM, "minimum forward distance of a run"),
        "superiority_radius_m": (NUM, "radius to count numerical superiority near the ball"),
    },
    "finishing": {
        "box_front_m": (NUM, "depth of the front edge of the box"),
        "end_line_zone_m": (NUM, "depth from which a cross comes from the end-line (cut-back) zone"),
        "box_half_width_m": (NUM, "half width of the box"),
        "six_yard_half_width_m": (NUM, "half width of the six-yard box"),
        "post_half_width_m": (NUM, "half width of the goal"),
        "rebound_zone_min_m": (NUM, "depth from which the rebound zone starts"),
    },
    "video": {
        "clip_pre_s": (NUM, "seconds before an event in a clip"),
        "clip_post_s": (NUM, "seconds after an event in a clip"),
        "max_clip_s": (NUM, "maximum clip length for sequences"),
    },
    "report": {
        "language": (str, "report language (reports are in English)"),
    },
    "formations": {
        "change_threshold": (
            NUM,
            "frame by frame, the formation in use changes only if another is cheaper by more than this share "
            "of its cost at that frame (EFPI-style stability rule; see pap.analysis.formations)",
        ),
        "scaling": (str, "template scaling: 'joint' (EFPI as published) or 'per_template' (each template on its own)"),
        "timeline_gap_steps": (NUM, "a gap longer than this many sampling steps ends a timeline segment"),
        "max_gap_s": (NUM, "a view of a requested instant uses the formation frame at most this far from it (s)"),
    },
    "calibration": {
        "on_line_px": (NUM, "a projected marking point is on a line when a line pixel is this close (px)"),
        "min_on_line": (NUM, "share of the visible marking points that must be on a line"),
        "min_marking_on_line": (NUM, "share each marking (with enough visible points) must have on a line"),
        "min_marking_points": (NUM, "visible points from which a marking is checked on its own"),
        "max_landmark_shift_px": (NUM, "the refined calibration may move a picked landmark this far at most (px)"),
        "sync_search_s": (NUM, "the sync check searches the video offset this far around the match's offset (s)"),
        "sync_smooth_steps": (NUM, "sync scores are averaged over this many neighbouring tracking frames"),
    },
    "clips": {
        "min_seconds": (NUM, "shorter stretches of one moment give no clip (s)"),
        "min_moment_s": (NUM, "inside a possession, a moment shorter than this joins the longer neighbouring one (s)"),
        "max_per_moment": (NUM, "clips of one moment in one possession at most (the longest are kept)"),
        "bridge_gap_s": (NUM, "a clip continues over a gap this long without frames of its moment (s)"),
        "review_per_match": (NUM, "clips offered for review in each match (a random sample over teams and moments)"),
        "review_max_estimated_share": (
            NUM,
            "clips with more estimated positions than this share are not offered for review",
        ),
        "pre_s": (NUM, "the review page plays this much before a clip (s)"),
        "post_s": (NUM, "the review page plays this much after a clip (s)"),
        "extend_step_s": (NUM, "each click on a clip's extend buttons adds this much before or after it (s)"),
        "max_extend_s": (NUM, "a clip can be extended by at most this much on each side (s)"),
    },
    "gpt": {
        "model": (str, "OpenAI model that reads the system of a clip from the video (D-020)"),
        "reasoning_effort": (str, "reasoning effort asked of the model: low, medium, high, xhigh or max"),
        "max_frames_per_clip": (int, "frames the model may read from one clip at most"),
        "max_fps": (NUM, "highest frame rate the model may ask for (frames per second)"),
        "frame_max_width": (int, "the clip is shown to the model at most this wide (pixels; caps each frame's cost)"),
        "jpeg_quality": (int, "ffmpeg JPEG quality of the frames sent (2 best, 31 worst)"),
        "max_turns": (int, "requests per clip at most (the model asks for frames between them)"),
        "max_output_tokens": (int, "tokens the model may write per request, reasoning included"),
        "timeout_s": (NUM, "timeout of one API request (s)"),
        "max_retries": (int, "retries of a failed API request"),
        "workers": (int, "clips read at the same time"),
        "ffmpeg_timeout_s": (NUM, "timeout of one ffmpeg run that cuts frames (s)"),
        "examples_per_request": (int, "the analyst's labelled clips shown as examples before a clip (0: none)"),
        "example_frames": (int, "frames shown of each example clip"),
        "draw": (bool, "justify each reading that names a system with a drawing of its lines on a frame"),
        "draw_frames": (int, "frames offered to the model to choose the clearest one for the drawing"),
        "draw_width": (int, "width of the frames sent for the drawing (pixels; the drawing uses the full frame)"),
        "grid_step_px": (int, "pixel grid on those frames: pixels between two grid lines"),
        "draw_effort": (str, "reasoning effort asked of the model for a drawing"),
        "mode": (
            str,
            "quick: one request per clip with the platform's frames (reading and drawing); agent: the model asks",
        ),
        "quick_frames": (int, "frames of the clip sent in a quick reading"),
        "quick_example_frames": (int, "frames of each example clip in a quick reading"),
        "batch_discount": (NUM, "price factor of the Batch API (0.5: half price), for the cost estimates"),
        "batch_max_mb": (NUM, "a batch input file stays under this size (MB; the Batch API takes up to 200)"),
        "cache_ttl": (str, "lifetime of the cached instructions and examples of a quick reading: 30m or 12h"),
        "upload_part_mb": (NUM, "a batch file goes up in parts of this size (MB), each retried on its own"),
        "price_input_per_m": (NUM, "USD per million input tokens (cost estimate only)"),
        "price_cached_input_per_m": (NUM, "USD per million cached input tokens (cost estimate only)"),
        "price_cache_write_30m_per_m": (
            NUM,
            "USD per million input tokens written to the cache for 30 minutes (cost estimate only)",
        ),
        "price_cache_write_12h_per_m": (
            NUM,
            "USD per million input tokens written to the cache for 12 hours (cost estimate only)",
        ),
        "price_output_per_m": (NUM, "USD per million output tokens, reasoning included (cost estimate only)"),
        "frame_tokens_per_megapixel": (NUM, "input tokens of one frame per megapixel (estimate before any reading)"),
    },
    "parts": {
        "grid_hz": (NUM, "the match is read this many times per second to cut it into parts"),
        "min_seconds": (NUM, "shorter parts are dropped (s)"),
        "min_third_s": (NUM, "inside a part, a third shorter than this joins the longer neighbouring one (s)"),
        "bridge_gap_s": (NUM, "a part continues over a gap without a possession this long (s)"),
    },
    "visibility": {
        "observed_min_coverage": (NUM, "coverage from which a player's position basis is 'observed'"),
        "mixed_min_coverage": (NUM, "coverage from which the basis is 'mixed' (else 'estimated')"),
        "max_shift_m": (NUM, "observed vs all-frames shift above which a position is unstable"),
        "full_confidence_s": (NUM, "seconds of play for a full sample score"),
        "min_observed_s": (NUM, "observed for less time than this: no observed position for the player"),
        "confidence_high": (NUM, "confidence score for the 'high' label"),
        "confidence_medium": (NUM, "confidence score for the 'medium' label"),
        "sensitivity_min_visible_share": (NUMS, "frame visibility thresholds of the sensitivity analysis"),
        "min_variants_for_robustness": (int, "variants with enough frames needed to call a result robust"),
    },
    "clickhouse": {
        "connect_timeout_s": (NUM, "connection timeout of the Python loader"),
        "send_receive_timeout_s": (NUM, "query timeout of the Python loader"),
        "max_events_per_match": (int, "row cap when loading one match's events"),
        "mcp_max_rows": (int, "maximum LIMIT allowed on MCP queries (PreToolUse hook)"),
        "large_tables": (
            STRS,
            "name fragments: a SELECT whose text contains one (normally in a table name) needs a match_id "
            "filter and named columns (PreToolUse hook)",
        ),
        "location_units": (str, "how the store keeps event locations: 'wyscout' (0-100), 'metres' or 'auto'"),
        "store_pitch_m": (NUMS, "pitch (length, width) in metres a store keeping metres scales Wyscout units to"),
    },
}
# Sections whose keys are approved definitions for components still to be built (Phase 1 and reports).
RESERVED_SECTIONS = frozenset({"build_up", "progression", "finishing", "report"})
# Keys read outside pap/ (by .claude/hooks/pre_tool_guard.py), not through get().
EXTERNAL_KEYS = frozenset({("clickhouse", "mcp_max_rows"), ("clickhouse", "large_tables")})


class ConfigError(ValueError):
    """config/settings.json does not match SCHEMA, or code asked for a key that does not exist."""


# Relations between keys that must hold: (section, key, test on the whole settings, message).
CHECKS = [
    (
        "gpt",
        "reasoning_effort",
        lambda st: st["gpt"]["reasoning_effort"] in ("low", "medium", "high", "xhigh", "max"),
        "must be low, medium, high, xhigh or max",
    ),
    (
        "gpt",
        "max_frames_per_clip",
        lambda st: (
            st["gpt"]["max_frames_per_clip"] > 0 and st["gpt"]["max_fps"] > 0 and st["gpt"]["frame_max_width"] >= 64
        ),
        "with max_fps must be above 0 (and frame_max_width at least 64)",
    ),
    (
        "gpt",
        "example_frames",
        lambda st: st["gpt"]["example_frames"] >= 1 and st["gpt"]["examples_per_request"] >= 0,
        "must be at least 1 (and examples_per_request not negative)",
    ),
    (
        "gpt",
        "draw_effort",
        lambda st: (
            st["gpt"]["draw_effort"] in ("low", "medium", "high", "xhigh", "max")
            and st["gpt"]["draw_frames"] >= 1
            and st["gpt"]["grid_step_px"] >= 20
        ),
        "must be low, medium, high, xhigh or max (with draw_frames at least 1 and grid_step_px at least 20)",
    ),
    (
        "gpt",
        "mode",
        lambda st: (
            st["gpt"]["mode"] in ("quick", "agent")
            and st["gpt"]["quick_frames"] >= 2
            and st["gpt"]["quick_example_frames"] >= 1
            and 0 < st["gpt"]["batch_discount"] <= 1
            and 1 <= st["gpt"]["batch_max_mb"] <= 200
            and st["gpt"]["cache_ttl"] in ("30m", "12h")
            and 0.25 <= st["gpt"]["upload_part_mb"] <= 64
            and st["gpt"]["price_cache_write_30m_per_m"] >= 0
            and st["gpt"]["price_cache_write_12h_per_m"] >= 0
        ),
        "must be quick or agent (with quick_frames at least 2, quick_example_frames at least 1, batch_discount in (0, 1], "
        "batch_max_mb between 1 and 200, cache_ttl 30m or 12h, upload_part_mb between 0.25 and 64 and cache-write prices not negative)",
    ),
    (
        "channels",
        "lanes_m",
        lambda st: (
            len(st["channels"]["lanes_m"]) == 4 and list(st["channels"]["lanes_m"]) == sorted(st["channels"]["lanes_m"])
        ),
        "must be 4 ascending widths",
    ),
    (
        "channels",
        "central_max_m",
        lambda st: st["channels"]["central_max_m"] > st["channels"]["central_min_m"],
        "must be greater than channels.central_min_m",
    ),
    (
        "moments",
        "progression_max_m",
        lambda st: st["moments"]["progression_max_m"] > st["moments"]["build_up_max_m"],
        "must be greater than moments.build_up_max_m",
    ),
    (
        "structure",
        "max_lines",
        lambda st: st["structure"]["max_lines"] >= st["structure"]["min_lines"],
        "must be at least structure.min_lines",
    ),
    (
        "visibility",
        "observed_min_coverage",
        lambda st: st["visibility"]["observed_min_coverage"] >= st["visibility"]["mixed_min_coverage"],
        "must be at least visibility.mixed_min_coverage",
    ),
    (
        "visibility",
        "confidence_high",
        lambda st: st["visibility"]["confidence_high"] >= st["visibility"]["confidence_medium"],
        "must be at least visibility.confidence_medium",
    ),
]


def _type_name(types) -> str:
    if isinstance(types, tuple) and types and types[0] == "list":
        inner = types[1]
        return "list of " + ("numbers" if inner == NUM else inner.__name__ + "s")
    if types == NUM:
        return "number"
    return types.__name__


def _type_ok(value, types) -> bool:
    if isinstance(types, tuple) and types and types[0] == "list":
        return isinstance(value, list) and all(_type_ok(v, types[1]) for v in value)
    types = types if isinstance(types, tuple) else (types,)
    if isinstance(value, bool):  # bool is an int subclass: never a valid number here
        return bool in types
    return isinstance(value, types)


def validate(settings: dict) -> List[str]:
    """All problems of `settings` against SCHEMA (empty list = valid)."""
    if not isinstance(settings, dict):
        return ["the file must contain one JSON object (sections)"]
    errors = []
    for section in settings:
        if not section.startswith("_") and section not in SCHEMA:
            errors.append(f"unknown section: {section}")
    for section, keys in SCHEMA.items():
        if section not in settings:
            errors.append(f"missing section: {section}")
            continue
        values = settings[section]
        if not isinstance(values, dict):
            errors.append(f"section is not an object: {section}")
            continue
        for key in values:
            if not key.startswith("_") and key not in keys:
                errors.append(f"unknown: {section}.{key}")
        for key, (types, _desc) in keys.items():
            if key not in values:
                errors.append(f"missing: {section}.{key}")
            elif not _type_ok(values[key], types):
                errors.append(f"type: {section}.{key} = {values[key]!r} (expected {_type_name(types)})")
    if not errors:
        for section, key, test, message in CHECKS:
            if not test(settings):
                errors.append(f"value: {section}.{key} = {settings[section][key]!r} {message}")
    return errors


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ConfigError(f"duplicate keys {dup}")
    return dict(pairs)


def _no_constants(name):
    raise ConfigError(f"{name} is not a valid number")


def parse_settings(text: str, name: str = "settings.json") -> dict:
    """Strict JSON: duplicate keys and NaN/Infinity are errors."""
    try:
        return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{name}: invalid JSON ({exc})") from None
    except ConfigError as exc:
        raise ConfigError(f"{name}: {exc}") from None


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    settings = parse_settings(path.read_text(encoding="utf-8"), path.name)
    errors = validate(settings)
    if errors:
        raise ConfigError(f"{path.name} is invalid:\n  " + "\n  ".join(errors))
    return settings


SETTINGS = load_settings()


def get(section: str, key: str):
    """Value of `section.key` from config/settings.json. Unknown keys raise ConfigError (no defaults)."""
    if key not in SCHEMA.get(section, {}):
        raise ConfigError(f"{section}.{key} is not a configuration key (see SCHEMA in pap/config.py)")
    return SETTINGS[section][key]


def load_env() -> None:
    """Load the .env file (ClickHouse credentials) if python-dotenv is installed."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(env_path, override=False)


load_env()
