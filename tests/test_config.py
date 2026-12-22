"""P4: config/settings.json is the only source of thresholds, validated against a schema."""

import ast
import copy
import json
import re
from pathlib import Path

import pytest
from conftest import requires_tracking as requires_final_tracking

from pap import config

ROOT = Path(__file__).resolve().parents[1]
CODE = sorted((ROOT / "pap").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))


def _settings():
    return json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))


def _config_get_calls():
    """Every call to pap.config.get / config.get in the code: (file, line, args, keywords)."""
    calls = []
    for path in CODE:
        if path.name == "config.py" and path.parent.name == "pap":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "config"
            ):
                calls.append((path.relative_to(ROOT).as_posix(), node.lineno, node.args, node.keywords))
    return calls


def test_settings_file_is_valid():
    assert config.validate(_settings()) == []


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda s: s["moments"].pop("build_up_max_m"), "missing: moments.build_up_max_m"),
        (lambda s: s["structure"].update(line_penalty=0.035), "unknown: structure.line_penalty"),
        (lambda s: s.update(new_section={"x": 1}), "unknown section: new_section"),
        (lambda s: s["phases"].update(transition_s="6"), "type: phases.transition_s"),
        (
            lambda s: s["visibility"].update(sensitivity_min_visible_share=0.5),
            "type: visibility.sensitivity_min_visible_share",
        ),
        (lambda s: s["tracking"].update(min_structure_s=True), "type: tracking.min_structure_s"),
        (lambda s: s.pop("video"), "missing section: video"),
    ],
)
def test_validation_reports_each_problem(mutate, fragment):
    s = copy.deepcopy(_settings())
    mutate(s)
    errors = config.validate(s)
    assert any(fragment in e for e in errors), errors


def test_comments_and_int_for_float_are_accepted():
    s = copy.deepcopy(_settings())
    s["moments"]["_note"] = "free text"
    s["moments"]["build_up_max_m"] = 35  # int where a float is expected
    assert config.validate(s) == []


def test_get_rejects_unknown_keys_and_defaults():
    with pytest.raises(config.ConfigError):
        config.get("structure", "line_penalty")
    with pytest.raises(TypeError):
        config.get("moments", "build_up_max_m", 35.0)  # inline defaults are not allowed
    assert config.get("moments", "build_up_max_m") == 35.0


def test_every_config_call_is_static_and_in_schema():
    calls = _config_get_calls()
    assert len(calls) > 20
    for file, line, args, keywords in calls:
        where = f"{file}:{line}"
        assert len(args) == 2 and not keywords, f"{where}: config.get takes exactly (section, key)"
        assert all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in args), where
        section, key = args[0].value, args[1].value
        assert key in config.SCHEMA.get(section, {}), f"{where}: {section}.{key} not in the schema"


def test_no_schema_key_is_dead():
    """Keys nobody reads are configuration drift, except sections reserved for components to come."""
    used = {(a[0].value, a[1].value) for _, _, a, _ in _config_get_calls()}
    hook = (ROOT / ".claude" / "hooks" / "pre_tool_guard.py").read_text(encoding="utf-8")
    for section, key in config.EXTERNAL_KEYS:
        assert f'"{key}"' in hook, f"{section}.{key} is declared as read by the hook but the hook does not read it"
    for section, keys in config.SCHEMA.items():
        if section in config.RESERVED_SECTIONS:
            continue
        for key in keys:
            if (section, key) not in config.EXTERNAL_KEYS:
                assert (section, key) in used, f"{section}.{key} is defined but never read"


def test_no_pitch_literals_in_code():
    """Pitch size comes from settings (pitch.length / pitch.width), never from literals."""
    pattern = re.compile(r"(?<![\w.])(1\.05|0\.68|52\.5|34\.0|105\.0|68\.0)(?![\w.])")
    for path in CODE:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                assert not pattern.fullmatch(repr(node.value)), f"{path.name}:{node.lineno} literal {node.value}"


def test_line_penalty_value_in_effect_is_preserved():
    # The prototype always ran with 22.0 m^2 (the old key name was never read): behaviour unchanged.
    assert config.get("structure", "line_penalty_m2") == 22.0


# ------------------------------------------------------------------ review follow-ups (P4 review notes)
@pytest.mark.parametrize(
    "text, fragment",
    [
        ('{"a": 1, "a": 2}', "duplicate keys"),
        ('{"a": NaN}', "NaN is not a valid number"),
        ('{"a": Infinity}', "Infinity is not a valid number"),
        ('{"a": ', "invalid JSON"),
    ],
)
def test_strict_json(text, fragment):
    with pytest.raises(config.ConfigError, match=fragment):
        config.parse_settings(text, "x.json")


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda s: s["channels"].update(lanes_m=["13.84", "24.84", "43.16", "54.16"]), "expected list of numbers"),
        (lambda s: s["channels"].update(lanes_m=[13.84, 24.84, 43.16]), "4 ascending widths"),
        (lambda s: s["channels"].update(lanes_m=[24.84, 13.84, 43.16, 54.16]), "4 ascending widths"),
        (lambda s: s["phases"].update(set_piece_types=["corner", 3]), "expected list of strs"),
        (lambda s: s["moments"].update(progression_max_m=30.0), "greater than moments.build_up_max_m"),
        (lambda s: s.update(pitch=[105, 68]), "section is not an object: pitch"),
    ],
)
def test_value_checks(mutate, fragment):
    s = copy.deepcopy(_settings())
    mutate(s)
    assert any(fragment in e for e in config.validate(s)), config.validate(s)


def test_top_level_must_be_an_object():
    assert config.validate([1, 2]) == ["the file must contain one JSON object (sections)"]


# Literals other than 0, 1, -1 that are allowed in pap/analysis, pap/model and pap/io, each with its reason.
# Anything else (a threshold) must come from config/settings.json.
EXEMPT_LITERALS = {
    ("formations.py", 2): "half of the pitch size: the template frame is centred",
    ("formations.py", 3): "players in a line of an in-possession template",
    ("formations.py", 4): "players in a line of an in-possession template",
    ("formations.py", 5): "players in a line of an in-possession template",
    ("formations.py", 6): "players in a line of an in-possession template",
    ("availability.py", 60.0): "seconds per minute",
    ("parts.py", 60.0): "seconds per minute (summary in minutes)",
    ("clickhouse.py", 100): "default row cap of the match-listing helper",
    ("clickhouse.py", 30): "rows printed by the --find CLI",
    ("clickhouse.py", 3600): "seconds per hour (time strings)",
    ("clickhouse.py", 60): "seconds per minute (time strings)",
    ("clickhouse.py", 443): "HTTPS port (default)",
    ("manifest.py", 1024): "bytes per KiB",
    ("manifest.py", 128): "block size (MiB) of the video checksum",
    ("manifest.py", 2): "[start, end] pairs",
    ("match.py", 100.0): "Wyscout coordinates are percentages",
    ("match.py", 2.0): "half of the pitch",
    ("match.py", 60): "clock formatting",
    ("structure.py", 60): "minutes in labels",
    ("tracking.py", 2): "two teams",
    ("wyscout_files.py", 3600): "seconds per hour (time strings)",
    ("wyscout_files.py", 60): "seconds per minute (time strings)",
}
# Module-level constants that may hold numbers: regulation, format or technical constants (not thresholds).
NAMED_CONSTANTS = {
    "ALTERNATIVES",  # clips: how many alternative systems are listed (display, not a threshold)
    "IN_POSSESSION",
    "_WIDE",
    "_HALF",
    "_CB_PAIR",
    "_CB_THREE",
    "_FULL_BACK",
    "_PIVOT_PAIR",
    "_DEPTH",
    "OUTFIELD_MAX",
    "OUTFIELD_MIN",
    "PERIOD_FIRST_MINUTE",
    "PERIOD_START_S",
    "PERIOD_MAP",
    "SCHEMA_VERSION",
    "_CHUNK",
    "FPS_SAMPLE_FRAMES",
    "MS_PER_S",
    "WYSCOUT_SCALE",  # clickhouse: Wyscout locations run 0-100 along each axis (format, not a threshold)
}
EXEMPT_INT_DEFAULTS = {("manifest.py", "block_mb"), ("clickhouse.py", "limit")}


def _numeric(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def test_no_threshold_literals_in_code():
    """Analysis, model and source code take thresholds from settings: no numeric defaults and no magic
    numbers, except the reasoned exemptions above."""
    folders = ("analysis", "model", "io")
    for path in sorted(p for f in folders for p in (ROOT / "pap" / f).glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        in_constant = set()
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                has_number = any(_numeric(n) and n.value not in (0, 1, -1) for n in ast.walk(node))
                if names and all(n.isupper() or n.lstrip("_").isupper() for n in names) and has_number:
                    assert set(names) <= NAMED_CONSTANTS, f"{path.name}: new numeric constant {names}"
                    in_constant |= {id(n) for n in ast.walk(node)}
        rounding = {
            id(n.args[1])
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "round" and len(n.args) == 2
        }  # ndigits of round() by position, not value
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args.args[len(node.args.args) - len(node.args.defaults) :] + node.args.kwonlyargs
                defaults = node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
                for arg, d in zip(args, defaults):
                    if _numeric(d) and d.value not in (0, 1):
                        assert (path.name, arg.arg) in EXEMPT_INT_DEFAULTS, (
                            f"{path.name}:{node.lineno} {node.name}({arg.arg}={d.value}): numeric default"
                        )
            if _numeric(node) and node.value not in (0, 1, -1) and id(node) not in in_constant | rounding:
                assert (path.name, node.value) in EXEMPT_LITERALS, f"{path.name}:{node.lineno} literal {node.value}"


@requires_final_tracking
def test_tracking_fps_is_measured_and_checked(tmp_path):
    from pap.io.manifest import load_manifest, resolve
    from pap.io.tracking import load_tracking_parquet

    path = resolve(load_manifest(5828004)["tracking"]["path"])
    td = load_tracking_parquet(path, None, step=5, fps=None)
    assert td.fps == pytest.approx(5.0) and td.step == 5
    with pytest.raises(ValueError, match="manifest fps 30"):
        load_tracking_parquet(path, None, step=5, fps=30)


def test_hook_denies_clickhouse_queries_without_limits(tmp_path):
    import os
    import subprocess
    import sys

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "settings.json").write_text('{"clickhouse": {}}', encoding="utf-8")
    payload = json.dumps(
        {"tool_name": "mcp__clickhouse__run_query", "tool_input": {"query": "SELECT a FROM t LIMIT 1"}}
    )
    p = subprocess.run(
        [sys.executable, str(ROOT / ".claude" / "hooks" / "pre_tool_guard.py")],
        input=payload,
        capture_output=True,
        text=True,
        env=dict(os.environ, CLAUDE_PROJECT_DIR=str(tmp_path)),
    )
    assert p.returncode == 2 and "mcp_max_rows" in p.stderr


def test_settings_only_read_through_get():
    """No direct SETTINGS access or imported get() that would bypass the static key check."""
    for path in CODE:
        if path.name == "config.py" and path.parent.name == "pap":
            continue
        src = path.read_text(encoding="utf-8")
        assert "SETTINGS[" not in src and "config.SETTINGS" not in src, path.name
        assert not re.search(r"from pap\.config import [^\n]*\bget\b", src), path.name
