"""Hooks are deterministic scripts: feed them Claude Code hook JSON and check the decision."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOKS = ROOT / ".claude" / "hooks"
pytestmark = pytest.mark.hooks


def run_hook(script: str, payload: dict, root: Path = ROOT):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(root))
    p = subprocess.run(
        [sys.executable, str(HOOKS / script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    return p.returncode, p.stdout, p.stderr


def guard(tool: str, **tool_input):
    rc, out, err = run_hook(
        "pre_tool_guard.py", {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input}
    )
    if rc == 2:
        return "deny"
    if rc == 0 and out.strip():
        return json.loads(out)["hookSpecificOutput"]["permissionDecision"]
    assert rc == 0, err
    return "allow"


# ------------------------------------------------------------------ PreToolUse: files
@pytest.mark.parametrize(
    "path, expected",
    [
        ("data/raw/5828004/v5/events.json", "deny"),
        (str(ROOT / "data/raw/5828004/v5/match.json"), "deny"),
        ("data/video/5828004/5828004_broadcast.mp4", "deny"),
        ("outputs/tracking_copy.parquet", "deny"),
        (".env", "deny"),
        ("./.env", "deny"),
        (".env.local", "deny"),
        (".env.example", "allow"),
        (".git/config", "deny"),
        ("pap/model/availability.py", "allow"),
        ("data/manifests/5828004.json", "allow"),
        ("docs/DECISIONS.md", "allow"),
    ],
)
def test_file_tools(path, expected):
    assert guard("Edit", file_path=path, old_string="a", new_string="b") == expected
    assert guard("Write", file_path=path, content="x") == expected


# ------------------------------------------------------------------ PreToolUse: Bash
@pytest.mark.parametrize(
    "cmd, expected",
    [
        ("cat .env", "deny"),
        ("grep PASSWORD .env", "deny"),
        ("cat .env.example", "allow"),
        ("cp x.json data/raw/5828004/v5/events.json", "deny"),
        ("echo hi > data/raw/5828004/note.txt", "deny"),
        ("sed -i 's/a/b/' data/raw/5828004/v5/match.json", "deny"),
        ("rm -rf data/raw/5828004", "deny"),
        ("mv data/video/5828004/5828004_broadcast.mp4 /tmp/", "deny"),
        ("ls -la data/raw/5828004", "allow"),
        (
            "ffmpeg -loglevel error -ss 10 -i data/video/5828004/5828004_broadcast.mp4 -frames:v 1 "
            "data/processed/video_checks/a.jpg",
            "allow",
        ),
        ("ffmpeg -i outputs/a.mp4 -c copy -y data/video/5828004/5828004_broadcast.mp4", "deny"),
        (".venv/bin/python -m pytest -q", "allow"),
        (".venv/bin/python -m pap.cli audit 5828004", "allow"),
        ("rm -rf outputs/old", "ask"),
        ("git reset --hard HEAD~1", "ask"),
        ("git clean -fdx", "ask"),
        ("git push --force origin main", "ask"),
        ("find outputs -name '*.xml' -delete", "ask"),
        ("clickhouse-client --query 'SELECT 1'", "ask"),
        ("git status --short", "allow"),
        ("git add -f private/set_piece_rules.py", "deny"),
        ("git add --force private/", "deny"),
        ("git -C /Users/me/Developer/performance-analysis-platform add -f private/set_piece_rules.py", "deny"),
        ("git stage -f private/set_piece_rules.py", "deny"),
        ("git add -f .", "deny"),
        ("git add -fA", "deny"),
        ("git add --all --force", "deny"),
        ("git add -f priv*", "deny"),
        ("cd repo && git add -f .claude/skills/local-notes/SKILL.md", "deny"),
        ("git add --fo private/x.py", "deny"),
        ("git add --forc .", "deny"),
        ("git commit --no-verif -m wip", "deny"),
        ("git -c core.hooksPath=/dev/null commit -m wip", "deny"),
        ("git config core.hooksPath /tmp/none", "deny"),
        ("git -c alias.put='add -f' put private/x.py", "deny"),
        ("sh -c 'git add -f private/x.py'", "deny"),
        ('bash -c "cd repo; git add -f private"', "deny"),
        ("eval git add -f private/x.py", "deny"),
        ("git add --f private/x.py", "deny"),
        ("bash -e -c 'git add -f private/x.py'", "deny"),
        ("bash --norc -c 'git add -f private/x.py'", "deny"),
        ("echo `git add -f private/x.py`", "deny"),
        ("git --config-env=core.hooksPath=HOOKS commit -m wip", "deny"),
        ("chmod -x .git/hooks/pre-commit", "deny"),
        ("rm .git/hooks/pre-push", "deny"),
        ("echo '[core]' >> .git/config", "deny"),
        ("ls .git/hooks", "allow"),
        ("git commit -m '-n is a flag'", "allow"),
        ("git config user.name 'Martim Jesus'", "allow"),
        ("git add -f private/x.py;echo done", "deny"),
        ("/usr/bin/git -c core.quotepath=off add -f private/x.py", "deny"),
        ("git update-index --add private/set_piece_rules.py", "deny"),
        ("git commit --no-verify -m wip", "deny"),
        ("git commit -nm wip", "deny"),
        ("git push --no-verify origin main", "deny"),
        ("git add -A", "allow"),
        ("git add -u && git commit -m 'drop the -f flag'", "allow"),
        ("git add pap/model/set_pieces.py tests/test_set_pieces.py", "allow"),
        ("git commit --amend --no-edit", "allow"),
        ("git log --follow -- pap/model/phases.py", "allow"),
        ("git push origin main", "allow"),
    ],
)
def test_bash(cmd, expected):
    assert guard("Bash", command=cmd) == expected


# ------------------------------------------------------------------ PreToolUse: ClickHouse MCP
MCP = "mcp__clickhouse__run_query"


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("SELECT * FROM db.tracking_frames LIMIT 10", "deny"),
        ("SELECT frame, x FROM db.tracking_frames LIMIT 10", "deny"),  # no match_id filter
        ("SELECT frame, x FROM db.tracking_frames WHERE match_id = 5828004 LIMIT 100", "allow"),
        ("SELECT type FROM match_events WHERE match_id IN (1, 2) LIMIT 50", "allow"),
        ("SELECT type FROM match_events LIMIT 50", "deny"),  # events tables are large too
        ("SELECT label FROM matches", "deny"),  # no LIMIT
        ("SELECT label FROM matches LIMIT 5000", "deny"),  # above the cap
        ("SELECT label FROM matches LIMIT 10, 20", "allow"),
        ("SELECT label FROM matches WHERE label = 'drop table x' LIMIT 5", "allow"),
        ("DESCRIBE TABLE match_events", "allow"),
        ("SHOW TABLES", "allow"),
        ("DROP TABLE matches", "deny"),
        ("SELECT 1 LIMIT 1; DROP TABLE x", "deny"),
        ("INSERT INTO t SELECT 1", "deny"),
        ("SELECT 1 LIMIT 1 SETTINGS readonly = 0", "deny"),
        ("", "deny"),
    ],
)
def test_clickhouse_sql(sql, expected):
    assert guard(MCP, query=sql) == expected


def test_chdb_denied():
    assert guard("mcp__clickhouse__run_chdb_select_query", query="SELECT 1") == "deny"


def test_other_tools_untouched():
    assert guard("Read", file_path=".env") == "allow"  # Read(.env) is denied by permissions, not by the hook
    assert guard("Grep", pattern="x") == "allow"


# ------------------------------------------------------------------ PostToolUse
def _mini_project(tmp_path: Path) -> Path:
    (tmp_path / "pap").mkdir()
    (tmp_path / ".claude" / "hooks").mkdir(parents=True)
    return tmp_path


def test_post_tool_ignores_non_code(tmp_path):
    root = _mini_project(tmp_path)
    rc, out, err = run_hook("post_tool_check.py", {"tool_name": "Edit", "tool_input": {"file_path": "README.md"}}, root)
    assert (rc, out, err) == (0, "", "")


def test_post_tool_reports_syntax_error(tmp_path):
    root = _mini_project(tmp_path)
    (root / "pap" / "bad.py").write_text("def f(:\n    return 1\n", encoding="utf-8")
    rc, out, err = run_hook(
        "post_tool_check.py", {"tool_name": "Write", "tool_input": {"file_path": str(root / "pap" / "bad.py")}}, root
    )
    assert rc == 2
    assert "SyntaxError" in err and "bad.py" in err
    assert len(err.splitlines()) <= 30


HAS_RUFF = (
    shutil.which("ruff") is not None
    or subprocess.run([sys.executable, "-m", "ruff", "--version"], capture_output=True).returncode == 0
)


@pytest.mark.skipif(not HAS_RUFF, reason="ruff not installed")
def test_post_tool_reports_lint_error(tmp_path):
    root = _mini_project(tmp_path)
    (root / "pap" / "lint.py").write_text("import os\n\n\ndef f():\n    return 1\n", encoding="utf-8")
    rc, out, err = run_hook(
        "post_tool_check.py", {"tool_name": "Edit", "tool_input": {"file_path": str(root / "pap" / "lint.py")}}, root
    )
    assert rc == 2
    assert "ruff" in err and "F401" in err


def test_post_tool_clean_code_is_silent(tmp_path):
    root = _mini_project(tmp_path)
    (root / "pap" / "good.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    rc, out, err = run_hook(
        "post_tool_check.py", {"tool_name": "Write", "tool_input": {"file_path": str(root / "pap" / "good.py")}}, root
    )
    assert (rc, err) == (0, "")


# ------------------------------------------------------------------ SessionStart
def test_session_start_reports_status():
    rc, out, err = run_hook("session_start.py", {"hook_event_name": "SessionStart", "source": "startup"})
    assert rc == 0, err
    assert "Phase:" in out and "Current task:" in out
    # A public clone has the manifest but not the licensed data: the hook must say which one it is.
    have_events = (ROOT / "data" / "raw" / "5828004").exists()
    assert "Match 5828004:" in out and ("events ok" if have_events else "events MISSING") in out
    assert len(out.splitlines()) <= 15


# ------------------------------------------------------------------ Stop
def _stop_project(tmp_path: Path, fingerprint_matches: bool, review: bool = True) -> Path:
    root = _mini_project(tmp_path)
    (root / "pap" / "m.py").write_text("X = 1\n", encoding="utf-8")
    sys.path.insert(0, str(HOOKS))
    try:
        from _common import fingerprint, save_state
    finally:
        sys.path.pop(0)
    fp = fingerprint(root) if fingerprint_matches else "old"
    state = {"last_validation": {"fingerprint": fp, "scope": "fast", "timestamp": "t"}}
    if review:
        state["last_review"] = {"fingerprint": fp, "part": "x", "verdict": "PASS", "timestamp": "t"}
    save_state(root, state)
    return root


def test_stop_blocks_unvalidated_code(tmp_path):
    root = _stop_project(tmp_path, fingerprint_matches=False)
    rc, out, _ = run_hook("stop_guard.py", {"hook_event_name": "Stop", "stop_hook_active": False}, root)
    assert rc == 0 and json.loads(out)["decision"] == "block"


def test_stop_does_not_loop(tmp_path):
    root = _stop_project(tmp_path, fingerprint_matches=False)
    rc, out, _ = run_hook("stop_guard.py", {"hook_event_name": "Stop", "stop_hook_active": True}, root)
    msg = json.loads(out)
    assert "decision" not in msg and "tests" in msg["systemMessage"]


def test_stop_allows_validated_code(tmp_path):
    root = _stop_project(tmp_path, fingerprint_matches=True)
    rc, out, _ = run_hook("stop_guard.py", {"hook_event_name": "Stop", "stop_hook_active": False}, root)
    assert (rc, out.strip()) == (0, "")


def test_stop_reports_missing_review(tmp_path):
    root = _stop_project(tmp_path, fingerprint_matches=True, review=False)
    rc, out, _ = run_hook("stop_guard.py", {"hook_event_name": "Stop", "stop_hook_active": False}, root)
    assert "review" in json.loads(out)["systemMessage"]


# ------------------------------------------------------------------ static configuration
def test_claude_config_is_valid():
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_claude_config.py")], capture_output=True, text=True, timeout=60
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert "agents=6 skills=6 rules=6" in p.stdout


def test_settings_wire_every_hook():
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    hooks = settings["hooks"]
    assert set(hooks) == {"PreToolUse", "PostToolUse", "SessionStart", "Stop"}
    assert "Bash" in hooks["PreToolUse"][0]["matcher"] and "mcp__clickhouse__" in hooks["PreToolUse"][0]["matcher"]
    deny = settings["permissions"]["deny"]
    assert "Read(.env)" in deny and "Edit(/data/raw/**)" in deny


def test_secrets_not_in_repo_files():
    mcp = (ROOT / ".mcp.json").read_text(encoding="utf-8")
    assert "PASSWORD" not in mcp
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for line in example.splitlines():
        if line.startswith(("CLICKHOUSE_PASSWORD", "CLICKHOUSE_USER", "CLICKHOUSE_HOST")):
            assert line.split("=", 1)[1].strip() == "", f"placeholder expected: {line.split('=')[0]}"
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "data/raw/**", "data/video/**"):
        assert pattern in ignored
