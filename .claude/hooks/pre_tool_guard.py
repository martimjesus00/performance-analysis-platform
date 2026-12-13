#!/usr/bin/env python3
"""PreToolUse guard: protects raw data, media, credentials and the ClickHouse server.

Decisions
* deny (exit 2, reason on stderr):
  - Edit/Write/MultiEdit/NotebookEdit on data/raw/**, *.parquet, *.mp4/.mov/.m4v/.mkv,
    .env (but not .env.example) or .git/**
  - Bash commands that mention .env (credential exposure)
  - Bash commands that combine a mutating verb with raw data or protected media
  - ClickHouse MCP queries that are not bounded, read-only, single SELECT/DESCRIBE/SHOW/EXPLAIN
* ask (JSON permissionDecision "ask"): other destructive shell commands (rm, git reset --hard,
  git clean, forced push, ...), so the user approves each one explicitly.
* allow: everything else (no output, exit 0).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys

from _common import load_settings, project_root, read_hook_input, relative_path

FILE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
MEDIA_SUFFIXES = (".parquet", ".mp4", ".mov", ".m4v", ".mkv")
ENV_RE = re.compile(r"(^|/)\.env($|\.(?!example$)[^/]+$)")
BASH_ENV_RE = re.compile(r"(^|[\s'\"=/<>|;&(])\.env(?!\.example)(\b|$)")
MUTATING_RE = re.compile(
    r"(^|[\s;&|(])(rm|mv|cp|rsync|tee|truncate|dd|chmod|chown|ln|touch|unzip|tar|install|shred)\b"
    r"|(^|[^<>&0-9])>{1,2}(?!&)|\bsed\s+-i|\bperl\s+-i|\bgit\s+(rm|mv|checkout|restore|clean|reset)\b"
)
DESTRUCTIVE_PATTERNS = [
    (re.compile(r"(^|[\s;&|(])rm\s"), "file deletion (rm)"),
    (re.compile(r"(^|[\s;&|(])(rmdir|unlink|shred)\s"), "file deletion"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "git reset --hard discards work"),
    (re.compile(r"\bgit\s+clean\b"), "git clean deletes untracked files"),
    (re.compile(r"\bgit\s+push\b.*(--force|\s-f\b)"), "forced git push"),
    (re.compile(r"\bgit\s+branch\s+-D\b"), "forced branch deletion"),
    (re.compile(r"\bgit\s+(checkout|restore)\s+(--\s|\.)"), "discarding working-tree changes"),
    (re.compile(r"\bfind\b.*\s-delete\b"), "find -delete"),
    (re.compile(r"\brsync\b.*--delete"), "rsync --delete"),
    (re.compile(r"\bgit\s+filter-(branch|repo)\b"), "history rewrite"),
]
CLICKHOUSE_CLI_RE = re.compile(r"\bclickhouse(-client|\s+client)\b")
GIT_GLOBAL_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--config-env"}
SHELL_SEPARATORS = {";", "&&", "||", "|", "&", "(", ")"}
SHELL_WRAPPERS = {"sh", "bash", "zsh", "dash"}
GIT_HOOKS_FILES_RE = re.compile(r"\.git/(hooks|config)\b")
MEDIA_TOOL_RE = re.compile(r"\bffmpeg\b")
PROTECTED_DIR_RE = re.compile(r"(^|/)data/(raw|video)/")
SQL_FORBIDDEN_RE = re.compile(
    r"\b(insert|alter|drop|truncate|create|rename|optimize|kill|system|grant|revoke|attach|detach|delete|update"
    r"|replace|backup|restore|set|settings|outfile)\b"
    # table functions that reach files, other servers or the network
    r"|\b(url|s3|s3cluster|file|remote|remotesecure|mysql|postgresql|hdfs|jdbc|odbc|executable|gcs"
    r"|azureblobstorage|cluster|clusterallreplicas)\s*\("
)
SQL_ALLOWED_START = ("select", "with", "describe", "desc", "show", "explain", "exists")


def deny(reason: str) -> None:
    sys.stderr.write(f"Blocked by project guard: {reason}\n")
    sys.exit(2)


def ask(reason: str) -> None:
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "ask",
                    "permissionDecisionReason": f"Project guard: {reason}. Approve only if intended.",
                }
            }
        )
    )
    sys.exit(0)


def is_protected_path(rel: str) -> str:
    r = rel.lower()
    if r.startswith("data/raw/") or "/data/raw/" in r:
        return "raw data is immutable (data/raw/**)"
    if r.endswith(MEDIA_SUFFIXES):
        return "tracking/video files are protected"
    if ENV_RE.search(r):
        return "credential files (.env) are never edited by Claude"
    if r.startswith(".git/") or "/.git/" in r:
        return "git internals are protected"
    return ""


def media_tool_writes_protected(cmd: str) -> bool:
    """True when ffmpeg gets a protected path anywhere except as an input (-i <path>)."""
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    for i, tok in enumerate(tokens):
        if PROTECTED_DIR_RE.search(tok) and (i == 0 or tokens[i - 1] != "-i"):
            return True
    return False


def _tokens(cmd: str) -> list:
    lexer = shlex.shlex(cmd.replace("`", " ; "), posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return cmd.split()


def nested_commands(cmd: str, depth: int = 0) -> list:
    """The command plus the command strings it runs through sh/bash/zsh -c or eval (two levels)."""
    out = [cmd]
    if depth >= 2:
        return out
    tokens = _tokens(cmd)
    for i, tok in enumerate(tokens):
        base = os.path.basename(tok)
        if base in SHELL_WRAPPERS:
            j = i + 1
            while j < len(tokens) and tokens[j].startswith("-") and not re.fullmatch(r"-[a-z]*c[a-z]*", tokens[j]):
                j += 1  # other shell options (-e, --norc, ...) before -c
            if j + 1 < len(tokens) and re.fullmatch(r"-[a-z]*c[a-z]*", tokens[j]):
                out += nested_commands(tokens[j + 1], depth + 1)
        elif base == "eval":
            j = i + 1
            while j < len(tokens) and tokens[j] not in SHELL_SEPARATORS:
                j += 1
            out += nested_commands(" ".join(tokens[i + 1 : j]), depth + 1)
    return out


def git_invocations(cmd: str) -> list:
    """(subcommand, arguments, global options) of every git call in a shell command."""
    tokens = _tokens(cmd)
    calls, i = [], 0
    while i < len(tokens):
        if os.path.basename(tokens[i]) != "git":
            i += 1
            continue
        j, options = i + 1, []
        while j < len(tokens) and tokens[j].startswith("-") and tokens[j] not in SHELL_SEPARATORS:
            name, eq, value = (
                tokens[j].partition("=") if tokens[j].startswith("--") else (tokens[j][:2], "", tokens[j][2:])
            )
            if name in GIT_GLOBAL_WITH_VALUE and not eq and not value and j + 1 < len(tokens):
                options.append((name, tokens[j + 1]))
                j += 2
            else:
                options.append((name, value))  # -ccore.x=y, --config-env=core.x=VAR
                j += 1
        k = j + 1
        while k < len(tokens) and tokens[k] not in SHELL_SEPARATORS:
            k += 1
        if j < len(tokens):
            calls.append((tokens[j], tokens[j + 1 : k], options))
        i = k
    return calls


def _short_flags(args: list) -> str:
    """Letters of the short options before '--' (e.g. '-fA' -> 'fA'); quoted values are skipped."""
    out = []
    for a in args:
        if a == "--":
            break
        if a.startswith("-") and not a.startswith("--") and not any(c.isspace() for c in a):
            out.append(a[1:])
    return "".join(out)


def _long_option(args: list, full: str, shortest: int) -> bool:
    """True when an argument is `full` or an abbreviation git accepts (at least `shortest` chars)."""
    for a in args:
        if a == "--":
            break
        name = a.split("=", 1)[0]
        if a.startswith("--") and len(name) >= shortest and full.startswith(name):
            return True
    return False


def _sets_hooks_or_alias(key: str) -> bool:
    return key.lower().startswith(("core.hookspath", "alias."))


def git_rule_broken(cmd: str) -> str:
    """Reason to deny a git call that could version ignored files or switch off the git hooks, else ''."""
    for command in nested_commands(cmd):
        for sub, args, options in git_invocations(command):
            if any(opt in ("-c", "--config-env") and _sets_hooks_or_alias(value) for opt, value in options):
                return "setting git hooks or aliases inline (-c) is blocked: the git hooks guard private and licensed material"
            if sub == "config":
                keys = [i for i, a in enumerate(args) if _sets_hooks_or_alias(a)]
                if any(i + 1 < len(args) and not args[i + 1].startswith("-") for i in keys):
                    return "changing core.hooksPath or git aliases is blocked: the git hooks guard private and licensed material"
            if sub in ("add", "stage") and (_long_option(args, "--force", 3) or "f" in _short_flags(args)):
                return "forced 'git add' is blocked: ignored files (private/, .claude/skills/local-*/, data) hold confidential, licensed or raw material and are never versioned; ask the owner if a forced add is really needed"
            if sub == "update-index" and "--add" in args:
                return "'git update-index --add' is blocked: it can version ignored files"
            if sub in ("commit", "push", "merge", "rebase", "cherry-pick", "am") and (
                _long_option(args, "--no-verify", 6) or (sub == "commit" and "n" in _short_flags(args))
            ):
                return "skipping the git hooks (--no-verify) is blocked: they stop private and licensed material from being versioned"
    return ""


def strip_sql(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"'(?:[^'\\]|\\.)*'", "''", sql)  # neutralise string literals
    return re.sub(r"\s+", " ", sql).strip().lower()


def check_sql(query: str, settings: dict) -> str:
    """Return a reason to deny, or '' when the query is acceptable."""
    ch = settings.get("clickhouse", {})
    max_rows, large_tables = ch.get("mcp_max_rows"), ch.get("large_tables")
    if (
        isinstance(max_rows, bool)
        or not isinstance(max_rows, int)
        or max_rows <= 0
        or not (isinstance(large_tables, list) and large_tables and all(isinstance(t, str) for t in large_tables))
    ):
        return "config/settings.json: clickhouse.mcp_max_rows / clickhouse.large_tables missing or invalid"
    large_tables = [t.lower() for t in large_tables]
    q = strip_sql(query or "")
    if not q:
        return "empty query"
    if ";" in q.rstrip(";"):
        return "one statement per call"
    q = q.rstrip(";").strip()
    if not q.startswith(SQL_ALLOWED_START):
        return "only SELECT / WITH / DESCRIBE / SHOW / EXPLAIN are allowed"
    if SQL_FORBIDDEN_RE.search(q) and not q.startswith(("describe", "desc", "show", "explain")):
        return "write or administrative keyword in query"
    if q.startswith(("select", "with")):
        m = re.search(r"\blimit\s+(\d+)(\s*,\s*(\d+))?", q)
        if not m:
            return f"add LIMIT <= {max_rows}"
        n = int(m.group(3) or m.group(1))
        if n > max_rows:
            return f"LIMIT {n} exceeds the project cap of {max_rows} rows"
        for t in large_tables:
            if t in q:
                if re.search(r"select\s+\*", q):
                    return f"SELECT * on a table matching '{t}' is not allowed; name the columns"
                if not re.search(r"\bwhere\b.*\bmatch_id\b\s*(=|in\b)", q):
                    return f"queries on tables matching '{t}' must filter by match_id"
    return ""


def main() -> None:
    data = read_hook_input()
    tool = data.get("tool_name", "")
    tin = data.get("tool_input") or {}
    root = project_root()

    if tool in FILE_TOOLS:
        rel = relative_path(tin.get("file_path") or tin.get("notebook_path"), root)
        reason = is_protected_path(rel)
        if reason:
            deny(f"{reason}: {rel}")
        return

    if tool == "Bash":
        cmd = tin.get("command", "") or ""
        if BASH_ENV_RE.search(cmd):
            deny("commands that touch .env could expose credentials; the Python loader reads it")
        touches_protected = ("data/raw" in cmd) or any(s in cmd.lower() for s in MEDIA_SUFFIXES)
        if touches_protected and MUTATING_RE.search(cmd):
            deny("raw data and media files are read-only; write derived files to data/processed/")
        if MEDIA_TOOL_RE.search(cmd) and media_tool_writes_protected(cmd):
            deny("ffmpeg may read data/raw or data/video only as an input (-i); write to outputs/ or data/processed/")
        reason = git_rule_broken(cmd)
        if reason:
            deny(reason)
        if GIT_HOOKS_FILES_RE.search(cmd) and MUTATING_RE.search(cmd):
            deny("git hooks and .git/config are protected: they guard private and licensed material")
        if CLICKHOUSE_CLI_RE.search(cmd):
            ask("direct ClickHouse client call; prefer the read-only MCP tool or pap.io.clickhouse")
        for pattern, label in DESTRUCTIVE_PATTERNS:
            if pattern.search(cmd):
                ask(label)
        return

    if tool.startswith("mcp__") and "clickhouse" in tool.lower():
        if tool.endswith("__run_query") or tool.endswith("__run_select_query"):
            reason = check_sql(tin.get("query", ""), load_settings(root))
            if reason:
                deny(f"ClickHouse query rejected ({reason})")
        elif tool.endswith("__run_chdb_select_query"):
            deny("chDB is not used in this project")
        return


if __name__ == "__main__":
    main()
