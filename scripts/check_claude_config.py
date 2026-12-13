#!/usr/bin/env python3
"""Static check of the Claude Code configuration (no model call, no network).

Validates frontmatter of subagents, skills and rules against the documented fields,
the hooks and permissions in .claude/settings.json, and .mcp.json (no secrets inline).
Exit 1 when anything is wrong.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_KEYS = {
    "name",
    "description",
    "tools",
    "disallowedTools",
    "model",
    "permissionMode",
    "maxTurns",
    "skills",
    "mcpServers",
    "hooks",
    "memory",
    "background",
    "omitClaudeMd",
    "effort",
    "isolation",
    "color",
    "initialPrompt",
}
AGENT_MODELS = {"sonnet", "opus", "haiku", "fable", "inherit"}
SKILL_KEYS = {
    "name",
    "description",
    "when_to_use",
    "argument-hint",
    "arguments",
    "disable-model-invocation",
    "user-invocable",
    "allowed-tools",
    "disallowed-tools",
    "model",
    "effort",
    "context",
    "agent",
    "background",
    "hooks",
    "paths",
    "shell",
    "metadata",
    "license",
    "compatibility",
}
KNOWN_TOOLS = {
    "Read",
    "Write",
    "Edit",
    "MultiEdit",
    "Grep",
    "Glob",
    "Bash",
    "WebFetch",
    "WebSearch",
    "NotebookEdit",
    "TodoWrite",
    "Agent",
    "Task",
    "Skill",
}
HOOK_EVENTS = {
    "PreToolUse",
    "PostToolUse",
    "SessionStart",
    "Stop",
    "SubagentStop",
    "UserPromptSubmit",
    "PreCompact",
    "SessionEnd",
    "Notification",
}


def frontmatter(path: Path):
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return None, text
    end = text.find("\n---", 4)
    if end < 0:
        return None, text
    block, body = text[4:end], text[end + 4 :]
    data, key = {}, None
    for line in block.splitlines():
        if not line.strip():
            continue
        m = re.match(r"^([A-Za-z_-]+):\s*(.*)$", line)
        if m:
            key, val = m.group(1), m.group(2).strip()
            data[key] = val.strip('"') if val else []
        elif line.strip().startswith("- ") and key is not None:
            if not isinstance(data.get(key), list):
                data[key] = []
            data[key].append(line.strip()[2:].strip().strip('"'))
    return data, body


def main() -> int:
    errors, notes = [], []

    agents = sorted((ROOT / ".claude" / "agents").glob("*.md"))
    for a in agents:
        fm, body = frontmatter(a)
        if fm is None:
            errors.append(f"{a.name}: missing frontmatter")
            continue
        unknown = set(fm) - AGENT_KEYS
        if unknown:
            errors.append(f"{a.name}: unknown keys {sorted(unknown)}")
        for req in ("name", "description"):
            if not fm.get(req):
                errors.append(f"{a.name}: '{req}' is required")
        if fm.get("name") and fm["name"] != a.stem:
            errors.append(f"{a.name}: name '{fm['name']}' differs from file name")
        if fm.get("model") and fm["model"] not in AGENT_MODELS and not fm["model"].startswith("claude-"):
            errors.append(f"{a.name}: model '{fm['model']}' not recognised")
        tools = fm.get("tools")
        if isinstance(tools, str):
            bad = [
                t.strip()
                for t in tools.split(",")
                if t.strip() and t.strip().split("(")[0] not in KNOWN_TOOLS and not t.strip().startswith("mcp__")
            ]
            if bad:
                errors.append(f"{a.name}: unknown tools {bad}")
        if len(body.strip()) < 200:
            errors.append(f"{a.name}: system prompt too short")
        notes.append(f"agent {fm.get('name')}: model={fm.get('model', 'inherit')} tools={fm.get('tools', 'all')}")

    # Skills in .claude/skills/local-*/ are private notes of one machine (git-ignored), not project config.
    skills = sorted(
        p for p in (ROOT / ".claude" / "skills").glob("*/SKILL.md") if not p.parent.name.startswith("local-")
    )
    for s in skills:
        fm, body = frontmatter(s)
        if fm is None:
            errors.append(f"{s.parent.name}: SKILL.md without frontmatter")
            continue
        unknown = set(fm) - SKILL_KEYS
        if unknown:
            errors.append(f"{s.parent.name}: unknown keys {sorted(unknown)}")
        if not fm.get("description"):
            errors.append(f"{s.parent.name}: description missing")
        if fm.get("name") and fm["name"] != s.parent.name:
            errors.append(f"{s.parent.name}: name differs from folder")
        lines = len(s.read_text(encoding="utf-8").splitlines())
        if lines > 500:
            errors.append(f"{s.parent.name}: SKILL.md has {lines} lines (> 500)")
        for link in re.findall(r"\]\(([^)]+)\)", body):
            if not link.startswith(("http", "#")) and not (s.parent / link).exists() and not (ROOT / link).exists():
                errors.append(f"{s.parent.name}: broken link {link}")
        mode = "user-only" if fm.get("disable-model-invocation") == "true" else "model+user"
        notes.append(f"skill /{s.parent.name}: {mode}{' fork' if fm.get('context') == 'fork' else ''}")

    for r in sorted((ROOT / ".claude" / "rules").glob("*.md")):
        fm, _ = frontmatter(r)
        if fm is None or not isinstance(fm.get("paths"), list) or not fm["paths"]:
            errors.append(f"rule {r.name}: needs a 'paths' list (path-scoped rules only)")
        else:
            notes.append(f"rule {r.name}: {len(fm['paths'])} path patterns")

    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    for event, groups in settings.get("hooks", {}).items():
        if event not in HOOK_EVENTS:
            errors.append(f"settings: unknown hook event {event}")
        for g in groups:
            for h in g.get("hooks", []):
                m = re.search(r"run\.sh\"?\s+(\S+\.py)", h.get("command", ""))
                if m and not (ROOT / ".claude" / "hooks" / m.group(1)).exists():
                    errors.append(f"settings: hook script {m.group(1)} missing")
    perms = settings.get("permissions", {})
    if "Read(.env)" not in perms.get("deny", []):
        errors.append("settings: .env must be denied to Read")

    mcp = json.loads((ROOT / ".mcp.json").read_text(encoding="utf-8"))
    raw = json.dumps(mcp)
    if re.search(r"PASSWORD|password\"\s*:", raw):
        errors.append(".mcp.json must not contain credentials")
    for name, srv in mcp.get("mcpServers", {}).items():
        if "url" in srv and "type" not in srv:
            errors.append(f".mcp.json {name}: url without type")
        notes.append(f"mcp {name}: {srv.get('type', 'stdio')}")

    claude_md = ROOT / "CLAUDE.md"
    n = len(claude_md.read_text(encoding="utf-8").splitlines()) if claude_md.exists() else 0
    if n == 0 or n > 200:
        errors.append(f"CLAUDE.md has {n} lines (expected 1-200)")

    print(
        f"agents={len(agents)} skills={len(skills)} rules={len(list((ROOT / '.claude' / 'rules').glob('*.md')))} "
        f"CLAUDE.md={n} lines"
    )
    for line in notes:
        print("  " + line)
    for e in errors:
        print("ERROR " + e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
