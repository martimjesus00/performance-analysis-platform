#!/usr/bin/env python3
"""SessionStart: print a short project status (added to Claude's context, ~10 lines).

Shows the development phase, the current task, the last successful validation and whether
the data each match manifest points to is present.
"""

from __future__ import annotations

import json

from _common import fingerprint, load_state, project_root


def main() -> None:
    root = project_root()
    lines = ["Project status (performance-analysis-platform):"]
    status_file = root / "project_status.json"
    try:
        st = json.loads(status_file.read_text(encoding="utf-8"))
        lines.append(f"- Phase: {st.get('phase', '?')} | Stage: {st.get('stage', '?')}")
        lines.append(f"- Current task: {st.get('current_task', '?')}")
        if st.get("awaiting_approval"):
            lines.append("- Awaiting user approval: " + "; ".join(st["awaiting_approval"]))
    except (OSError, ValueError):
        lines.append("- project_status.json missing or invalid")

    state = load_state(root)
    last = state.get("last_validation")
    if last:
        fresh = "up to date" if last.get("fingerprint") == fingerprint(root) else "STALE: code changed since"
        lines.append(f"- Last successful validation: {last.get('scope')} at {last.get('timestamp')} ({fresh})")
    else:
        lines.append("- Last successful validation: none recorded (run scripts/validate.py)")
    review = state.get("last_review")
    if review:
        lines.append(
            f"- Last independent review: {review.get('part')} -> {review.get('verdict')} ({review.get('timestamp')})"
        )

    for mf in sorted((root / "data" / "manifests").glob("*.json")):
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
        except ValueError:
            lines.append(f"- {mf.name}: invalid manifest")
            continue
        parts = []
        for key in ("events", "tracking", "video"):
            src = m.get(key) or {}
            path = src.get("path")
            if not path:
                parts.append(f"{key} none")
                continue
            ok = (root / path).exists()
            size = src.get("size_bytes")
            if ok and size and (root / path).is_file():
                ok = (root / path).stat().st_size == size
            parts.append(f"{key} {'ok' if ok else 'MISSING'}")
        video = m.get("video") or {}
        off = video.get("offset_status", "unverified")
        lines.append(f"- Match {m.get('match_id')}: " + ", ".join(parts) + f" | video offset {off}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
