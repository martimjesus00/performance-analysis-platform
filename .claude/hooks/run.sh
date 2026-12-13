#!/usr/bin/env bash
# Runs a hook script with the project's virtual environment when it exists,
# otherwise with the system python3 (hooks use the standard library only).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${CLAUDE_PROJECT_DIR:-$(cd "$HERE/../.." && pwd)}"
if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="$(command -v python3)"; fi
exec "$PY" "$HERE/$1"
