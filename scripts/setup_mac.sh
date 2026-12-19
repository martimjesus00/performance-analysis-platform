#!/usr/bin/env bash
# One-time setup on the Mac (Intel or Apple Silicon). Idempotent: safe to re-run.
#   bash scripts/setup_mac.sh
# Creates .venv with the newest suitable Python (3.11-3.13; unravelsports needs >= 3.11), installs requirements, runs the
# test suite and the Claude Code configuration check, and writes logs/setup_mac.log.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs
LOG="logs/setup_mac.log"
exec > >(tee "$LOG") 2>&1

echo "== performance-analysis-platform setup ($(date '+%Y-%m-%d %H:%M'))"
echo "macOS: $(sw_vers -productVersion 2>/dev/null || echo '?')  arch: $(uname -m)"

echo "== Python interpreters found"
BEST=""; BEST_VER=0
for cand in python3.13 python3.12 python3.11 python3 /usr/local/bin/python3 /opt/homebrew/bin/python3 /usr/bin/python3; do
  P="$(command -v "$cand" 2>/dev/null || true)"; [ -z "$P" ] && continue
  V="$("$P" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || true)"; [ -z "$V" ] && continue
  echo "  $cand -> $P ($V)"
  N="$("$P" -c 'import sys; print(sys.version_info[0]*100+sys.version_info[1])')"
  if [ "$N" -ge 311 ] && [ "$N" -le 313 ] && [ "$N" -gt "$BEST_VER" ]; then BEST="$P"; BEST_VER="$N"; fi
done
if [ -z "$BEST" ]; then
  echo "ERROR: no Python 3.11-3.13 found. Install one (e.g. from python.org) and re-run." ; exit 1
fi
echo "Using: $BEST ($("$BEST" --version 2>&1))"

if [ ! -x .venv/bin/python ]; then
  "$BEST" -m venv .venv || { echo "ERROR: venv creation failed"; exit 1; }
elif ! .venv/bin/python -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)'; then
  echo "ERROR: the existing .venv uses $(.venv/bin/python --version 2>&1); 3.11-3.13 is needed."
  echo "       Remove it (rm -rf .venv) and run this script again." ; exit 1
fi
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt -r requirements-dev.txt || { echo "ERROR: pip install failed"; exit 1; }
[ -d .git ] && .venv/bin/python scripts/git_guard.py install
echo "== Installed"
.venv/bin/python -c 'import sys, numpy, pandas, pyarrow; print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| pandas", pandas.__version__, "| pyarrow", pyarrow.__version__)'
.venv/bin/python -m pip show clickhouse-connect python-dotenv pytest ruff 2>/dev/null | grep -E "^(Name|Version)" | paste - -

echo "== Optional tools"
for t in uv ffmpeg ffprobe claude git; do printf "  %-8s %s\n" "$t" "$(command -v $t || echo 'not found')"; done

echo "== Claude Code configuration check"
.venv/bin/python scripts/check_claude_config.py || true

echo "== Test suite"
.venv/bin/python scripts/validate.py --full || true
echo "== Done. Log: $LOG"
