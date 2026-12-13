#!/usr/bin/env bash
# Launches the official ClickHouse MCP server (mcp-clickhouse) for Claude Code, read-only.
#
# * Credentials come only from the project's .env file (never from .mcp.json or the repo).
# * Write access, DROP and chDB are forced off whatever .env says.
# * Query timeout and connection timeouts are bounded; result size is capped by the
#   project's PreToolUse hook (LIMIT <= clickhouse.mcp_max_rows in config/settings.json).
# * Nothing secret is printed: errors name the missing variable, never its value.
set -euo pipefail

ROOT="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ENV_FILE="$ROOT/.env"
MCP_VERSION="0.7.0"

if [ ! -f "$ENV_FILE" ]; then
  echo "clickhouse-mcp: $ENV_FILE not found. Copy .env.example to .env and fill in the read-only account." >&2
  exit 1
fi

# Export only CLICKHOUSE_* keys from .env (KEY=VALUE lines; quotes stripped; no shell evaluation).
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|'#'*) continue ;; esac
  key="${line%%=*}"; val="${line#*=}"
  case "$key" in CLICKHOUSE_*) ;; *) continue ;; esac
  val="${val%\"}"; val="${val#\"}"; val="${val%\'}"; val="${val#\'}"
  export "$key=$val"
done < "$ENV_FILE"

for v in CLICKHOUSE_HOST CLICKHOUSE_USER CLICKHOUSE_PASSWORD; do
  if [ -z "${!v:-}" ]; then echo "clickhouse-mcp: $v is empty in .env" >&2; exit 1; fi
done

export CLICKHOUSE_PORT="${CLICKHOUSE_PORT:-443}"
export CLICKHOUSE_SECURE="${CLICKHOUSE_SECURE:-true}"
export CLICKHOUSE_CONNECT_TIMEOUT="${CLICKHOUSE_CONNECT_TIMEOUT:-15}"
export CLICKHOUSE_MCP_QUERY_TIMEOUT="${CLICKHOUSE_MCP_QUERY_TIMEOUT:-30}"
# Forced safety settings (not overridable from .env)
export CLICKHOUSE_ALLOW_WRITE_ACCESS=false
export CLICKHOUSE_ALLOW_DROP=false
export CHDB_ENABLED=false

if ! command -v uv >/dev/null 2>&1; then
  echo "clickhouse-mcp: 'uv' is not installed (see README > Quick start)." >&2
  exit 1
fi
exec uv run --quiet --with "mcp-clickhouse==${MCP_VERSION}" --python 3.12 mcp-clickhouse
