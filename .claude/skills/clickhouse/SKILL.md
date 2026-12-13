---
name: clickhouse
description: Safe use of a read-only ClickHouse event store - bounded query patterns, the read-only MCP server and the Python loader. Load before any ClickHouse query or loader change.
when_to_use: Questions about the ClickHouse database, finding matches, inspecting tables, or loading events from ClickHouse.
user-invocable: true
---
# ClickHouse event store (read-only)

**Paths:** ingestion = Python loader `pap/io/clickhouse.py` (`load_match(..., source="clickhouse")`). Exploration = MCP server `clickhouse` (tools `list_databases`, `list_tables`, `run_query`). Credentials, the database and the table names live only in `.env` (`CLICKHOUSE_HOST/PORT/USER/PASSWORD/DATABASE/SECURE`, `CLICKHOUSE_EVENTS_TABLE`, `CLICKHOUSE_MATCHES_TABLE`). Credentials never appear in code, logs or chat; database and table names stay out of versioned files. Connection: HTTPS, port 443, `secure=true`.

Notes that are specific to one deployment (table list, sizes, known ids) belong in a local skill under `.claude/skills/local-*/`, which git ignores. Never copy them into versioned files.

## Query rules (enforced by `.claude/hooks/pre_tool_guard.py`)
- One read-only statement: `SELECT`/`WITH`/`DESCRIBE`/`SHOW`/`EXPLAIN`/`EXISTS`.
- `SELECT` needs `LIMIT` ≤ `clickhouse.mcp_max_rows` (config). A query whose text contains one of the `clickhouse.large_tables` fragments (tracking, events), normally in a table name, additionally needs `WHERE … match_id = …` (or `IN (…)`) and named columns. Large tables whose names contain neither fragment are not recognised: filter them by `match_id` anyway.
- Server timeouts come from `config/settings.json` → `clickhouse`. Write access is disabled in the MCP launcher (`CLICKHOUSE_ALLOW_WRITE_ACCESS=false`) and should also be impossible for the database account.

## Patterns
```sql
SHOW TABLES;                                                   -- what exists
DESCRIBE TABLE <events_table>;                                 -- schema first
SELECT match_id, label, date_utc FROM <matches_table>
 WHERE label ILIKE '%Spain%' ORDER BY date_utc DESC LIMIT 20;
SELECT count() FROM <events_table> WHERE match_id = 5828004 LIMIT 1;
```
Versioned tables (several rows per id with a version column) must be deduplicated before joining, e.g. `ORDER BY _version DESC LIMIT 1 BY id`. Column names above are illustrative: confirm them with `DESCRIBE`.

## Loader mapping
`COLUMN_ALIASES` in `pap/io/clickhouse.py` maps unknown column names to the common schema and is **not yet verified against a real database**. Before trusting ClickHouse events: run `.venv/bin/python -m pap.io.clickhouse --describe`, fix the aliases, and add a test comparing one match loaded from files and from ClickHouse (same event count, periods, teams, shots, goals).
