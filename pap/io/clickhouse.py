"""Load a match from a ClickHouse event store (Wyscout-style tables) into the common model.

Credentials, the database and the table names come from the `.env` file (never from the code):
    CLICKHOUSE_HOST=...
    CLICKHOUSE_PORT=443
    CLICKHOUSE_USER=...
    CLICKHOUSE_PASSWORD=...
    CLICKHOUSE_DATABASE=...
    CLICKHOUSE_EVENTS_TABLE=...
    CLICKHOUSE_MATCHES_TABLE=...

The table schemas are introspected at run time and mapped onto the common event schema,
so a renamed column only needs a new alias in COLUMN_ALIASES. Run
`python -m pap.io.clickhouse --describe` to print the columns the server exposes.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from pap import config
from pap.model.match import EVENT_COLUMNS, MatchData

PERIOD_START_S = {"1H": 0, "2H": 2700, "1E": 5400, "2E": 6300, "P": 7200}  # match clock at each period start
TABLE_ENV = {"events": "CLICKHOUSE_EVENTS_TABLE", "matches": "CLICKHOUSE_MATCHES_TABLE"}  # names live in .env
WYSCOUT_SCALE = 100.0  # Wyscout locations run 0-100 along each axis
VERSION_COLUMNS = ("_version", "version")  # a store may keep several versions of a row
MATCH_ID_COLUMNS = ("match_id", "wyscout_match_id", "id")  # the matches table's match id, first one present
# location columns of the common schema (x with its y): converted together when the store keeps metres
LOCATION_PAIRS = (
    ("x", "y"),
    ("end_x", "end_y"),
    ("possession_start_x", "possession_start_y"),
    ("possession_end_x", "possession_end_y"),
)

# target column -> candidate source columns (first one present wins)
COLUMN_ALIASES: Dict[str, List[str]] = {
    "event_id": ["id", "event_id"],
    "related_event_id": ["related_event_id"],
    "match_id": ["match_id"],
    "period": ["match_period", "period"],
    "minute": ["minute"],
    "second": ["second"],
    "match_timestamp": ["match_timestamp"],
    "video_s": ["video_timestamp", "video_ts", "videotimestamp"],
    "team_id": ["team_id"],
    "team_name": ["team_name"],
    "team_formation": ["team_formation"],
    "opp_id": ["opponent_team_id", "opponent_id"],
    "opp_name": ["opponent_team_name", "opponent_name"],
    "opp_formation": ["opponent_team_formation", "opponent_formation"],
    "player_id": ["player_id"],
    "player_name": ["player_name"],
    "player_position": ["player_position"],
    "type": ["primary_type", "type_primary"],
    "secondary": ["secondary_types", "type_secondary"],
    "x": ["x", "location_x"],
    "y": ["y", "location_y"],
    "end_x": ["pass_end_location_x", "pass_end_x", "end_location_x", "end_x"],
    "end_y": ["pass_end_location_y", "pass_end_y", "end_location_y", "end_y"],
    "carry_end_x": ["carry_end_location_x", "carry_end_x"],
    "carry_end_y": ["carry_end_location_y", "carry_end_y"],
    "pass_accurate": ["pass_accurate", "is_accurate"],
    "pass_length": ["pass_length"],
    "pass_height": ["pass_height"],
    "recipient_id": ["pass_recipient_id", "recipient_id"],
    "recipient_name": ["pass_recipient_name", "recipient_name"],
    "shot_xg": ["shot_xg"],
    "shot_on_target": ["shot_on_target"],
    "shot_goal": ["shot_is_goal", "shot_goal", "is_goal"],
    "shot_body_part": ["shot_body_part"],
    "duel_type": ["duel_type"],
    "duel_kept": ["duel_kept_possession"],
    "duel_recovered": ["duel_recovered_possession"],
    "duel_progressed": ["duel_progressed_with_ball"],
    "duel_stopped": ["duel_stopped_progress"],
    "aerial_first_touch": ["duel_first_touch", "aerial_duel_first_touch"],
    "carry_progression": ["carry_progression"],
    "possession_id": ["possession_id"],
    "possession_team_id": ["possession_team_id"],
    "possession_types": ["possession_types"],
    "possession_event_index": ["possession_event_index"],
    "possession_events_n": ["possession_events_number", "possession_events_n"],
    "possession_duration": ["possession_duration"],
    "possession_start_x": ["possession_start_location_x", "possession_start_x"],
    "possession_start_y": ["possession_start_location_y", "possession_start_y"],
    "possession_end_x": ["possession_end_location_x", "possession_end_x"],
    "possession_end_y": ["possession_end_location_y", "possession_end_y"],
    "possession_xg": ["possession_attack_xg"],
    "possession_with_shot": ["possession_attack_with_shot"],
    "possession_flank": ["possession_attack_flank"],
    "yellow_card": ["infraction_yellow_card"],
    "red_card": ["infraction_red_card"],
}

PERIOD_ALIASES = {
    "1H": "1H",
    "2H": "2H",
    "1E": "1E",
    "2E": "2E",
    "E1": "1E",
    "E2": "2E",
    "P": "P",
    "1": "1H",
    "2": "2H",
    "3": "1E",
    "4": "2E",
    "5": "P",
}


def _ts_to_s(v) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    try:
        h, m, s = str(v).split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except ValueError:
        return np.nan


def resolve_columns(available: Iterable[str]) -> Dict[str, Optional[str]]:
    avail = {c.lower(): c for c in available}
    out = {}
    for target, cands in COLUMN_ALIASES.items():
        out[target] = next((avail[c.lower()] for c in cands if c.lower() in avail), None)
    return out


def _flag(v) -> Optional[bool]:
    """True/False from a bool or 0/1 value; None when missing (as in the Wyscout file loader)."""
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return None
    return bool(v)


def _whole(values: pd.Series) -> bool:
    v = values.dropna().astype(float)
    return bool(np.isclose(v, np.round(v)).all())


def location_scale(df: pd.DataFrame) -> Optional[Tuple[float, float]]:
    """Divisors (x, y) that turn the store's event locations into Wyscout units; None when they are
    Wyscout units already.

    `clickhouse.location_units`: 'wyscout'; 'metres' (Wyscout units scaled to `clickhouse.store_pitch_m`);
    'auto': metres when every location is a whole Wyscout unit once divided back, but not as it is
    (Wyscout gives whole units). Raises when no reading fits (locations beyond 0-100 that are not whole
    units in metres): the store's convention must then be set by hand."""
    mode = config.get("clickhouse", "location_units")
    if mode not in ("auto", "wyscout", "metres"):
        raise ValueError(f"clickhouse.location_units must be 'auto', 'wyscout' or 'metres', not {mode!r}")
    length, width = (float(v) for v in config.get("clickhouse", "store_pitch_m"))
    scale = (length / WYSCOUT_SCALE, width / WYSCOUT_SCALE)
    if mode != "auto":
        return scale if mode == "metres" else None
    xs = pd.concat([pd.to_numeric(df[cx], errors="coerce") for cx, _ in LOCATION_PAIRS]).dropna()
    ys = pd.concat([pd.to_numeric(df[cy], errors="coerce") for _, cy in LOCATION_PAIRS]).dropna()
    if xs.empty or ys.empty:
        return None
    if _whole(xs / scale[0]) and _whole(ys / scale[1]) and not (_whole(xs) and _whole(ys)):
        return scale
    if xs.max() > WYSCOUT_SCALE or ys.max() > WYSCOUT_SCALE:
        raise ValueError(
            "event locations go beyond Wyscout's 0-100 and are not whole Wyscout units scaled to "
            "clickhouse.store_pitch_m: set clickhouse.location_units"
        )
    return None


def latest_versions(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per event: the newest version when the store keeps several (a version column)."""
    eid = resolve_columns(raw.columns).get("event_id")
    if eid is None or not raw[eid].duplicated().any():
        return raw
    version = next((c for c in raw.columns if c.lower() in VERSION_COLUMNS), None)
    if version is None:
        raise RuntimeError("events repeated with no version column to choose between them: check the table")
    return raw.sort_values(version, kind="mergesort").drop_duplicates(subset=[eid], keep="last")


def map_events(raw: pd.DataFrame, match_id: int) -> pd.DataFrame:
    """Map a raw ClickHouse events frame onto EVENT_COLUMNS: the same events as the Wyscout file loader
    (locations in Wyscout units, `location_scale`; aerial duels and events per possession as in the files)."""
    cols = resolve_columns(raw.columns)
    df = pd.DataFrame(index=raw.index)

    def take(target, default=None):
        src = cols.get(target)
        return raw[src] if src is not None else pd.Series([default] * len(raw), index=raw.index)

    for c in EVENT_COLUMNS:
        if c in ("match_s",):
            continue
        df[c] = take(c)
    df["match_id"] = take("match_id", match_id).fillna(match_id)
    # end location falls back to the carry end location
    if cols.get("end_x") is None or df["end_x"].isna().all():
        df["end_x"] = take("carry_end_x")
        df["end_y"] = take("carry_end_y")
    else:
        df["end_x"] = df["end_x"].where(df["end_x"].notna(), take("carry_end_x"))
        df["end_y"] = df["end_y"].where(df["end_y"].notna(), take("carry_end_y"))
    df["period"] = df["period"].astype(str).map(lambda p: PERIOD_ALIASES.get(p, p))
    ts = take("match_timestamp")
    if cols.get("match_timestamp"):
        df["match_s"] = ts.map(_ts_to_s)
    else:
        base = PERIOD_START_S
        df["match_s"] = [
            max(base.get(p, 0), m * 60 + s)
            for p, m, s in zip(df["period"], df["minute"].fillna(0), df["second"].fillna(0))
        ]
    df["video_s"] = pd.to_numeric(df["video_s"], errors="coerce")
    for c in ("secondary", "possession_types"):
        df[c] = df[c].map(lambda v: list(v) if isinstance(v, (list, tuple, np.ndarray)) else [])
    for c in ("yellow_card", "red_card"):
        df[c] = df[c].fillna(False).astype(bool)
    for c in ("pass_accurate", "shot_goal", "duel_kept"):  # bool or 0/1 in the store -> True/False/None
        df[c] = df[c].map(_flag).astype(object)
    num = [
        "x",
        "y",
        "end_x",
        "end_y",
        "pass_length",
        "shot_xg",
        "carry_progression",
        "possession_start_x",
        "possession_start_y",
        "possession_end_x",
        "possession_end_y",
        "possession_xg",
        "possession_duration",
    ]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    scale = location_scale(df)
    if scale is not None:
        whole = config.get("clickhouse", "location_units") == "auto"  # detected: every value is a whole unit
        for pair in LOCATION_PAIRS:
            for c, divisor in zip(pair, scale):
                units = df[c] / divisor
                df[c] = np.round(units) if whole else units
    # the store may keep video times as 32-bit floats: back to Wyscout's milliseconds
    df["video_s"] = df["video_s"].map(lambda v: round(v, 3))
    # Wyscout's files give a duel with an aerialDuel object the type aerial_duel (see the file loader)
    aerial = df["duel_type"].isna() & df["type"].eq("duel") & df["secondary"].map(lambda t: "aerial_duel" in t)
    df.loc[aerial, "duel_type"] = "aerial_duel"
    if cols.get("possession_events_n") is None:  # as in Wyscout's files: the events of the possession
        counts = df["possession_id"].map(df["possession_id"].value_counts())
        df["possession_events_n"] = counts.where(df["possession_id"].notna())
    df = df[EVENT_COLUMNS].sort_values(["match_s", "event_id"], kind="mergesort").reset_index(drop=True)
    return df


class ClickHouseSource:
    def __init__(self, client=None, database: Optional[str] = None, tables: Optional[Dict[str, str]] = None):
        self.database = database or os.environ.get("CLICKHOUSE_DATABASE") or ""
        self.tables = dict(tables or {})
        self._client = client

    def table(self, kind: str) -> str:
        """Qualified name of the 'events' or 'matches' table; database and names come from .env."""
        name = self.tables.get(kind) or os.environ.get(TABLE_ENV[kind]) or ""
        missing = [k for k, v in (("CLICKHOUSE_DATABASE", self.database), (TABLE_ENV[kind], name)) if not v]
        if missing:
            raise RuntimeError(f"{', '.join(missing)} not set. Fill in the .env file (see .env.example).")
        return f"{self.database}.{name}"

    # -------------------------------------------------------------- connection
    @property
    def client(self):
        if self._client is None:
            import clickhouse_connect

            missing = [
                k for k in ("CLICKHOUSE_HOST", "CLICKHOUSE_USER", "CLICKHOUSE_PASSWORD") if not os.environ.get(k)
            ]
            if missing:
                raise RuntimeError(f"{', '.join(missing)} not set. Fill in the .env file (see .env.example).")
            self._client = clickhouse_connect.get_client(
                host=os.environ["CLICKHOUSE_HOST"],
                port=int(os.environ.get("CLICKHOUSE_PORT") or 443),
                username=os.environ["CLICKHOUSE_USER"],
                password=os.environ["CLICKHOUSE_PASSWORD"],
                database=self.database,
                secure=(os.environ.get("CLICKHOUSE_SECURE") or "true").lower() != "false",
                connect_timeout=config.get("clickhouse", "connect_timeout_s"),
                send_receive_timeout=config.get("clickhouse", "send_receive_timeout_s"),
            )
        return self._client

    def query_df(self, sql: str, parameters: Optional[dict] = None) -> pd.DataFrame:
        return self.client.query_df(sql, parameters=parameters or {})

    def columns(self, kind: str) -> List[str]:
        df = self.query_df(f"DESCRIBE TABLE {self.table(kind)}")
        return df["name"].tolist()

    # -------------------------------------------------------------- matches
    def find_matches(
        self,
        team: Optional[str] = None,
        team_id: Optional[int] = None,
        competition_id: Optional[int] = None,
        season_id: Optional[int] = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        cols = set(self.columns("matches"))
        where, params = [], {}
        if team_id is not None:
            team_cols = [c for c in ("home_team_id", "away_team_id", "team_id") if c in cols]
            where.append("(" + " OR ".join(f"{c} = {{tid:Int64}}" for c in team_cols) + ")")
            params["tid"] = int(team_id)
        if team and "label" in cols:
            where.append("positionCaseInsensitiveUTF8(label, {team:String}) > 0")
            params["team"] = team
        if competition_id is not None and "competition_id" in cols:
            where.append("competition_id = {cid:Int64}")
            params["cid"] = int(competition_id)
        if season_id is not None and "season_id" in cols:
            where.append("season_id = {sid:Int64}")
            params["sid"] = int(season_id)
        order = next((c for c in ("date_utc", "match_date_utc", "date", "dateutc") if c in cols), None)
        sql = f"SELECT * FROM {self.table('matches')}"
        if where:
            sql += " WHERE " + " AND ".join(where)
        if order:
            sql += f" ORDER BY {order} DESC"
        sql += f" LIMIT {int(limit)}"
        return self.query_df(sql, params)

    # -------------------------------------------------------------- one match
    def load_match(self, match_id: int) -> MatchData:
        """Events of one match: named columns only, bounded by match_id and a row cap."""
        available = self.columns("events")
        versions = {c for c in available if c.lower() in VERSION_COLUMNS}
        wanted = sorted({c for c in resolve_columns(available).values() if c} | {"match_id"} | versions)
        cap = int(config.get("clickhouse", "max_events_per_match"))
        select = ", ".join(f"`{c}`" for c in wanted)
        events_table = self.table("events")
        raw = self.query_df(
            f"SELECT {select} FROM {events_table} WHERE match_id = {{mid:Int64}} LIMIT {cap + 1}",
            {"mid": int(match_id)},
        )
        if raw.empty:
            raise LookupError(f"No events for match {match_id} in {events_table}")
        if len(raw) > cap:
            raise RuntimeError(f"match {match_id}: more than {cap} event rows (duplicated versions?); check the table")
        return match_from_raw(latest_versions(raw), match_id, self._match_meta(match_id))

    def _match_meta(self, match_id: int) -> dict:
        try:
            cols = set(self.columns("matches"))
            key = next((c for c in MATCH_ID_COLUMNS if c in cols), "match_id")
            m = self.query_df(
                f"SELECT * FROM {self.table('matches')} WHERE {key} = {{mid:Int64}} LIMIT 1",
                {"mid": int(match_id)},
            )
        except Exception:  # pragma: no cover - meta is optional
            return {}
        return m.iloc[0].to_dict() if not m.empty else {}


def match_from_raw(raw: pd.DataFrame, match_id: int, meta: Optional[dict] = None) -> MatchData:
    from pap.io.wyscout_files import _players_table, set_final_scores

    meta = meta or {}
    events = map_events(raw, match_id)
    teams = {}
    for tid, g in events.dropna(subset=["team_id"]).groupby("team_id"):
        teams[int(tid)] = {
            "name": g["team_name"].dropna().iloc[0] if g["team_name"].notna().any() else str(tid),
            "side": None,
            "score": None,
        }
    for side in ("home", "away"):
        tid = meta.get(f"{side}_team_id")
        if tid is not None and int(tid) in teams:
            teams[int(tid)]["side"] = side
    players = _players_table(events, None, pd.DataFrame())
    md = MatchData(
        match_id=int(match_id),
        label=str(meta.get("label") or meta.get("match_label") or f"Match {match_id}"),
        date=str(meta.get("date_utc") or meta.get("match_date_utc") or ""),
        competition=str(meta.get("competition_id") or ""),
        teams=teams,
        players=players,
        events=events,
        source=f"clickhouse:{match_id}",
    )
    set_final_scores(md)
    return md


def _cli():  # pragma: no cover - manual diagnostics
    parser = argparse.ArgumentParser(description="ClickHouse diagnostics")
    parser.add_argument("--describe", action="store_true", help="print the columns of the main tables")
    parser.add_argument("--find", help="search matches whose label contains this text")
    args = parser.parse_args()
    src = ClickHouseSource()
    if args.describe:
        for kind in ("events", "matches"):
            cols = src.columns(kind)
            print(f"{src.table(kind)}: {len(cols)} columns")
            mapping = resolve_columns(cols) if kind == "events" else {}
            for target, srccol in mapping.items():
                print(f"  {target:24s} <- {srccol}")
            print("  all:", ", ".join(cols))
    if args.find:
        print(src.find_matches(team=args.find).head(30).to_string())


if __name__ == "__main__":  # pragma: no cover
    _cli()
