"""Load Wyscout API files (v3/v4/v5 JSON) for any league into the common model.

Accepted inputs
* a folder that contains events.json (+ match.json, formations.json, directions.json, physicaldata.json)
* a folder with version sub-folders (e.g. 5828004/v5/events.json): the newest version is used
* a .zip archive with any of the above layouts
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from pap import config
from pap.model.match import EVENT_COLUMNS, MatchData


def _ts_to_s(ts: Optional[str]) -> float:
    if not ts:
        return np.nan
    try:
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except ValueError:
        return np.nan


def _to_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _g(d: Optional[dict], *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def find_data_dir(path: Path) -> Path:
    """Return the folder that holds events.json (newest vN sub-folder when present)."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        target = config.CACHE_DIR / "unzipped" / path.stem
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path) as zf:
                zf.extractall(target)
        path = target
    candidates = [p.parent for p in path.rglob("events.json")]
    if not candidates:
        raise FileNotFoundError(f"No events.json under {path}")

    def version_key(p: Path):
        m = re.search(r"v(\d+)$", p.name)
        return int(m.group(1)) if m else 0

    return sorted(candidates, key=version_key)[-1]


def normalize_events(raw_events: list, match_id: int) -> pd.DataFrame:
    rows = []
    for e in raw_events:
        t = e.get("type") or {}
        loc = e.get("location") or {}
        ps = e.get("pass") or {}
        sh = e.get("shot") or {}
        gd = e.get("groundDuel") or {}
        ad = e.get("aerialDuel") or {}
        ca = e.get("carry") or {}
        inf = e.get("infraction") or {}
        po = e.get("possession") or {}
        end = ps.get("endLocation") or ca.get("endLocation") or {}
        att = po.get("attack") or {}
        rows.append(
            {
                "match_id": match_id,
                "event_id": e.get("id"),
                "related_event_id": e.get("relatedEventId"),
                "period": e.get("matchPeriod"),
                "minute": e.get("minute"),
                "second": e.get("second"),
                "match_s": _ts_to_s(e.get("matchTimestamp")),
                "video_s": _to_float(e.get("videoTimestamp")),
                "team_id": _g(e, "team", "id"),
                "team_name": _g(e, "team", "name"),
                "team_formation": _g(e, "team", "formation"),
                "opp_id": _g(e, "opponentTeam", "id"),
                "opp_name": _g(e, "opponentTeam", "name"),
                "opp_formation": _g(e, "opponentTeam", "formation"),
                "player_id": _g(e, "player", "id"),
                "player_name": _g(e, "player", "name"),
                "player_position": _g(e, "player", "position"),
                "type": t.get("primary"),
                "secondary": list(t.get("secondary") or []),
                "x": loc.get("x"),
                "y": loc.get("y"),
                "end_x": end.get("x"),
                "end_y": end.get("y"),
                "pass_accurate": ps.get("accurate") if ps else None,
                "pass_length": ps.get("length") if ps else None,
                "pass_height": ps.get("height") if ps else None,
                "recipient_id": _g(ps, "recipient", "id"),
                "recipient_name": _g(ps, "recipient", "name"),
                "shot_xg": sh.get("xg") if sh else None,
                "shot_on_target": sh.get("onTarget") if sh else None,
                "shot_goal": sh.get("isGoal") if sh else None,
                "shot_body_part": sh.get("bodyPart") if sh else None,
                "duel_type": gd.get("duelType") if gd else ("aerial_duel" if ad else None),
                "duel_kept": gd.get("keptPossession") if gd else None,
                "duel_recovered": gd.get("recoveredPossession") if gd else None,
                "duel_progressed": gd.get("progressedWithBall") if gd else None,
                "duel_stopped": gd.get("stoppedProgress") if gd else None,
                "aerial_first_touch": ad.get("firstTouch") if ad else None,
                "carry_progression": ca.get("progression") if ca else None,
                "possession_id": po.get("id"),
                "possession_team_id": _g(po, "team", "id"),
                "possession_types": list(po.get("types") or []),
                "possession_event_index": po.get("eventIndex"),
                "possession_events_n": po.get("eventsNumber"),
                "possession_duration": _to_float(po.get("duration")),
                "possession_start_x": _g(po, "startLocation", "x"),
                "possession_start_y": _g(po, "startLocation", "y"),
                "possession_end_x": _g(po, "endLocation", "x"),
                "possession_end_y": _g(po, "endLocation", "y"),
                "possession_xg": att.get("xg") if att else None,
                "possession_with_shot": att.get("withShot") if att else None,
                "possession_flank": att.get("flank") if att else None,
                "yellow_card": bool(inf.get("yellowCard")) if inf else False,
                "red_card": bool(inf.get("redCard")) if inf else False,
            }
        )
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    num_cols = [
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
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(["match_s", "event_id"], kind="mergesort").reset_index(drop=True)
    return df


def _load_json(folder: Path, name: str):
    p = folder / name
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _players_table(events: pd.DataFrame, match_json: Optional[dict], formations: pd.DataFrame) -> pd.DataFrame:
    ev_players = (
        events.dropna(subset=["player_id"])
        .query("player_id != 0")
        .groupby(["player_id", "team_id"])
        .agg(
            name=("player_name", "first"),
            position=("player_position", lambda s: s.mode().iat[0] if not s.mode().empty else None),
            n_events=("event_id", "count"),
        )
        .reset_index()
    )
    ev_players["player_id"] = ev_players["player_id"].astype(int)
    ev_players["team_id"] = ev_players["team_id"].astype(int)
    shirt = {}
    starters = set()
    subs_in, subs_out = {}, {}
    if match_json:
        for tid, td in (match_json.get("teamsData") or {}).items():
            form = td.get("formation") or {}
            for p in form.get("lineup") or []:
                shirt[(int(p["playerId"]), int(tid))] = p.get("shirtNumber")
                starters.add(int(p["playerId"]))
            for p in form.get("bench") or []:
                shirt[(int(p["playerId"]), int(tid))] = p.get("shirtNumber")
            for s in form.get("substitutions") or []:
                subs_in[int(s["playerIn"])] = s.get("minute")
                subs_out[int(s["playerOut"])] = s.get("minute")
    rows = []
    known = set(zip(ev_players.player_id, ev_players.team_id))
    for (pid, tid), sn in shirt.items():
        if (pid, tid) not in known:
            rows.append({"player_id": pid, "team_id": tid, "name": None, "position": None, "n_events": 0})
    players = pd.concat([ev_players, pd.DataFrame(rows)], ignore_index=True) if rows else ev_players
    players["shirt"] = [shirt.get((p, t)) for p, t in zip(players.player_id, players.team_id)]
    players["starter"] = players.player_id.isin(starters)
    players["minute_in"] = players.player_id.map(subs_in)
    players["minute_out"] = players.player_id.map(subs_out)
    if not formations.empty:
        pos = formations.explode("players").dropna(subset=["players"])
        if not pos.empty:
            pos = pd.DataFrame(
                {
                    "player_id": [p["playerId"] for p in pos["players"]],
                    "wy_position": [p["position"] for p in pos["players"]],
                }
            )
            main_pos = pos.groupby("player_id")["wy_position"].agg(lambda s: s.mode().iat[0])
            players["wy_position"] = players.player_id.map(main_pos)
    if "wy_position" not in players:
        players["wy_position"] = players["position"].str.lower()
    players["wy_position"] = players["wy_position"].fillna(players["position"].str.lower())
    return players


def _formations_table(form_json: Optional[dict]) -> pd.DataFrame:
    if not form_json:
        return pd.DataFrame(
            columns=[
                "team_id",
                "scheme",
                "start_video_s",
                "end_video_s",
                "period_start",
                "period_end",
                "players_on_field",
                "players",
            ]
        )
    rows = []
    for side, segs in form_json.items():
        for s in segs:
            rows.append(
                {
                    "team_id": int(s.get("teamId")),
                    "scheme": s.get("scheme"),
                    "start_video_s": _to_float(s.get("startSec")),
                    "end_video_s": _to_float(s.get("endSec")),
                    "period_start": s.get("matchPeriodStart"),
                    "period_end": s.get("matchPeriodEnd"),
                    "players_on_field": s.get("playersOnField"),
                    "players": s.get("players") or [],
                }
            )
    return pd.DataFrame(rows).sort_values(["team_id", "start_video_s"]).reset_index(drop=True)


def _physical_table(phys_json) -> Optional[pd.DataFrame]:
    if not phys_json:
        return None
    rows = []
    for team in phys_json:
        for p in team.get("players", []):
            for m in p.get("metrics", []):
                for v in m.get("values", []):
                    rows.append(
                        {
                            "team_id": int(team.get("teamId")),
                            "team_name": team.get("teamName"),
                            "player_id": int(p.get("id")),
                            "player_name": p.get("name"),
                            "metric": m.get("name"),
                            "phase": v.get("phase"),
                            "value": _to_float(v.get("value")),
                        }
                    )
    return pd.DataFrame(rows) if rows else None


def load_match(path) -> MatchData:
    folder = find_data_dir(Path(path))
    ev_json = _load_json(folder, "events.json")
    raw_events = ev_json.get("events", ev_json) if isinstance(ev_json, dict) else ev_json
    match_json = _load_json(folder, "match.json") or {}
    match_id = int(match_json.get("wyId") or (raw_events[0].get("matchId") if raw_events else 0))
    events = normalize_events(raw_events, match_id)
    formations = _formations_table(_load_json(folder, "formations.json"))
    directions_raw = _load_json(folder, "directions.json")
    directions = None
    if directions_raw:
        alias = {"1H": "1H", "2H": "2H", "E1": "1E", "E2": "2E", "1E": "1E", "2E": "2E"}
        directions = {  # periods that were not played (no extra time) carry no team
            alias.get(k, k): int(v["leftToRightTeamId"])
            for k, v in directions_raw.items()
            if v.get("leftToRightTeamId") is not None
        }

    teams = {}
    names = events.dropna(subset=["team_id"]).groupby("team_id")["team_name"].first().to_dict()
    for tid, td in (match_json.get("teamsData") or {}).items():
        tid = int(tid)
        teams[tid] = {
            "name": names.get(tid, str(tid)),
            "side": td.get("side"),
            "score": td.get("score"),
            "score_ht": td.get("scoreHT"),
            "score_et": td.get("scoreET"),
            "score_p": td.get("scoreP"),
            "coach_id": td.get("coachId"),
        }
    for tid, name in names.items():
        teams.setdefault(int(tid), {"name": name, "side": None, "score": None})

    players = _players_table(events, match_json, formations)
    md = MatchData(
        match_id=match_id,
        label=match_json.get("label") or f"Match {match_id}",
        date=str(match_json.get("dateutc") or match_json.get("date") or ""),
        competition=str(match_json.get("competitionId") or ""),
        teams=teams,
        players=players,
        events=events,
        formations=formations,
        directions=directions,
        source=f"wyscout-files:{folder}",
        physical=_physical_table(_load_json(folder, "physicaldata.json")),
    )
    set_final_scores(md)
    return md


def set_final_scores(md: MatchData) -> None:
    """Final score from the events (goals + own goals), so extra time is always included.

    Penalty shoot-out kicks (period "P") are not goals of the match and are excluded.
    """
    ev = md.events[md.events["period"] != "P"]
    goals = ev[(ev["shot_goal"] == True)]  # noqa: E712
    own = ev[ev["secondary"].apply(lambda s: "own_goal" in s)]
    for tid, info in md.teams.items():
        n = int((goals["team_id"] == tid).sum()) + int((own["opp_id"] == tid).sum())
        if goals.empty and own.empty:
            n = max(int(info.get("score") or 0), int(info.get("score_et") or 0))
        info["score_total"] = n
