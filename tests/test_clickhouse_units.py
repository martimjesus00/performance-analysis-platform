"""A ClickHouse event store gives the same events as Wyscout's files (synthetic rows, no credentials).

Some stores keep Wyscout locations scaled to a pitch in metres and their video times as 32-bit
floats, call pass accuracy `is_accurate`, and keep neither the aerial duel type nor the number of
events of a possession: the mapper restores what the file loader gives.
"""

import numpy as np
import pandas as pd
import pytest

from pap import config
from pap.io.clickhouse import location_scale, map_events

UNITS_X = [36, 100, 0, 51, 5, 88]
UNITS_Y = [46, 0, 100, 50, 51, 30]


def _raw(x, y, **extra):
    n = len(x)
    frame = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "match_id": 7,
            "match_period": "1H",
            "minute": 0,
            "second": np.arange(n),
            "match_timestamp": [f"00:00:{i:02d}.000" for i in range(n)],
            "video_timestamp": np.float32(np.arange(n) + 2.122).astype(float),
            "team_id": 1,
            "primary_type": ["pass", "duel", "duel", "pass", "goal_kick", "pass"][:n],
            "secondary_types": [[], ["aerial_duel"], ["loose_ball_duel"], [], [], []][:n],
            "x": x,
            "y": y,
            "pass_end_x": x,
            "pass_end_y": y,
            "possession_id": [10, 10, 10, 11, 11, None][:n],
            "possession_start_x": x,
            "possession_start_y": y,
        }
    )
    for k, v in extra.items():
        frame[k] = v
    return frame


def _scale():
    length, width = config.get("clickhouse", "store_pitch_m")
    return length / 100.0, width / 100.0


def test_locations_in_metres_come_back_as_wyscout_units():
    sx, sy = _scale()
    xm = np.float32(np.array(UNITS_X) * sx).astype(float)  # as a 32-bit store keeps them
    ym = np.float32(np.array(UNITS_Y) * sy).astype(float)
    ev = map_events(_raw(xm, ym), 7).sort_values("event_id")
    assert ev["x"].tolist() == UNITS_X and ev["y"].tolist() == UNITS_Y
    assert ev["end_x"].tolist() == UNITS_X and ev["possession_start_y"].tolist() == UNITS_Y


def test_wyscout_units_are_kept():
    ev = map_events(_raw(UNITS_X, UNITS_Y), 7).sort_values("event_id")
    assert ev["x"].tolist() == UNITS_X and ev["y"].tolist() == UNITS_Y
    assert location_scale(ev) is None


def test_unknown_convention_is_refused():
    with pytest.raises(ValueError, match="location_units"):
        map_events(_raw([36.3, 104.7, 0.2, 51.1, 5.0, 88.0], UNITS_Y), 7)


def test_forced_units(monkeypatch):
    real_get = config.get
    monkeypatch.setattr(
        config, "get", lambda s, k: "metres" if (s, k) == ("clickhouse", "location_units") else real_get(s, k)
    )
    sx, sy = _scale()
    ev = map_events(_raw(list(np.array(UNITS_X) * sx), list(np.array(UNITS_Y) * sy)), 7).sort_values("event_id")
    assert np.allclose(ev["x"], UNITS_X) and np.allclose(ev["y"], UNITS_Y)


def test_file_loader_fields_are_restored():
    raw = _raw(UNITS_X, UNITS_Y, is_accurate=[True, None, None, False, None, True])
    ev = map_events(raw, 7).sort_values("event_id").reset_index(drop=True)
    assert ev["pass_accurate"].tolist() == [True, None, None, False, None, True]  # `is_accurate` in some stores
    assert ev["duel_type"].tolist()[:3] == [None, "aerial_duel", None]  # loose-ball duels have no type
    assert ev["possession_events_n"].tolist()[:5] == [3, 3, 3, 2, 2] and pd.isna(ev["possession_events_n"][5])
    assert ev["video_s"].tolist() == [round(i + 2.122, 3) for i in range(6)]  # milliseconds, not float32 noise


def test_only_the_newest_version_of_an_event_is_kept():
    from pap.io.clickhouse import latest_versions

    raw = _raw(UNITS_X[:3], UNITS_Y[:3])
    old = raw.iloc[[1]].assign(_version=1, primary_type="touch")
    new = raw.assign(_version=2)
    kept = latest_versions(pd.concat([new, old], ignore_index=True))
    assert len(kept) == 3 and kept.loc[kept["id"] == 2, "primary_type"].item() == "duel"
    with pytest.raises(RuntimeError, match="version"):
        latest_versions(pd.concat([raw, raw.iloc[[0]]], ignore_index=True))
