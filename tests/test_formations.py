"""pap/analysis/formations.py: EFPI template matching frame by frame (D-012)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import requires_tracking

from pap import config
from pap.analysis import formations as F


def _players(name: str, n: int = 10, shrink: float = 0.65, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Players on template `name` (template frame), shrunk uniformly to a team block, with noise.
    Neutral for both scalings: no template-specific stretching is built in."""
    names, tmpl, _ = F.templates(n)
    rng = np.random.default_rng(seed)
    xy = tmpl[names.index(name)] * shrink
    return xy + rng.normal(0.0, noise, xy.shape)


def _with_scaling(monkeypatch, scaling: str) -> None:
    real_get = config.get
    monkeypatch.setattr(config, "get", lambda s, k: scaling if (s, k) == ("formations", "scaling") else real_get(s, k))


def _recognised(n: int, noise: float = 0.0) -> float:
    names, _, _ = F.templates(n)
    hits = [F.match_formation(_players(m, n, noise=noise, seed=i))["formation"] == m for i, m in enumerate(names)]
    return float(np.mean(hits))


def test_every_distinct_mplsoccer_shape_is_a_template():
    from unravel.soccer.models.formations.detection import Formations

    forms = Formations(pitch_length=config.get("pitch", "length"), pitch_width=config.get("pitch", "width"))
    for n in (F.OUTFIELD_MIN, 9, F.OUTFIELD_MAX):
        raw = dict(forms.get_formation_positions_left_to_right()[n])
        names, tmpl, _ = F.templates(n)
        for k, xy in raw.items():  # every mplsoccer shape is kept (once, under the shortest alias)
            assert any(F.same_shape(xy, t) for t in tmpl), k
        for i in range(len(names)):  # and no two templates are the same shape
            assert not any(F.same_shape(tmpl[i], tmpl[j]) for j in range(i))
    names, _, _ = F.templates(10)
    assert len(names) > 60 and "3511" in names and "3331" in names  # different shapes, both kept
    assert "433" in names and "41221" not in names  # identical shapes: the shorter name


def test_same_shape_compares_point_sets():
    a = np.array([[0.0, 1.0], [0.0, -1.0], [5.0, 0.0]])
    assert F.same_shape(a, a[::-1])
    b = np.array([[0.0, -1.0], [5.0, 1.0], [5.0, 0.0]])  # same x values and same y values, other points
    assert not F.same_shape(a, b)


def test_shapes_are_found_with_both_scalings(monkeypatch):
    for scaling in F.SCALINGS:
        _with_scaling(monkeypatch, scaling)
        for n in (F.OUTFIELD_MIN, 9, F.OUTFIELD_MAX):
            assert _recognised(n, noise=1.0) >= (0.75 if n == F.OUTFIELD_MIN else 0.95), (scaling, n)
    _with_scaling(monkeypatch, "rows")
    with pytest.raises(ValueError):
        F.match_formation(_players("442"))


def test_default_scaling_is_efpi_as_published():
    assert config.get("formations", "scaling") == "joint"


@pytest.mark.parametrize("name", ["433", "4231", "352", "41212", "235", "2323"])
def test_shape_is_found_through_noise_and_shuffling(name):
    rng = np.random.default_rng(7)
    xy = _players(name, noise=0.8, seed=3)[rng.permutation(10)]
    found = F.match_formation(xy)
    assert found["formation"] == name
    assert found["second"] != name and found["margin"] > 0


def test_left_and_right_follow_the_attacking_direction():
    # team frame: w = 0 is the attacking-left touchline; a back four from left to right
    names, tmpl, _ = F.templates(10)
    xy = tmpl[names.index("442")] * 0.65
    d = xy[:, 0] + config.get("pitch", "length") / 2
    w = config.get("pitch", "width") / 2 - xy[:, 1]
    found = F.match_formation(F.to_template_frame(d, w))
    back = np.argsort(d)[:4]
    left_back, right_back = back[np.argmin(w[back])], back[np.argmax(w[back])]
    assert found["labels"][left_back].startswith("L") and found["labels"][right_back].startswith("R")


def test_fewer_outfield_players_use_their_own_templates():
    for n in (F.OUTFIELD_MIN, 9):
        names, _, _ = F.templates(n)
        assert F.match_formation(_players(names[-1], n=n))["formation"] == names[-1]


def test_in_possession_structures_are_their_own_templates():
    from unravel.soccer.models.formations.detection import Formations

    forms = Formations(pitch_length=config.get("pitch", "length"), pitch_width=config.get("pitch", "width"))
    mplsoccer_names = set(dict(forms.get_formation_positions_left_to_right()[10]))
    names, _, _ = F.templates(10)
    for lines in F.IN_POSSESSION:
        name = "".join(map(str, lines))
        assert name in names and name not in mplsoccer_names  # added, never shadowed by an mplsoccer shape
    xy, labels = F.in_possession_template((2, 3, 5))
    assert len(xy) == 10 and list(labels[:2]) == ["LCB", "RCB"] and labels[-1] == "RW"
    assert (np.diff(sorted(set(xy[:, 0]))) > 0).all()  # lines from the back to the front


def test_display_names():
    assert F.display("4231") == "4-2-3-1" and F.display("343flat") == "3-4-3 flat"


def test_goalkeepers_from_either_position_field():
    players = pd.DataFrame(
        {
            "team_id": [1, 1, 1, 1, 2],
            "player_id": [10, 11, 12, 13, 20],
            "position": ["GK", None, "CB", np.nan, "GK"],
            "wy_position": [np.nan, "gk", "cb", None, "gk"],
        }
    )
    assert F.goalkeepers(SimpleNamespace(players=players), 1) == {10, 11}


def test_stability_rule():
    costs = np.array([10.0, 9.5, 8.0])
    assert F.stability_step(None, 2, costs, 0.1, restart=False) == 2  # first frame: the cheapest
    assert F.stability_step(0, 1, np.array([10.0, 9.5]), 0.1, restart=False) == 0  # 5 % cheaper: kept
    assert F.stability_step(0, 2, costs, 0.1, restart=False) == 2  # 20 % cheaper: changes
    assert F.stability_step(0, 1, np.array([10.0, 9.5]), 0.1, restart=True) == 1  # new possession or count
    assert F.stability_step(1, 1, costs, 0.1, restart=False) == 1


def _frames(rows):
    cols = ["team_id", "period", "possession_id", "video_s", "formation", "moment", "n_estimated", "n_players"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


def test_timeline_merges_consecutive_frames_and_breaks_at_changes():
    rows = [(1, "1H", 7, 10.0 + 0.2 * i, "433", "build_up", 0, 10) for i in range(5)]  # 10.0-10.8
    rows += [(1, "1H", 7, 11.0 + 0.2 * i, "235", "progression", 2, 10) for i in range(3)]  # formation change
    rows += [(1, "1H", 8, 11.6, "235", "progression", 0, 10)]  # new possession
    rows += [(1, "1H", 8, 13.0, "235", F.NO_MOMENT, 0, 10)]  # after a gap longer than allowed
    tl = F.formation_timeline(_frames(rows))
    assert list(tl.columns) == F.TIMELINE_COLUMNS
    assert tl["formation"].tolist() == ["433", "235", "235", "235"] and tl["frames"].tolist() == [5, 3, 1, 1]
    assert tl["estimated_share"].tolist()[1] == pytest.approx(0.2) and tl["moments"].iloc[3] == F.NO_MOMENT


def test_timeline_of_no_frames_is_empty():
    assert F.formation_timeline(pd.DataFrame(columns=F.FRAME_COLUMNS)).empty


@requires_tracking
def test_reference_match_frame_by_frame(final):
    from pap.model.availability import count_on_pitch

    fr = F.formation_frames(final, 1598)
    assert list(fr.columns) == F.FRAME_COLUMNS and len(fr) > 1000
    keepers = F.goalkeepers(final, 1598)
    assert keepers and not any(set(p) & keepers for p in fr["positions"])  # outfield players only
    assert (fr["n_estimated"] <= fr["n_players"]).all()
    # every outfield player on the pitch is there (no frame in the middle of a substitution)
    assert (fr["n_players"] == count_on_pitch(final, 1598, fr["video_s"].to_numpy(float)) - 1).all()
    assert set(fr["moment"]) <= set(F.MOMENTS) | {F.NO_MOMENT} and (fr["moment"] == F.NO_MOMENT).any()
    # the stability rule: inside a possession the formation only changes to that frame's cheapest template
    same = fr["possession_id"].eq(fr["possession_id"].shift()) & fr["n_players"].eq(fr["n_players"].shift())
    changed = same & fr["formation"].ne(fr["formation"].shift())
    assert (fr.loc[changed, "formation"] == fr.loc[changed, "best"]).all()
    assert (fr["formation"] == fr["best"]).mean() > 0.6
    assert ((fr["margin"] < 0) == (fr["formation"] != fr["best"])).all()  # kept, no longer the cheapest
    tl = F.formation_timeline(fr)
    assert tl["frames"].sum() == len(fr) and (tl["end_video_s"] > tl["start_video_s"]).all()
    pd.testing.assert_frame_equal(fr, F.formation_frames(final, 1598))  # cached copy, same result
    only = F.formation_frames(final, 1598, moments=["finishing"])
    assert len(only) and set(only["moment"]) == {"finishing"}


def test_structures_with_fewer_players_keep_their_lines():
    nine = F.in_possession_structures(9)
    assert {(1, 3, 5), (2, 2, 5), (2, 3, 4)} <= set(nine) and all(sum(x) == 9 for x in nine)
    assert all(sum(x) == 8 for x in F.in_possession_structures(8))
    names, _, _ = F.templates(9)
    assert "234" in names and "2142" in names  # two at the back with the wide players high
