"""pap/video/tactical.py: the team's lines linked at one exact frame."""

import numpy as np
import pytest
from conftest import requires_tracking

from pap import config
from pap.analysis import formations as F
from pap.video import tactical as T


def test_line_counts():
    assert T.line_counts("4231") == [4, 2, 3, 1] and T.line_counts("343flat") == [3, 4, 3]


@pytest.mark.parametrize("n", [F.OUTFIELD_MIN, 9, F.OUTFIELD_MAX])
def test_every_template_splits_into_lines_back_to_front(n):
    names, tmpl, _ = F.templates(n)
    for name in names:
        xy = np.round(tmpl[names.index(name)], 3)
        lines = T.template_lines(name, n)
        assert [len(x) for x in lines] == T.line_counts(name), name
        assert sorted(s for x in lines for s in x) == list(range(n)), name
        for line in lines:  # left to right inside a line (template y > 0 is the attacking left)
            assert (np.diff(xy[line, 1]) <= 0).all(), name
        for a, b in zip(lines, lines[1:]):
            assert xy[a, 0].max() <= xy[b, 0].min(), name  # each line is not behind the previous one
            if xy[a, 0].max() == xy[b, 0].min():  # a depth tie across two lines: central slots go deeper
                tie = xy[a, 0].max()
                assert np.abs(xy[a][xy[a, 0] == tie, 1]).max() <= np.abs(xy[b][xy[b, 0] == tie, 1]).min(), name


def test_tied_depths_put_the_wingers_with_the_striker():
    names, _, labels = F.templates(10)
    lines = T.template_lines("31213", 10)
    lab = labels[names.index("31213")]
    assert [str(lab[s]) for s in lines[3]] == ["CAM"]
    assert sorted(str(lab[s]) for s in lines[4]) == ["LW", "RW", "ST"]


def test_template_lines_need_the_right_number_of_players():
    with pytest.raises(ValueError):
        T.template_lines("235", 9)


def test_plot_coordinates():
    length, width = config.get("pitch", "length"), config.get("pitch", "width")
    # the team attacks left to right; its attacking-left touchline (w = 0) is drawn at the top
    assert tuple(map(float, T.plot_xy(0.0, 0.0))) == (0.0, width)
    assert tuple(map(float, T.plot_xy(length, width))) == (length, 0.0)
    # the opponents' own goal line is on the right, their attacking left at the bottom
    assert tuple(map(float, T.opponent_xy(0.0, 0.0))) == (length, 0.0)
    assert len(T.LINE_COLOURS) >= max(len(T.line_counts(n)) for n in F.templates(10)[0])


@requires_tracking
def test_frame_lines_and_drawing(final, tmp_path):
    fr = F.formation_frames(final, 1598)
    t = float(fr["video_s"].iloc[len(fr) // 2])
    info = T.frame_lines(final, 1598, t)
    assert [len(x) for x in info["lines"]] == T.line_counts(info["row"]["formation"])
    assert sorted(p for x in info["lines"] for p in x) == sorted(info["players"]["player_id"])
    assert not set(info["labels"]) & F.goalkeepers(final, 1598)
    for line in info["lines"]:  # linked from one touchline to the other
        w = info["players"].set_index("player_id").loc[line, "w"].to_numpy()
        assert (np.diff(w) >= 0).all()
    out = T.draw(final, 1598, t, tmp_path / "view.png")
    assert out.exists() and out.stat().st_size > 10_000
    image = tmp_path / "frame.png"
    import matplotlib.pyplot as plt

    plt.imsave(image, np.zeros((72, 128, 3)))
    assert T.draw(final, 1598, t, tmp_path / "side.png", image=image).exists()


@requires_tracking
def test_an_instant_outside_the_offensive_phase_is_refused(final):
    times = np.sort(F.formation_frames(final, 1598)["video_s"].to_numpy())
    others = F.formation_frames(final, 12274)["video_s"].to_numpy()
    i = np.clip(np.searchsorted(times, others), 1, len(times) - 1)
    far = others[np.minimum(np.abs(others - times[i - 1]), np.abs(others - times[i])) > 5.0]
    assert len(far)
    with pytest.raises(ValueError, match="not in its organised offensive phase"):
        T.frame_lines(final, 1598, float(far[0]))
