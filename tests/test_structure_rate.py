"""Sampling rate of structure frames: durations and visibility thresholds use the rate the frames were
actually sampled at, not `tracking.analysis_hz` and not the spacing between the frames given."""

import dataclasses
from types import SimpleNamespace

import pytest
from conftest import SPAIN, requires_tracking

from pap import config
from pap.analysis import visibility as vis
from pap.analysis.common import view_hz


def _md(fps):
    return SimpleNamespace(tracking=SimpleNamespace(fps=fps))


@pytest.mark.parametrize(
    "fps, hz, expected",
    [
        (25.0, 5.0, 5.0),  # step 5
        (30.0, 5.0, 5.0),  # step 6
        (12.5, 5.0, 6.25),  # 12.5 / 5 = 2.5 -> step 2 (round half to even) -> 6.25 fps
        (25.0, 10.0, 12.5),  # 2.5 -> step 2 -> 12.5 fps, not the requested 10
        (3.0, 5.0, 3.0),  # kept rate below the requested rate -> step 1
        (2.5, 5.0, 2.5),  # 0.5 -> step 1 (never 0)
    ],
)
def test_view_hz_hand_values(fps, hz, expected):
    assert view_hz(_md(fps), hz) == pytest.approx(expected)


@requires_tracking
def test_view_hz_matches_frames_view_spacing(final):
    from pap.analysis.common import frames_view

    t = frames_view(final)["video_s"].to_numpy()
    spacing = float((t[1:] - t[:-1]).min())
    assert 1.0 / spacing == pytest.approx(view_hz(final), rel=0.02)


def _capture_hz(monkeypatch):
    """Record the `hz` passed to every visibility.player_summary call (direct or via sensitivity)."""
    seen = []
    original = vis.player_summary

    def spy(pos, policy="all", hz=None):
        seen.append(hz)
        return original(pos, policy, hz)

    monkeypatch.setattr(vis, "player_summary", spy)
    return seen


@requires_tracking
def test_isolated_frames_count_at_sampling_rate(final, monkeypatch):
    """Every third build-up frame: each still counts 1 / view_hz seconds (not the 3x gap between them)."""
    from pap.analysis.structure import context_frames, structure_in_frames

    fr = context_frames(final, SPAIN)
    sub = fr[(fr.phase == "offensive") & (fr.moment == "build_up")].iloc[::3]
    seen = _capture_hz(monkeypatch)
    st = structure_in_frames(final, SPAIN, sub, "t")
    assert st is not None
    hz = view_hz(final)
    assert st.n_frames == len(sub)
    assert st.seconds == pytest.approx(len(sub) / hz)
    assert st.confidence["duration_s"] == pytest.approx(round(len(sub) / hz, 1), abs=0.051)
    assert seen and set(seen) == {hz}


@pytest.fixture(scope="module")
def half_rate(final):
    """The reference match with every second kept tracking frame: kept rate fps/2 (12.5 fps from the
    reference 25 fps), so the context view runs at 6.25 fps (step 2), not `tracking.analysis_hz`."""
    tr = final.tracking
    frames = tr.frames.iloc[::2].reset_index(drop=True)
    players = tr.players[tr.players["frame"].isin(frames["frame"])].reset_index(drop=True)
    tr2 = dataclasses.replace(tr, fps=tr.fps / 2, step=tr.step * 2, frames=frames, players=players)
    return dataclasses.replace(final, tracking=tr2, cache={})


@requires_tracking
def test_rate_follows_tracking_not_analysis_hz(final, half_rate, monkeypatch):
    from pap.analysis.structure import context_frames, static_build_up_structure, structure_in_frames

    md = half_rate
    kept = md.tracking.fps  # static build-up uses every kept frame
    rate = view_hz(md)  # context frames
    assert kept == pytest.approx(final.tracking.fps / 2)
    assert rate != config.get("tracking", "analysis_hz") and rate != kept

    fr = context_frames(md, SPAIN)
    t = fr["video_s"].to_numpy()
    assert 1.0 / float((t[1:] - t[:-1]).min()) == pytest.approx(rate, rel=0.02)
    sub = fr[(fr.phase == "offensive") & (fr.moment == "build_up")]
    seen = _capture_hz(monkeypatch)
    st = structure_in_frames(md, SPAIN, sub, "t")
    assert st is not None and st.seconds == pytest.approx(len(sub) / rate)
    assert seen and all(h == pytest.approx(rate) for h in seen)

    seen.clear()
    st = static_build_up_structure(md, SPAIN)
    assert st is not None and st.seconds == pytest.approx(st.n_frames / kept)
    assert seen and all(h == pytest.approx(kept) for h in seen)
