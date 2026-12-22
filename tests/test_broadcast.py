"""pap/video/broadcast.py: formation lines on the broadcast frame and the video-tracking sync check."""

import numpy as np
import pandas as pd
import pytest
from conftest import ARGENTINA, SPAIN, requires_tracking
from PIL import Image, ImageDraw

from pap.analysis import formations as F
from pap.model.match import MatchData
from pap.video import broadcast, camera

WIDTH, HEIGHT = 1280, 720
# a wide synthetic view of the whole pitch: u = 640 + 11 X, v = 380 - 8 Y (far touchline at the top)
H_WIDE = np.array([[11.0, 0.0, 640.0], [0.0, -8.0, 380.0], [0.0, 0.0, 1.0]])
TRUE_OFFSET = -0.6


def _frame_with_players(md, video_s: float) -> np.ndarray:
    """Grass with a player-sized blob standing on the projected feet of every tracked player."""
    rng = np.random.default_rng(0)
    grass = np.clip(np.array([52, 128, 52]) + rng.normal(0, 5, (HEIGHT, WIDTH, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(grass)
    draw = ImageDraw.Draw(im)
    _, players = broadcast._players_at(md, video_s)
    uv, _ = camera.project(H_WIDE, np.c_[players["X"].to_numpy(float), players["Y"].to_numpy(float)])
    for u, v in uv:
        draw.rectangle([u - 5, v - 26, u + 5, v], fill=(170, 20, 30))
    return np.asarray(im)


def _calibration() -> camera.Calibration:
    return camera.Calibration(H=H_WIDE.tolist(), width=WIDTH, height=HEIGHT, source="test")


@pytest.fixture(scope="module")
def spain_instant(final):
    fr = F.formation_frames(final, SPAIN)
    fr = fr[fr["n_estimated"] == 0]  # every Spain player on camera: the sync check reads the players it sees
    t = float(fr["video_s"].iloc[len(fr) // 3])
    return t, t - TRUE_OFFSET  # tracking time, and the video-file time that shows it


@requires_tracking
def test_the_sync_check_finds_the_offset(final, spain_instant):
    t, _ = spain_instant
    true = final.offset_at(t) + 0.48  # away from the match's offset there, inside the search window
    found = broadcast.estimate_offset(final, _calibration(), _frame_with_players(final, t), t - true)
    assert found["best_offset_s"] == pytest.approx(true, abs=0.081)
    assert found["best_score"] > found["current_score"] and found["players"] >= 15


@requires_tracking
def test_lines_are_drawn_on_the_frame(final, spain_instant, tmp_path):
    t, file_s = spain_instant
    image = tmp_path / "frame.png"
    Image.fromarray(_frame_with_players(final, t)).save(image)
    out = broadcast.draw(final, SPAIN, file_s, image, _calibration(), tmp_path / "lines.png", offset_s=TRUE_OFFSET)
    assert out.exists() and Image.open(out).size == (WIDTH, HEIGHT)
    with pytest.raises(ValueError, match="calibration is for"):
        small = tmp_path / "small.png"
        Image.new("RGB", (640, 360)).save(small)
        broadcast.draw(final, SPAIN, file_s, small, _calibration(), tmp_path / "x.png", offset_s=TRUE_OFFSET)


@requires_tracking
def test_an_instant_outside_the_offensive_phase_is_refused(final, tmp_path):
    times = np.sort(F.formation_frames(final, SPAIN)["video_s"].to_numpy())
    others = F.formation_frames(final, ARGENTINA)["video_s"].to_numpy()
    i = np.clip(np.searchsorted(times, others), 1, len(times) - 1)
    far = others[np.minimum(np.abs(others - times[i - 1]), np.abs(others - times[i])) > 5.0]
    image = tmp_path / "frame.png"
    Image.new("RGB", (WIDTH, HEIGHT)).save(image)
    with pytest.raises(ValueError, match="not in its organised offensive phase"):
        broadcast.draw(final, SPAIN, float(far[0]), image, _calibration(), tmp_path / "x.png", offset_s=0.0)


def test_tracking_time_follows_the_offset_and_its_drift():
    md = MatchData(1, "", "", "", {}, pd.DataFrame(), pd.DataFrame(), video_offset_s=0.25)
    assert broadcast.tracking_time(md, 100.0) == pytest.approx(100.25)
    assert broadcast.tracking_time(md, 100.0, offset_s=-0.6) == pytest.approx(99.4)  # a fixed offset
    md.video_offset_rate = -1e-4  # the offset loses 0.1 s every 1000 s of video
    assert broadcast.tracking_time(md, 1000.0) == pytest.approx(1000.15)
    assert broadcast.tracking_time(md, 1000.0, offset_s=-0.6) == pytest.approx(999.4)
    assert md.file_time(md.tracking_time(4321.5)) == pytest.approx(4321.5)
    assert md.offset_at(md.tracking_time(5000.0)) == pytest.approx(0.25 - 0.5)
    times = md.file_time(np.array([0.25, 1000.15]))
    assert isinstance(times, np.ndarray) and times == pytest.approx([0.0, 1000.0])
