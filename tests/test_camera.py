"""pap/video/camera.py: broadcast calibration on the pitch plane, on a synthetic broadcast camera."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pap.video import camera

WIDTH, HEIGHT = 1280, 720


def _camera_homography(position=(0.0, -55.0, 20.0), target=(30.0, 0.0, 0.0), focal=1400.0) -> np.ndarray:
    """Pitch -> image homography of a pinhole camera (world: X right, Y far, Z up) aimed at `target`."""
    c, t = np.asarray(position, float), np.asarray(target, float)
    forward = (t - c) / np.linalg.norm(t - c)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.vstack([right, down, forward])
    K = np.array([[focal, 0.0, WIDTH / 2], [0.0, focal, HEIGHT / 2], [0.0, 0.0, 1.0]])
    P = K @ np.c_[R, -R @ c]
    return P[:, [0, 1, 3]]


def _frame(H: np.ndarray, seed: int = 0) -> np.ndarray:
    """A broadcast-like frame: noisy grass, white markings 3 px wide, a few players."""
    rng = np.random.default_rng(seed)
    grass = np.clip(np.array([52, 128, 52]) + rng.normal(0, 5, (HEIGHT, WIDTH, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(grass)
    draw = ImageDraw.Draw(im)
    for pts in camera.markings().values():
        uv, front = camera.project(H, pts)
        for a, b, ok in zip(uv[:-1], uv[1:], front[:-1] & front[1:]):
            if ok:
                draw.line([tuple(a), tuple(b)], fill=(236, 236, 236), width=3)
    for u, v in rng.uniform((100, 250), (1180, 650), (8, 2)):
        draw.rectangle([u - 5, v - 26, u + 5, v], fill=(170, 20, 30))
    return np.asarray(im)


H_TRUE = _camera_homography()
PICKS = [
    "right_box_front_far",
    "right_box_front_near",
    "right_six_front_far",
    "right_arc_far",
    "right_corner_far",
    "right_box_goal_far",
]


def _pixels(H, names):
    world = np.array([camera.landmark_point(n) for n in names])
    return camera.project(H, world)[0]


def _marking_error(H_a, H_b) -> float:
    pts = np.vstack(list(camera.markings().values()))
    a, front = camera.project(H_a, pts)
    inside = camera._in_image(a, front, WIDTH, HEIGHT)
    b, _ = camera.project(H_b, pts[inside])
    return float(np.median(np.linalg.norm(a[inside] - b, axis=1)))


def test_the_synthetic_camera_sees_the_landmarks():
    uv = _pixels(H_TRUE, PICKS)
    assert ((uv >= 0) & (uv < [WIDTH, HEIGHT])).all()


def test_landmarks_lie_on_the_markings():
    pts = np.vstack(list(camera.markings(step=0.05).values()))
    for name, (x, y) in camera.landmarks().items():
        if name.endswith(("spot", "mark")):
            continue  # spots are not lines
        assert np.hypot(pts[:, 0] - x, pts[:, 1] - y).min() < 0.05, name


def test_four_landmarks_give_the_camera_exactly():
    four = ["right_box_front_far", "right_box_front_near", "right_six_front_far", "right_corner_far"]
    H = camera.homography_from_points([camera.landmark_point(n) for n in four], _pixels(H_TRUE, four))
    assert _marking_error(H_TRUE, H) < 1e-6


def test_degenerate_or_too_few_landmarks_are_refused():
    names = ["halfway_far", "circle_far", "circle_near", "circle_left"]  # three on the halfway line
    with pytest.raises(camera.CalibrationError, match="degenerate"):
        camera.homography_from_points([camera.landmark_point(n) for n in names], _pixels(H_TRUE, names))
    with pytest.raises(camera.CalibrationError):
        camera.homography_from_points([(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (0, 1)])
    with pytest.raises(camera.CalibrationError, match="unknown landmark"):
        camera.landmark_point("left_post")


def test_project_and_to_pitch_are_inverse():
    xy = np.array([[36.0, 20.16], [52.5, 0.0], [10.0, -30.0]])
    uv, front = camera.project(H_TRUE, xy)
    assert front.all() and np.allclose(camera.to_pitch(H_TRUE, uv), xy)


def test_line_pixels_follow_the_markings():
    rgb = _frame(H_TRUE)
    mask = camera.line_pixels(rgb)
    assert mask.mean() < 0.05  # thin lines only: no grass, no players
    q = camera.quality(H_TRUE, mask)
    assert q["on_line"] > 0.95 and q["visible_points"] > 200


def test_rough_landmarks_are_refined_onto_the_lines(tmp_path):
    rgb = _frame(H_TRUE)
    rng = np.random.default_rng(1)
    rough = _pixels(H_TRUE, PICKS) + rng.normal(0, 6, (len(PICKS), 2))
    cal = camera.calibrate(rgb, dict(zip(PICKS, map(tuple, rough))), file_s=12.5)
    assert _marking_error(H_TRUE, cal.matrix) < 1.5
    assert cal.quality["on_line"] > 0.9 and cal.width == WIDTH and cal.file_s == 12.5
    again = camera.Calibration.load(cal.save(tmp_path / "cal.json"))
    assert np.allclose(again.matrix, cal.matrix) and again.landmarks == cal.landmarks


def test_mislabelled_landmarks_are_refused():
    rgb = _frame(H_TRUE)
    uv = _pixels(H_TRUE, PICKS)
    swapped = dict(zip(PICKS, map(tuple, uv)))
    swapped["right_box_front_far"], swapped["right_box_front_near"] = (
        swapped["right_box_front_near"],
        swapped["right_box_front_far"],
    )
    with pytest.raises(camera.CalibrationError):
        camera.calibrate(rgb, swapped)


def test_mirrored_landmarks_are_refused():
    rgb = _frame(H_TRUE)
    uv = _pixels(H_TRUE, PICKS)
    mirrored = {n.replace("right_", "left_"): tuple(p) for n, p in zip(PICKS, uv)}  # the other end's names
    with pytest.raises(camera.CalibrationError, match="mirrored"):
        camera.calibrate(rgb, mirrored)
    assert camera.orientation(H_TRUE, (36.0, 0.0)) < 0  # a real camera
