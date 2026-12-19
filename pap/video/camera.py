"""Broadcast camera on the pitch plane (Phase 1.4).

A calibration is a homography H that maps a point of the pitch plane, in the tracking's raw centred
metres (X along the length, positive towards the right of the main camera; Y across, positive towards
the far touchline), to the pixels of one broadcast frame: [u, v, w] = H @ [X, Y, 1], pixel = (u/w, v/w).

It is estimated from four or more landmarks (pitch points whose pixel the analyst knows, such as the
corners of a penalty area, named in `landmarks()`) and then refined on the white lines of the frame:
the pitch markings are projected and pulled onto the line pixels (chamfer matching with a robust
least-squares fit, coarse to fine). The quality report gives the share of projected marking points
that lie on line pixels, for the whole pitch and for each marking; a calibration whose markings do
not lie on the lines is refused (CalibrationError), never drawn.

The camera model is a plane-to-image homography: lens distortion is not modelled, so markings far
from the image centre of a wide shot can be a few pixels off.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, optimize

from pap import config

# Pitch markings (IFAB Law 1), metres.
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_HALF_WIDTH = 20.16
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_HALF_WIDTH = 9.16
CIRCLE_RADIUS = 9.15
PENALTY_MARK_DISTANCE = 11.0

SAMPLE_STEP_M = 0.25  # spacing of the points sampled along the markings
# Line pixels: thinner than TOPHAT_SIZE px, brighter than the local background by TOPHAT_RELATIVE of it
# (and at least TOPHAT_MIN grey levels, so lines in shadow count), unsaturated, on or next to grass.
TOPHAT_SIZE = 9
TOPHAT_MIN = 10.0
TOPHAT_RELATIVE = 0.15
LINE_MAX_SATURATION = 0.35
GRASS_MIN_SATURATION = 0.2
GRASS_CLOSING = 6
# Refinement stages: (truncation of the distance to the lines, px; prior on the control points, px;
# only markings within this distance of a picked landmark count, px). Starting near the landmarks,
# where the first estimate is good, lets the far markings come within reach stage by stage.
STAGES = ((60.0, 80.0, 250.0), (25.0, 40.0, 500.0), (12.0, 25.0, np.inf))
CONTROL_POINTS = ((0.2, 0.35), (0.8, 0.35), (0.8, 0.9), (0.2, 0.9))  # image fractions (x, y)
# Acceptance (config 'calibration'): share of visible marking points on a line pixel, overall and
# per marking, landmark consistency, and orientation (mirrored landmarks are refused).
MIN_SINGULAR_RATIO = 1e-6  # DLT: second-smallest / largest singular value (degenerate landmarks)


class CalibrationError(ValueError):
    """The landmarks or the frame do not determine a trustworthy calibration."""


def _half() -> Tuple[float, float]:
    return config.get("pitch", "length") / 2.0, config.get("pitch", "width") / 2.0


def landmarks() -> Dict[str, Tuple[float, float]]:
    """Named pitch points (raw centred metres) that an analyst can pick on a frame.

    'left'/'right' are the ends at the left/right of the main camera, 'far'/'near' the touchline
    sides away from/towards it; 'arc' points are where the penalty arc meets the penalty area line.
    """
    hl, hw = _half()
    r = CIRCLE_RADIUS
    arc_y = float(np.sqrt(r**2 - (PENALTY_AREA_DEPTH - PENALTY_MARK_DISTANCE) ** 2))
    pts: Dict[str, Tuple[float, float]] = {
        "centre_spot": (0.0, 0.0),
        "halfway_far": (0.0, hw),
        "halfway_near": (0.0, -hw),
        "circle_far": (0.0, r),
        "circle_near": (0.0, -r),
        "circle_left": (-r, 0.0),
        "circle_right": (r, 0.0),
    }
    for side, s in (("left", -1.0), ("right", 1.0)):
        goal, box = s * hl, s * (hl - PENALTY_AREA_DEPTH)
        six, mark = s * (hl - GOAL_AREA_DEPTH), s * (hl - PENALTY_MARK_DISTANCE)
        pts.update(
            {
                f"{side}_corner_far": (goal, hw),
                f"{side}_corner_near": (goal, -hw),
                f"{side}_box_goal_far": (goal, PENALTY_AREA_HALF_WIDTH),
                f"{side}_box_goal_near": (goal, -PENALTY_AREA_HALF_WIDTH),
                f"{side}_box_front_far": (box, PENALTY_AREA_HALF_WIDTH),
                f"{side}_box_front_near": (box, -PENALTY_AREA_HALF_WIDTH),
                f"{side}_six_goal_far": (goal, GOAL_AREA_HALF_WIDTH),
                f"{side}_six_goal_near": (goal, -GOAL_AREA_HALF_WIDTH),
                f"{side}_six_front_far": (six, GOAL_AREA_HALF_WIDTH),
                f"{side}_six_front_near": (six, -GOAL_AREA_HALF_WIDTH),
                f"{side}_penalty_mark": (mark, 0.0),
                f"{side}_arc_far": (box, arc_y),
                f"{side}_arc_near": (box, -arc_y),
                f"{side}_arc_tip": (mark - s * r, 0.0),
            }
        )
    return pts


def markings(step: float = SAMPLE_STEP_M) -> Dict[str, np.ndarray]:
    """Points sampled every `step` metres along each pitch marking, by name ((n, 2) arrays)."""
    hl, hw = _half()
    r = CIRCLE_RADIUS
    out: Dict[str, np.ndarray] = {}

    def seg(name, a, b):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        out[name] = np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t

    def arc(name, centre, deg0, deg1):
        n = max(3, int(r * np.radians(abs(deg1 - deg0)) / step) + 1)
        th = np.radians(np.linspace(deg0, deg1, n))
        out[name] = np.c_[centre[0] + r * np.cos(th), centre[1] + r * np.sin(th)]

    seg("touchline_far", (-hl, hw), (hl, hw))
    seg("touchline_near", (-hl, -hw), (hl, -hw))
    seg("halfway", (0.0, -hw), (0.0, hw))
    arc("circle", (0.0, 0.0), 0.0, 360.0)
    half_arc = float(np.degrees(np.arccos((PENALTY_AREA_DEPTH - PENALTY_MARK_DISTANCE) / r)))
    for side, s in (("left", -1.0), ("right", 1.0)):
        goal, box, six = s * hl, s * (hl - PENALTY_AREA_DEPTH), s * (hl - GOAL_AREA_DEPTH)
        seg(f"{side}_goal_line", (goal, -hw), (goal, hw))
        seg(f"{side}_box_front", (box, -PENALTY_AREA_HALF_WIDTH), (box, PENALTY_AREA_HALF_WIDTH))
        seg(f"{side}_box_far", (box, PENALTY_AREA_HALF_WIDTH), (goal, PENALTY_AREA_HALF_WIDTH))
        seg(f"{side}_box_near", (box, -PENALTY_AREA_HALF_WIDTH), (goal, -PENALTY_AREA_HALF_WIDTH))
        seg(f"{side}_six_front", (six, -GOAL_AREA_HALF_WIDTH), (six, GOAL_AREA_HALF_WIDTH))
        seg(f"{side}_six_far", (six, GOAL_AREA_HALF_WIDTH), (goal, GOAL_AREA_HALF_WIDTH))
        seg(f"{side}_six_near", (six, -GOAL_AREA_HALF_WIDTH), (goal, -GOAL_AREA_HALF_WIDTH))
        centre = (s * (hl - PENALTY_MARK_DISTANCE), 0.0)
        mid = 180.0 if s > 0 else 0.0  # the arc lies on the halfway side of the penalty mark
        arc(f"{side}_arc", centre, mid - half_arc, mid + half_arc)
    return out


def project(H: np.ndarray, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pixels of pitch points `xy` ((n, 2) metres) and whether each is in front of the camera."""
    p = np.c_[np.asarray(xy, float), np.ones(len(xy))] @ np.asarray(H, float).T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = p[:, :2] / w[:, None]
    return uv, w > 0


def to_pitch(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Pitch points (metres) seen at pixels `uv` ((n, 2))."""
    p = np.c_[np.asarray(uv, float), np.ones(len(uv))] @ np.linalg.inv(np.asarray(H, float)).T
    return p[:, :2] / p[:, 2:3]


def homography_from_points(world: Sequence, image: Sequence) -> np.ndarray:
    """Homography pitch -> image from n >= 4 correspondences (normalised DLT, least squares).

    Raises CalibrationError when the points do not determine it (fewer than four, or degenerate,
    e.g. three of four landmarks on one line). The sign is set so that the landmarks are in front.
    """
    world, image = np.asarray(world, float), np.asarray(image, float)
    if world.shape != image.shape or world.ndim != 2 or world.shape[1] != 2 or len(world) < 4:
        raise CalibrationError("at least four landmark correspondences (X, Y) <-> (u, v) are needed")

    def normaliser(p):
        c = p.mean(axis=0)
        spread = np.mean(np.linalg.norm(p - c, axis=1))
        if spread == 0:
            raise CalibrationError("the landmarks coincide")
        s = np.sqrt(2.0) / spread
        return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])

    tw, ti = normaliser(world), normaliser(image)
    wn = np.c_[world, np.ones(len(world))] @ tw.T
    im = np.c_[image, np.ones(len(image))] @ ti.T
    rows = []
    for (x, y, _), (u, v, _) in zip(wn, im):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, s, vt = np.linalg.svd(np.asarray(rows))
    if len(s) < 9:
        s = np.r_[s, np.zeros(9 - len(s))]
    if s[-2] / s[0] < MIN_SINGULAR_RATIO:
        raise CalibrationError("degenerate landmarks: pick four points with no three on one line")
    H = np.linalg.inv(ti) @ vt[-1].reshape(3, 3) @ tw
    H /= np.linalg.norm(H)
    w = (np.c_[world, np.ones(len(world))] @ H.T)[:, 2]
    if np.median(w) < 0:
        H = -H
    return H


def _saturation(img: np.ndarray) -> np.ndarray:
    hi, lo = img.max(axis=2), img.min(axis=2)
    return (hi - lo) / (hi + 1e-3)


def grass_pixels(rgb: np.ndarray, close: bool = True) -> np.ndarray:
    """Mask of grass pixels (green dominant, saturated); `close` fills the thin gaps of the lines."""
    img = np.asarray(rgb, dtype=np.float32)
    grass = (img[..., 1] > img[..., 0]) & (img[..., 1] > img[..., 2]) & (_saturation(img) > GRASS_MIN_SATURATION)
    return ndimage.binary_closing(grass, iterations=GRASS_CLOSING) if close else grass


def line_pixels(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of the pitch-line pixels of an RGB frame (uint8, (h, w, 3))."""
    img = np.asarray(rgb, dtype=np.float32)
    lum = img.mean(axis=2)
    background = ndimage.grey_opening(lum, size=(TOPHAT_SIZE, TOPHAT_SIZE))
    bright = (lum - background) > np.maximum(TOPHAT_MIN, TOPHAT_RELATIVE * background)
    return bright & (_saturation(img) < LINE_MAX_SATURATION) & grass_pixels(img)


def _in_image(uv: np.ndarray, front: np.ndarray, width: int, height: int, margin: float = 0.0):
    return (
        front
        & np.isfinite(uv).all(axis=1)
        & (uv[:, 0] >= -margin)
        & (uv[:, 0] <= width - 1 + margin)
        & (uv[:, 1] >= -margin)
        & (uv[:, 1] <= height - 1 + margin)
    )


def _distances(dist: np.ndarray, H: np.ndarray, pts: np.ndarray, cap: float) -> np.ndarray:
    h, w = dist.shape
    uv, front = project(H, pts)
    inside = _in_image(uv, front, w, h)
    d = np.full(len(pts), cap, dtype=float)
    if inside.any():
        sampled = ndimage.map_coordinates(dist, [uv[inside, 1], uv[inside, 0]], order=1, mode="nearest")
        d[inside] = np.minimum(sampled, cap)
    return d, inside


def quality(H: np.ndarray, mask: np.ndarray) -> Dict:
    """Share of visible marking points on line pixels, overall and per marking."""
    dist = ndimage.distance_transform_edt(~mask).astype(np.float32)
    per: Dict[str, Dict] = {}
    on_all, n_all = 0, 0
    for name, pts in markings().items():
        d, inside = _distances(dist, H, pts, np.inf)
        n = int(inside.sum())
        if n == 0:
            continue
        on = int((d[inside] <= config.get("calibration", "on_line_px")).sum())
        per[name] = {"points": n, "on_line": round(on / n, 3)}
        on_all, n_all = on_all + on, n_all + n
    return {"visible_points": n_all, "on_line": round(on_all / n_all, 3) if n_all else 0.0, "markings": per}


def refine(
    H: np.ndarray, rgb: np.ndarray, mask: Optional[np.ndarray] = None, anchors: Optional[np.ndarray] = None
) -> np.ndarray:
    """Pull the projected markings onto the line pixels of the frame (coarse to fine), starting
    with the markings near `anchors` (the picked landmark pixels; default: all markings at once)."""
    height, width = rgb.shape[:2]
    if mask is None:
        mask = line_pixels(rgb)
    dist = ndimage.distance_transform_edt(~mask).astype(np.float32)
    all_pts = np.vstack(list(markings().values()))
    uv, front = project(H, all_pts)
    keep = _in_image(uv, front, width, height, margin=0.05 * width)
    all_pts, uv = all_pts[keep], uv[keep]
    if len(all_pts) < config.get("calibration", "min_marking_points"):
        raise CalibrationError("too few pitch markings in view to refine the calibration")
    if anchors is None:
        near = np.zeros(len(all_pts))
    else:
        a = np.asarray(anchors, float)
        near = np.min(np.linalg.norm(uv[:, None, :] - a[None, :, :], axis=-1), axis=1)
    ctrl_img = np.array([[fx * width, fy * height] for fx, fy in CONTROL_POINTS])
    ctrl_world = to_pitch(H, ctrl_img)
    for cap, prior, radius in STAGES:
        pts = all_pts[near <= radius]
        if len(pts) < config.get("calibration", "min_marking_points"):
            continue
        scale = 10.0 / np.sqrt(len(pts))
        c0 = project(H, ctrl_world)[0].ravel()

        def residuals(c, c0=c0, cap=cap, prior=prior, pts=pts, scale=scale):
            Hc = homography_from_points(ctrl_world, c.reshape(4, 2))
            d, _ = _distances(dist, Hc, pts, cap)
            return np.r_[d * scale, (c - c0) / prior]

        # unbounded robust fit: bounding the control points lost real calibrations in tests; a fit
        # that drifts away is caught by the acceptance checks (landmark shift, markings on lines)
        sol = optimize.least_squares(residuals, c0, loss="soft_l1", f_scale=0.5, diff_step=1e-3, max_nfev=400)
        H = homography_from_points(ctrl_world, sol.x.reshape(4, 2))
    return H


@dataclass
class Calibration:
    """Homography of one frame, how it was obtained, and its quality."""

    H: List[List[float]]
    width: int
    height: int
    file_s: Optional[float] = None
    source: str = "landmarks+lines"
    landmarks: Dict[str, List[float]] = field(default_factory=dict)  # name -> [u, v] picked
    quality: Dict = field(default_factory=dict)

    @property
    def matrix(self) -> np.ndarray:
        return np.asarray(self.H, dtype=float)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def orientation(H: np.ndarray, xy: Tuple[float, float]) -> float:
    """Determinant of the projection's Jacobian at pitch point `xy`: negative for a real camera
    (main, reverse-angle or behind the goal), positive when the pitch is seen mirrored, as when
    every landmark is named after the opposite end or touchline (the markings are symmetric)."""
    x, y = xy
    eps = 0.5
    uv, _ = project(H, np.array([[x, y], [x + eps, y], [x, y + eps]]))
    j = np.c_[uv[1] - uv[0], uv[2] - uv[0]] / eps
    return float(np.linalg.det(j))


def _check(H: np.ndarray, q: Dict, picked: Dict[str, Tuple[float, float]]) -> None:
    shifts = {}
    for name, (u, v) in picked.items():
        uv, front = project(H, np.array([landmark_point(name)]))
        shifts[name] = float(np.hypot(uv[0, 0] - u, uv[0, 1] - v)) if front[0] else np.inf
    bad = {k: round(s, 1) for k, s in shifts.items() if s > config.get("calibration", "max_landmark_shift_px")}
    poor = {
        k: m["on_line"]
        for k, m in q["markings"].items()
        if m["points"] >= config.get("calibration", "min_marking_points")
        and m["on_line"] < config.get("calibration", "min_marking_on_line")
    }
    problems = []
    centre = tuple(np.mean([landmark_point(k) for k in picked], axis=0))
    if orientation(H, centre) >= 0:
        problems.append("the landmarks are mirrored: check left/right and far/near in their names")
    if q["on_line"] < config.get("calibration", "min_on_line"):
        problems.append(f"only {q['on_line']:.0%} of the visible marking points lie on the lines")
    if poor:
        problems.append(f"markings off the lines: {poor}")
    if bad:
        problems.append(f"landmarks moved more than {config.get('calibration', 'max_landmark_shift_px'):.0f}px: {bad}")
    if problems:
        raise CalibrationError("; ".join(problems))


def landmark_point(key: str) -> Tuple[float, float]:
    """Pitch point of a landmark: a `landmarks()` name, or 'X,Y' in raw centred metres."""
    named = landmarks()
    if key in named:
        return named[key]
    try:
        x, y = (float(v) for v in key.split(","))
    except ValueError:
        raise CalibrationError(f"unknown landmark {key!r}: use a name of landmarks() or 'X,Y'") from None
    return x, y


def calibrate(rgb: np.ndarray, picked: Dict[str, Tuple[float, float]], file_s: Optional[float] = None) -> Calibration:
    """Calibrate one frame from landmarks (name or 'X,Y' -> picked pixel (u, v))."""
    world = [landmark_point(k) for k in picked]
    image = [picked[k] for k in picked]
    mask = line_pixels(rgb)
    H = refine(homography_from_points(world, image), rgb, mask, anchors=np.asarray(image, float))
    q = quality(H, mask)
    _check(H, q, picked)
    height, width = rgb.shape[:2]
    return Calibration(
        H=H.tolist(),
        width=int(width),
        height=int(height),
        file_s=file_s,
        landmarks={k: [float(u), float(v)] for k, (u, v) in picked.items()},
        quality=q,
    )
