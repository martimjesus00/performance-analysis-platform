"""Observed vs estimated tracking positions: coverage, stability, confidence and sensitivity.

Broadcast tracking marks every position VISIBLE (player in the camera view) or ESTIMATED
(off-camera, provider estimate); in the reference match 63 % of player rows are estimated.
Estimated positions are kept, because they carry information, but they are never presented as
observations: every summary says how much of it is observed and whether the result depends on
the estimates. Thresholds: `config/settings.json` -> `visibility`.

Definitions
* coverage (player) = observed frames / frames of the player in the sample.
* basis (player) = 'observed' if coverage >= observed_min_coverage, 'mixed' if coverage >=
  mixed_min_coverage, else 'estimated'.
* shift_m (player) = distance between the median position over observed frames and over all
  frames (NaN when observed for less than min_observed_s seconds: no observed position).
* confidence (a set of players) = min(coverage score, stability score, sample score):
  coverage score = min(1, mean player coverage / observed_min_coverage);
  stability score = share of players with shift_m <= max_shift_m (never observed = unstable);
  sample score = min(1, seconds of play / full_confidence_s).
  Label 'high' if >= confidence_high, 'medium' if >= confidence_medium, else 'low'. Callers that
  run the sensitivity analysis lower the label to 'low' when the result is not robust.
* sensitivity: a result is recomputed on the frames whose share of observed players is at least
  each value of sensitivity_min_visible_share, with both policies ('all' frames or
  'observed_only'). It is robust when at least min_variants_for_robustness variants have enough frames and all of them
  give the same result. max_shift_m (largest displacement from the baseline among the players the
  result uses) is reported alongside as information.

Limitation: observed positions are not ground truth. The camera follows the ball, so a player is
mostly observed when he is near it: observed-only medians lean towards the ball, estimated ones
towards the provider's model. A large shift_m means "the answer depends on which one you trust".
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from pap import config

POLICIES = ("all", "observed_only")
SUMMARY_COLUMNS = [
    "player_id",
    "n_frames",
    "n_observed",
    "coverage",
    "d",
    "w",
    "d_all",
    "w_all",
    "d_obs",
    "w_obs",
    "shift_m",
    "basis",
]


def _basis(coverage: np.ndarray) -> np.ndarray:
    hi = config.get("visibility", "observed_min_coverage")
    lo = config.get("visibility", "mixed_min_coverage")
    return np.where(coverage >= hi, "observed", np.where(coverage >= lo, "mixed", "estimated")).astype(object)


def _hz(hz: Optional[float]) -> float:
    return float(config.get("tracking", "analysis_hz") if hz is None else hz)


def player_summary(pos: pd.DataFrame, policy: str = "all", hz: Optional[float] = None) -> pd.DataFrame:
    """Per player: frames, observed frames, coverage, median position under `policy`, shift and basis.

    `pos` is a long table with player_id, frame, d, w (team frame, metres) and visible (bool), sampled
    at `hz` frames per second (default `tracking.analysis_hz`).
    policy='all' uses every row; 'observed_only' uses VISIBLE rows only (NaN when never observed).
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}, not {policy!r}")
    pos = pos.dropna(subset=["player_id"])
    if pos.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    g = pos.groupby("player_id")
    out = g.agg(
        n_frames=("frame", "nunique"), n_observed=("visible", "sum"), d_all=("d", "median"), w_all=("w", "median")
    )
    obs = pos[pos["visible"].astype(bool)].groupby("player_id")[["d", "w"]].median()
    out["n_observed"] = out["n_observed"].astype(int)
    enough = out["n_observed"] >= int(np.ceil(config.get("visibility", "min_observed_s") * _hz(hz)))
    out["d_obs"] = obs["d"].reindex(out.index).where(enough)
    out["w_obs"] = obs["w"].reindex(out.index).where(enough)
    out["coverage"] = out["n_observed"] / g.size()
    out["shift_m"] = np.hypot(out["d_all"] - out["d_obs"], out["w_all"] - out["w_obs"])
    out["d"] = out["d_all"] if policy == "all" else out["d_obs"]
    out["w"] = out["w_all"] if policy == "all" else out["w_obs"]
    out["basis"] = _basis(out["coverage"].to_numpy())
    return out.reset_index()[SUMMARY_COLUMNS]


def frame_visible_share(pos: pd.DataFrame) -> pd.Series:
    """Share of the identified players of each frame that are observed (in the camera view)."""
    pos = pos.dropna(subset=["player_id"])
    return pos.groupby("frame")["visible"].mean()


def confidence(summary: pd.DataFrame, duration_s: float) -> dict:
    """Confidence of a result built from these players over `duration_s` seconds of play."""
    full = config.get("visibility", "full_confidence_s")
    observed_min = config.get("visibility", "observed_min_coverage")
    max_shift = config.get("visibility", "max_shift_m")
    coverage = float(summary["coverage"].mean()) if len(summary) else 0.0
    stable = summary["shift_m"].le(max_shift) if len(summary) else pd.Series(dtype=bool)
    scores = {
        "coverage_score": round(min(1.0, coverage / observed_min), 3),
        "stability_score": round(float(stable.mean()) if len(stable) else 0.0, 3),
        "sample_score": round(min(1.0, duration_s / full), 3),
    }
    score = min(scores.values())
    label = (
        "high"
        if score >= config.get("visibility", "confidence_high")
        else "medium"
        if score >= config.get("visibility", "confidence_medium")
        else "low"
    )
    return {
        "score": score,
        "label": label,
        "observed_share": round(coverage, 3),
        "duration_s": round(float(duration_s), 1),
        **scores,
    }


def sensitivity(
    pos: pd.DataFrame,
    result_fn: Callable[[pd.DataFrame, list], tuple],
    min_s: float,
    thresholds=None,
    hz: Optional[float] = None,
) -> pd.DataFrame:
    """Recompute `result_fn(player_summary, frame_ids) -> (result, used_player_ids)` for each
    frame-visibility threshold and policy.

    Returns one row per variant: min_visible_share, policy, n_frames, result ('insufficient' when
    less than `min_s` seconds of frames remain (at `hz`) or result_fn returns no result) and max_shift_m (largest
    displacement of a used player from the baseline: all frames, policy 'all').
    """
    thresholds = config.get("visibility", "sensitivity_min_visible_share") if thresholds is None else thresholds
    share = frame_visible_share(pos)
    min_frames = int(np.ceil(min_s * _hz(hz)))
    base = player_summary(pos, "all", hz).set_index("player_id")[["d", "w"]]
    rows = []
    for policy in POLICIES:
        for t in thresholds:
            frames = share.index[share >= t]
            sub = pos[pos["frame"].isin(frames)]
            n = int(sub["frame"].nunique())
            result, used = None, []
            if n >= min_frames:
                summ = player_summary(sub, policy, hz)
                if len(summ):
                    result, used = result_fn(summ, list(frames))
                    if result is not None:
                        moved = (
                            summ.set_index("player_id").loc[list(used), ["d", "w"]] - base.loc[list(used)].to_numpy()
                        )
            dist = np.hypot(moved["d"], moved["w"]) if result is not None and len(used) else pd.Series(dtype=float)
            rows.append(
                {
                    "min_visible_share": float(t),
                    "policy": policy,
                    "n_frames": n,
                    "result": "insufficient" if result is None else result,
                    "max_shift_m": round(float(np.nanmax(dist)), 2) if dist.notna().any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def robustness(table: pd.DataFrame) -> dict:
    """robust: True/False, or None when it cannot be assessed: fewer than min_variants_for_robustness
    variants with enough frames, or no usable variant for one of the policies (then the dependence on
    estimated positions is untested). variants: result per variant; reason: why robust is not True."""
    variants = {f"{r.policy}@{r.min_visible_share:g}": r.result for r in table.itertuples()}
    ok = table[table["result"] != "insufficient"]
    if len(ok) < config.get("visibility", "min_variants_for_robustness"):
        return {"robust": None, "variants": variants, "reason": "robustness not assessable (too few frames)"}
    if set(ok["policy"]) != set(POLICIES):
        return {
            "robust": None,
            "variants": variants,
            "reason": "dependence on estimated positions not assessable (no usable observed-only variant)",
        }
    robust = bool(ok["result"].nunique() == 1)
    return {
        "robust": robust,
        "variants": variants,
        "reason": "" if robust else "label changes between visibility variants",
    }


def is_robust(table: pd.DataFrame) -> bool:
    """True only when `robustness(table)` says robust: at least `visibility.min_variants_for_robustness`
    variants have enough frames, both policies ('all' and 'observed_only') have a usable variant, and
    every usable variant gives the same result."""
    return robustness(table)["robust"] is True
