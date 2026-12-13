"""P2: observed vs estimated tracking positions - coverage, stability, confidence and sensitivity."""

import numpy as np
import pandas as pd
import pytest
from conftest import SPAIN, requires_tracking

from pap import config
from pap.analysis import visibility as vis

BIAS_M = 8.0


def _positions(coverages, n_frames=1000, bias=BIAS_M, seed=0):
    """Synthetic team: player i stands at d = 20 + 10 i, w = 34. Observed rows have 0.3 m noise;
    estimated rows are pushed `bias` metres forward (the provider's estimate drifts)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, cov in enumerate(coverages):
        n_obs = int(round(cov * n_frames))
        visible = np.zeros(n_frames, dtype=bool)
        visible[rng.permutation(n_frames)[:n_obs]] = True
        d = 20.0 + 10 * i + rng.normal(0, 0.3, n_frames) + np.where(visible, 0.0, bias)
        w = 34.0 + rng.normal(0, 0.3, n_frames)
        rows.append(
            pd.DataFrame({"frame": np.arange(n_frames), "player_id": 100 + i, "d": d, "w": w, "visible": visible})
        )
    return pd.concat(rows, ignore_index=True)


def test_player_summary_policies_and_basis():
    pos = _positions([0.9, 0.5, 0.1, 0.0])
    obs = vis.player_summary(pos, policy="observed_only").set_index("player_id")
    allp = vis.player_summary(pos, policy="all").set_index("player_id")
    truth = {100: 20.0, 101: 30.0, 102: 40.0}
    for pid, d in truth.items():
        assert obs.loc[pid, "d"] == pytest.approx(d, abs=0.5), "observed-only medians are unbiased"
    assert np.isnan(obs.loc[103, "d"]), "a never-observed player has no observed position"
    assert allp.loc[102, "d"] == pytest.approx(40.0 + BIAS_M, abs=1.0), "mostly estimated -> biased"
    assert allp.loc[103, "d"] == pytest.approx(50.0 + BIAS_M, abs=1.0)
    assert obs.loc[100, "coverage"] == pytest.approx(0.9) and obs.loc[103, "coverage"] == 0.0
    assert allp.loc[102, "shift_m"] == pytest.approx(BIAS_M, abs=1.0)
    assert allp.loc[100, "shift_m"] < 1.0 and np.isnan(allp.loc[103, "shift_m"])
    assert allp["basis"].tolist() == ["observed", "mixed", "estimated", "estimated"]
    assert (allp["basis"] == obs["basis"]).all(), "the basis label does not depend on the policy"


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        vis.player_summary(_positions([0.5]), policy="weighted")


def test_frame_visible_share():
    pos = pd.DataFrame(
        {
            "frame": [1, 1, 1, 1, 2, 2],
            "player_id": [1, 2, 3, 4, 1, 2],
            "d": 0.0,
            "w": 0.0,
            "visible": [True, True, False, False, True, True],
        }
    )
    assert vis.frame_visible_share(pos).to_dict() == {1: 0.5, 2: 1.0}


def test_confidence_monotonic_in_coverage_sample_and_stability():
    good = vis.confidence(vis.player_summary(_positions([0.9] * 10)), duration_s=200.0)
    poor = vis.confidence(vis.player_summary(_positions([0.15] * 10)), duration_s=200.0)
    tiny = vis.confidence(vis.player_summary(_positions([0.9] * 10, n_frames=40)), duration_s=8.0)
    stable = vis.confidence(vis.player_summary(_positions([0.4] * 10, bias=0.0)), duration_s=200.0)
    unstable = vis.confidence(vis.player_summary(_positions([0.4] * 10, bias=BIAS_M)), duration_s=200.0)
    assert good["label"] == "high" and poor["label"] == "low" and tiny["label"] == "low"
    assert good["score"] > poor["score"] and good["score"] > tiny["score"]
    assert stable["stability_score"] == 1.0 and unstable["stability_score"] == 0.0
    assert stable["score"] > unstable["score"]
    for c in (good, poor, tiny, stable, unstable):
        assert 0.0 <= c["score"] <= 1.0
        assert c["score"] == min(c["coverage_score"], c["stability_score"], c["sample_score"])


def test_confidence_exact_values_with_a_never_observed_player():
    # 3 players: coverage 0.9, 0.36, 0.0 -> mean 0.42; observed_min_coverage 0.6 -> coverage score 0.7.
    # Stable: the first two (bias 0); the never-observed player counts as unstable -> 2/3.
    summary = vis.player_summary(_positions([0.9, 0.36, 0.0], bias=0.0))
    c = vis.confidence(summary, duration_s=50.0)
    assert c["coverage_score"] == pytest.approx(0.7, abs=0.001)
    assert c["stability_score"] == pytest.approx(0.667, abs=0.001)
    assert c["sample_score"] == pytest.approx(0.5)  # 50 s of 100 s
    assert c["score"] == pytest.approx(0.5) and c["label"] == "medium"


def test_few_observed_frames_are_not_an_observed_position():
    k = int(config.get("visibility", "min_observed_s") * config.get("tracking", "analysis_hz"))
    pos = _positions([k / 1000.0 - 0.001, (k + 5) / 1000.0], n_frames=1000)
    summ = vis.player_summary(pos, policy="observed_only").set_index("player_id")
    assert np.isnan(summ.loc[100, "d"]) and np.isnan(summ.loc[100, "shift_m"])
    assert not np.isnan(summ.loc[101, "d"])


def test_sensitivity_detects_dependence_on_estimates():
    # A result that depends on mean depth: true mean depth is 35 m; "high" above 37 m.
    def label(summary, frames):
        s = summary.dropna(subset=["d"])
        return (None, []) if len(s) < 3 else ("high" if s["d"].mean() > 37 else "deep", list(s["player_id"]))

    unbiased = vis.sensitivity(_positions([0.6, 0.5, 0.4, 0.5], bias=0.0), label, min_s=10.0)
    biased = vis.sensitivity(_positions([0.6, 0.5, 0.4, 0.5], bias=BIAS_M), label, min_s=10.0)
    thresholds = config.get("visibility", "sensitivity_min_visible_share")
    assert len(unbiased) == 2 * len(thresholds)
    assert set(unbiased["policy"]) == {"all", "observed_only"}
    assert vis.is_robust(unbiased) and not vis.is_robust(biased)
    assert set(unbiased["result"]) == {"deep"}
    assert set(biased.loc[biased.policy == "observed_only", "result"]) == {"deep"}, "observed-only stays unbiased"
    assert "high" in set(biased.loc[biased.policy == "all", "result"]), "estimates push the result"
    assert biased["max_shift_m"].max() > 5.0 > unbiased["max_shift_m"].max()


def test_robustness_needs_a_usable_variant_of_each_policy():
    table = pd.DataFrame(
        {
            "min_visible_share": [0.0, 0.3, 0.0, 0.3],
            "policy": ["all", "all", "observed_only", "observed_only"],
            "n_frames": [500, 400, 500, 400],
            "result": ["GK-4-4-2", "GK-4-4-2", "insufficient", "insufficient"],
            "max_shift_m": [0.0, 0.5, np.nan, np.nan],
        }
    )
    rob = vis.robustness(table)
    assert rob["robust"] is None and "observed-only" in rob["reason"]
    table.loc[2, "result"] = "GK-4-4-2"
    assert vis.robustness(table)["robust"] is True
    table.loc[3, "result"] = "GK-4-3-3"
    assert vis.robustness(table)["robust"] is False


def test_robustness_needs_two_sufficient_variants():
    table = pd.DataFrame(
        {
            "min_visible_share": [0.0, 0.5],
            "policy": ["all", "all"],
            "n_frames": [500, 10],
            "result": ["GK-4-4-2", "insufficient"],
            "max_shift_m": [0.0, np.nan],
        }
    )
    assert not vis.is_robust(table)


def test_sensitivity_filters_frames_by_threshold():
    # 4 players, 100 frames; in frame f the first (f % 5) players are observed -> share 0, .25, .5, .75, 1.
    rows = [
        {"frame": f, "player_id": p, "d": 10.0 * p, "w": 30.0, "visible": p < f % 5}
        for f in range(100)
        for p in range(4)
    ]
    pos = pd.DataFrame(rows)

    def label(summary, frames):
        return "x", list(summary["player_id"])

    table = vis.sensitivity(pos, label, min_s=6.0, thresholds=[0.0, 0.3, 0.5, 0.7]).set_index(
        ["policy", "min_visible_share"]
    )
    for policy in ("all", "observed_only"):
        assert table.loc[(policy, 0.0), "n_frames"] == 100
        assert table.loc[(policy, 0.3), "n_frames"] == 60  # shares .5, .75, 1
        assert table.loc[(policy, 0.5), "n_frames"] == 60
        assert table.loc[(policy, 0.7), "n_frames"] == 40  # shares .75, 1
    assert table.loc[("all", 0.7), "result"] == "x"


def test_sensitivity_marks_insufficient_variants():
    def label(summary, frames):
        return "x", list(summary["player_id"])

    table = vis.sensitivity(_positions([0.2] * 4, n_frames=60), label, min_s=10.0)
    small = table["n_frames"] < 50
    assert small.any(), "the fixture must produce variants with too few frames"
    assert (table.loc[small, "result"] == "insufficient").all()
    assert (table.loc[~small, "result"] == "x").all()


def test_max_shift_only_counts_players_used():
    # 100 and 101 are always observed (never move); 102 is observed half of the time with a biased
    # estimate, so its all-frames median moves by ~4 m between thresholds.
    pos = _positions([1.0, 1.0, 0.5], bias=BIAS_M)

    def used_100_101(summary, frames):
        return "x", [100, 101]

    def used_all(summary, frames):
        return "x", list(summary["player_id"])

    only = vis.sensitivity(pos, used_100_101, min_s=2.0)
    every = vis.sensitivity(pos, used_all, min_s=2.0)
    assert (only.loc[only.policy == "all", "max_shift_m"] < 1.0).all(), "player 102 is not used and must not count"
    assert every.loc[every.policy == "all", "max_shift_m"].max() > 2.0, "control: 102 does move"


@requires_tracking
def test_reference_coverage_matches_provider_share(final):
    pl = final.tracking.players
    share = 1 - pl.loc[pl.team_id == SPAIN, "visible"].mean()
    assert share == pytest.approx(0.632, abs=0.005)


@requires_tracking
def test_structures_carry_confidence_robustness_and_basis(final):
    from pap.analysis.structure import team_structures

    structs = team_structures(final, SPAIN)
    assert structs
    for s in structs:
        c = s.confidence
        assert c["label"] in ("high", "medium", "low") and 0 <= c["score"] <= 1
        assert set(s.players["basis"].dropna()) <= {"observed", "mixed", "estimated"}
        assert s.players["coverage"].between(0, 1).all()
        summ = s.summary()
        assert summ["confidence"] == c["label"] and 0 <= summ["observed_share"] <= 1
        assert summ["robust"] in (True, False, None) and len(summ["variant_labels"]) == 8
        if s.robust is not True:
            assert c["label"] == "low", "a structure that is not robust is never reported above low"


@requires_tracking
def test_static_build_up_structure_has_confidence(final):
    from pap.analysis.structure import static_build_up_structure

    st = static_build_up_structure(final, SPAIN)
    assert st is not None and st.confidence["label"] == "low"
    assert st.confidence["duration_s"] < 10  # a few frames at each goal kick
    assert st.summary()["observed_share"] is not None


@requires_tracking
def test_observed_only_structure_needs_every_player_observed(final):
    from pap.analysis.structure import context_frames, structure_in_frames

    fr = context_frames(final, SPAIN)
    frames = fr[(fr.phase == "offensive") & (fr.moment == "finishing")]
    assert structure_in_frames(final, SPAIN, frames, "t", policy="all") is not None
    # the goalkeeper is (almost) never on camera while Spain attacks the box
    assert structure_in_frames(final, SPAIN, frames, "t", policy="observed_only") is None


@requires_tracking
def test_policy_all_labels_unchanged(final):
    """Policy 'all' gives the labels of the P1-P4 implementation (pre-publication; P2 itself did not
    change any label, P3 changed three Argentina labels through its unassigned frames, see D-008)."""
    import json
    from pathlib import Path

    from pap.analysis.structure import static_build_up_structure, team_structures

    golden = json.loads((Path(__file__).parent / "golden" / "5828004_reference.json").read_text(encoding="utf-8"))
    got = {}
    for tid in (SPAIN, 12274):
        for split in (None, "period"):
            for s in team_structures(final, tid, split=split):
                got[f"{tid}|{s.context}"] = s.label
        st = static_build_up_structure(final, tid)
        got[f"{tid}|static_build_up"] = None if st is None else st.label
    assert got == golden["structure_labels"]


@requires_tracking
def test_structure_sensitivity_table(final):
    from pap.analysis.structure import context_frames, structure_sensitivity

    fr = context_frames(final, SPAIN)
    frames = fr[(fr.phase == "offensive") & (fr.moment == "build_up")]
    table = structure_sensitivity(final, SPAIN, frames)
    thresholds = config.get("visibility", "sensitivity_min_visible_share")
    assert len(table) == 2 * len(thresholds)
    base = table[(table.policy == "all") & (table.min_visible_share == 0.0)].iloc[0]
    assert base["n_frames"] == len(frames) and isinstance(base["result"], str)
    n = table[table.policy == "all"]["n_frames"].tolist()
    assert all(a > b for a, b in zip(n, n[1:])), f"each threshold must remove frames: {n}"
