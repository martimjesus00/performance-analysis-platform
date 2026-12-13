"""Set-piece situations: public interface and provisional rule.

The owner's set-piece definition is confidential and not part of this repository; when it is
installed (private/), its own tests run alongside these. The public suite pins the provisional
rule so that its results never depend on a private file.
"""

import os
import subprocess

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pap.model import set_pieces
from pap.model.phases import phase_at, possession_phases
from tests.conftest import ROOT, requires_final


def test_public_suite_uses_the_provisional_rule():
    assert os.environ[set_pieces.RULES_ENV] == "provisional"
    assert set_pieces.resolve_mode() == "provisional"
    assert set_pieces.resolve_mode("auto") == "provisional"


def test_unknown_mode_is_an_error():
    with pytest.raises(ValueError):
        set_pieces.resolve_mode("strict")


def test_confidential_rules_must_be_installed(tmp_path):
    with pytest.raises(RuntimeError):
        set_pieces.resolve_mode("confidential", path=tmp_path / "missing.py")


def test_private_module_contract(tmp_path):
    good = tmp_path / "rules.py"
    good.write_text("RULES_NAME = 'x'\n\ndef situations(md):\n    return None\n", encoding="utf-8")
    assert set_pieces.private_rules(good).RULES_NAME == "x"
    bad = tmp_path / "bad.py"
    bad.write_text("RULES_NAME = 'x'\n", encoding="utf-8")
    with pytest.raises(ImportError):
        set_pieces.private_rules(bad)


def test_rules_are_fixed_once_resolved():
    md = SimpleNamespace(set_piece_rules="auto", cache={})
    assert set_pieces.mode_of(md) == "provisional" and md.set_piece_rules == "provisional"
    md.cache.clear()  # documented after replacing events: must not unfix the rules
    md.set_piece_rules = "confidential"  # events and caches were built with the other rules
    with pytest.raises(RuntimeError, match="fixed"):
        set_pieces.mode_of(md)
    md.set_piece_rules = "provisional"
    assert set_pieces.own_phases(md) == {}


def test_in_windows():
    win = np.array([[10.0, 20.0], [30.0, 31.0]])
    got = set_pieces.in_windows(win, [5, 10, 19.9, 20, 30.5, 31, np.nan])
    assert got.tolist() == [False, True, True, False, True, False, False]
    assert not set_pieces.in_windows(None, [10]).any()


def test_situation_windows_override_the_possession_phase():
    table = pd.DataFrame(
        {
            "team_id": [1],
            "period": ["1H"],
            "start_video_s": [0.0],
            "end_video_s": [50.0],
            "start_type": ["open_play"],
            "start_d": [30.0],
            "origin": ["open_play"],
            "transition_end_s": [0.0],
            "static_build_up": [False],
        },
        index=pd.Index([7], name="possession_key"),
    )
    keys = np.array([7, 7, 7, np.nan])
    t = np.array([5.0, 15.0, 25.0, 15.0])
    assert phase_at(table, keys, t, windows=np.array([[10.0, 20.0]])).tolist() == [
        "offensive",
        "set_piece",
        "offensive",
        None,
    ]
    assert phase_at(table, keys, t).tolist() == ["offensive", "offensive", "offensive", None]
    own = table.assign(origin=["restart_phase"])  # a phase of its own set by the private rules
    assert phase_at(own, keys, t).tolist() == ["restart_phase", "restart_phase", "restart_phase", None]
    assert phase_at(own, keys, t, windows=np.array([[10.0, 20.0]])).tolist()[1] == "set_piece"


@requires_final
def test_provisional_situations_are_rule_a(final_events):
    sit = set_pieces.situations(final_events)
    table = possession_phases(final_events)
    assert len(sit) == int((table["origin"] == "set_piece").sum()) == 62
    assert set_pieces.windows(final_events) is None
    assert set_pieces.rules_name(final_events).startswith("provisional")


def test_private_folder_is_never_versioned():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    ignored = subprocess.run(["git", "check-ignore", "-q", "private/set_piece_rules.py"], cwd=ROOT)
    tracked = subprocess.run(["git", "ls-files", "private"], cwd=ROOT, capture_output=True, text=True)
    assert ignored.returncode == 0 and tracked.stdout.strip() == ""
