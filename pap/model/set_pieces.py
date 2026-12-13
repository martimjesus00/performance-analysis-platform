"""Set-piece situations: which team is playing a set piece, from when to when (video clock).

Two sources of rules:

* ``confidential``: the owner's set-piece definition. It is confidential and is not part of this
  repository: it lives in ``private/set_piece_rules.py`` (git-ignored) on the owner's machine and
  is used whenever it is installed.
* ``provisional``: rule A of docs/DECISIONS.md D-007. Every Wyscout possession that starts from a
  corner, a free kick or a penalty is a set piece as a whole.

The mode is fixed per match in ``md.set_piece_rules`` when the match is loaded. ``auto`` (the
default, or the ``PAP_SET_PIECE_RULES`` environment variable) picks the confidential rules when
they are installed. The public test suite pins ``provisional`` so that its results never depend
on a private file.

A private rules module must define ``RULES_NAME`` (str) and ``situations(md) -> DataFrame`` with at
least ``SITUATION_COLUMNS``; windows must not overlap.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Dict, Optional

import numpy as np
import pandas as pd

from pap.config import ROOT

PRIVATE_RULES = ROOT / "private" / "set_piece_rules.py"
RULES_ENV = "PAP_SET_PIECE_RULES"
MODES = ("auto", "provisional", "confidential")
SITUATION_COLUMNS = [
    "team_id",
    "period",
    "start_video_s",
    "end_video_s",
    "restart_event_id",
    "restart_type",
    "stop_rule",
]

_loaded: Dict[str, ModuleType] = {}


def private_rules(path: Optional[Path] = None) -> Optional[ModuleType]:
    """The confidential rules module, or None when it is not installed on this machine."""
    path = Path(path) if path is not None else PRIVATE_RULES
    if not path.exists():
        return None
    key = f"{path.resolve()}:{path.stat().st_mtime_ns}"
    if key not in _loaded:
        spec = importlib.util.spec_from_file_location("pap_private_set_piece_rules", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        missing = [name for name in ("RULES_NAME", "situations") if not hasattr(module, name)]
        if missing:
            raise ImportError(f"{path.name} does not define {', '.join(missing)}")
        _loaded[key] = module
    return _loaded[key]


def resolve_mode(requested: Optional[str] = None, path: Optional[Path] = None) -> str:
    """'provisional' or 'confidential' for a requested mode. None or 'auto' defer to the
    PAP_SET_PIECE_RULES environment variable; 'auto' there (or no variable) picks the confidential
    rules when they are installed."""
    explicit = (requested or "").strip().lower()
    mode = explicit if explicit and explicit != "auto" else (os.environ.get(RULES_ENV) or "auto").strip().lower()
    if mode not in MODES:
        raise ValueError(f"set-piece rules must be one of {MODES}, not {mode!r}")
    if mode == "auto":
        return "confidential" if private_rules(path) is not None else "provisional"
    if mode == "confidential" and private_rules(path) is None:
        raise RuntimeError("confidential set-piece rules requested, but private/set_piece_rules.py is not installed")
    return mode


def mode_of(md) -> str:
    """Mode of this match: resolved once (at load), then fixed, because the event phases and every
    cache depend on it. Changing `md.set_piece_rules` afterwards raises; load the match again."""
    requested = getattr(md, "set_piece_rules", None)
    fixed = getattr(md, "_set_piece_mode", None)
    if fixed is None:
        fixed = requested if requested in ("provisional", "confidential") else resolve_mode(requested)
        md._set_piece_mode = fixed  # not in md.cache: clearing the caches must not unfix it
        md.set_piece_rules = fixed
    elif requested != fixed:
        raise RuntimeError(
            f"the set-piece rules of a loaded match are fixed ('{fixed}'); load it again to use '{requested}'"
        )
    return fixed


def own_phases(md) -> dict:
    """Restart type -> phase of its own for possessions that start with it, as set by the confidential
    rules (OWN_PHASE_RESTARTS); empty with the provisional rule."""
    if mode_of(md) != "confidential":
        return {}
    return dict(getattr(private_rules(), "OWN_PHASE_RESTARTS", None) or {})


def rules_name(md) -> str:
    """Name of the rules in use, for reports ('provisional rule A (D-007)' or the private name)."""
    if mode_of(md) == "confidential":
        return str(private_rules().RULES_NAME)
    return "provisional rule A (D-007)"


def _provisional(md) -> pd.DataFrame:
    from pap.model.phases import possession_phases  # local import: phases imports this module

    table = possession_phases(md)
    sp = table[table["origin"] == "set_piece"]
    return pd.DataFrame(
        {
            "team_id": sp["team_id"].to_numpy(),
            "period": sp["period"].to_numpy(),
            "start_video_s": sp["start_video_s"].to_numpy(dtype=float),
            "end_video_s": sp["end_video_s"].to_numpy(dtype=float),
            "restart_event_id": pd.array([pd.NA] * len(sp), dtype="Int64"),
            "restart_type": sp["start_type"].to_numpy(),
            "stop_rule": "end_of_possession",
        }
    )


def situations(md) -> pd.DataFrame:
    """Set-piece situations of the match, sorted by start (cached per mode)."""
    mode = mode_of(md)
    key = f"set_piece_situations:{mode}"
    if key in md.cache:
        return md.cache[key]
    if mode == "confidential":
        out = private_rules().situations(md)
        missing = [c for c in SITUATION_COLUMNS if c not in out.columns]
        if missing:
            raise ValueError(f"private set-piece rules returned no {', '.join(missing)}")
    else:
        out = _provisional(md)
    out = out.sort_values("start_video_s", kind="mergesort").reset_index(drop=True)
    starts = out["start_video_s"].to_numpy(dtype=float)
    ends = out["end_video_s"].to_numpy(dtype=float)
    if mode == "confidential" and len(out) and (np.any(ends < starts) or np.any(starts[1:] < ends[:-1])):
        raise ValueError("set-piece situations must have end >= start and must not overlap")
    md.cache[key] = out
    return out


def windows(md) -> Optional[np.ndarray]:
    """(n, 2) array of [start, end) video times of the situations, or None with the provisional rule.

    With the provisional rule the set-piece phase comes from the possession table itself, exactly
    as before this module existed.
    """
    if mode_of(md) != "confidential":
        return None
    sit = situations(md)
    return sit[["start_video_s", "end_video_s"]].to_numpy(dtype=float)


def in_windows(win: Optional[np.ndarray], video_s) -> np.ndarray:
    """True where a video time falls inside one of the [start, end) windows."""
    t = np.asarray(video_s, dtype=float)
    if win is None or len(win) == 0:
        return np.zeros(t.shape, dtype=bool)
    idx = np.searchsorted(win[:, 0], t, side="right") - 1
    inside = idx >= 0
    take = np.clip(idx, 0, None)
    return inside & np.isfinite(t) & (t < win[take, 1])
