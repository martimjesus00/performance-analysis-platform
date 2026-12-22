"""Labels the analyst gives to clips: an append-only CSV per match (the latest row of a clip wins).

Each row keeps the system the model suggested at that time and the model's settings, so that the
labels measure how often the suggestion is right and can later tune or train the detection.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd

from pap import config

LABEL_COLUMNS = [
    "clip_id",
    "match_id",
    "team_id",
    "phase",
    "moment",
    "start_video_s",
    "end_video_s",
    "suggested",
    "label",
    "status",
    "model",
    "rules",
    "labelled_at",
]
UNCLEAR = "unclear"  # the analyst sees no clear system in the clip
STATUSES = ("confirmed", "corrected", UNCLEAR)


def labels_path(match_id: int) -> Path:
    """Where the labels of a match are kept (git-ignored)."""
    return config.DATA_DIR / "labels" / f"{match_id}_systems.csv"


def model_tag() -> str:
    """Settings of the formation detection and of the clips that made the suggestions."""
    return (
        f"efpi-{config.get('formations', 'scaling')}-t{config.get('formations', 'change_threshold')}"
        f"-clips-{config.get('clips', 'min_seconds')}-{config.get('clips', 'bridge_gap_s')}"
    )


def save_label(path: Path, clip: Dict, label: str, rules: str = "") -> Dict:
    """Append the analyst's label for `clip` (a clips row) and return the stored row; `rules` names
    the set-piece rules in use, which shape the organised phases and therefore the clips."""
    status = UNCLEAR if label == UNCLEAR else "confirmed" if label == clip["suggested"] else "corrected"
    row = {k: clip.get(k) for k in LABEL_COLUMNS if k in clip}
    row.update(
        {
            "label": label,
            "status": status,
            "model": model_tag(),
            "rules": rules,
            "labelled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def load_labels(path: Path) -> pd.DataFrame:
    """The current label of every labelled clip (the latest row of each)."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=LABEL_COLUMNS)
    df = pd.read_csv(path, dtype={"clip_id": str, "suggested": str, "label": str})
    return df.drop_duplicates("clip_id", keep="last").reset_index(drop=True)


def agreement(labels: pd.DataFrame, clip_ids=None) -> Dict:
    """How often the suggested system was right, overall, by moment and by team; with `clip_ids`,
    only labels of those clips count (clips change when their settings or the set-piece rules do)."""
    if clip_ids is not None:
        labels = labels[labels["clip_id"].isin(set(clip_ids))]
    judged = labels[labels["status"].isin(["confirmed", "corrected"])]

    def rate(df):
        return round(float((df["status"] == "confirmed").mean()), 3) if len(df) else None

    confusions = (
        judged[judged["status"] == "corrected"].groupby(["suggested", "label"]).size().sort_values(ascending=False)
    )
    return {
        "reviewed": int(len(labels)),
        "confirmed": int((labels["status"] == "confirmed").sum()),
        "corrected": int((labels["status"] == "corrected").sum()),
        "unclear": int((labels["status"] == UNCLEAR).sum()),
        "agreement": rate(judged),
        "by_moment": {str(k): rate(g) for k, g in judged.groupby("moment")},
        "by_team": {str(k): rate(g) for k, g in judged.groupby("team_id")},
        "confusions": [{"suggested": a, "label": b, "clips": int(n)} for (a, b), n in confusions.head(10).items()],
    }


# ----------------------------------------------------------------------------- clip extensions
EXTENSION_COLUMNS = ["clip_id", "match_id", "before_s", "after_s", "start_video_s", "end_video_s", "extended_at"]


def extensions_path(match_id: int) -> Path:
    """Where the analyst's extensions of clips and parts are kept (git-ignored), one file per match."""
    return config.DATA_DIR / "labels" / f"{match_id}_extensions.csv"


def save_extension(
    path: Path, clip_id: str, match_id, before_s: float, after_s: float, start_video_s, end_video_s
) -> Dict:
    """Append how much earlier a clip should start and how much later it should end (s; the latest
    row of a clip wins). The clip's own window is kept with it, so that the cut can be tuned later."""
    limit = config.get("clips", "max_extend_s")
    before_s, after_s = float(before_s), float(after_s)
    if not (0 <= before_s <= limit and 0 <= after_s <= limit):
        raise ValueError(f"an extension must be between 0 and {limit:g} s")
    row = {
        "clip_id": clip_id,
        "match_id": match_id,
        "before_s": before_s,
        "after_s": after_s,
        "start_video_s": start_video_s,
        "end_video_s": end_video_s,
        "extended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=EXTENSION_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def load_extensions(path: Path) -> Dict[str, list]:
    """clip_id -> [before_s, after_s] (the latest row of each clip); empty without a file."""
    path = Path(path)
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype={"clip_id": str}).drop_duplicates("clip_id", keep="last")
    return {c: [float(b), float(a)] for c, b, a in zip(df["clip_id"], df["before_s"], df["after_s"])}
