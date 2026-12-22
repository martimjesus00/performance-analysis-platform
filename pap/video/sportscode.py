"""Sportscode / Hudl XML timelines from analysis windows.

An instance is a window of the match video with a code (row) and optional labels. Times in
the XML are seconds from the start of the video file: `file_s = video_s - offset_s`, with the
match's offset at that instant (`MatchData.offset_at`: the manifest offset and its drift). Windows
are clamped to [0, duration] and to `max_clip_s`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence
from xml.etree import ElementTree as ET

from pap import config

# Sportscode's XML import aligns the first instance with the start of the timeline ("Start"
# alignment). An anchor instance at 0 s keeps every other instance at its own video time.
ANCHOR_CODE = "Video start"
ANCHOR_END_S = 1.0
ANCHOR_COLOUR = (120, 120, 120)

DEFAULT_COLOURS = [(220, 40, 40), (40, 110, 220), (40, 160, 80), (230, 160, 20), (140, 60, 180), (90, 90, 90)]


@dataclass
class Instance:
    start: float  # seconds in the video file
    end: float
    code: str
    labels: Dict[str, str] = field(default_factory=dict)


def window(
    video_s: float,
    offset_s: float,
    pre_s: Optional[float] = None,
    post_s: Optional[float] = None,
    duration_s: Optional[float] = None,
) -> Optional[tuple]:
    """(start, end) in file seconds around an instant on the video clock, or None if outside the file."""
    pre_s = config.get("video", "clip_pre_s") if pre_s is None else pre_s
    post_s = config.get("video", "clip_post_s") if post_s is None else post_s
    t = float(video_s) - float(offset_s)
    start, end = max(0.0, t - pre_s), t + post_s
    if duration_s is not None:
        end = min(end, float(duration_s))
    if end <= start:
        return None
    return round(start, 3), round(end, 3)


def span(
    start_video_s: float,
    end_video_s: float,
    offset_s: float,
    duration_s: Optional[float] = None,
    max_clip_s: Optional[float] = None,
) -> Optional[tuple]:
    """(start, end) in file seconds for a sequence on the video clock, capped at `max_clip_s`."""
    max_clip_s = config.get("video", "max_clip_s") if max_clip_s is None else max_clip_s
    start = max(0.0, float(start_video_s) - float(offset_s))
    end = min(float(end_video_s) - float(offset_s), start + max_clip_s)
    if duration_s is not None:
        end = min(end, float(duration_s))
    if end <= start:
        return None
    return round(start, 3), round(end, 3)


def to_xml(
    instances: Sequence[Instance], colours: Optional[Dict[str, tuple]] = None, anchor: bool = True
) -> ET.ElementTree:
    """Build the Sportscode XML tree (ALL_INSTANCES + ROWS), instances sorted by start time.

    With `anchor` (default) an instance `ANCHOR_CODE` at 0 s is added, so that Sportscode's import
    keeps the instances at their video times."""
    instances = list(instances)
    if anchor:
        instances.append(Instance(0.0, ANCHOR_END_S, ANCHOR_CODE, {}))
        colours = {**(colours or {}), ANCHOR_CODE: ANCHOR_COLOUR}
    root = ET.Element("file")
    all_inst = ET.SubElement(root, "ALL_INSTANCES")
    for i, inst in enumerate(sorted(instances, key=lambda x: (x.start, x.code)), start=1):
        node = ET.SubElement(all_inst, "instance")
        ET.SubElement(node, "ID").text = str(i)
        ET.SubElement(node, "start").text = f"{inst.start:.3f}"
        ET.SubElement(node, "end").text = f"{inst.end:.3f}"
        ET.SubElement(node, "code").text = inst.code
        for group, text in inst.labels.items():
            label = ET.SubElement(node, "label")
            ET.SubElement(label, "group").text = str(group)
            ET.SubElement(label, "text").text = str(text)
    rows = ET.SubElement(root, "ROWS")
    codes = list(dict.fromkeys(inst.code for inst in sorted(instances, key=lambda x: x.code)))
    for k, code in enumerate(codes):
        r, g, b = (colours or {}).get(code, DEFAULT_COLOURS[k % len(DEFAULT_COLOURS)])
        row = ET.SubElement(rows, "row")
        ET.SubElement(row, "code").text = code
        # Sportscode stores 16-bit colour channels
        ET.SubElement(row, "R").text = str(int(r) * 257)
        ET.SubElement(row, "G").text = str(int(g) * 257)
        ET.SubElement(row, "B").text = str(int(b) * 257)
    return ET.ElementTree(root)


def write_xml(
    instances: Iterable[Instance], path: Path, colours: Optional[Dict[str, tuple]] = None, anchor: bool = True
) -> Path:
    """Write the timeline; refuses to write inside data/raw (raw data is immutable)."""
    path = Path(path)
    if "data/raw" in path.resolve().as_posix():
        raise ValueError("timelines are outputs: write them under outputs/ or data/processed/")
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = to_xml(list(instances), colours, anchor=anchor)
    ET.indent(tree, space="  ")  # Python >= 3.9
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def read_xml(path: Path, include_anchor: bool = False) -> List[Instance]:
    """Parse a Sportscode XML back into instances (used by tests and for round trips); the anchor
    instance is left out unless `include_anchor`."""
    out = []
    for node in ET.parse(path).getroot().iter("instance"):
        if node.findtext("code", "") == ANCHOR_CODE and not include_anchor:
            continue
        labels = {lab.findtext("group", ""): lab.findtext("text", "") for lab in node.findall("label")}
        out.append(
            Instance(float(node.findtext("start")), float(node.findtext("end")), node.findtext("code", ""), labels)
        )
    return out
