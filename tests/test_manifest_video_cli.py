"""Manifest, Sportscode XML, CLI and ingestion script."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ARGENTINA, FINAL_ID, SPAIN, requires_final

from pap.io import manifest as mf
from pap.video import sportscode as sc

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ manifest
@requires_final
def test_reference_manifest_is_valid_and_matches_disk():
    m = mf.load_manifest(FINAL_ID)
    assert m["video"]["offset_status"] in mf.OFFSET_STATUSES
    rows = {r["role"]: r for r in mf.verify(m)}
    assert rows["events:events.json"]["exists"] and rows["events:events.json"]["size_ok"]
    assert all(r["size_ok"] is not False for r in rows.values()), "size mismatch: data differ from the manifest"
    assert m["orientation"]["l2r_team_by_period"] == {"1H": SPAIN, "2H": ARGENTINA, "1E": SPAIN, "2E": ARGENTINA}


@requires_final
def test_manifest_checksums_of_events():
    m = mf.load_manifest(FINAL_ID)
    for name, meta in m["events"]["files"].items():
        p = mf.resolve(f"{m['events']['path']}/{name}")
        assert mf.sha256_file(p) == meta["sha256"], name


@requires_final
def test_manifest_periods_agree_with_events(final_events):
    m = mf.load_manifest(FINAL_ID)
    for p, (start, end) in m["periods"].items():
        v = final_events.events.loc[final_events.events["period"] == p, "video_s"]
        assert v.min() >= start and v.max() < end, p
    assert mf.period_of(m, 5798.659) == "2H" and mf.period_of(m, 7283.1) == "2E" and mf.period_of(m, 9e9) is None


def _minimal():
    return {
        "schema_version": 1,
        "match_id": 1,
        "events": {"path": "x"},
        "tracking": None,
        "video": {"path": "v.mp4", "offset_s": 0.0, "offset_status": "unverified"},
        "orientation": {"l2r_team_by_period": {"1H": 10}},
        "periods": {"1H": [0, 10]},
    }


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda m: m.pop("periods"), "missing keys"),
        (lambda m: m["video"].update(offset_status="ok"), "offset_status"),
        (lambda m: m["video"].update(offset_s="0"), "offset_s"),
        (lambda m: m["video"].update(offset_rate="0"), "offset_rate"),
        (lambda m: m["video"].update(offset_rate=True), "offset_rate"),
        (lambda m: m["video"].update(offset_rate=-1.0), "offset_rate"),
        (lambda m: m.update(periods={"1H": [10, 5]}), "start < end"),
        (lambda m: m["orientation"].update(l2r_team_by_period={"2H": 1}), "unknown periods"),
        (lambda m: m.update(tracking={"path": "t.parquet"}), "fps"),
    ],
)
def test_manifest_validation_rejects(mutate, message):
    m = _minimal()
    mf.validate_manifest(m)  # the minimal manifest itself is valid
    mutate(m)
    with pytest.raises(mf.ManifestError, match=message):
        mf.validate_manifest(m)


def test_block_digest_matches_manual_computation(tmp_path):
    data = bytes(range(256)) * 9000  # 2.3 MB -> 3 blocks of 1 MiB
    p = tmp_path / "f.bin"
    p.write_bytes(data)
    mib = 1024 * 1024
    hexes = [hashlib.sha256(data[i : i + mib]).hexdigest() for i in range(0, len(data), mib)]
    assert len(hexes) == 3
    assert mf.block_digest(p, block_mb=1) == hashlib.sha256("".join(hexes).encode()).hexdigest()


def test_verify_detects_size_and_hash_mismatch(tmp_path, monkeypatch):
    f = tmp_path / "a.json"
    f.write_text("{}", encoding="utf-8")
    m = _minimal()
    m["events"] = {"path": str(tmp_path), "files": {"a.json": {"size_bytes": 2, "sha256": "0" * 64}}}
    m["video"] = None
    rows = mf.verify(m, hashes=True)
    assert rows[0]["exists"] and rows[0]["size_ok"] and rows[0]["hash_ok"] is False
    m["events"]["files"]["a.json"]["size_bytes"] = 3
    assert mf.verify(m)[0]["size_ok"] is False


# ------------------------------------------------------------------ Sportscode
def test_window_applies_offset_and_clamps():
    assert sc.window(100.0, 2.0, pre_s=4, post_s=3) == (94.0, 101.0)
    assert sc.window(1.0, 0.0, pre_s=4, post_s=3) == (0.0, 4.0)
    assert sc.window(8451.0, 0.0, pre_s=4, post_s=3, duration_s=8452.9) == (8447.0, 8452.9)
    assert sc.window(9000.0, 0.0, pre_s=4, post_s=3, duration_s=100.0) is None


def test_span_caps_long_sequences():
    assert sc.span(10.0, 100.0, offset_s=1.0, max_clip_s=30) == (9.0, 39.0)
    assert sc.span(10.0, 12.0, offset_s=0.0, max_clip_s=30) == (10.0, 12.0)
    assert sc.span(12.0, 10.0, offset_s=0.0, max_clip_s=30) is None


def test_xml_round_trip_and_escaping(tmp_path):
    inst = [
        sc.Instance(20.0, 27.0, "Spain shot", {"Player": "Ferrán Torres", "Note": "a < b & c"}),
        sc.Instance(5.0, 9.0, "Argentina corner", {}),
    ]
    out = sc.write_xml(inst, tmp_path / "t.xml")
    back = sc.read_xml(out)
    assert [(i.start, i.code) for i in back] == [(5.0, "Argentina corner"), (20.0, "Spain shot")]
    assert back[1].labels == {"Player": "Ferrán Torres", "Note": "a < b & c"}
    text = out.read_text(encoding="utf-8")
    assert "<ROWS>" in text and text.count("<row>") == 3 and "&amp;" in text
    first = sc.read_xml(out, include_anchor=True)[0]
    assert (first.start, first.code) == (0.0, sc.ANCHOR_CODE)  # keeps video times on Sportscode import
    assert len(sc.read_xml(sc.write_xml(inst, tmp_path / "plain.xml", anchor=False), include_anchor=True)) == 2


def test_xml_refuses_raw_folder():
    with pytest.raises(ValueError):
        sc.write_xml([], ROOT / "data" / "raw" / "x.xml")


# ------------------------------------------------------------------ CLI
def _cli(*args):
    p = subprocess.run([sys.executable, "-m", "pap.cli", *args], cwd=ROOT, capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout.strip(), p.stderr


@requires_final
def test_cli_manifest_check():
    rc, out, err = _cli("manifest-check", str(FINAL_ID))
    data = json.loads(out)
    assert data["manifest"]["valid"] and data["manifest"]["size_mismatch"] == []
    assert len(out.splitlines()) == 1


@requires_final
def test_cli_audit_without_tracking():
    rc, out, err = _cli("audit", str(FINAL_ID), "--no-tracking")
    assert rc == 0, err
    data = json.loads(out)
    assert data["events"]["score_final"] == {"Spain": 1, "Argentina": 0}
    assert data["events"]["score_regular_time"] == {"Spain": 0, "Argentina": 0}
    assert [r["player"] for r in data["events"]["red_cards"]] == ["E. Fernández"]
    assert data["tracking"] == {"present": False}
    assert data["availability"]["source"] == "formations"
    assert data["availability"]["on_pitch_at_end"] == {str(SPAIN): 11, str(ARGENTINA): 10}
    assert len(out) < 4000


@requires_final
def test_cli_clips_xml(tmp_path, final_events):
    out_xml = tmp_path / "spain_shots.xml"
    rc, out, err = _cli("clips", str(FINAL_ID), "--team", "Spain", "--type", "shot", "--out", str(out_xml))
    assert rc == 0, err
    ev = final_events.events
    n_shots = int(((ev.team_id == SPAIN) & (ev.type == "shot")).sum())
    inst = sc.read_xml(out_xml)
    assert json.loads(out)["instances"] == len(inst) == n_shots
    goals = [i for i in inst if i.labels.get("Outcome") == "goal"]
    assert len(goals) == 1 and goals[0].labels["Period"] == "2E"
    video = json.loads((ROOT / "data" / "manifests" / f"{FINAL_ID}.json").read_text(encoding="utf-8"))["video"]
    file_s = (7283.117 - video["offset_s"]) / (1 + video.get("offset_rate", 0.0))  # the offset drifts
    assert goals[0].start == pytest.approx(file_s - 4.0, abs=0.01)


# ------------------------------------------------------------------ ingestion script
@requires_final
def test_ingest_script_copies_write_once(tmp_path):
    proj = tmp_path / "proj"
    for d in ("pap", "scripts", "config"):
        shutil.copytree(ROOT / d, proj / d, ignore=shutil.ignore_patterns("__pycache__"))
    src = ROOT / "data" / "raw" / str(FINAL_ID) / "v5"
    cmd = [sys.executable, str(proj / "scripts" / "ingest_match.py"), "123", "--events", str(src)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    m = json.loads((proj / "data" / "manifests" / "123.json").read_text(encoding="utf-8"))
    assert m["events"]["path"] == "data/raw/123/v5" and len(m["events"]["files"]) == 8
    assert m["video"] is None and m["tracking"] is None
    assert m["orientation"]["l2r_team_by_period"]["1E"] == SPAIN  # E1 key normalised to 1E
    copied = proj / "data" / "raw" / "123" / "v5" / "events.json"
    assert copied.read_bytes() == (src / "events.json").read_bytes()
    assert not (copied.stat().st_mode & 0o222), "raw copies must be read-only"
    again = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert again.returncode != 0 and "already exists" in (again.stderr + again.stdout)


@requires_final
def test_the_manifest_offset_applies_without_the_video_file(tmp_path):
    from pap.io.load import load_match

    md = load_match(FINAL_ID, tracking=False, video_path=tmp_path / "absent.mp4")
    assert md.video_path is None or not Path(md.video_path).exists()
    # the offset drifts: +0.10 s at the start of the file, -0.78 s at its end (D-015)
    assert md.video_offset_s == pytest.approx(0.099) and md.video_offset_rate == pytest.approx(-1.042e-4)
    assert md.offset_at(0.1) == pytest.approx(0.099, abs=0.001)
    assert md.offset_at(8452.9) == pytest.approx(-0.78, abs=0.01)
