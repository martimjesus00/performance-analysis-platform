"""Matches without extra time: their directions file lists E1/E2 with no team (semi-finals)."""

import json
import shutil

from conftest import requires_final

from pap import config
from pap.io import wyscout_files


@requires_final
def test_a_match_without_extra_time_loads(tmp_path):
    src = config.ROOT / "data" / "raw" / "5828004" / "v5"
    folder = tmp_path / "v5"
    shutil.copytree(src, folder, copy_function=shutil.copyfile)  # raw files are read-only copies: take content only
    directions = json.loads((folder / "directions.json").read_text(encoding="utf-8"))
    for period in ("E1", "E2"):
        directions[period] = {"leftToRightTeamId": None, "rightToLeftTeamId": None}
    (folder / "directions.json").write_text(json.dumps(directions), encoding="utf-8")
    md = wyscout_files.load_match(folder)
    assert md.match_id == 5828004 and md.teams
