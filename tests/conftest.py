import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The public suite never depends on the confidential set-piece rules (private/, git-ignored).
os.environ["PAP_SET_PIECE_RULES"] = "provisional"

FINAL_ID = 5828004
SPAIN, ARGENTINA = 1598, 12274


def _has_final() -> bool:
    return (ROOT / "data" / "raw" / str(FINAL_ID)).exists()


def _has_tracking() -> bool:
    from pap.io.load import find_tracking_file

    return find_tracking_file(FINAL_ID) is not None


requires_final = pytest.mark.skipif(not _has_final(), reason="reference match not in data/raw")
requires_tracking = pytest.mark.skipif(not (_has_final() and _has_tracking()), reason="tracking file missing")


@pytest.fixture(scope="session")
def final_events():
    from pap.io.load import load_match

    return load_match(FINAL_ID, tracking=False)


@pytest.fixture(scope="session")
def final():
    from pap.io.load import load_match

    return load_match(FINAL_ID, tracking=True)
