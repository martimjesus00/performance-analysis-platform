"""Boolean event columns from ClickHouse become True/False/None, as in the Wyscout file loader."""

import numpy as np
import pandas as pd

from pap.io.clickhouse import _flag


def test_flags_are_true_false_or_none():
    values = (True, False, 1, 0, np.int64(1), np.bool_(False), None, np.nan, pd.NA)
    assert [_flag(v) for v in values] == [True, False, True, False, True, False, None, None, None]
