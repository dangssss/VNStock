"""Chấm luật contract bằng pandas (``contract_rules``): cùng cách đếm với bản Spark ``vnstock_batch.quality.runner``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.contract_rules import count_bad

FRAME = pd.DataFrame(
    {
        "k": [1, 1, 2, 3],
        "a": [0.0, 2.0, np.nan, 5.0],
        "b": [9.0, 1.0, 7.0, np.nan],
    }
)


def bad(typ, cols, params=None, expressions=None):
    return count_bad(FRAME, {"name": "x", "type": typ, "params": params}, cols, expressions or {})


@pytest.mark.parametrize(
    ("typ", "cols", "params", "expected"),
    [
        ("unique", ["k"], None, 1),
        ("not_null", ["a", "b"], None, 2),
        ("range", ["a"], {"min": 1}, 1),  # ô trống không tính là vi phạm
        ("range", ["a", "b"], {"min": 1, "max": 6}, 2),  # dòng 0 (a thấp), dòng 2 (b cao)
        ("accepted_values", ["a", "b"], {"values": [0, 1, 2]}, 3),  # dòng cuối sai ở a, dòng 0 và 2 sai ở b
        ("accepted_values", ["a", "b"], {"values": [1]}, 4),  # dòng 0 sai cả hai cột vẫn là một dòng
    ],
)
def test_dem_theo_dong(typ, cols, params, expected):
    assert bad(typ, cols, params) == expected


def test_bieu_thuc_ra_trong_la_vi_pham():
    passes = {"x": lambda df, cols: (df[cols[0]] < 3).where(df[cols[0]].notna())}
    assert bad("expression", ["a"], expressions=passes) == 2


def test_luat_chua_co_ban_pandas_thi_khong_cham():
    assert bad("expression", ["a"]) is None
    assert bad("regex", ["a"]) is None
