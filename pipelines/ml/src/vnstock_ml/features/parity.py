"""C11: bảng feature do Spark ghi có trùng bản pandas trên cùng bản nến không (T080). Lệnh ``features.job parity``."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.data import load_checked_bars
from vnstock_ml.features.store import from_bars, read_table
from vnstock_ml.features.v1 import FEATURES_V1

#: Cột phải trùng tuyệt đối (cờ, mã, tập dòng); các cột còn lại lệch tuyệt đối ≤ :data:`TOL`.
EXACT = ("in_universe", "after_last_bar", "hit_up", "hit_dn", "ex_code")
TOL = 1e-9  # tiêu chí C11 (kế hoạch T080)
COMPARED = ["in_universe", "after_last_bar", *FEATURES_V1, "y"]


def compare(ref: pd.DataFrame, got: pd.DataFrame, columns: list[str]) -> dict[str, dict]:
    """So từng cột trên cùng (symbol, trade_date): số ô khác, NaN khác chỗ, lệch tuyệt đối/tương đối lớn nhất."""
    keys = ["symbol", "trade_date"]
    a = ref.set_index(keys).sort_index()
    b = got.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        only_a, only_b = a.index.difference(b.index), b.index.difference(a.index)
        raise AssertionError(f"tập dòng khác nhau: {len(only_a)} chỉ ở bản pandas, {len(only_b)} chỉ ở bảng")
    out: dict[str, dict] = {}
    for c in columns:
        x, y = a[c].to_numpy("float64"), b[c].to_numpy("float64")
        nan_x, nan_y = np.isnan(x), np.isnan(y)
        both = ~nan_x & ~nan_y
        d = np.abs(x[both] - y[both])
        rel = d / np.maximum(np.abs(x[both]), 1e-300)
        out[c] = {
            "rows": int(len(x)),
            "nan_mismatch": int((nan_x != nan_y).sum()),
            "cells_different": int((d > 0).sum()),
            "max_abs": float(d.max()) if len(d) else 0.0,
            "max_rel": float(rel.max()) if len(rel) else 0.0,
        }
    return out


def verdict(res: dict[str, dict]) -> list[str]:
    """Cột trượt C11: NaN khác chỗ, cột chính xác có ô khác, hoặc lệch tuyệt đối > :data:`TOL`."""
    return sorted(
        k for k, v in res.items() if v["nan_mismatch"] or (k in EXACT and v["cells_different"]) or v["max_abs"] > TOL
    )


def parity(cfg: MLConfig, settings: Mapping) -> dict:
    """Trên dữ liệu thật: đọc bảng, tính lại bằng pandas từ cùng bản nến, so mọi ô (log T080 mục 1.9)."""
    ref = from_bars(load_checked_bars(cfg), cfg, extend=True)
    tab = read_table(cfg, settings)
    if ref.snapshot.data_version != tab.snapshot.data_version:
        raise AssertionError(f"bảng tính từ {tab.snapshot.data_version}, nến hiện tại là {ref.snapshot.data_version}")
    res = compare(ref.frame, tab.frame, COMPARED)
    bad = verdict(res)
    return {
        "rows": len(ref.frame),
        "symbols": int(ref.frame["symbol"].nunique()),
        "table": tab.table,
        "columns": res,
        "passed": not bad,
        "failed": bad,
    }
