"""Fixture chung cho test đơn vị khối ML.

``synth``: dữ liệu giả cho test M2 — nến ngày của 5 mã HOSE, đi ngẫu nhiên nhưng không bao giờ chạm biên độ.
``vol``: panel biến động mô phỏng cho test LightGBM (T060) và tinh chỉnh (T061).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.data.quality import clean_bars
from vnstock_ml.features import add_universe, build_grid
from vnstock_ml.modeling.split import assign_folds, walk_forward

SESS = pd.bdate_range("2025-01-06", periods=160)
SYMS = ("AAA", "BBB", "CCC", "DDD", "EEE")
KW = {"price_tol": 0.005, "tick_vnd": 100, "min_coverage": 0.5}
UNIVERSE = {"min_value_vnd": 1e9, "min_traded_ratio": 0.9, "min_history": 60}


def make_raw(seed: int, cut: int | None = None, tail_seed: int | None = None) -> pd.DataFrame:
    """Nến thô. Từ phiên ``cut + 1`` trở đi dùng bộ sinh ``tail_seed`` (và bỏ bớt dòng của AAA) — để kiểm point-in-time.

    DDD có phiên volume 0 (giữ giá tham chiếu), EEE thiếu dòng mỗi 7 phiên (DNSE không trả dòng): cả hai là phiên trống
    trên lưới. Mỗi phiên giá đi tối đa ±3 % (biên độ HOSE 7 %), làm tròn bước giá 50 đồng.
    """
    rows = []
    for k, s in enumerate(SYMS):
        rng = np.random.default_rng([seed, k])  # bộ sinh riêng từng mã: đổi đuôi mã này không đổi đầu mã khác
        tail = np.random.default_rng([tail_seed, k]) if tail_seed is not None else None
        p = 20_000.0
        for i, d in enumerate(SESS):
            g = tail if (tail is not None and cut is not None and i > cut) else rng
            if s == "EEE" and i % 7 == 3:
                continue
            if g is tail and s == "AAA" and g.random() < 0.3:
                continue
            vol = 0 if (s == "DDD" and i % 11 == 5) else int(g.integers(50_000, 150_000))
            prev = p
            if vol:
                p = p * float(np.exp(np.clip(g.normal(0, 0.015), -0.03, 0.03)))
            c = round(p / 50) * 50
            o = round(prev * float(np.exp(g.normal(0, 0.004))) / 50) * 50 if vol else c
            hi = max(o, c) + 50 * int(g.integers(0, 4)) if vol else c
            lo = min(o, c) - 50 * int(g.integers(0, 4)) if vol else c
            rows.append(
                {
                    "symbol": s,
                    "trade_date": d,
                    "exchange": "HOSE",
                    "open_vnd": o,
                    "high_vnd": hi,
                    "low_vnd": lo,
                    "close_vnd": c,
                    "volume_shares": vol,
                    "bar_time": "09:00",
                }
            )
    return pd.DataFrame(rows)


def make_grid(raw: pd.DataFrame) -> pd.DataFrame:
    res = clean_bars(raw, **KW)
    assert res.report.passed, res.report.to_frame()
    return add_universe(build_grid(res.bars, res.calendar), **UNIVERSE)


@pytest.fixture(scope="session")
def synth() -> SimpleNamespace:
    return SimpleNamespace(SESS=SESS, SYMS=SYMS, KW=KW, UNIVERSE=UNIVERSE, make_raw=make_raw, make_grid=make_grid)


def make_vol_panel(
    n_sym: int, n_sess: int, horizon: int, floor: float, folds: int = 2, val_folds: int = 1
) -> tuple[pd.DataFrame, list]:
    """Panel mô phỏng: σ thật theo AR(1) trên log, feature = σ quá khứ có nhiễu, nhãn = σ tương lai × nhiễu Gamma.

    Walk-forward: ``folds`` fold × 21 phiên, cửa sổ train 300 phiên, ``val_folds`` fold đầu là validation.
    """
    rng = np.random.default_rng(7)
    rows = []
    for k in range(n_sym):
        ls = np.empty(n_sess)
        ls[0] = -4.0
        for t in range(1, n_sess):
            ls[t] = -4.0 + 0.97 * (ls[t - 1] + 4.0) + 0.08 * rng.normal()
        sig = np.exp(ls)
        cc = {w: pd.Series(sig).rolling(w, min_periods=1).mean().to_numpy() for w in (5, 20, 60)}
        fut = pd.Series(sig).shift(-horizon).to_numpy()
        y = np.maximum(fut * np.sqrt(rng.gamma(4, 0.25, n_sess)), floor)
        rows.append(
            pd.DataFrame(
                {
                    "symbol": f"S{k:02d}",
                    "sess": np.arange(n_sess),
                    "in_universe": True,
                    "cc5": cc[5] * np.exp(0.05 * rng.normal(size=n_sess)),
                    "cc20": cc[20],
                    "cc60": cc[60],
                    "ex_code": float(k % 3),
                    "y": np.where(np.arange(n_sess) < n_sess - horizon, y, np.nan),
                }
            )
        )
    f = pd.concat(rows, ignore_index=True)
    wf = walk_forward(n_sess, horizon, folds=folds, fold_days=21, train_sessions=300, val_folds=val_folds)
    f["fold"] = assign_folds(f["sess"], wf)
    return f, wf


@pytest.fixture(scope="session")
def vol() -> SimpleNamespace:
    return SimpleNamespace(make=make_vol_panel)
