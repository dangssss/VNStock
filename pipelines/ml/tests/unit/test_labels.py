"""T041 (C01 — nhãn RV 5 phiên) và T043 (C18 — nhãn không rò rỉ sang feature)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.features import FEATURES_V1, build_features
from vnstock_ml.labels import make_labels

H, FLOOR = 5, 1e-3


@pytest.fixture(scope="module")
def grid(synth) -> pd.DataFrame:
    return synth.make_grid(synth.make_raw(seed=1))


def _sym(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    return df[df.symbol == sym].reset_index(drop=True)


# ── C01: định nghĩa nhãn ──────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("sym", ["AAA", "DDD", "EEE"])
def test_C01_nhan_bang_cong_thuc_tren_luoi_phien(grid, sym):
    """y_t = sqrt(mean r²_{t+1..t+5}) với r = 0 ở phiên trống; DDD có phiên volume 0, EEE thiếu dòng."""
    lab = _sym(make_labels(grid, H, FLOOR), sym)
    r2 = _sym(grid, sym).r2.to_numpy()
    for t in (10, 40, 77, 120):
        want = max(np.sqrt(r2[t + 1 : t + 1 + H].mean()), FLOOR)
        assert lab.y[t] == pytest.approx(want, rel=1e-12)


def test_C01_cua_so_tinh_theo_phien_khong_theo_dong(grid):
    """EEE thiếu dòng mỗi 7 phiên: lưới vẫn có ô, nhãn vẫn là đúng 5 phiên lịch (n_traded_fwd < 5)."""
    e = _sym(grid, "EEE")
    assert (e.sess.diff().dropna() == 1).all()  # lưới liền, không nhảy phiên
    lab = _sym(make_labels(grid, H, FLOOR), "EEE")
    assert (lab.n_traded_fwd.dropna() < 5).any()
    missing = e.index[~e.is_traded]
    t = int(missing[3]) - 2  # cửa sổ t+1..t+5 chứa một phiên trống
    want = np.sqrt(e.r2[t + 1 : t + 6].mean())
    assert e.r2[t + 2] == 0
    assert lab.y[t] == pytest.approx(want, rel=1e-12)


def test_C01_cuoi_du_lieu_va_san(grid):
    lab = make_labels(grid, H, FLOOR)
    last = lab.groupby("symbol").tail(H)
    assert last.y.isna().all()  # chưa đủ 5 phiên tương lai
    assert lab.y.dropna().ge(FLOOR).all()
    flat = grid.copy()
    flat["r2"] = 0.0
    assert make_labels(flat, H, FLOOR).y.dropna().eq(FLOOR).all()  # 5 phiên đứng giá → nhãn = sàn, không 0


def test_C01_nen_loi_trong_cua_so_thi_nhan_trong(grid):
    g = grid.copy()
    i = g.index[(g.symbol == "BBB") & (g.sess == 100)][0]
    g.loc[i, "bad_return"] = True
    lab = make_labels(g, H, FLOOR)
    b = lab[lab.symbol == "BBB"].set_index("sess").y
    assert b.loc[95:99].isna().all()  # cửa sổ t+1..t+5 chứa phiên 100
    assert b.loc[[94, 100]].notna().all()
    g.loc[i, ["bad_return", "is_jump"]] = [False, True]  # bước nhảy chưa giải thích cũng làm trống nhãn
    assert np.isnan(make_labels(g, H, FLOOR).set_index(["symbol", "sess"]).y.loc[("BBB", 97)])


# ── C18: không rò rỉ ──────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("k", [-3, 0, 6, 9])
def test_C18_doi_loi_suat_ngoai_t1_t5_khong_doi_nhan(grid, k):
    t = 80
    g = grid.copy()
    m = (g.symbol == "CCC") & (g.sess == _sym(grid, "CCC").sess[t] + k)
    g.loc[m, "r2"] = 0.04  # lợi suất 20 %
    a = _sym(make_labels(grid, H, FLOOR), "CCC").y[t]
    b = _sym(make_labels(g, H, FLOOR), "CCC").y[t]
    assert a == b  # bằng tuyệt đối


@pytest.mark.parametrize("k", [1, 3, 5])
def test_C18_doi_loi_suat_trong_t1_t5_doi_nhan(grid, k):
    t = 80
    g = grid.copy()
    m = (g.symbol == "CCC") & (g.sess == _sym(grid, "CCC").sess[t] + k)
    g.loc[m, "r2"] = 0.04
    assert _sym(make_labels(g, H, FLOOR), "CCC").y[t] > _sym(make_labels(grid, H, FLOOR), "CCC").y[t]


def test_C18_feature_khong_chua_nhan(grid):
    feats = build_features(grid, FLOOR)
    lab = make_labels(grid, H, FLOOR)
    assert "y" not in feats.columns and set(FEATURES_V1).isdisjoint(lab.columns)
    ok = lab.y.notna()
    for c in FEATURES_V1:
        x = feats.loc[ok, c]
        assert not np.allclose(x.fillna(-1), lab.y[ok]), c
    # cc5 tại t là RV của t-4..t — đúng bằng nhãn của t-5, không chồng một phiên nào với nhãn của t
    a = feats.groupby("symbol").cc5.shift(0)
    b = lab.groupby("symbol").y.shift(5)
    both = a.notna() & b.notna() & (b > FLOOR)
    assert np.allclose(a[both], b[both], rtol=1e-12)
