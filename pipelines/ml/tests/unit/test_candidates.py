"""T062 — feature ứng viên: point-in-time (C02), lịch đáo hạn VN30F, nhóm thị trường đúng định nghĩa."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.features import build_features
from vnstock_ml.features.candidates import CANDIDATES, build_candidates, days_to_expiry, third_thursday

CUT = 100


def _frame(grid: pd.DataFrame) -> pd.DataFrame:
    f = build_features(grid)
    c = build_candidates(grid, f)
    return pd.concat([grid[["symbol", "sess"]], c], axis=1)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_C02_doi_du_lieu_sau_t_khong_doi_ung_vien_tai_t(synth, seed):
    a = _frame(synth.make_grid(synth.make_raw(seed)))
    b = _frame(synth.make_grid(synth.make_raw(seed, cut=CUT, tail_seed=seed + 1000)))
    pa, pb = a[a.sess <= CUT].reset_index(drop=True), b[b.sess <= CUT].reset_index(drop=True)
    pd.testing.assert_frame_equal(pa, pb, check_exact=True)
    na, nb = a[a.sess == CUT + 1].reset_index(drop=True), b[b.sess == CUT + 1].reset_index(drop=True)
    assert not na[["gk20", "ovn", "mkt_cc5"]].equals(nb[["gk20", "ovn", "mkt_cc5"]])


def test_lich_dao_han_vn30f():
    assert third_thursday(2025, 1) == pd.Timestamp("2025-01-16")
    assert third_thursday(2026, 10) == pd.Timestamp("2026-10-15")
    d = pd.Series(pd.to_datetime(["2025-01-08", "2025-01-09", "2025-01-15", "2025-01-16", "2017-06-01", "2017-07-20"]))
    got = days_to_expiry(d).tolist()
    assert got[:4] == [8.0, 7.0, 1.0, 35.0]  # ngày đáo hạn tự nó không tính: kỳ kế tiếp là 20/02/2025
    assert np.isnan(got[4])  # trước kỳ đầu tiên của VN30F (17/08/2017)
    assert got[5] == 28.0


def test_gia_tri_va_nhom_thi_truong(synth):
    grid = synth.make_grid(synth.make_raw(2))
    f = build_features(grid)
    c = build_candidates(grid, f)
    assert list(c.columns) == list(CANDIDATES)
    assert (c["gk20"].dropna() >= 0).all() and (c["bb_width"].dropna() > 0).all()
    np.testing.assert_array_equal(c["traded20"].to_numpy(), grid["traded20"].to_numpy())
    assert set(c["earn"].unique()) <= {0.0, 1.0}
    assert (c.loc[grid["trade_date"].dt.month.isin([1, 4, 7, 10]), "earn"] == 1).all()
    # mkt_ret5 tại phiên t = tổng 5 phiên của trung bình lợi suất trên các mã thuộc universe tại từng phiên
    u = grid[grid["in_universe"]]
    mkt_r = u.groupby("sess")["r_use"].mean()
    t = int(mkt_r.index[-1])
    want = sum(mkt_r[s] for s in range(t - 4, t + 1))
    got = c.loc[grid["sess"] == t, "mkt_ret5"].unique()
    assert len(got) == 1 and got[0] == pytest.approx(want, rel=1e-12)
    # cùng phiên thì mọi mã có cùng giá trị nhóm thị trường
    per_sess = pd.concat([grid["sess"], c["mkt_cc20"]], axis=1).groupby("sess")["mkt_cc20"]
    assert (per_sess.nunique(dropna=False) <= 1).all()
