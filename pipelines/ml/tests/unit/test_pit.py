"""T042 (C02 — feature point-in-time) và kiểm từng feature của bộ v1 (T040)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.data.quality import clean_bars
from vnstock_ml.features import FEATURES_V1, add_universe, build_features, build_grid, feature_set_version
from vnstock_ml.features.v1 import PARAMS, tick_vnd
from vnstock_ml.tracking import validate_tags

CUT = 100


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_C02_doi_du_lieu_sau_t_khong_doi_feature_tai_t(synth, seed):
    """Sinh lại toàn bộ dữ liệu sau phiên t (giá, khối lượng, bỏ bớt dòng) → feature và universe tại mọi phiên ≤ t
    giữ nguyên tới từng bit (tiêu chí C02: bằng nhau tuyệt đối); tại t+1 thì khác."""
    a = build_features(synth.make_grid(synth.make_raw(seed)))
    b = build_features(synth.make_grid(synth.make_raw(seed, cut=CUT, tail_seed=seed + 1000)))
    pa, pb = a[a.sess <= CUT].reset_index(drop=True), b[b.sess <= CUT].reset_index(drop=True)
    pd.testing.assert_frame_equal(pa, pb, check_exact=True)
    na, nb = a[a.sess == CUT + 1].reset_index(drop=True), b[b.sess == CUT + 1].reset_index(drop=True)
    assert not na[list(FEATURES_V1)].equals(nb[list(FEATURES_V1)])


def test_C02_phien_dau_chua_du_cua_so_thi_trong(synth):
    f = build_features(synth.make_grid(synth.make_raw(0)))
    aaa = f[f.symbol == "AAA"].reset_index(drop=True)
    assert aaa.cc60[:59].isna().all() and aaa.cc60[59:].notna().all()
    assert aaa.cc20[:19].isna().all() and aaa.ret20[:19].isna().all()
    assert not aaa.in_universe[:59].any()  # cần ≥ 60 phiên đã khớp


KW = {"price_tol": 0.005, "tick_vnd": 100, "min_coverage": 0.5}
UNIVERSE = {"min_value_vnd": 1e9, "min_traded_ratio": 0.9, "min_history": 60}


def _one(close_prev: int, close: int, exchange: str, day: str) -> pd.Series:
    """Feature phiên cuối của AAA: đứng giá 29 phiên rồi đi từ ``close_prev`` tới ``close``."""
    d = pd.bdate_range(end=day, periods=30)
    rows = []
    for s in ("AAA", "BBB", "CCC"):
        for i, t in enumerate(d):
            c = close if (s == "AAA" and i == len(d) - 1) else close_prev
            rows.append(
                {
                    "symbol": s,
                    "trade_date": t,
                    "exchange": exchange,
                    "open_vnd": c,
                    "high_vnd": c,
                    "low_vnd": c,
                    "close_vnd": c,
                    "volume_shares": 100_000,
                    "bar_time": "09:00",
                }
            )
    res = clean_bars(pd.DataFrame(rows), **KW)
    g = add_universe(build_grid(res.bars, res.calendar), **UNIVERSE)
    f = build_features(g)
    return f[f.symbol == "AAA"].iloc[-1]


def test_tran_san_theo_bien_do_tai_ngay():
    assert _one(20_000, 21_400, "HOSE", "2026-03-10").hit_up == 1  # +7 % = trần HOSE từ 2013
    assert _one(20_000, 21_000, "HOSE", "2026-03-10").hit_up == 0  # +5 %: chưa chạm
    assert _one(20_000, 18_600, "HOSE", "2026-03-10").hit_dn == 1
    assert _one(20_000, 22_000, "HNX", "2026-03-10").hit_up == 1  # HNX 10 %
    assert np.isnan(_one(20_000, 23_000, "UPCoM", "2026-03-10").hit_up)  # UPCoM để trống
    assert _one(20_000, 21_000, "HOSE", "2012-12-20").hit_up == 1  # HOSE 5 % trước 15/01/2013


def test_buoc_gia_theo_san_va_vung_gia():
    close = pd.Series([9_990.0, 20_000.0, 60_000.0, 20_000.0, np.nan])
    ex = pd.Series(["HOSE", "HOSE", "HOSE", "HNX", "HOSE"])
    t = tick_vnd(close, ex)
    assert t[:4].tolist() == [10.0, 50.0, 100.0, 100.0] and np.isnan(t[4])


def test_feature_set_version_on_dinh_va_doi_khi_doi_tham_so():
    assert feature_set_version() == feature_set_version()
    assert feature_set_version().startswith("v1-")
    assert feature_set_version(params={**PARAMS, "ewma_lambda": 0.97}) != feature_set_version()
    assert feature_set_version(FEATURES_V1[:-1]) != feature_set_version()
    # đúng định dạng tag MLflow của T006 (v<số>-<8 hex>)
    validate_tags(
        {
            "data_version": "sha256:" + "a" * 64,
            "feature_set_version": feature_set_version(),
            "git_commit": "b" * 40,
            "fold": "all",
        },
        folds=6,
    )


def test_du_19_feature_khong_vo_cuc(synth):
    f = build_features(synth.make_grid(synth.make_raw(3)))
    assert len(FEATURES_V1) == 19 and list(f.columns[4:]) == list(FEATURES_V1)
    u = f[f.in_universe]
    assert len(u) > 0
    assert np.isfinite(u[list(FEATURES_V1)].fillna(0).to_numpy()).all()
    assert u[["cc5", "cc20", "cc60", "ewma", "ret20", "log_adv", "ex_code"]].notna().all().all()
    assert (u.ex_code == 0).all()  # HOSE
    assert u.pk20.gt(0).all() and u.cc20.gt(0).all()
