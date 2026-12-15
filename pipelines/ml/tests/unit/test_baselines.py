"""C12 — hệ số HAR khớp statsmodels; HAR fit lại mỗi phiên không dùng nhãn chưa biết (T052)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from vnstock_ml.modeling import baselines as bl

FLOOR = 1e-3
H = 5


def _panel(seed: int = 0, n_sym: int = 6, n_sess: int = 400) -> pd.DataFrame:
    """Panel giả: biến động theo mã có trí nhớ (log-AR), feature cc5/cc20/cc60 là trung bình trượt của nó."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_sym):
        lv = np.zeros(n_sess)
        lv[0] = np.log(0.02)
        for t in range(1, n_sess):
            lv[t] = np.log(0.02) * 0.05 + 0.95 * lv[t - 1] + rng.normal(0, 0.15)
        v = np.exp(lv) * (1 + 0.3 * k)
        s = pd.Series(v)
        rows.append(
            pd.DataFrame(
                {
                    "symbol": f"S{k}",
                    "sess": np.arange(n_sess),
                    "cc5": s.rolling(5, min_periods=1).mean() * np.exp(rng.normal(0, 0.1, n_sess)),
                    "cc20": s.rolling(20, min_periods=1).mean(),
                    "cc60": s.rolling(60, min_periods=1).mean(),
                    "ewma": s.ewm(alpha=0.06).mean(),
                    "y": (s.shift(-3).bfill() * np.exp(rng.normal(0, 0.4, n_sess))).clip(lower=FLOOR),
                    "in_universe": rng.random(n_sess) > 0.05,
                }
            )
        )
    p = pd.concat(rows, ignore_index=True)
    p.loc[p.groupby("symbol").cumcount() >= n_sess - H, "y"] = np.nan  # cuối dữ liệu chưa có nhãn
    return p


@pytest.fixture
def panel():
    return _panel()


def test_C12_ols_gop_khop_statsmodels(panel):
    x, z = bl.har_design(panel, "log", FLOOR)
    ok = np.isfinite(z)
    beta, c, valid = bl.fit_har(x[ok], z[ok], np.zeros(ok.sum(), dtype=int), 1, wls=False, form="log")
    ref = sm.OLS(z[ok], sm.add_constant(x[ok])).fit()
    assert valid[0]
    assert np.abs(beta[0] - ref.params).max() <= 1e-10
    assert c[0] == pytest.approx(np.mean(np.exp(2 * ref.resid)), rel=1e-12)


def test_C12_ols_tung_ma_khop_statsmodels(panel):
    x, z = bl.har_design(panel, "log", FLOOR)
    ok = np.isfinite(z)
    codes, names = pd.factorize(panel.loc[ok, "symbol"])
    beta, _, valid = bl.fit_har(x[ok], z[ok], codes, len(names), wls=False, form="log")
    assert valid.all()
    for g in range(len(names)):
        m = codes == g
        ref = sm.OLS(z[ok][m], sm.add_constant(x[ok][m])).fit().params
        assert np.abs(beta[g] - ref).max() <= 1e-10


def test_C12_wls_khop_statsmodels(panel):
    x, z = bl.har_design(panel, "log", FLOOR)
    ok = np.isfinite(z)
    xx, zz = sm.add_constant(x[ok]), z[ok]
    beta, _, _ = bl.fit_har(x[ok], zz, np.zeros(len(zz), dtype=int), 1, wls=True, form="log")
    # FGLS từng bước bằng statsmodels: OLS → hồi quy ln e² → trọng số 1/exp(fitted) → WLS
    e = sm.OLS(zz, xx).fit().resid
    aux = sm.OLS(np.log(np.clip(e**2, 1e-6, None)), xx).fit()
    ref = sm.WLS(zz, xx, weights=np.exp(-aux.fittedvalues)).fit().params
    assert np.abs(beta[0] - ref).max() <= 1e-10


def test_C12_har_muc_khop_statsmodels(panel):
    x, z = bl.har_design(panel, "level", FLOOR)
    ok = np.isfinite(z)
    beta, c, _ = bl.fit_har(x[ok], z[ok], np.zeros(ok.sum(), dtype=int), 1, wls=False, form="level")
    ref = sm.OLS(z[ok], sm.add_constant(x[ok])).fit().params
    assert np.abs(beta[0] - ref).max() / np.abs(ref).max() <= 1e-10
    assert c[0] == 1.0


def test_ma_it_quan_sat_dung_ban_gop(panel):
    x, z = bl.har_design(panel, "log", FLOOR)
    ok = np.isfinite(z)
    codes, names = pd.factorize(panel.loc[ok, "symbol"])
    _, _, valid = bl.fit_har(x[ok], z[ok], codes, len(names), wls=False, form="log", min_obs=10_000)
    assert not valid.any()
    ev = np.arange(300, 320)
    r = bl.har_forecast(panel, bl.HarSpec("log", False, False, 200), ev, H, FLOOR, min_obs=10_000)
    pooled = bl.har_forecast(panel, bl.HarSpec("log", True, False, 200), ev, H, FLOOR)
    assert r.fallback_share == 1.0
    pd.testing.assert_series_equal(r.pred, pooled.pred)


@pytest.mark.parametrize("spec", [bl.HarSpec("log", True, False, 150), bl.HarSpec("log", False, True, 150)])
def test_har_moi_phien_chi_dung_nhan_da_biet(panel, spec):
    """Đổi nhãn của mọi phiên s ≥ t − H (chưa biết tại t) không đổi dự báo tại t; đổi nhãn s < t − H thì đổi."""
    t = 330
    base = bl.har_forecast(panel, spec, np.array([t]), H, FLOOR).pred
    fut = panel.copy()
    fut.loc[fut.sess >= t - H, "y"] *= 3.0
    pd.testing.assert_series_equal(bl.har_forecast(fut, spec, np.array([t]), H, FLOOR).pred, base, check_exact=True)
    past = panel.copy()
    past.loc[past.sess == t - H - 1, "y"] *= 3.0
    changed = bl.har_forecast(past, spec, np.array([t]), H, FLOOR).pred
    assert not np.allclose(changed.dropna(), base.dropna())


def test_calibrated_la_hang_so_toi_uu_qlike(panel):
    ev = np.array([350])
    nv = bl.naive(panel, FLOOR)
    cal = bl.calibrated(panel, nv, ev, 200, H, FLOOR)
    w = panel.sess.between(350 - H - 200, 350 - H - 1) & panel.in_universe & panel.y.notna()
    c = np.mean((panel.y[w] / nv[w]) ** 2)
    rows = panel.sess == 350
    assert np.allclose(cal[rows], np.sqrt(c) * nv[rows])
    assert cal[~rows].isna().all()
