"""C04 — QLIKE = ½ Gamma deviance trên phương sai; các thước đo phụ và Diebold–Mariano (T051)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import mean_gamma_deviance

from vnstock_ml.modeling.metrics import by_fold, daily_loss, diebold_mariano, qlike, score, skill


@pytest.fixture
def yh():
    rng = np.random.default_rng(7)
    y = np.exp(rng.normal(np.log(0.02), 0.5, 5000))
    h = y * np.exp(rng.normal(0, 0.3, 5000))
    return y, h


def test_C04_qlike_bang_nua_gamma_deviance(yh):
    y, h = yh
    ours = qlike(y, h).mean()
    ref = 0.5 * mean_gamma_deviance(y**2, h**2)
    assert abs(ours - ref) <= 1e-9


def test_C04_qlike_bang_0_khi_du_bao_dung(yh):
    y, _ = yh
    assert np.abs(qlike(y, y)).max() <= 1e-12
    # QLIKE ≥ 0 và phạt dự báo thấp nặng hơn dự báo cao cùng tỉ lệ
    assert (qlike(y, y * 1.3) >= 0).all()
    assert qlike(np.array([1.0]), np.array([0.5]))[0] > qlike(np.array([1.0]), np.array([2.0]))[0]


def test_score_va_skill():
    df = pd.DataFrame(
        {
            "sess": np.repeat(np.arange(4), 10),
            "y": np.tile(np.linspace(0.01, 0.05, 10), 4),
        }
    )
    df["good"] = df["y"]
    df["rev"] = df.groupby("sess")["y"].transform(lambda s: s.iloc[::-1].to_numpy())
    g, r = score(df, "good"), score(df, "rev")
    assert g["qlike"] == pytest.approx(0) and g["mae"] == pytest.approx(0)
    assert g["spearman_daily"] == pytest.approx(1) and r["spearman_daily"] == pytest.approx(-1)
    assert g["precision_top10"] == pytest.approx(1) and r["precision_top10"] == pytest.approx(0)
    assert skill(0.8, 1.0) == pytest.approx(0.2)
    df["fold"] = np.where(df.sess < 2, "val0", "val1")
    t = by_fold(df, ["good", "rev"])
    assert set(t["fold"]) == {"val0", "val1", "all"} and len(t) == 6


def test_dm_khong_tu_tuong_quan_trung_t_test():
    rng = np.random.default_rng(1)
    a, b = pd.Series(rng.normal(0.5, 1, 300)), pd.Series(rng.normal(0.7, 1, 300))
    r = diebold_mariano(a, b, horizon=1)
    # H = 1: DM = t-test một mẫu trên d (sai số chuẩn chia n thay vì n−1, HLN đưa về đúng t-test)
    t_ref = stats.ttest_1samp((a - b).to_numpy(), 0.0)
    assert r.stat == pytest.approx(t_ref.statistic, rel=1e-12)
    assert r.p_value == pytest.approx(t_ref.pvalue, rel=1e-9)
    assert r.p_less < 0.05 and r.mean_diff < 0


def test_dm_chuoi_giong_nhau_va_loss_theo_ngay():
    df = pd.DataFrame({"sess": np.repeat(np.arange(30), 5), "y": 0.02})
    rng = np.random.default_rng(3)
    df["a"] = 0.02 * np.exp(rng.normal(0, 0.1, len(df)))
    df["b"] = 0.02 * np.exp(rng.normal(0, 0.4, len(df)))
    la, lb = daily_loss(df, "a"), daily_loss(df, "b")
    assert len(la) == 30
    r = diebold_mariano(la, lb, horizon=5)
    assert r.stat < 0 and r.p_less < 0.01


def test_dm_hai_du_bao_trung_tuyet_doi():
    """Chênh lệch ≡ 0 (feature thêm vào mà cây không dùng, T062): t = 0, p hai phía 1, p một phía 0,5, không NaN."""
    la = pd.Series(np.random.default_rng(4).gamma(2, 0.3, 40))
    with np.errstate(all="raise"):
        r = diebold_mariano(la, la.copy(), horizon=5)
    assert (r.stat, r.p_value, r.p_less, r.mean_diff, r.n) == (0.0, 1.0, 0.5, 0.0, 40)
