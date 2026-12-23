"""T066 — Spearman và precision@top theo phiên, khoảng tin cậy, so sánh cặp, luật H10."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.modeling.metrics import score
from vnstock_ml.modeling.ranking import daily_ranks, mean_ci, paired

pytest.importorskip("arch")


def _cells(seed: int = 0, n_sess: int = 80, n_sym: int = 47) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sig = np.exp(rng.normal(-4, 0.5, (n_sess, n_sym)))
    f = pd.DataFrame(
        {
            "symbol": np.tile([f"S{k:02d}" for k in range(n_sym)], n_sess),
            "sess": np.repeat(np.arange(n_sess), n_sym),
            "y": (sig * np.sqrt(rng.chisquare(5, sig.shape) / 5)).ravel(),
        }
    )
    f["good"] = (sig * np.exp(rng.normal(0, 0.1, sig.shape))).ravel()
    f["poor"] = (sig * np.exp(rng.normal(0, 0.8, sig.shape))).ravel()
    f["noise"] = rng.uniform(size=len(f))
    f["ex"] = np.where(f["symbol"] < "S20", "A", "B")
    return f.sort_values(["symbol", "sess"]).reset_index(drop=True)


def test_khop_metrics_score_va_k_lam_tron_len():
    f = _cells()
    d = daily_ranks(f, ["good", "poor"])
    for m in ("good", "poor"):
        s = score(f, m)
        part = d[d["model"] == m]
        assert part["spearman"].mean() == pytest.approx(s["spearman_daily"], abs=1e-12)
        assert part["precision"].mean() == pytest.approx(s["precision_top10"], abs=1e-12)
    assert (d["n"] == 47).all() and (d["k"] == 5).all()  # ⌈4,7⌉ = 5
    assert d["random"].iloc[0] == pytest.approx(5 / 47)


def test_truong_hop_bien_dung_hoan_hao_dao_nguoc_ngau_nhien():
    f = _cells(n_sess=300)
    f["perfect"], f["reverse"] = f["y"] * 3, -f["y"]
    d = daily_ranks(f, ["perfect", "reverse", "noise"]).groupby("model")[["spearman", "precision", "random"]].mean()
    assert d.loc["perfect", "spearman"] == pytest.approx(1) and d.loc["perfect", "precision"] == pytest.approx(1)
    assert d.loc["reverse", "spearman"] == pytest.approx(-1) and d.loc["reverse", "precision"] == 0
    assert abs(d.loc["noise", "spearman"]) < 0.03
    assert abs(d.loc["noise", "precision"] - d.loc["noise", "random"]) < 0.02


def test_khong_phu_thuoc_thu_tu_dong_ke_ca_khi_du_bao_bang_nhau():
    f = _cells()
    f["tied"] = (f["good"] * 200).round() / 200  # nhiều ô bằng nhau trong cùng phiên
    a = daily_ranks(f, ["tied"])
    b = daily_ranks(f.sample(frac=1, random_state=3), ["tied"])
    pd.testing.assert_frame_equal(a, b)


def test_theo_nhom_va_bo_nhom_nho():
    f = _cells()
    f.loc[(f["ex"] == "A") & (f["sess"] == 0) & (f["symbol"] > "S05"), "ex"] = "C"  # phiên 0: nhóm A còn 6 ô
    d = daily_ranks(f, ["good"], by="ex", min_n=10)
    assert set(d["ex"]) == {"A", "B", "C"}
    assert not ((d["sess"] == 0) & (d["ex"] == "A")).any()
    assert (d.loc[d["ex"] == "B", "n"] == 27).all() and (d.loc[d["ex"] == "B", "k"] == 3).all()


def test_khoang_tin_cay_va_so_sanh_cap():
    rng = np.random.default_rng(1)
    idx = pd.RangeIndex(200)
    a = pd.Series(0.55 + rng.normal(0, 0.05, 200), index=idx)
    b = pd.Series(a - 0.02 + rng.normal(0, 0.01, 200), index=idx)
    ci = mean_ci(a, block=5, reps=2000, seed=0)
    assert ci["ci_lo"] < ci["mean"] < ci["ci_hi"] and ci["n_sessions"] == 200
    r = paired(a, b, horizon=5, block=5, reps=2000, seed=0)
    assert r["diff"] == pytest.approx((a - b).mean()) and r["ci_lo"] > 0 and r["p_greater"] < 0.001
    assert paired(b, a, horizon=5, block=5, reps=500, seed=0)["p_greater"] > 0.999
    with pytest.raises(ValueError, match="cùng các phiên"):
        paired(a, b.iloc[1:], horizon=5, block=5, reps=100, seed=0)
    with pytest.raises(ValueError, match="NaN"):
        mean_ci(pd.Series([0.1, np.nan, 0.2]), block=2, reps=10, seed=0)


def test_luat_h10_va_dieu_kien_vung():
    from vnstock_ml.evaluation.ranking import _h10

    def tabs(sp_lo=0.5, pr_lo=0.35, fold_min=0.5, p_har=0.01):
        models = pd.DataFrame(
            [
                {"frame": "test", "model": "lgbm", "metric": "spearman", "mean": 0.54, "ci_lo": sp_lo, "ci_hi": 0.6},
                {"frame": "test", "model": "lgbm", "metric": "precision", "mean": 0.4, "ci_lo": pr_lo, "ci_hi": 0.45},
            ]
        ).assign(random=0.104)
        folds = pd.DataFrame({"frame": "test", "model": "lgbm", "fold": ["test0", "test1"]})
        folds = folds.assign(spearman=[fold_min, 0.6], precision=[0.4, 0.4])
        pairs = pd.DataFrame(
            [
                {"frame": "test", "a": "lgbm", "b": "har", "metric": m, "diff": 0.01, "p_greater": p_har}
                for m in ("spearman", "precision")
            ]
        )
        return {"models": models, "folds": folds, "pairs": pairs}

    def rule(**kw):
        h = _h10(tabs(**kw)).iloc[0]
        return bool(h["accepted"]), bool(h["solid"])

    assert rule() == (True, True)
    assert rule(p_har=0.2) == (True, False)  # không hơn HAR có ý nghĩa
    assert rule(sp_lo=0.29) == (True, False)  # cận dưới dưới ngưỡng
    assert rule(fold_min=0.25) == (True, False)  # một fold dưới ngưỡng
    t = tabs()
    t["models"].loc[1, "mean"] = 0.19
    assert (bool(_h10(t).iloc[0]["accepted"]), bool(_h10(t).iloc[0]["solid"])) == (False, False)
