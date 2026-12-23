"""T063 — C13 (DM khớp statsmodels), bootstrap khối cho skill, DM từng mã, Model Confidence Set."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vnstock_ml.modeling.inference import block_length, daily_sums, model_confidence_set, per_stock_dm, skill_ci
from vnstock_ml.modeling.metrics import diebold_mariano, qlike

sm = pytest.importorskip("statsmodels.api")
pytest.importorskip("arch")


def _hac_t(d: np.ndarray, maxlags: int, kernel: str) -> float:
    """t của hệ số chặn khi hồi quy d lên hằng số, sai số chuẩn HAC của statsmodels (không hiệu chỉnh bậc tự do)."""
    fit = sm.OLS(d, np.ones((len(d), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags, "kernel": kernel, "use_correction": False}
    )
    return float(fit.params[0] / fit.bse[0])


def _hln(n: int, h: int) -> float:
    return float(np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n))


@pytest.mark.parametrize("h", [1, 3, 5])
def test_C13_dm_khop_statsmodels_hac_kernel_deu(h):
    """C13: DM thô = t HAC kernel đều, trễ H − 1 (statsmodels); nhân hệ số HLN ra đúng thống kê của ta."""
    rng = np.random.default_rng(10 + h)
    e = rng.normal(size=400)
    d = 0.08 + np.convolve(e, np.ones(h) / h, mode="valid")[:380]  # MA(h − 1): tự tương quan tới trễ h − 1
    a, b = pd.Series(d + 1.0), pd.Series(np.ones_like(d))
    r = diebold_mariano(a, b, horizon=h)
    want = _hac_t(d, h - 1, "uniform") * _hln(len(d), h)
    assert r.stat == pytest.approx(want, rel=1e-10)
    assert r.p_value == pytest.approx(2 * stats.t.sf(abs(want), len(d) - 1), rel=1e-10)
    assert r.p_less == pytest.approx(stats.t.cdf(want, len(d) - 1), rel=1e-10)


def test_C13_nhanh_bartlett_khop_statsmodels():
    """Chuỗi dao động đổi dấu mỗi phiên: phương sai dài hạn trọng số đều ≤ 0 → dùng Bartlett, khớp statsmodels."""
    rng = np.random.default_rng(3)
    d = 0.05 + np.where(np.arange(300) % 2 == 0, 1.0, -1.0) + 0.1 * rng.normal(size=300)
    e = d - d.mean()
    lrv_uniform = (e @ e + 2 * (e[1:] @ e[:-1])) / len(e)
    assert lrv_uniform <= 0  # đúng là rơi vào nhánh dự phòng
    r = diebold_mariano(pd.Series(d), pd.Series(np.zeros_like(d)), horizon=2)
    want = _hac_t(d, 1, "bartlett") * _hln(len(d), 2)
    assert r.stat == pytest.approx(want, rel=1e-10)


def _cells(seed: int = 0, n_sess: int = 150, n_sym: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sig = np.exp(rng.normal(-4, 0.3, (n_sess, n_sym)))
    f = pd.DataFrame(
        {
            "symbol": np.tile([f"S{k:02d}" for k in range(n_sym)], n_sess),
            "sess": np.repeat(np.arange(n_sess), n_sym),
            "y": (sig * np.sqrt(rng.gamma(4, 0.25, sig.shape))).ravel(),
        }
    )
    f["tot"] = (sig * np.exp(rng.normal(0, 0.15, sig.shape))).ravel()
    f["kem"] = (sig * np.exp(rng.normal(0, 0.45, sig.shape))).ravel()
    f["kem2"] = f["kem"] * np.exp(rng.normal(0, 0.01, len(f)))
    return f


def test_skill_ci_dung_skill_gop_va_tai_lap():
    f = _cells()
    s = daily_sums(f, ["tot", "kem"])
    assert s["n"].sum() == len(f) and list(s.index) == sorted(s.index)
    r = skill_ci(s, "tot", "kem", block=5, reps=500, seed=1)
    want = 1 - qlike(f["y"], f["tot"]).mean() / qlike(f["y"], f["kem"]).mean()
    assert r["skill"] == pytest.approx(want, rel=1e-12)  # đúng skill gộp trên ô, không phải trung bình theo phiên
    assert r["ci_lo"] < r["skill"] < r["ci_hi"] and r["ci_lo"] > 0
    assert skill_ci(s, "tot", "kem", block=5, reps=500, seed=1) == r
    same = skill_ci(s.assign(kem=s["tot"]), "tot", "kem", block=5, reps=200, seed=1)
    assert same["skill"] == same["ci_lo"] == same["ci_hi"] == 0.0


def test_dm_tung_ma_va_loc_so_phien():
    f = _cells()
    f = f[~((f["symbol"] == "S00") & (f["sess"] >= 40))]  # S00 chỉ còn 40 phiên → bị loại khi min_obs = 63
    t, summ = per_stock_dm(f, "tot", "kem", horizon=5, min_obs=63)
    assert summ["n_stocks"] == 29 and summ["n_stocks_all"] == 30 and "S00" not in set(t["symbol"])
    assert summ["share_win_sig"] > 0.9 and summ["share_loss_sig"] == 0.0
    np.testing.assert_allclose(t["p_less"] + t["p_greater"], 1.0)
    g = f[f["symbol"] == "S05"].sort_values("sess")
    ref = diebold_mariano(pd.Series(qlike(g["y"], g["tot"])), pd.Series(qlike(g["y"], g["kem"])), horizon=5)
    assert t.set_index("symbol").loc["S05", "dm_stat"] == pytest.approx(ref.stat, rel=1e-12)


def test_mcs_loai_mo_hinh_kem_giu_hai_mo_hinh_nhu_nhau():
    f = _cells()
    s = daily_sums(f, ["tot", "kem", "kem2"])
    m = model_confidence_set(s, ["tot", "kem", "kem2"], size=0.1, block=5, reps=500, seed=2)
    assert m.set_index("model")["in_mcs"].to_dict() == {"tot": True, "kem": False, "kem2": False}
    assert m.set_index("model").loc["tot", "mcs_pvalue"] == 1.0
    m2 = model_confidence_set(s, ["kem", "kem2"], size=0.1, block=5, reps=500, seed=2)
    assert m2["in_mcs"].all()  # hai dự báo gần như trùng nhau: không loại được cái nào


def test_do_dai_khoi():
    rng = np.random.default_rng(0)
    assert block_length(rng.normal(size=300), minimum=5) == 5  # chuỗi độc lập → khối tối ưu ngắn, lấy mức sàn
    ar = np.zeros(2000)
    for t in range(1, 2000):
        ar[t] = 0.9 * ar[t - 1] + rng.normal()
    assert block_length(ar, minimum=5) > 5


def _write_preds(d, n_sym: int = 40, n_sess: int = 150, seed: int = 5, lgbm_meta: dict | None = None):
    """File giả theo đúng định dạng của ``train baselines`` / ``train lgbm``: fold val0 rồi test0, 75 phiên mỗi fold."""
    import json

    rng = np.random.default_rng(seed)
    sig = np.exp(rng.normal(-4, 0.3, (n_sess, n_sym)))
    noise = {"naive": 0.7, "naive_cal": 0.6, "ewma": 0.5, "ewma_cal": 0.45, "har": 0.3, "har_lvl": 0.32, "lgbm": 0.15}
    f = pd.DataFrame(
        {
            "symbol": np.tile([f"S{k:02d}" for k in range(n_sym)], n_sess),
            "sess": np.repeat(np.arange(n_sess), n_sym),
            "y": (sig * np.sqrt(rng.gamma(4, 0.25, sig.shape))).ravel(),
        }
    )
    f["trade_date"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(f["sess"], unit="D")
    f["fold"] = np.where(f["sess"] < n_sess // 2, "val0", "test0")
    for m, s in noise.items():
        f[m] = (sig * np.exp(rng.normal(0, s, sig.shape))).ravel()
    base_dir, lgbm_dir = d / "base", d / "lgbm"
    base_dir.mkdir()
    lgbm_dir.mkdir()
    meta = {"data_version": "sha256:" + "a" * 64, "feature_set_version": "v1-01f8bd04", "har_spec": "harlog_x"}
    f.drop(columns=["lgbm"]).assign(garch=np.nan, gjr=np.nan).to_parquet(base_dir / "predictions.parquet")
    (base_dir / "predictions.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    f[["symbol", "sess", "trade_date", "fold", "y", "lgbm"]].to_parquet(lgbm_dir / "predictions_lgbm.parquet")
    lm = {**meta, "features": ["cc5"], "lgbm": {"num_leaves": "127"}, **(lgbm_meta or {})}
    (lgbm_dir / "predictions_lgbm.meta.json").write_text(json.dumps(lm), encoding="utf-8")
    return base_dir, lgbm_dir


@pytest.fixture
def cfg():
    from vnstock_common.settings import load_settings
    from vnstock_ml.config import load_config

    return load_config(load_settings("dev", environ={}))


def test_stage_inference_dau_cuoi(tmp_path, monkeypatch, cfg):
    from vnstock_ml.evaluation import inference

    monkeypatch.setattr(inference, "REPS", 300)
    base_dir, lgbm_dir = _write_preds(tmp_path)
    res = inference.run_inference(cfg, tmp_path / "out", base_dir, lgbm_dir, log_mlflow=False)
    for role in ("val", "test"):
        r = res[role]
        assert r["n_cells"] == 40 * 75 and r["n_sessions"] == 75 and r["block"] >= cfg.horizon_days
        assert (tmp_path / "out" / f"inference_{role}_mcs.csv").exists()
        h = r["hypotheses"].set_index("hypothesis")
        assert h.loc["H7", "accepted"] and h.loc["H7", "solid"] and h.loc["H7", "mcs90"] == "lgbm"
        assert h.loc["H6", "accepted"]
        ss = r["stocks_summary"].set_index(["model", "ref"])
        assert ss.loc[("lgbm", "har"), "n_stocks"] == 40
    # skill trong bảng DM = skill gộp trên ô
    t = res["test"]["dm"].set_index(["model", "ref"])
    s = pd.read_parquet(lgbm_dir / "predictions_lgbm.parquet").merge(
        pd.read_parquet(base_dir / "predictions.parquet")[["symbol", "sess", "har"]], on=["symbol", "sess"]
    )
    s = s[s["fold"] == "test0"]
    want = 1 - qlike(s["y"], s["lgbm"]).mean() / qlike(s["y"], s["har"]).mean()
    assert t.loc[("lgbm", "har"), "skill"] == pytest.approx(want, rel=1e-12)


def test_stage_inference_chan_meta_lech(tmp_path, cfg):
    from vnstock_ml.evaluation import inference

    base_dir, lgbm_dir = _write_preds(tmp_path, lgbm_meta={"data_version": "sha256:" + "b" * 64})
    with pytest.raises(ValueError, match="data_version"):
        inference.run_inference(cfg, tmp_path / "out", base_dir, lgbm_dir, log_mlflow=False)
    (lgbm_dir / "predictions_lgbm.meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="train lgbm"):
        inference.run_inference(cfg, tmp_path / "out", base_dir, lgbm_dir, log_mlflow=False)
