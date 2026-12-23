"""T065 — hồi quy Mincer–Zarnowitz trên phương sai, sai số Driscoll–Kraay, bảng decile, luật H9."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.modeling.calibration import decile_table, mz, plot_reliability, session_codes

pytest.importorskip("statsmodels")


def _cells(seed: int = 0, n_sess: int = 150, n_sym: int = 80) -> pd.DataFrame:
    """σ thật thay đổi theo mã và theo phiên (có cú sốc chung của phiên); y² = σ²·χ²₅/5 nên E[y² | σ] = σ²."""
    rng = np.random.default_rng(seed)
    common = np.repeat(rng.normal(0, 0.3, n_sess), n_sym)
    sig = np.exp(-4 + rng.normal(0, 0.4, n_sess * n_sym) + common)
    return pd.DataFrame(
        {
            "symbol": np.tile([f"S{k:02d}" for k in range(n_sym)], n_sess),
            "sess": np.repeat(np.arange(100, 100 + n_sess), n_sym),
            "sig": sig,
            "y": sig * np.sqrt(rng.chisquare(5, sig.size) / 5),
        }
    )


def test_du_bao_dung_thi_a_gan_0_b_gan_1():
    f = _cells()
    for gls in (False, True):
        r = mz(f, "sig", gls=gls)
        assert r["b_ci_lo"] < 1 < r["b_ci_hi"] and abs(r["b"] - 1) < 0.1
        assert r["a_ci_lo"] < 0 < r["a_ci_hi"]
        assert r["n_sessions"] == 150 and r["n_cells"] == 150 * 80
    assert abs(mz(f, "sig")["ratio"] - 1) < 0.05


def test_he_so_dung_nghia_phong_dai_va_bi_nen():
    f = _cells()
    s2 = (100 * f["sig"]) ** 2
    f["double"] = f["sig"] * np.sqrt(2)  # phương sai dự báo gấp đôi → E[y² | h²] = h²/2 → b = 0,5
    f["shrunk"] = np.sqrt((s2.mean() + 0.5 * (s2 - s2.mean())) / 1e4)  # bị nén một nửa về trung bình → b = 2
    for gls in (False, True):
        assert abs(mz(f, "double", gls=gls)["b"] - 0.5) < 0.05
        assert abs(mz(f, "shrunk", gls=gls)["b"] - 2.0) < 0.2
    # điểm ước lượng của MZ-OLS đúng là OLS thường trên %²
    b, a = np.polyfit((100 * f["shrunk"]) ** 2, (100 * f["y"]) ** 2, 1)
    r = mz(f, "shrunk")
    assert r["a"] == pytest.approx(a, rel=1e-9) and r["b"] == pytest.approx(b, rel=1e-9)


def test_driscoll_kraay_khop_cong_thuc_tay_va_khong_phu_thuoc_thu_tu_dong():
    f = _cells(seed=3, n_sess=40, n_sym=25)
    f["h"] = f["sig"] * np.exp(np.random.default_rng(4).normal(0, 0.2, len(f)))
    lags = 4
    yv, hv = (100 * f["y"].to_numpy()) ** 2, (100 * f["h"].to_numpy()) ** 2
    x = np.column_stack([np.ones_like(hv), hv])
    beta = np.linalg.lstsq(x, yv, rcond=None)[0]
    xu = x * (yv - x @ beta)[:, None]
    t = f["sess"].to_numpy() - 100
    st = np.vstack([np.bincount(t, weights=xu[:, j]) for j in range(2)]).T
    s = st.T @ st
    for k in range(1, lags + 1):
        g = st[k:].T @ st[:-k]
        s += (1 - k / (lags + 1)) * (g + g.T)
    hinv = np.linalg.inv(x.T @ x)
    n, n_sess = len(yv), 40
    v = hinv @ s @ hinv * n_sess / (n_sess - 1) * (n - 1) / (n - 2)
    r = mz(f, "h", maxlags=lags)
    assert r["se_a"] == pytest.approx(np.sqrt(v[0, 0]), rel=1e-9)
    assert r["se_b"] == pytest.approx(np.sqrt(v[1, 1]), rel=1e-9)
    d = beta - [0, 1]
    assert r["wald_f"] == pytest.approx(d @ np.linalg.solve(v, d) / 2, rel=1e-9)
    r2 = mz(f.sample(frac=1, random_state=7), "h", maxlags=lags)
    assert r2["se_b"] == pytest.approx(r["se_b"], rel=1e-9) and r2["b"] == pytest.approx(r["b"], rel=1e-12)


def test_dung_khi_phien_khong_lien_tuc_hoac_du_bao_khong_duong():
    f = _cells(n_sess=10, n_sym=5)
    with pytest.raises(ValueError, match="liên tục"):
        mz(f[f["sess"] != 104], "sig")
    assert (session_codes(f["sess"]) == f["sess"] - 100).all()
    g = f.copy()
    g.loc[g.index[0], "sig"] = 0.0
    with pytest.raises(ValueError, match="không dương"):
        mz(g, "sig")


def test_bang_decile_deu_tang_dan_va_on_dinh():
    f = _cells()
    d = decile_table(f, "sig")
    assert list(d["bin"]) == list(range(10)) and (d["n_cells"] == len(f) // 10).all()
    assert d["mean_h2"].is_monotonic_increasing
    assert ((d["ratio"] - 1).abs() < 0.1).all()  # dự báo đúng: mỗi decile mean(y²) ≈ mean(σ̂²)
    pd.testing.assert_frame_equal(d, decile_table(f.sample(frac=1, random_state=2), "sig"))


def test_luat_h9_va_dieu_kien_vung():
    from vnstock_ml.train import _h9

    def tab(b, lo, hi, b_gls):
        base = {"frame": "test", "model": "lgbm", "a": 0.0, "a_rel": 0.0, "wald_p": 0.5, "r2": 0.1, "ratio": 1.0}
        return pd.DataFrame(
            [
                base | {"method": "ols", "b": b, "b_ci_lo": lo, "b_ci_hi": hi},
                base | {"method": "gls", "b": b_gls, "b_ci_lo": b_gls - 0.1, "b_ci_hi": b_gls + 0.1},
                base | {"model": "har", "method": "ols", "b": 5.0, "b_ci_lo": 4.0, "b_ci_hi": 6.0},
            ]
        )

    def rule(*a):
        h = _h9(tab(*a)).iloc[0]
        return bool(h["accepted"]), bool(h["solid"])

    assert rule(0.95, 0.85, 1.05, 1.0) == (True, True)
    assert rule(0.95, 0.75, 1.15, 1.0) == (True, False)  # khoảng tin cậy ra ngoài dải
    assert rule(0.95, 0.85, 1.05, 1.3) == (True, False)  # GLS ngoài dải
    assert rule(0.78, 0.70, 0.86, 1.0) == (False, False)
    assert rule(1.2, 1.1, 1.2, 1.0) == (True, True)  # biên đóng


def test_hinh_hieu_chuan_ghi_file(tmp_path):
    f = _cells(n_sess=30, n_sym=20)
    f["h"] = f["sig"] * 1.2
    d = pd.concat(
        [decile_table(f, m).assign(frame=k) for k in ("test", "stress") for m in ("sig", "h")], ignore_index=True
    )
    path = tmp_path / "hieu-chuan.png"
    plot_reliability(d, path, panels={"test": "Phần chấm", "stress": "Stress"}, labels={"sig": "đúng", "h": "cao"})
    assert path.stat().st_size > 10_000
