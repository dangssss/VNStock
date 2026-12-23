"""T064 — nhóm thanh khoản trong từng phiên, chế độ biến động ex-ante, skill theo nhóm, cửa sổ stress, luật H8."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.modeling.metrics import qlike
from vnstock_ml.modeling.stability import group_table, liquidity_tercile, plot_forest, stress_window, vol_regime

pytest.importorskip("arch")


def _cells(seed: int = 0, n_sess: int = 60, n_sym: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sig = np.exp(rng.normal(-4, 0.3, (n_sess, n_sym)))
    f = pd.DataFrame(
        {
            "symbol": np.tile([f"S{k:02d}" for k in range(n_sym)], n_sess),
            "sess": np.repeat(np.arange(n_sess), n_sym),
            "y": (sig * np.sqrt(rng.gamma(4, 0.25, sig.shape))).ravel(),
            "log_adv": rng.normal(1, 2, sig.size),
            "mkt_cc20": np.repeat(rng.uniform(0.005, 0.02, n_sess), n_sym),
        }
    )
    f["m"] = (sig * np.exp(rng.normal(0, 0.15, sig.shape))).ravel()
    f["ref"] = (sig * np.exp(rng.normal(0, 0.45, sig.shape))).ravel()
    f["ex"] = np.where(f["symbol"] < "S10", "HOSE", np.where(f["symbol"] < "S20", "HNX", "UPCoM"))
    return f


def test_tercile_thanh_khoan_cat_trong_tung_phien():
    f = _cells(n_sym=10)
    k = liquidity_tercile(f)
    sizes = k.groupby(f["sess"]).value_counts().unstack()
    assert (sizes[["thấp", "vừa", "cao"]].to_numpy() == [4, 3, 3]).all()  # hạng 0…9 → (r·3)//10 = 0×4, 1×3, 2×3
    for _, g in f.assign(k=k).groupby("sess"):  # nhóm cao luôn có ADV lớn hơn nhóm thấp trong cùng phiên
        assert g.loc[g.k == "cao", "log_adv"].min() > g.loc[g.k == "thấp", "log_adv"].max()
    shuffled = f.sample(frac=1, random_state=1)
    pd.testing.assert_series_equal(liquidity_tercile(shuffled).sort_index(), k.sort_index())  # không phụ thuộc thứ tự
    with pytest.raises(ValueError, match="log_adv"):
        liquidity_tercile(f.assign(log_adv=f["log_adv"].where(f.index != 5)))


def test_che_do_bien_dong_lay_mot_phan_ba_so_phien_cao_nhat():
    f = _cells()
    r = vol_regime(f)
    per = f.assign(r=r).groupby("sess").agg(r=("r", "nunique"), lab=("r", "first"), v=("mkt_cc20", "first"))
    assert (per["r"] == 1).all() and (per["lab"] == "cao").sum() == 20  # 60 phiên → 20 phiên cao
    assert per.loc[per.lab == "cao", "v"].min() > per.loc[per.lab == "thường", "v"].max()


def test_skill_theo_nhom_dung_skill_gop_va_kiem_nhom():
    f = _cells()
    t = group_table(f, "m", "ref", "ex", ["HOSE", "HNX", "UPCoM", "khác"], block=5, reps=300, seed=1)
    assert list(t["group"]) == ["HOSE", "HNX", "UPCoM", "all"]  # nhóm rỗng "khác" bị bỏ, thêm dòng all
    g = f[f["ex"] == "HNX"]
    want = 1 - qlike(g["y"], g["m"]).mean() / qlike(g["y"], g["ref"]).mean()
    row = t.set_index("group").loc["HNX"]
    assert row["skill"] == pytest.approx(want, rel=1e-12) and row["ci_lo"] < row["skill"] < row["ci_hi"]
    assert row["n_cells"] == len(g) and row["n_symbols"] == 10 and row["n_sessions"] == 60
    assert t.set_index("group").loc["all", "n_cells"] == len(f)
    with pytest.raises(ValueError, match="ngoài danh sách"):
        group_table(f, "m", "ref", "ex", ["HOSE", "HNX"], block=5, reps=50, seed=1)


def test_cua_so_stress_chon_khoi_cao_nhat_trong_mien_cho_phep():
    mkt = pd.Series(np.ones(300), index=pd.RangeIndex(100, 400))
    mkt.loc[150:179] = 5.0  # đỉnh nằm trước first_ok → không được chọn
    mkt.loc[300:329] = 3.0
    assert stress_window(mkt, 30, first_ok=200, last_ok=399) == (300, 329)
    assert stress_window(mkt, 30, first_ok=100, last_ok=399) == (150, 179)
    assert stress_window(mkt, 30, first_ok=200, last_ok=320)[1] <= 320
    flat = pd.Series(np.ones(50), index=pd.RangeIndex(0, 50))
    assert stress_window(flat, 10, 5, 49) == (5, 14)  # bằng nhau → khối sớm nhất
    with pytest.raises(ValueError, match="liên tục"):
        stress_window(mkt.drop(index=250), 30, 200, 399)
    with pytest.raises(ValueError, match="không có khối"):
        stress_window(mkt, 30, 390, 399)


def test_luat_h8_va_dieu_kien_vung():
    from vnstock_ml import train

    def tab(skills_kpi, skills_har):
        rows = []
        for ref, sk in (("naive_cal", skills_kpi), ("har", skills_har)):
            for by, groups in sk.items():
                for g, s in groups.items():
                    rows.append({"ref": ref, "by": by, "group": g, "skill": s, "ci_lo": s - 0.02, "ci_hi": s + 0.02})
        return pd.DataFrame(rows)

    good = {"fold": {"test0": 0.2, "test1": 0.3, "all": 0.25}, "exchange": {"HOSE": 0.2, "HNX": 0.1, "UPCoM": 0.05}}
    har_good = {"fold": {"test0": 0.02, "test1": 0.1, "all": 0.06}, "exchange": {"HOSE": 0.05, "HNX": 0.01}}
    stress_pos = pd.DataFrame(
        [{"ref": "har", "by": "fold", "group": "all", "skill": 0.03, "ci_lo": 0.0, "ci_hi": 0.06}]
    )
    stress_neg = stress_pos.assign(skill=-0.01)
    gate = {"gate_worst_fold_skill_vs_naive": 0.1}
    h, d = train._h8(tab(good, har_good), stress_pos, gate)
    assert h.loc[0, "accepted"] and h.loc[0, "solid"] and h.loc[0, "worst_skill_vs_kpi_fold_exchange"] == 0.05
    assert h.loc[0, "worst_group_vs_har"] == "exchange=HNX"
    assert not train._h8(tab(good, har_good), stress_neg, gate)[0].loc[0, "solid"]  # stress âm → không vững
    har_bad = {**har_good, "exchange": {"HOSE": 0.05, "HNX": -0.01}}
    h2 = train._h8(tab(good, har_bad), stress_pos, gate)[0]
    assert h2.loc[0, "accepted"] and not h2.loc[0, "solid"]
    kpi_bad = {**good, "exchange": {"HOSE": 0.2, "HNX": -0.001, "UPCoM": 0.05}}
    assert not train._h8(tab(kpi_bad, har_good), stress_pos, gate)[0].loc[0, "accepted"]
    row = d[(d.frame == "test") & (d.ref == "naive_cal") & (d.by == "exchange")].iloc[0]
    assert row["n_groups"] == 3 and row["n_positive"] == 3 and row["worst_group"] == "UPCoM"


def test_hinh_forest_ghi_file(tmp_path):
    rows = pd.DataFrame(
        [
            {"ref": r, "section": s, "label": lab, "kind": k, "skill": v, "ci_lo": v - 0.03, "ci_hi": v + 0.03}
            for r in ("naive_cal", "har")
            for s, lab, k, v in (
                ("all", "Cả", "test", 0.2),
                ("fold", "F1", "test", 0.1),
                ("stress", "S", "stress", 0.05),
            )
        ]
    )
    path = tmp_path / "f5.png"
    plot_forest(rows, path, titles={"naive_cal": "a", "har": "b"}, legend={"test": "t", "stress": "s"})
    assert path.stat().st_size > 10_000 and path.read_bytes()[:4] == b"\x89PNG"
    bad = rows.copy()
    bad.loc[bad.index[-1], "label"] = "khác"
    with pytest.raises(ValueError, match="cùng danh sách"):
        plot_forest(bad, tmp_path / "x.png", titles={"naive_cal": "a", "har": "b"}, legend={"test": "t", "stress": "s"})


def test_o_khong_ro_san_vao_nhom_chua_ro_khong_bi_bo():
    from vnstock_ml import train

    f = _cells(n_sess=30).rename(columns={"m": "lgbm"})
    f["ex_code"] = np.where(f["symbol"] < "S10", 0.0, np.where(f["symbol"] < "S20", 1.0, 2.0))
    f.loc[(f["symbol"] == "S25") & (f["sess"] < 5), "ex_code"] = np.nan
    f["fold"] = np.where(f["sess"] < 15, "test0", "test1")
    g = train._stability_groups(f)
    assert (g["exchange"] == "chưa rõ").sum() == 5 and g["exchange"].notna().all()
    assert set(g["exchange"].unique()) == {"HOSE", "HNX", "UPCoM", "chưa rõ"}
