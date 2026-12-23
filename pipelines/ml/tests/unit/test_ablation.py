"""T062 — ablation: định nghĩa 21 bộ, Holm, gộp thay đổi, luật nhận, chạy từng vai, chặn chấm khi chưa chốt trên val."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from vnstock_ml.config import LgbmConfig
from vnstock_ml.features.candidates import EVENTS, MARKET
from vnstock_ml.features.v1 import FEATURES_V1, feature_set_version
from vnstock_ml.modeling.ablation import (
    GROUPS_V1,
    REF,
    FeatureSet,
    ablation_sets,
    combine,
    decide,
    holm,
    run_sets,
)
from vnstock_ml.modeling.lgbm import lgbm_forecast

H, FLOOR = 5, 1e-3
LC = LgbmConfig(
    learning_rate=0.1,
    num_leaves=7,
    min_data_in_leaf=40,
    feature_fraction=1.0,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=0.0,
    max_rounds=200,
    early_stopping_rounds=20,
    es_sessions=42,
    refit_full=True,
    num_threads=2,
)


def test_21_bo_16_thay_doi_khong_trung():
    sets, path = ablation_sets()
    by = {s.name: s for s in sets}
    assert len(sets) == 21 and sum(s.kind == "change" for s in sets) == 16
    assert by[REF].features == FEATURES_V1 and by[REF].version == feature_set_version()  # v1 = mô hình chính
    assert path == ["f0_har", "f1_bien_dong", "f2_thanh_khoan", "v1-tran_san", REF, "v1+thi_truong", "f6_su_kien"]
    assert by["f0_har"].features == GROUPS_V1["har"]
    assert by["v1+thi_truong"].features == FEATURES_V1 + MARKET
    assert by["f6_su_kien"].features == FEATURES_V1 + MARKET + EVENTS
    assert set(by["v1-chieu_gia"].features) == set(FEATURES_V1) - set(GROUPS_V1["chieu_gia"])
    assert by["v1-ret20_dist_ma20"].features == tuple(f for f in FEATURES_V1 if f not in ("ret20", "dist_ma20"))
    # mỗi bước của chuỗi thêm dần chứa bước trước
    for a, b in zip(path, path[1:], strict=False):
        assert set(by[a].features) < set(by[b].features)
    # bộ có feature ứng viên thì phiên bản tính cả tham số ứng viên → khác mọi bộ khác
    assert len({s.version for s in sets}) == 21


def test_holm_khop_statsmodels():
    multipletests = pytest.importorskip("statsmodels.stats.multitest").multipletests
    p = pd.Series([0.01, 0.04, 0.03, 0.005, 0.5, 0.2], index=list("abcdef"))
    got = holm(p)
    want = multipletests(p.to_numpy(), method="holm")[1]
    np.testing.assert_allclose(got.to_numpy(), want, rtol=0, atol=1e-15)
    np.testing.assert_allclose(got[["d", "a", "c", "b"]].to_numpy(), [0.03, 0.05, 0.12, 0.12])


def test_gop_thay_doi():
    sets, _ = ablation_sets()
    c = combine(sets, ["v1+ovn", "v1-pk5", "v1+thi_truong", "v1-ret20_dist_ma20"])
    want = tuple(f for f in FEATURES_V1 if f not in ("pk5", "ret20", "dist_ma20")) + ("ovn", *MARKET)
    assert c.features == want and c.kind == "combined"


def _scored(n_sess: int = 120, n_sym: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sig = np.exp(rng.normal(-4, 0.3, (n_sess, n_sym)))
    y = sig * np.sqrt(rng.gamma(4, 0.25, sig.shape))
    noisy = sig * np.exp(rng.normal(0, 0.35, sig.shape))
    f = pd.DataFrame({"sess": np.repeat(np.arange(n_sess), n_sym), "y": y.ravel(), REF: noisy.ravel()})
    f["tot"] = (sig * np.exp(rng.normal(0, 0.15, sig.shape))).ravel()  # sát σ hơn hẳn → thắng rõ
    f["nhieu"] = f[REF] * np.exp(rng.normal(0, 0.01, len(f)))  # gần như v1 → không đủ bằng chứng
    f["kem"] = f[REF] * 1.3  # lệch hẳn
    return f


def test_luat_nhan_chi_thay_doi_thang_ro():
    t = decide(_scored(), ["tot", "nhieu", "kem"], H).set_index("feature_set")
    assert t.loc["tot", "accepted"] and not t.loc["nhieu", "accepted"] and not t.loc["kem", "accepted"]
    assert (t["p_holm"] >= t["p_less"]).all()
    assert t.loc["tot", "skill"] > 0 > t.loc["kem", "skill"]


@pytest.fixture(scope="module")
def panel(vol) -> tuple[pd.DataFrame, list]:
    return vol.make(10, 480, H, FLOOR, folds=2, val_folds=1)


def test_run_sets_trung_lgbm_forecast_va_chay_tung_vai(panel):
    f, wf = panel
    val = [fo for fo in wf if fo.role == "val"]
    sets = [FeatureSet("a", ("cc5", "cc20", "cc60", "ex_code"), "ref"), FeatureSet("b", ("cc5", "cc60"), "change")]
    r = run_sets(f, val, sets, LC, 1, H, FLOOR)
    want = lgbm_forecast(f, val, ("cc5", "cc60"), LC, 1, H, FLOOR).pred
    np.testing.assert_array_equal(r.preds["b"].to_numpy(), want[r.preds.index.to_numpy()])
    sess = f.loc[r.preds.index, "sess"]
    assert sess.min() == val[0].test_start and sess.max() == val[-1].test_end  # chỉ cửa sổ chấm của fold val
    assert set(r.folds["feature_set"]) == {"a", "b"} and len(r.folds) == 2 * len(val)
    with pytest.raises(ValueError, match="từng vai"):
        run_sets(f, wf, sets, LC, 1, H, FLOOR)
    with pytest.raises(KeyError, match="mkt_cc5"):
        run_sets(f, val, [FeatureSet("c", ("cc5", "mkt_cc5"), "change")], LC, 1, H, FLOOR)


def test_cham_test_can_quyet_dinh_tren_val(tmp_path, monkeypatch):
    """``--role test`` dừng khi chưa có decision.json hoặc khi decision.json lệch cấu hình hiện tại."""
    from types import SimpleNamespace

    from vnstock_common.settings import load_settings
    from vnstock_ml.config import load_config
    from vnstock_ml.experiments import ablation

    cfg = load_config(load_settings("dev", environ={}))
    fake = SimpleNamespace(data_version="sha256:" + "0" * 64, folds=[], frame=pd.DataFrame())
    monkeypatch.setattr(ablation, "build_panel", lambda *a, **k: fake)
    monkeypatch.setattr(ablation, "load_baseline_predictions", lambda *a, **k: (pd.DataFrame(), {"har_spec": "har"}))
    with pytest.raises(FileNotFoundError, match="role val"):
        ablation.run_lgbm_ablation(cfg, tmp_path, tmp_path, role="test", log_mlflow=False)
    sets, _ = ablation_sets()
    dec = {
        "data_version": fake.data_version,
        "lgbm": {"num_leaves": "1"},  # khác cấu hình hiện tại
        "sets": {s.name: list(s.features) for s in sets},
        "har_spec": "har",
        "combined": None,
    }
    (tmp_path / "decision.json").write_text(json.dumps(dec), encoding="utf-8")
    with pytest.raises(ValueError, match="lgbm"):
        ablation.run_lgbm_ablation(cfg, tmp_path, tmp_path, role="test", log_mlflow=False)
    with pytest.raises(ValueError, match="role"):
        ablation.run_lgbm_ablation(cfg, tmp_path, tmp_path, role="all", log_mlflow=False)
