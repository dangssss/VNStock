"""T060 — LightGBM walk-forward: khoảng trống early stopping, point-in-time, tái lập (C08), metric dừng sớm = QLIKE."""

from __future__ import annotations

import json
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from vnstock_ml.config import LgbmConfig
from vnstock_ml.modeling.lgbm import inner_split, lgbm_forecast
from vnstock_ml.modeling.lgbm_model import LgbmModel
from vnstock_ml.modeling.metrics import qlike

H, FLOOR, N_SYM, N_SESS = 5, 1e-3, 12, 520
FEATS = ("cc5", "cc20", "cc60", "ex_code")
LC = LgbmConfig(
    learning_rate=0.1,
    num_leaves=7,
    min_data_in_leaf=40,
    feature_fraction=1.0,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=0.0,
    max_rounds=300,
    early_stopping_rounds=20,
    es_sessions=42,
    refit_full=True,
    num_threads=2,
)


@pytest.fixture(scope="module")
def panel(vol) -> tuple[pd.DataFrame, list]:
    return vol.make(N_SYM, N_SESS, H, FLOOR)


def _run(f, folds, lc=LC, **kw):
    return lgbm_forecast(f, folds, FEATS, lc, 11, H, FLOOR, **kw)


def test_khoang_trong_early_stopping(panel):
    _, folds = panel
    for fo in folds:
        fit_end, es_start = inner_split(fo, LC.es_sessions, H)
        assert fit_end + H < es_start  # nhãn phần fit không đọc lợi suất trong đoạn dừng sớm
        assert fo.train_end - es_start + 1 == LC.es_sessions
        assert fo.train_end + H < fo.test_start  # gap của walk-forward giữ nguyên
    with pytest.raises(ValueError, match="quá ngắn"):
        inner_split(folds[0], 400, H)


def test_C08_cung_seed_cung_so(panel):
    f, folds = panel
    a, b = _run(f, folds), _run(f, folds)
    assert np.array_equal(a.pred, b.pred, equal_nan=True)
    assert [x.best_iter for x in a.folds] == [x.best_iter for x in b.folds]
    c = lgbm_forecast(f, folds, FEATS, LC, 12, H, FLOOR)  # seed khác → bagging khác → số khác
    assert not np.array_equal(a.pred, c.pred, equal_nan=True)


def test_point_in_time_doi_nhan_sau_cua_so_train(panel):
    f, folds = panel
    base = _run(f, folds)
    for fo in folds:
        g = f.copy()
        late = g["sess"] > fo.train_end  # nhãn của các phiên này đọc lợi suất từ phiên chấm đầu trở đi
        g.loc[late, "y"] = g.loc[late, "y"] * 3.0
        got = _run(g, [fo])
        m = (f["sess"] >= fo.test_start) & (f["sess"] <= fo.test_end)
        assert np.array_equal(got.pred[m.to_numpy()], base.pred[m.to_numpy()])


def test_metric_dung_som_la_qlike_va_refit(panel):
    f, folds = panel
    lc = replace(LC, refit_full=False)
    r = _run(f, folds, lc, keep_boosters=tuple(fo.name for fo in folds))
    for fo, info in zip(folds, r.folds, strict=True):
        assert info.n_train == info.n_fit
        es = f[(f.sess >= info.es_start) & (f.sess <= fo.train_end) & f.in_universe & f.y.notna()]
        var = r.boosters[fo.name].predict(es[list(FEATS)], num_iteration=info.best_iter)
        # gamma_deviance của LightGBM = 2·Σ QLIKE với nhãn y² lưu float32 và dự báo + 1e-9: trùng tới sai số máy
        y32 = np.sqrt(np.square(es.y.to_numpy()).astype("float32").astype("float64"))
        assert info.es_qlike == pytest.approx(qlike(y32, np.sqrt(var + 1e-9)).mean(), rel=1e-12)
        # so với QLIKE thường (float64, không epsilon) chỉ lệch ~1e-6: không đổi lựa chọn số cây
        assert info.es_qlike == pytest.approx(qlike(es.y, np.sqrt(var)).mean(), rel=1e-5)
    full = _run(f, folds)
    assert all(x.n_train > x.n_fit for x in full.folds)  # refit dùng thêm đoạn dừng sớm + gap


def test_pyfunc_cham_lai_dung_so(panel):
    f, folds = panel
    last = folds[-1]
    r = _run(f, folds, keep_boosters=(last.name,))
    model = pickle.loads(pickle.dumps(LgbmModel(r.boosters[last.name], FEATS, FLOOR, last.name, "2026-12-03")))
    m = ((f["sess"] >= last.test_start) & (f["sess"] <= last.test_end)).to_numpy()
    np.testing.assert_allclose(model.predict(None, f.loc[m, list(FEATS)]), r.pred[m], rtol=0, atol=1e-15)


def test_stage_lgbm_chan_du_bao_moc_lech_du_lieu(tmp_path):
    from vnstock_ml.features import feature_set_version
    from vnstock_ml.training.predictions import load_baseline_predictions

    pd.DataFrame({"symbol": ["A"], "sess": [1]}).to_parquet(tmp_path / "predictions.parquet")
    meta = {"data_version": "sha256:" + "a" * 64, "feature_set_version": feature_set_version(), "har_spec": "x"}
    (tmp_path / "predictions.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _, got = load_baseline_predictions(tmp_path, "sha256:" + "a" * 64)
    assert got["har_spec"] == "x"
    with pytest.raises(ValueError, match="data_version"):
        load_baseline_predictions(tmp_path, "sha256:" + "b" * 64)
    with pytest.raises(FileNotFoundError):
        load_baseline_predictions(tmp_path / "khong-co", "sha256:" + "a" * 64)


def test_sanity_lgbm_khong_doi_panel_va_dung_cau_truc(panel):
    from vnstock_ml.modeling.sanity import run_lgbm_sanity

    f, folds = panel
    val = [fo for fo in folds if fo.role == "val"]
    y_before = f["y"].to_numpy().copy()
    pred = _run(f, folds).pred
    t = run_lgbm_sanity(f, val, FEATS, LC, 11, H, FLOOR, pred)
    np.testing.assert_array_equal(f["y"].to_numpy(), y_before)  # phép xáo nhãn làm trên bản chép
    assert len(t) == 5 and t["n_obs"].iloc[2] + t["n_obs"].iloc[3] == t["n_obs"].iloc[1]
    # nhãn xáo: không được còn skill dương so với hằng số của cùng cửa sổ (đó là dấu hiệu rò rỉ)
    assert t.loc[0, "skill_qlike"] < 0.01
    assert t.loc[4, "skill_qlike"] > 0.05  # còn mô hình thật thì học được tín hiệu mô phỏng
