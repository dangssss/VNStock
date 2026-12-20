"""T061 — tinh chỉnh LightGBM: rút cấu hình tái lập, không đọc fold chấm, cấu hình 0 trùng T060, luật chọn đã khai."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from vnstock_ml.config import TUNED_PARAMS, LgbmConfig
from vnstock_ml.modeling.lgbm import lgbm_forecast
from vnstock_ml.modeling.tuning import config_name, lhs_configs, select_config, tune_lgbm

H, FLOOR = 5, 1e-3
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
SPACE = {
    "num_leaves": (3, 7, 15, 31),
    "min_data_in_leaf": (20, 40, 80),
    "learning_rate": (0.05, 0.1, 0.2),
    "feature_fraction": (0.5, 1.0),
}
INC = {k: getattr(LC, k) for k in TUNED_PARAMS}


@pytest.fixture(scope="module")
def panel(vol) -> tuple[pd.DataFrame, list]:
    return vol.make(12, 520, H, FLOOR, folds=2, val_folds=2)


def test_lhs_tai_lap_dung_luoi_va_phu_deu():
    a = lhs_configs(SPACE, 13, 5, INC)
    assert a == lhs_configs(SPACE, 13, 5, INC)
    assert a != lhs_configs(SPACE, 13, 6, INC)
    assert len(a) == 13 and a[0] == INC
    keys = [tuple(c[k] for k in SPACE) for c in a]
    assert len(set(keys)) == len(keys)
    for k, levels in SPACE.items():
        drawn = [c[k] for c in a[1:]]
        assert set(drawn) <= set(levels)
        counts = pd.Series(drawn).value_counts().reindex(levels, fill_value=0)
        assert counts.min() >= 1  # 12 cấu hình rút, mỗi tham số ≤ 4 mức: mức nào cũng có mặt
        assert counts.max() - counts.min() <= 1  # Latin hypercube: các mức xuất hiện gần đều


def test_lhs_bao_loi():
    with pytest.raises(ValueError, match="incumbent"):
        lhs_configs(SPACE, 5, 1, {"num_leaves": 7})
    tiny = {"num_leaves": (3, 7), "min_data_in_leaf": (20,), "learning_rate": (0.1,), "feature_fraction": (1.0,)}
    with pytest.raises(ValueError, match="lưới nhỏ hơn"):
        lhs_configs(tiny, 4, 1, INC)


def test_khong_doc_fold_cham(panel):
    """Đổi nhãn và feature sau phiên chấm cuối của fold validation cuối → kết quả tinh chỉnh không đổi."""
    f, folds = panel
    configs = lhs_configs(SPACE, 3, 1, INC)
    a = tune_lgbm(f, folds, FEATS, LC, configs, 11, H, FLOOR)
    last_val = max(fo.test_end for fo in folds if fo.role == "val")
    assert last_val < max(fo.test_end for fo in folds)  # panel có fold chấm sau fold validation
    g = f.copy()
    late = g["sess"] > last_val
    g.loc[late, "y"] = g.loc[late, "y"] * 3.0
    g.loc[late, "cc5"] = g.loc[late, "cc5"] * 2.0
    b = tune_lgbm(g, folds, FEATS, LC, configs, 11, H, FLOOR)
    pd.testing.assert_frame_equal(a.preds, b.preds, check_exact=True)
    assert a.folds["best_iter"].tolist() == b.folds["best_iter"].tolist()
    assert a.folds["fold"].str.startswith("val").all()
    assert f.loc[a.preds.index, "fold"].str.startswith("val").all()
    assert list(a.preds.columns) == [config_name(i) for i in range(3)]


def test_cau_hinh_0_trung_lgbm(panel):
    """Cấu hình 0 = ml.lgbm đang dùng: dự báo trùng tuyệt đối với đường T060 trên cùng fold validation."""
    f, folds = panel
    val = [fo for fo in folds if fo.role == "val"]
    t = tune_lgbm(f, folds, FEATS, LC, [INC], 11, H, FLOOR)
    ref = lgbm_forecast(f, val, FEATS, LC, 11, H, FLOOR).pred
    idx = f.index.get_indexer(t.preds.index)
    np.testing.assert_array_equal(t.preds["cfg00"].to_numpy(), ref[idx])
    other = tune_lgbm(f, folds, FEATS, LC, [{**INC, "num_leaves": 31}], 11, H, FLOOR)
    assert not np.array_equal(other.preds["cfg00"].to_numpy(), t.preds["cfg00"].to_numpy())
    assert replace(LC, **INC) == LC


def test_cau_hinh_co_khoa_la_bi_chan(panel):
    f, folds = panel
    with pytest.raises(ValueError, match="ngoài TUNED_PARAMS"):
        tune_lgbm(f, folds, FEATS, LC, [{**INC, "lambda_l2": 5.0}], 11, H, FLOOR)


def test_luat_chon():
    tab = pd.DataFrame({"model": ["har", "cfg00", "cfg01", "cfg02"], "qlike": [0.50, 0.60, 0.59, 0.59]})
    names = ["cfg00", "cfg01", "cfg02"]
    assert select_config(tab, names) == "cfg01"  # nhỏ nhất trong các cấu hình; HAR không thuộc danh sách
    tab["qlike"] = 0.6
    assert select_config(tab, names) == "cfg00"  # bằng nhau: giữ cấu hình đang dùng
    with pytest.raises(ValueError):
        select_config(tab, ["cfg99"])
