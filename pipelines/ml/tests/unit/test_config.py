"""T030 — vnstock_ml.config: đọc mục ml: của configs/env, kiểm giá trị, seed tập trung."""

from __future__ import annotations

import copy

import pytest

from vnstock_common.settings import load_settings
from vnstock_ml.config import load_config, rng
from vnstock_ml.tracking import experiment_name, registered_model_name


@pytest.fixture(scope="module")
def settings() -> dict:
    return load_settings("dev", environ={})


def test_doc_dung_gia_tri_base(settings):
    cfg = load_config(settings)
    assert cfg.horizon_days == 5
    assert cfg.gap_days == 5  # khoảng trống walk-forward = horizon (ADR-0013 mục 4)
    assert (cfg.training.years, cfg.training.folds, cfg.training.fold_days) == (4, 6, 21)
    assert cfg.training.har_windows == (250, 500, 750, 1000)  # ADR-0013 mục 5, bổ sung 15/12/2026
    assert cfg.universe.min_value_vnd == 1_000_000_000
    assert cfg.label_floor == 0.001
    assert cfg.data.path.is_absolute()
    assert cfg.experiment == experiment_name(settings)
    assert cfg.registered_model == registered_model_name(settings)
    assert cfg.lgbm_tuning.n_configs == 30
    assert list(cfg.lgbm_tuning.space()) == ["num_leaves", "min_data_in_leaf", "learning_rate", "feature_fraction"]
    g = cfg.governance  # T071: ngưỡng cổng (ADR-0013 mục 5) và monitoring (mục 9)
    assert (g.min_skill_kpi, g.alpha, g.min_worst_fold_skill) == (0.10, 0.05, 0.0)
    assert (g.monitoring.psi_watch, g.monitoring.psi_alert) == (0.1, 0.25)
    assert cfg.strict_promote is False  # T072: registry dev trên laptop DS (log T072 mục 1.3)
    assert cfg.challenger_hold_days == 21  # T083: 14 ngày của ADR-0013 mục 11 + 7 ngày duyệt PR
    sp, lg = cfg.spark_gbt, cfg.lgbm  # T068: tham số Spark dịch từ LightGBM (log T068 mục 1.3)
    assert (sp.step_size, sp.subsampling_rate, float(sp.feature_subset)) == (
        lg.learning_rate,
        lg.bagging_fraction,
        lg.feature_fraction,
    )
    assert sp.min_instances_per_node == lg.min_data_in_leaf and sp.master == f"local[{lg.num_threads}]"
    assert (sp.max_depth, sp.max_iter, sp.validation_tol, sp.max_bins) == (6, 1000, 0.0, 255)
    pr = cfg.prediction  # T081: ngưỡng của batch prediction (log T081 mục 1.4, 1.8)
    assert (pr.lookback_days, pr.ref_sessions, pr.max_median_shift, pr.min_coverage) == (1100, 20, 2.0, 0.99)
    assert pr.out_dir.is_absolute() and pr.sinks == ("parquet",)  # dev: laptop không có lake/Mongo


@pytest.mark.parametrize("env", ["staging", "prod"])
def test_predict_ghi_lake_va_mongo(env):
    """T081: ngoài dev, predict ghi Delta + Mongo theo contract gold.price_predictions."""
    assert load_config(load_settings(env, environ={})).prediction.sinks == ("delta", "mongo")


@pytest.mark.parametrize("env", ["staging", "prod"])
def test_registry_dung_chung_doi_pr(env):
    """T072: staging/prod giữ ``strict_promote`` của base.yaml — promote phải có URL PR và run cổng sạch."""
    assert load_config(load_settings(env, environ={})).strict_promote is True


def test_bien_moi_truong_ghi_de(settings):
    s = load_settings("dev", environ={"VNSTOCK__ML__DATA__SOURCE": "dnse_crawl", "VNSTOCK__ML__SEED": "7"})
    cfg = load_config(s)
    assert cfg.data.source == "dnse_crawl"
    assert cfg.seed == 7


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("data", "source"), "csv"),
        (("training", "folds"), 0),
        (("training", "har_windows"), [20]),
        (("dq", "min_coverage"), 1.5),
        (("label", "floor"), 0),
        (("lgbm_tuning", "n_configs"), 31),  # trần 30 của kế hoạch T061
        (("lgbm_tuning", "num_leaves"), [7, 7]),
        (("lgbm_tuning", "learning_rate"), [0.05, 1.5]),
        (("governance", "owner"), " "),  # T071: card phải có chủ model
        (("governance", "min_skill_kpi"), 1.0),
        (("governance", "alpha"), 0),
        (("governance", "monitoring", "psi_alert"), 0.05),  # cảnh báo phải trên ngưỡng theo dõi
        (("governance", "monitoring", "live_window_sessions"), 0),
        (("registry", "strict_promote"), "yes"),  # T072: phải là true/false
        (("registry", "challenger_hold_days"), 7),  # T083: ADR-0013 đòi chấm bóng ≥ 2 tuần
        (("spark_gbt", "max_depth"), 31),  # T068: Spark giới hạn độ sâu 30
        (("spark_gbt", "validation_tol"), -0.1),
        (("spark_gbt", "feature_subset"), "nửa"),
        (("spark_gbt", "feature_subset"), "1.5"),
        (("spark_gbt", "master"), "yarn"),  # local mode (ADR-0013)
        (("prediction", "lookback_days"), 300),  # T081: dưới số phiên HAR 250 + H + 1 + 60 + 20 cần
        (("prediction", "max_median_shift"), 1.0),
        (("prediction", "min_coverage"), 0),
        (("prediction", "ref_sessions"), 0),
        (("prediction", "sinks"), ["kafka"]),
        (("prediction", "sinks"), ["parquet", "parquet"]),
        (("prediction", "sinks"), []),
    ],
)
def test_cau_hinh_sai_bi_chan(settings, path, value):
    s = copy.deepcopy(settings)
    node = s["ml"]
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    with pytest.raises(ValueError, match="Cấu hình ml không hợp lệ"):
        load_config(s)


def test_as_params_phang_va_la_chuoi(settings):
    p = load_config(settings).as_params()
    assert p["training.folds"] == "6"
    assert p["training.har_windows"] == "250,500,750,1000"
    assert p["lgbm_tuning.num_leaves"] == "7,15,31,63,127,255"
    assert all(isinstance(v, str) for v in p.values())


def test_seed_tai_lap(settings):
    cfg = load_config(settings)
    assert rng(cfg).random(3).tolist() == rng(cfg).random(3).tolist()
    assert rng(cfg, 1).random() != rng(cfg, 2).random()
