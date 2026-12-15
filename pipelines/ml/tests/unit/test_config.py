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
    assert all(isinstance(v, str) for v in p.values())


def test_seed_tai_lap(settings):
    cfg = load_config(settings)
    assert rng(cfg).random(3).tolist() == rng(cfg).random(3).tolist()
    assert rng(cfg, 1).random() != rng(cfg, 2).random()
