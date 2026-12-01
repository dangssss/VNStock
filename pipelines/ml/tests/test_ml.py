"""Feature không nhìn tương lai, walk-forward có khoảng trống, train → registry → @champion → predict đúng contract."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from vnstock_common.contracts import load_registry, record_errors
from vnstock_ml import features
from vnstock_ml.predict import DATASET, to_records
from vnstock_ml.train import evaluate, is_better, walk_forward_folds

H = 5


def synthetic_bars(n_days: int = 420, symbols: int = 4, seed: int = 0) -> pd.DataFrame:
    """Random walk có biến động thay đổi chậm (dự báo được một phần) + một mã thanh khoản thấp."""
    rng = np.random.default_rng(seed)
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]
    rows = []
    for s in range(symbols + 1):
        sigma = 0.01 + 0.01 * (1 + np.sin(np.arange(n_days) / 40 + s))
        r = rng.normal(0, sigma)
        close = 20_000 * np.exp(np.cumsum(r))
        volume = 2_000_000 if s < symbols else 100  # mã cuối: GTGD ≈ 2 triệu đ/ngày → bị lọc
        for i, d in enumerate(days):
            c = int(close[i])
            rows.append(
                {
                    "symbol": f"S{s}",
                    "trade_date": d,
                    "high_vnd": int(c * 1.01),
                    "low_vnd": int(c * 0.99),
                    "close_vnd": c,
                    "volume_shares": volume,
                    "value_vnd": c * volume,
                }
            )
    return pd.DataFrame(rows)


def test_target_is_future_volatility_and_features_ignore_the_future():
    bars = synthetic_bars()
    f = features.build(bars, H)
    s0 = bars[bars.symbol == "S0"].reset_index(drop=True)
    r = np.log(s0.close_vnd / s0.close_vnd.shift(1))
    t = 100  # dòng thứ t của S0 (đủ 60 phiên cho vol_60)
    row = f[(f.symbol == "S0") & (f.trade_date == s0.trade_date[t])].iloc[0]
    assert row.target == pytest.approx(r[t + 1 : t + 1 + H].std())
    assert row.vol_20 == pytest.approx(r[t - 19 : t + 1].std())
    cut = features.build(bars[bars.trade_date <= s0.trade_date[t]], H)  # bỏ toàn bộ tương lai
    again = cut[(cut.symbol == "S0") & (cut.trade_date == s0.trade_date[t])].iloc[0]
    assert np.allclose(again[features.FEATURES].astype(float), row[features.FEATURES].astype(float))
    assert np.isnan(again.target)


def test_illiquid_symbols_are_dropped_and_latest_is_last_day():
    f = features.build(synthetic_bars(), H)
    assert "S4" not in set(f.symbol)
    last = features.latest(f)
    assert set(last.symbol) == {"S0", "S1", "S2", "S3"} and last.trade_date.nunique() == 1
    # ngày cuối mới nạp một phần: các mã khác vẫn lấy phiên gần nhất của mình; mã ngừng giao dịch lâu bị bỏ
    partial = f[~((f.symbol != "S0") & (f.trade_date == f.trade_date.max()))]
    partial = partial[~((partial.symbol == "S3") & (partial.trade_date > f.trade_date.max() - timedelta(days=30)))]
    got = features.latest(partial).set_index("symbol").trade_date
    assert set(got.index) == {"S0", "S1", "S2"} and got["S1"] < got["S0"]


def test_walk_forward_leaves_a_horizon_gap_before_each_test_window():
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(300)]
    folds = walk_forward_folds(dates, H, folds=3, fold_days=20)
    assert [f.test_to for f in folds][-1] == dates[-1]
    for f in folds:
        assert dates.index(f.test_from) - dates.index(f.train_until) == H + 1
    with pytest.raises(ValueError):
        walk_forward_folds(dates[:100], H, folds=6, fold_days=21)


def test_evaluate_reports_naive_and_model_per_fold():
    pytest.importorskip("sklearn")
    labeled = features.build(synthetic_bars(), H).dropna(subset=["target"])
    rep = evaluate(labeled, H, folds=3, fold_days=20)
    assert list(rep.metrics["model"]["fold"]) == [0, 1, 2]
    assert (rep.metrics["model"]["n"] > 0).all()
    assert rep.mean("model") > 0 and "skill_mae" in rep.metrics["model"]


def test_promotion_needs_to_beat_naive_and_current_champion():
    assert is_better(0.010, 0.012, None)
    assert not is_better(0.013, 0.012, None)
    assert not is_better(0.011, 0.012, 0.010)
    assert is_better(0.009, 0.012, 0.010)


def test_prediction_records_satisfy_the_contract():
    last = features.latest(features.build(synthetic_bars(), H))
    recs = to_records(last, np.full(len(last), 0.02), "vnstock-volatility", "3", H, date(2026, 12, 1))
    ds = load_registry().dataset(DATASET)
    assert recs and all(record_errors(ds, r) == [] for r in recs)
    assert recs[0]["prediction_date"] == "2026-12-01" and recs[0]["model_version"] == "3"


def test_train_registers_champion_then_predict_scores_it(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    pytest.importorskip("sklearn")
    from vnstock_ml.predict.__main__ import main as predict_main
    from vnstock_ml.train.__main__ import main as train_main

    bars = synthetic_bars(n_days=600)
    bars["trade_date"] = [date.today() - timedelta(days=599 - (d - date(2024, 1, 1)).days) for d in bars.trade_date]
    pq = tmp_path / "bars.parquet"
    bars.to_parquet(pq)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("VNSTOCK__ML__TRAINING__FOLDS", "3")
    monkeypatch.setenv("VNSTOCK__ML__TRAINING__FOLD_DAYS", "20")
    monkeypatch.setenv("VNSTOCK__ML__TRAINING__MIN_VALUE_VND", "1000000")
    monkeypatch.delenv("MONGO_URI", raising=False)
    monkeypatch.chdir(tmp_path)  # artifact store mặc định ./mlruns

    assert train_main(["--parquet", str(pq), "--years", "2"]) == 0
    from mlflow.tracking import MlflowClient

    c = MlflowClient()
    runs = c.search_runs([c.get_experiment_by_name("vnstock-volatility").experiment_id])
    assert {r.info.run_name for r in runs} == {"naive-vol20", "hgb"}
    assert str(c.get_model_version_by_alias("vnstock-volatility", "champion").version) == "1"  # chưa có → tự gán
    assert predict_main(["--parquet", str(pq), "--no-kafka", "--no-lake"]) == 0

    # champion đang có kém hơn: lần train sau chỉ là ứng viên, đổi alias cần --promote (ADR-0008)
    c.log_metric(c.get_model_version("vnstock-volatility", "1").run_id, "mae", 1.0)
    assert train_main(["--parquet", str(pq), "--years", "2"]) == 0
    assert str(c.get_model_version_by_alias("vnstock-volatility", "champion").version) == "1"
    assert c.get_model_version("vnstock-volatility", "2").tags["candidate"] == "true"
    assert train_main(["--parquet", str(pq), "--years", "2", "--promote"]) == 0
    assert str(c.get_model_version_by_alias("vnstock-volatility", "champion").version) == "3"
