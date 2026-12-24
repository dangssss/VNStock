"""Cả luồng chạy thật trên nến giả, qua đúng các lệnh DAG gọi: train → MLflow → registry → predict từng ngày → monitor.

Test đơn vị thay từng mảnh bằng đồ giả (client MLflow, model, hàm đọc dữ liệu) nên không thấy lỗi ở chỗ nối: model ghi
ra mà không nạp lại được, tên cột lệch nhau, biến môi trường không tới được cấu hình. Các số cần kiểm được tính lại ở
đây bằng numpy từ nến gốc, không gọi lại hàm của package.

Không nằm trong test này: ``features.job`` (cần Java, CI chạy ``self-check`` trong image ``vnstock/spark``) và cổng
duyệt (``test_governance_*``, ``test_registry``), nên HAR-log được gắn thẳng ``@champion``.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")
pytest.importorskip("lightgbm")

EXPERIMENT, MODEL = "e2e", "vnstock-volatility"
N_TRAIN, H = 340, 5  # số phiên có lúc train; horizon của nhãn
SYMBOLS = [f"S{k:02d}" for k in range(12)]
SECTORS = {s: ("Ngân hàng", "Thép")[k % 2] for k, s in enumerate(SYMBOLS)}


def make_bars() -> pd.DataFrame:
    """12 mã HOSE, biến động có cụm (log σ theo AR(1), cùng hệ số ở mọi mã), không phiên nào vượt biên độ 7 %."""
    n = N_TRAIN + H + 2
    days = pd.bdate_range("2025-01-06", periods=n).date
    out = []
    for k, symbol in enumerate(SYMBOLS):
        rng = np.random.default_rng([2026, k])
        shock, log_sigma = 0.15 * rng.standard_normal(n), np.zeros(n)
        for t in range(1, n):
            log_sigma[t] = 0.97 * log_sigma[t - 1] + shock[t]
        r = np.clip(0.012 * np.exp(log_sigma) * rng.standard_normal(n), -0.06, 0.06)
        close = np.round(40_000 * np.exp(np.cumsum(r)) / 50) * 50
        first = np.r_[close[0], close[:-1]]  # giá mở cửa = giá đóng cửa phiên trước
        out.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "trade_date": days,
                    "exchange": "HOSE",
                    "open_vnd": first,
                    "high_vnd": np.maximum(first, close) + 50 * rng.integers(0, 4, n),
                    "low_vnd": np.minimum(first, close) - 50 * rng.integers(0, 4, n),
                    "close_vnd": close,
                    "volume_shares": rng.integers(200_000, 400_000, n),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def environment(root: Path) -> dict[str, str]:
    """Cấu hình thu nhỏ, đặt bằng biến môi trường như trong container: một fold chọn, một fold chấm, cây nhỏ."""
    ml = {
        "TRACKING_URI": f"sqlite:///{(root / 'mlflow.db').as_posix()}",
        "EXPERIMENT": EXPERIMENT,
        "DATA__SOURCE": "parquet",
        "DATA__PATH": (root / "bars.parquet").as_posix(),
        "DATA__LAST_GOOD": (root / "last_good.json").as_posix(),
        "DATA__EXCHANGE_HISTORY": (root / "khong_co.parquet").as_posix(),
        "FEATURES__SOURCE": "compute",
        "TRAINING__YEARS": "1",
        "TRAINING__FOLDS": "1",
        "TRAINING__VAL_FOLDS": "1",
        "TRAINING__HAR_WINDOWS": "[100]",
        "LGBM__NUM_LEAVES": "7",
        "LGBM__MIN_DATA_IN_LEAF": "50",
        "LGBM__MAX_ROUNDS": "60",
        "LGBM__EARLY_STOPPING_ROUNDS": "20",
        "LGBM__ES_SESSIONS": "42",
        "PREDICTION__LOOKBACK_DAYS": "36500",  # nến giả có ngày cố định: test không hỏng khi lịch thật trôi đi
        "PREDICTION__SECTOR_MAP": (root / "sector_map.parquet").as_posix(),
        "PREDICTION__OUT_DIR": (root / "predictions").as_posix(),
        "MONITOR__OUT_DIR": (root / "monitoring").as_posix(),
        "GOVERNANCE__MONITORING__LIVE_WINDOW_SESSIONS": "2",
    }
    return {"VNSTOCK_ENV": "dev", **{f"VNSTOCK__ML__{k}": v for k, v in ml.items()}}


def read_day(out_dir: Path, day: date, name: str = "predictions") -> pd.DataFrame:
    return pd.read_parquet(out_dir / f"prediction_date={day}" / f"{name}.parquet")


def sigma_of(out_dir: Path, day: date) -> pd.Series:
    """σ̂ ngày theo (alias, mã)."""
    return read_day(out_dir, day).set_index(["model_alias", "symbol"])["sigma_1d"].sort_index()


@pytest.fixture(scope="module")
def flow(tmp_path_factory) -> SimpleNamespace:
    """Một lần chạy cho cả file: train ở cuối phiên 340, rồi mỗi phiên sau thêm nến và dự báo như DAG hằng ngày."""
    from vnstock_ml.monitor import main as monitor
    from vnstock_ml.predict import main as predict
    from vnstock_ml.train import main as train

    root, bars = tmp_path_factory.mktemp("e2e"), make_bars()
    days = sorted(bars["trade_date"].unique())
    first, second, last = days[N_TRAIN], days[N_TRAIN + 1], days[-1]  # nhãn của hai ngày đầu đủ 5 phiên ở ngày cuối

    def bars_until(day: date) -> None:
        bars[bars["trade_date"] <= day].to_parquet(root / "bars.parquet", index=False)

    pd.DataFrame({"symbol": SYMBOLS, "sector": SECTORS.values()}).to_parquet(root / "sector_map.parquet")
    with pytest.MonkeyPatch.context() as mp:
        for key, value in environment(root).items():
            mp.setenv(key, value)
        mlflow.set_tracking_uri(environment(root)["VNSTOCK__ML__TRACKING_URI"])
        mlflow.create_experiment(EXPERIMENT, artifact_location=(root / "artifacts").as_uri())
        client = mlflow.MlflowClient()

        bars_until(days[N_TRAIN - 1])
        train(["baselines", "--out", str(root / "baselines")])
        har = "tags.role = 'test' and tags.fold = 'all' and tags.model LIKE 'harlog_pool%'"
        (run,) = mlflow.search_runs(experiment_names=[EXPERIMENT], filter_string=har, output_format="list")
        train(["registry", "register", "--run", run.info.run_id])
        client.set_registered_model_alias(MODEL, "champion", "1")
        client.delete_registered_model_alias(MODEL, "challenger")
        train(["challenger", "--work", str(root / "weekly")])

        for day in (first, second, last):
            bars_until(day)
            assert predict(["--asof", day.isoformat()]) == 0
        assert monitor(["--asof", last.isoformat()]) == 0

        mp.setenv("VNSTOCK__ML__PREDICTION__OUT_DIR", str(root / "backfill"))
        assert predict(["--feature-date", first.isoformat()]) == 0
        versions = {v.version: v.tags for v in client.search_model_versions(f"name = '{MODEL}'")}
        aliases = client.get_registered_model(MODEL).aliases
    mlflow.set_tracking_uri(None)
    return SimpleNamespace(
        root=root,
        bars=bars,
        days=(first, second, last),
        aliases={k: str(v) for k, v in aliases.items()},
        versions={str(k): v for k, v in versions.items()},
    )


def test_registry_co_hai_model(flow):
    assert flow.aliases == {"champion": "1", "challenger": "2"}
    champion, challenger = flow.versions["1"], flow.versions["2"]
    assert champion["model"].startswith("harlog_pool") and challenger["model"] == "lgbm"
    assert champion["data_version"] == challenger["data_version"]  # hai model train trên cùng một bản nến


def test_du_bao_hang_ngay_nap_dung_model(flow):
    """Mỗi ngày: đủ 12 mã, bản phát hành của ``@champion``, bản chấm bóng của ``@challenger``, không rơi về fallback."""
    for day in flow.days:
        got = read_day(flow.root / "predictions", day)
        assert got.groupby(["model_alias", "model_version"])["symbol"].nunique().to_dict() == {
            ("champion", "1"): len(SYMBOLS),
            ("challenger", "2"): len(SYMBOLS),
        }
        assert set(pd.to_datetime(got["feature_date"]).dt.date) == {day}
        assert (got["sigma_1d"] > 0).all()
        folder = flow.root / "predictions" / f"prediction_date={day}"
        manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        assert manifest["published"] == "champion" and all(a["ok"] for a in manifest["aliases"].values())


def test_nganh_la_trung_binh_cua_ban_phat_hanh(flow):
    day = flow.days[-1]
    stocks = read_day(flow.root / "predictions", day).query("model_alias == 'champion'")
    want = stocks.groupby(stocks["symbol"].map(SECTORS))["score"].mean()
    got = read_day(flow.root / "predictions", day, "sectors").set_index("sector")["score"]
    assert sorted(got.index) == sorted(want.index)
    np.testing.assert_allclose(got[want.index], want, rtol=1e-12)


def test_cham_bu_trung_ban_da_phat_hanh(flow):
    """Chấm lại ngày đầu khi đã có thêm 6 phiên: số phải y như hôm đó, vì chấm bù chỉ đọc nến tới ngày đó."""
    then, now = (sigma_of(flow.root / name, flow.days[0]) for name in ("predictions", "backfill"))
    pd.testing.assert_series_equal(then, now, check_exact=True)


def test_monitor_cham_dung_nhan_tre(flow):
    """QLIKE của monitor trên hai ngày đã đủ nhãn = số tính tay từ giá đóng cửa và file dự báo."""
    close = flow.bars.pivot(index="trade_date", columns="symbol", values="close_vnd")
    r2 = np.log(close).diff() ** 2
    y2 = (sum(r2.shift(-k) for k in range(1, H + 1)) / H).clip(lower=0.001**2)
    mon = pd.read_parquet(flow.root / "monitoring" / f"run_date={flow.days[-1]}" / "monitoring.parquet")
    mon = mon[mon["layer"] == "performance"].set_index(["metric", "subject"])
    for alias in ("champion", "challenger"):
        by_day = []
        for day in flow.days[:2]:
            sigma = sigma_of(flow.root / "predictions", day)[alias]
            ratio = y2.loc[day, sigma.index] / sigma**2
            by_day.append((ratio - np.log(ratio) - 1).mean())
        row = mon.loc[("qlike_20", alias)]
        assert row["value"] == pytest.approx(np.mean(by_day), rel=1e-9)
        assert row["status"] == "ok"
