"""Đầu vào của monitor (T082): prediction log, bản phát hành của ngày cần đo, manifest của predict."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import pandas as pd

from vnstock_common.contracts import ContractRegistry
from vnstock_ml.config import MLConfig
from vnstock_ml.lake import lake_table
from vnstock_ml.monitoring.live_eval import LOG_COLUMNS
from vnstock_ml.serving import sinks
from vnstock_ml.serving.records import DATASET, PUBLISHED

LOG_READ_COLUMNS = [*LOG_COLUMNS, "feature_set_version"]


class MonitorError(RuntimeError):
    """Không đo được: prediction log không có ngày cần đo, hoặc bản ghi của monitor sai contract."""


def as_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date


def read_log(cfg: MLConfig, settings: Mapping, reg: ContractRegistry, source: str) -> pd.DataFrame:
    """Prediction log: bảng Delta ``gold.price_predictions`` hoặc các file Parquet của predict."""
    if source == "delta":
        from vnstock_batch.lake import exists, read_table

        uri, options = lake_table(settings, reg.dataset(DATASET))
        if not exists(uri, options):
            return pd.DataFrame(columns=LOG_READ_COLUMNS)
        return read_table(uri, options, columns=LOG_READ_COLUMNS).to_pandas()
    files = sorted(cfg.prediction.out_dir.glob("prediction_date=*/predictions.parquet"))
    if not files:
        return pd.DataFrame(columns=LOG_READ_COLUMNS)
    return pd.concat([pd.read_parquet(f, columns=LOG_READ_COLUMNS) for f in files], ignore_index=True)


def read_manifest(cfg: MLConfig, day: date) -> dict | None:
    path = sinks.manifest_path(cfg.prediction.out_dir, day.isoformat())
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@dataclass(frozen=True)
class Release:
    """Bản phát hành của một ``prediction_date`` trong prediction log."""

    run_date: date
    alias: str  # champion | fallback
    version: str
    feature_date: date
    feature_set_version: str | None
    rows: pd.DataFrame


def release_of(log: pd.DataFrame, run_date: date) -> Release:
    day = log[as_date(log["prediction_date"]) == run_date]
    rows = day[day["model_alias"].isin(PUBLISHED)]
    if rows.empty:
        raise MonitorError(f"prediction log không có bản phát hành ngày {run_date}")
    if rows["model_alias"].nunique() != 1 or rows["model_version"].nunique() != 1:
        raise MonitorError(f"bản phát hành ngày {run_date} lẫn nhiều alias/version")
    return Release(
        run_date,
        alias=str(rows["model_alias"].iloc[0]),
        version=str(rows["model_version"].iloc[0]),
        feature_date=max(as_date(rows["feature_date"])),
        feature_set_version=next(iter(rows["feature_set_version"].dropna()), None),
        rows=rows,
    )
