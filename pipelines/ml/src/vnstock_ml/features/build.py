"""Tính và ghi ``gold.ml_features`` bằng Spark (T080; ADR-0013 mục 3). Chạy qua ``vnstock_ml.features.job build``.

1. DQ gate bằng pandas trong driver (:func:`~vnstock_ml.data.load_checked_bars`); gate trượt thì raise, không ghi gì.
2. Nến đã qua gate ghi ra Parquet tạm, Spark đọc lại; lưới, universe, 19 feature bằng Window
   (:mod:`vnstock_ml.features.spark`). Spark chạy local trong container: Parquet tạm nằm trên đĩa của driver.
3. Luật ``run_on: write`` của ``gold_ml_features`` chặn ghi nếu có lỗi mức ``error``. Riêng luật độ tươi: gate đã
   kiểm theo lịch giao dịch tại ``asof``.
4. Ghi đè partition ``feature_set_version`` hiện tại trong một commit Delta (contract 1.1.0, ``write_mode: overwrite``).
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.data import CheckedBars, load_checked_bars
from vnstock_ml.features.grid import BAR_COLS
from vnstock_ml.features.store import DATASET, table_location
from vnstock_ml.features.v1 import feature_set_version


def _rss_mib() -> int:
    import resource  # chỉ có trên Linux: job chạy trong image vnstock/spark

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def release_memory() -> None:
    """Trả cho hệ điều hành phần RAM Python đã giải phóng, để JVM trong cùng container dùng.

    Chỉ ``del`` thì Arrow (mimalloc) và glibc vẫn giữ khoảng 1 GiB suốt lúc Spark tính (log 2026-12-24-ml-spark-rerun).
    """
    import ctypes

    import pyarrow as pa

    pa.default_memory_pool().release_unused()
    ctypes.CDLL("libc.so.6").malloc_trim(0)  # glibc: image vnstock/spark là Debian


def _spark_uri(cfg: MLConfig, settings: Mapping) -> str:
    """URI cho Spark: thư mục cục bộ phải có ``file://`` vì ``fs.defaultFS`` của image là HDFS."""
    uri, _ = table_location(cfg, settings)
    return Path(uri).resolve().as_uri() if cfg.features.path is not None else uri


def spark_rows(spark: Any, checked: CheckedBars, cfg: MLConfig, tmp: Path) -> Any:
    """Nến đã qua gate → Parquet tạm → DataFrame Spark đúng các cột của contract 1.1.0 (chưa ghi)."""
    from vnstock_ml.features import spark as S  # noqa: N812

    bars = checked.bars[checked.bars["sess"] >= 0][BAR_COLS]
    span = bars.groupby("symbol")["sess"].agg(["min", "max"])
    longest = int((span["max"] - span["min"]).max() + 1) if len(span) else 0
    if longest > S.MAX_EWMA_SESSIONS:
        raise ValueError(f"mã dài {longest} phiên > {S.MAX_EWMA_SESSIONS}: EWMA dạng đóng sẽ tràn số")
    bars.to_parquet(tmp / "bars.parquet", index=False)
    cal = checked.calendar
    pd.DataFrame({"sess": np.arange(len(cal)), "trade_date": cal.sessions.date}).to_parquet(tmp / "cal.parquet")
    b = spark.read.parquet((tmp / "bars.parquet").as_uri())
    c = spark.read.parquet((tmp / "cal.parquet").as_uri())
    u = cfg.universe
    grid = S.build_grid(b, c, extend_to=len(cal) - 1)
    grid = S.add_universe(grid, u.min_value_vnd, u.min_traded_ratio, u.min_history)
    return S.table_rows(S.build_features(grid, cfg.label_floor), feature_set_version(), checked.snapshot.data_version)


def enforce(df: Any, asof: date | None) -> list[dict]:
    """Luật ``run_on: write`` của dataset. Độ tươi: gate đã kiểm tại ``asof``. ``row_count`` có ``where``: lọc trước."""
    from vnstock_batch.quality.runner import QualityError, rulesets_for, run_check
    from vnstock_common.contracts import load_registry

    reg = load_registry()
    out, blocking = [], []
    for rs in rulesets_for(reg, DATASET, "write"):
        for check in rs.spec["checks"]:
            if check["type"] == "freshness":
                detail = f"gate kiểm theo lịch tại {asof}" if asof else "bỏ qua: không có --asof (train trên bản cũ)"
                out.append({"name": check["name"], "severity": check["severity"], "passed": True, "detail": detail})
                continue
            p = check.get("params") or {}
            data = df.where(p["where"]) if check["type"] == "row_count" and p.get("where") else df
            r = run_check(data, check, reg.dataset(DATASET))
            out.append({"name": r.name, "severity": r.severity, "passed": r.passed, "failed": r.failed,
                        "total": r.total, "samples": [str(s) for s in r.samples[:3]]})  # fmt: skip
            if not r.passed and r.severity == "error" and rs.spec.get("on_failure", "block") == "block":
                blocking.append(out[-1])
    if blocking:
        raise QualityError(f"{DATASET} bị chặn ghi: {blocking}")
    return out


def _write(spark: Any, rows: Any, uri: str, fsv: str) -> int:
    """Ghi đè partition ``fsv``; trả phiên bản Delta vừa tạo."""
    from delta.tables import DeltaTable

    from vnstock_batch.jobs.spark_io import conform
    from vnstock_common.contracts import load_registry

    writer = conform(rows, load_registry().dataset(DATASET)).write.format("delta")
    writer = writer.partitionBy("feature_set_version").mode("overwrite")
    if DeltaTable.isDeltaTable(spark, uri):
        writer = writer.option("replaceWhere", f"feature_set_version = '{fsv}'")
    writer.save(uri)
    return DeltaTable.forPath(spark, uri).history(1).select("version").first()[0]


def build(cfg: MLConfig, settings: Mapping, asof: date | None) -> dict:
    """Chạy cả bốn bước; trả tóm tắt để in ra log của DAG."""
    from pyspark.sql import functions as F  # noqa: N812

    from vnstock_ml.features.spark import spark_session

    t0 = time.time()
    checked = load_checked_bars(cfg, asof=asof)
    t_gate = time.time() - t0
    spark = spark_session(cfg.features.master, cfg.features.driver_memory)
    spark.sparkContext.setLogLevel("WARN")
    fsv, snap, uri = feature_set_version(), checked.snapshot, _spark_uri(cfg, settings)
    with tempfile.TemporaryDirectory(prefix="ml_features_") as tmp:
        rows = spark_rows(spark, checked, cfg, Path(tmp)).persist()
        del checked
        release_memory()  # trả RAM của nến trước khi Spark tính
        n = rows.count()
        t_spark = time.time() - t0 - t_gate
        rules = enforce(rows, asof)
        version = _write(spark, rows, uri, fsv)
        last = rows.agg(F.max("trade_date")).first()[0]
        universe_last = rows.where((F.col("trade_date") == F.lit(last)) & F.col("in_universe")).count()
        rows.unpersist()
    spark.stop()
    return {
        "table": f"delta:{DATASET}@v{version}",
        "uri": uri,
        "feature_set_version": fsv,
        "source_data_version": snap.data_version,
        "rows": n,
        "last_trade_date": str(last),
        "universe_at_last": universe_last,
        "rules_not_passed": [r for r in rules if not r["passed"]],
        "seconds": {"gate": round(t_gate, 1), "spark": round(t_spark, 1), "total": round(time.time() - t0, 1)},
        "driver_maxrss_mib": _rss_mib(),
    }
