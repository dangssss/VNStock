"""Batch layer (Spark, Airflow gọi qua spark-submit): master dataset -> batch views -> MongoDB Batch View.

Đọc <LAKE_URI>/master/dnse.bars | dnse.instruments | dnse.refs | dnse.sectors (Parquet do hdfs-sink ghi),
khử trùng (nến cùng mã + thời điểm: bản nạp mới nhất thắng), tính lại TOÀN BỘ từ dữ liệu gốc mỗi lần chạy,
ghi <LAKE_URI>/views/<view>/ (Parquet, nguồn sự thật của view) rồi xuất sang MongoDB.

    spark-submit --master local[2] vnstock/spark/batch_views.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F  # noqa: N812 - conventional PySpark alias
from pyspark.sql.utils import AnalysisException

log = logging.getLogger("vnstock.batch_views")
BAR_SCHEMA = (
    "symbol string, bar_type string, resolution string, time double, open double, high double, low double, "
    "close double, volume double"
)


def master(spark: SparkSession, lake: str, topic: str) -> DataFrame | None:
    try:
        return spark.read.parquet(f"{lake}/master/{topic}")
    except AnalysisException:
        log.warning("Chưa có dữ liệu topic %s trong master dataset", topic)
        return None


def daily_bars(spark: SparkSession, lake: str) -> DataFrame | None:
    raw = master(spark, lake, "dnse.bars")
    if raw is None:
        return None
    df = raw.select(F.from_json("payload", BAR_SCHEMA).alias("p"), "ingest_time", "offset").select(
        "p.*", "ingest_time", "offset"
    )
    latest = Window.partitionBy("symbol", "bar_type", "resolution", "time").orderBy(
        F.col("ingest_time").desc(), F.col("offset").desc()
    )
    return (
        df.withColumn("rn", F.row_number().over(latest))
        .where("rn = 1")
        .drop("rn", "offset")
        .where("resolution = '1D' AND close IS NOT NULL AND symbol IS NOT NULL")
        .withColumn("date", F.date_format(F.timestamp_seconds("time"), "yyyy-MM-dd"))
    )


def per_symbol(bars: DataFrame) -> list:
    """Một dòng mỗi mã: số liệu trên toàn lịch sử + 30 phiên gần nhất (đủ cho KL TB 20 phiên, mốc 7 ngày, 14 nến)."""
    rn = F.row_number().over(Window.partitionBy("symbol").orderBy(F.col("time").desc()))
    peak = F.coalesce("high", "close")
    return (
        bars.withColumn("rn", rn)
        .groupBy("symbol")
        .agg(
            F.max(peak).alias("ath"),
            F.max_by("date", peak).alias("ath_date"),
            F.min("date").alias("history_from"),
            F.count(F.lit(1)).alias("sessions"),
            F.expr("max(coalesce(high, close)) FILTER (WHERE rn <= 252)").alias("high_52w"),
            F.expr("min(coalesce(low, close)) FILTER (WHERE rn <= 252)").alias("low_52w"),
            F.expr(
                "sort_array(collect_list(struct(time, date, open, high, low, close, volume)) FILTER (WHERE rn <= 30))"
            ).alias("recent"),
            F.expr(
                "sort_array(collect_list(struct(time, date, open, high, low, close, volume)) FILTER (WHERE rn <= 252))"
            ).alias("year"),
        )
        .collect()
    )


def payload_maps(spark: SparkSession, lake: str, topic: str) -> list[dict]:
    raw = master(spark, lake, topic)
    if raw is None:
        return []
    return [
        dict(r.p or {})
        for r in raw.orderBy("ingest_time", "offset")
        .select(F.from_json("payload", "map<string,string>").alias("p"))
        .collect()
    ]


def index_rows(bars: DataFrame, names: list[str]) -> list[dict]:
    rn = F.row_number().over(Window.partitionBy("symbol").orderBy(F.col("time").desc()))
    last2 = bars.where(F.col("bar_type") == "INDEX").withColumn("rn", rn).where("rn <= 2").collect()
    by = {}
    for r in sorted(last2, key=lambda r: r.rn, reverse=True):
        by.setdefault(r.symbol, []).append(r)
    out = []
    for name in names:
        rs = by.get(name)
        if rs:
            last, prev = rs[-1], (rs[0] if len(rs) == 2 else None)
            out.append(
                {
                    "index": name,
                    "date": last.date,
                    "close": last.close,
                    "volume": last.volume,
                    "chg": (last.close / prev.close - 1) if prev and prev.close else None,
                }
            )
    return out


def write_views(spark: SparkSession, lake: str, views: dict) -> None:
    for name in (
        "batch_snapshot",
        "batch_stats",
        "batch_refs",
        "top_lists",
        "daily_summary",
        "sectors",
        "batch_series",
    ):
        docs = views[name]
        if docs:
            rdd = spark.sparkContext.parallelize([json.dumps(d, ensure_ascii=False, default=str) for d in docs])
            spark.read.json(rdd).write.mode("overwrite").parquet(f"{lake}/views/{name}")


def export(db, views: dict, started: float) -> dict:
    from vnstock.db import replace_view, upsert_many
    from vnstock.timeutil import now, session_close

    counts = {
        name: replace_view(db[name], views[name])
        for name in ("batch_snapshot", "batch_stats", "batch_refs", "top_lists", "sectors", "batch_series")
    }
    counts["daily_summary"] = upsert_many(db.daily_summary, views["daily_summary"])  # giữ lịch sử từng ngày
    db.batch_meta.replace_one(
        {"_id": "batch"},
        {
            "_id": "batch",
            "as_of": views["as_of"],
            "batch_as_of": session_close(views["as_of"]),
            "computed_at": now(),
            "duration_s": round(time.time() - started, 1),
            "symbols": len(views["batch_snapshot"]),
            "rows": counts,
        },
        upsert=True,
    )
    return counts


def run(spark: SparkSession, cfg, db) -> dict:
    started = time.time()
    lake = cfg.lake_uri
    bars = daily_bars(spark, lake)
    if bars is None:
        return {}
    bars = bars.cache()
    rows = per_symbol(bars.where(F.col("bar_type") == "STOCK"))
    if not rows:
        log.warning("Master dataset chưa có nến 1D cổ phiếu")
        return {}
    from vnstock.views import assemble

    rows = [
        {
            **{k: a[k] for k in ("symbol", "ath", "ath_date", "history_from", "sessions", "high_52w", "low_52w")},
            "recent": [b.asDict() for b in a.recent],
            "year": [b.asDict() for b in a.year],
        }
        for a in rows
    ]
    views = assemble(
        cfg,
        rows,
        payload_maps(spark, lake, "dnse.instruments"),
        payload_maps(spark, lake, "dnse.refs"),
        payload_maps(spark, lake, "dnse.sectors"),
        index_rows(bars, cfg.indexes),
    )
    write_views(spark, lake, views)
    counts = export(db, views, started)
    log.info("Batch views as_of %s: %s (%.1f s)", views["as_of"], counts, time.time() - started)
    bars.unpersist()
    return {**counts, "as_of": views["as_of"]}


def main() -> None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from vnstock import config
    from vnstock import db as dbm

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # worker cùng phiên bản Python với driver
    cfg = config.load()
    spark = (
        SparkSession.builder.appName("vnstock-batch-views")
        .master(os.environ.get("SPARK_MASTER", "local[2]"))
        .config("spark.sql.session.timeZone", "Asia/Ho_Chi_Minh")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    try:
        result = run(spark, cfg, dbm.connect(cfg))
        print(json.dumps(result, default=str))
        if not result:
            sys.exit(2)  # Airflow đánh dấu lỗi khi chưa có dữ liệu
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
