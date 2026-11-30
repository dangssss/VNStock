"""Batch views (Spark): pure DataFrame transforms + the jobs that read/write them through ``Lake``.

Port of archive/v1-poc:batch/views.py. The Lambda rule is unchanged: a view is a function of ALL raw data, recomputed
(not incremented), and the latest ingest of a bar wins (DNSE adjusts history after ex-dates).

    sectors     bronze.dnse_sectors ⋈ bronze.dnse_instruments            → silver.sector_map (+ Mongo sectors)
    bars        bronze.dnse_bars (1D, stocks) ⋈ silver.sector_map         → gold.bars_1d (+ Parquet export)
    market      gold.bars_1d + bronze.dnse_refs of the day               → gold.market_snapshot (+ Mongo)
    volatility  gold.bars_1d                                              → gold.sector_volatility (+ Parquet export)
    compact     every Delta table in contracts                            → OPTIMIZE + VACUUM (7 days)

Units: bronze keeps DNSE units (price in thousand VND); gold is in VND / shares (docs/02-data-layer §3).
v1 jobs not ported as such: ``stats`` (ATH, 20-day volume) and ``daily`` (session summary) are columns of
gold.market_snapshot; ``refs`` is read directly from bronze; ``bars`` → Mongo export waits for the API port.
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F  # noqa: N812 (PySpark convention)

from vnstock_batch.jobs.corp import TERMS, session_reference
from vnstock_batch.jobs.spark_io import Lake
from vnstock_common.market_calendar import MIN_SESSION_FRACTION, session_fraction  # noqa: F401 (re-exported)

log = logging.getLogger(__name__)
VN = ZoneInfo("Asia/Ho_Chi_Minh")
EXCHANGES = {"STO": "HOSE", "STX": "HNX", "UPX": "UPCOM"}
PRICE_UNIT = 1_000  # bronze price: thousand VND
MONGO_BARS_DAYS = 10  # job bars re-sends the last N days of daily bars to Mongo (late corrections included)


def latest_by(df: DataFrame, keys: list[str], order: str = "ingest_time") -> DataFrame:
    w = Window.partitionBy(*keys).orderBy(F.col(order).desc_nulls_last())
    return df.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")


def latest_snapshot(df: DataFrame, col: str = "snapshot_date") -> DataFrame:
    last = df.agg(F.max(col)).first()[0]
    return df.where(F.col(col) == F.lit(last)) if last is not None else df.limit(0)


def exchange_of(market_id: Any) -> Any:
    expr = F.lit(None).cast("string")
    for mid, name in EXCHANGES.items():
        expr = F.when(market_id == mid, name).otherwise(expr)
    return expr


# ── transforms ────────────────────────────────────────────────────────
def sector_map(sectors: DataFrame, instruments: DataFrame) -> DataFrame:
    """Latest DNSE sector snapshot, one row per listed symbol, exchange from the latest instruments."""
    sec = latest_by(latest_snapshot(sectors), ["symbol"])
    short = F.col("shortName") if "shortName" in instruments.columns else F.lit(None)
    full = F.col("name") if "name" in instruments.columns else F.lit(None)
    ins = latest_by(latest_snapshot(instruments), ["symbol"]).select(
        "symbol", exchange_of(F.col("marketId")).alias("exchange"), F.coalesce(short, full).alias("name")
    )
    updated = sec.agg(F.max("ingest_time")).first()[0]
    return (
        sec.join(ins, "symbol")
        .where(F.col("exchange").isNotNull())
        .select(
            "symbol",
            "name",
            "exchange",
            "sector_id",
            F.col("sector_name").alias("sector"),
            F.lit(None).cast("string").alias("sub_sector"),
            F.lit(updated).cast("timestamp").alias("updated_at"),
        )
    )


def bars_1d(bars: DataFrame, sectors: DataFrame, since: date | None = None) -> DataFrame:
    """bronze.dnse_bars → one daily bar per (stock, trade_date) in VND, latest ingest wins, % vs previous close."""
    b = latest_by(
        bars.where((F.col("resolution") == "1D") & (F.col("asset_type") == "STOCK")), ["symbol", "trade_date"]
    )
    w = Window.partitionBy("symbol").orderBy("trade_date")

    def vnd(c: str) -> Any:
        return F.round(F.col(c) * PRICE_UNIT).cast("long")

    out = (
        b.select(
            "symbol",
            "trade_date",
            vnd("open").alias("open_vnd"),
            vnd("high").alias("high_vnd"),
            vnd("low").alias("low_vnd"),
            vnd("close").alias("close_vnd"),
            F.col("volume").cast("long").alias("volume_shares"),
        )
        .withColumn("year", F.year("trade_date"))
        .withColumn("value_vnd", (F.col("close_vnd") * F.col("volume_shares")).cast("long"))
        .withColumn("pct_change", F.round((F.try_divide(F.col("close_vnd"), F.lag("close_vnd").over(w)) - 1) * 100, 2))
        .join(sectors.select("symbol", "exchange", "sector"), "symbol", "left")
    )
    return out.where(F.col("trade_date") >= F.lit(since)) if since else out


def market_snapshot(
    bars: DataFrame, refs: DataFrame, day: date, fraction: float = 1.0, event_refs: DataFrame | None = None
) -> DataFrame:
    """One row per stock for ``day``: close, % vs reference, 7-session %, volume vs its 20-session average, ATH.

    Reference = official (bronze.dnse_refs) → else, on an ex-date, the theoretical one from ``event_refs``
    (``symbol, event_ref_vnd``; null = terms unknown ⇒ no % change rather than a wrong one) → else previous close.
    """
    w = Window.partitionBy("symbol").orderBy("trade_date")
    prev20 = w.rowsBetween(-20, -1)
    hist = (
        bars.where(F.col("trade_date") <= F.lit(day))
        .withColumn("prev_close", F.lag("close_vnd").over(w))
        .withColumn("close_7", F.lag("close_vnd", 7).over(w))
        .withColumn("avg20", F.avg("volume_shares").over(prev20))
        .withColumn("n20", F.count("volume_shares").over(prev20))
        .withColumn("max_prev_close", F.max("close_vnd").over(w.rowsBetween(Window.unboundedPreceding, -1)))
        # ATH = highest high so far; earliest day on ties (max of (high, -day number))
        .withColumn(
            "_ath",
            F.max(F.struct(F.col("high_vnd"), (-F.datediff("trade_date", F.lit("1970-01-01"))).alias("nd"))).over(
                w.rowsBetween(Window.unboundedPreceding, 0)
            ),
        )
    )
    ref = latest_by(refs.where(F.col("trade_date") == F.lit(day)), ["symbol"]).select(
        "symbol", F.round(F.col("basicPrice") * PRICE_UNIT).cast("long").alias("ref_vnd")
    )
    if event_refs is None:
        event_refs = bars.sparkSession.createDataFrame([], "symbol string, event_ref_vnd long")
    ev = event_refs.select("symbol", "event_ref_vnd", F.lit(True).alias("has_event"))
    avg20 = F.when(F.col("n20") >= 5, F.col("avg20"))
    fallback = F.when(F.col("has_event"), F.col("event_ref_vnd")).otherwise(F.col("prev_close"))
    ref_price = F.coalesce(F.col("ref_vnd"), fallback)
    return (
        hist.where(F.col("trade_date") == F.lit(day))
        .join(ref, "symbol", "left")
        .join(ev, "symbol", "left")
        .select(
            "symbol",
            "trade_date",
            "exchange",
            "sector",
            "close_vnd",
            F.round((F.try_divide(F.col("close_vnd"), ref_price) - 1) * 100, 2).alias("pct_change"),
            F.round((F.try_divide(F.col("close_vnd"), F.col("close_7")) - 1) * 100, 2).alias("pct_change_7d"),
            "volume_shares",
            "value_vnd",
            F.round(avg20, 0).alias("avg_volume_20d"),
            F.round(F.try_divide(F.col("volume_shares") / F.lit(fraction), avg20), 2).alias("volume_ratio"),
            (F.col("close_vnd") >= F.coalesce(F.col("max_prev_close"), F.col("close_vnd"))).alias("is_ath"),
            F.col("_ath.high_vnd").alias("ath_vnd"),
            F.date_add(F.lit("1970-01-01").cast("date"), -F.col("_ath.nd")).alias("ath_date"),
        )
    )


def sector_volatility(bars: DataFrame) -> DataFrame:
    """Per sector and day: mean of each stock's 20-session log-return stdev (× √252, %) and 20-session return."""
    w = Window.partitionBy("symbol").orderBy("trade_date")
    w20 = w.rowsBetween(-19, 0)
    per_symbol = (
        bars.where(F.col("sector").isNotNull() & (F.col("close_vnd") > 0))
        .withColumn("lr", F.log(F.try_divide(F.col("close_vnd"), F.lag("close_vnd").over(w))))
        .withColumn("n", F.count("lr").over(w20))
        .withColumn("vol", F.when(F.col("n") == 20, F.stddev_samp("lr").over(w20) * math.sqrt(252) * 100))
        .withColumn("ret", (F.try_divide(F.col("close_vnd"), F.lag("close_vnd", 20).over(w)) - 1) * 100)
        .where(F.col("vol").isNotNull())
    )
    return per_symbol.groupBy("sector", "trade_date").agg(
        F.count("*").cast("int").alias("n_symbols"),
        F.round(F.avg("vol"), 4).alias("volatility_20d"),
        F.round(F.avg("ret"), 4).alias("return_20d"),
    )


# ── jobs ──────────────────────────────────────────────────────────────
def job_sectors(lake: Lake, **_: Any) -> dict:
    df = sector_map(lake.read("bronze.dnse_sectors"), lake.read("bronze.dnse_instruments")).cache()
    lake.write(df, "silver.sector_map")
    mongo = lake.to_mongo(df, "silver.sector_map")
    n = df.count()
    df.unpersist()
    return {"symbols": n, "mongo": mongo}


def job_bars(lake: Lake, since: date | None = None, **_: Any) -> dict:
    """``since`` limits what is written (Delta + Mongo); without it Delta gets everything and Mongo the last
    ``MONGO_BARS_DAYS`` days (the first fill of serving_batch.bars_1d: ``bars --since 2000-01-01``)."""
    df = bars_1d(lake.read("bronze.dnse_bars"), lake.read("silver.sector_map"), since).cache()
    lake.write(df, "gold.bars_1d")
    mongo_since = since or default_since(MONGO_BARS_DAYS)
    mongo = lake.to_mongo(df.where(F.col("trade_date") >= F.lit(mongo_since)), "gold.bars_1d")
    n, last = df.count(), df.agg(F.max("trade_date")).first()[0]
    df.unpersist()
    return {"rows": n, "last_trade_date": str(last), "mongo": mongo, "exports": lake.export_parquet("gold.bars_1d")}


def job_market(lake: Lake, day: date | None = None, **_: Any) -> dict:
    bars = lake.read("gold.bars_1d")
    day = day or bars.agg(F.max("trade_date")).first()[0]
    if day is None:
        return {"rows": 0}
    refs = lake.read("bronze.dnse_refs").where(F.col("trade_date") == F.lit(day))
    names = lake.read("silver.sector_map").select("symbol", "name")
    df = market_snapshot(bars, refs, day, session_fraction(day), ex_date_refs(lake, bars, day))
    df = df.join(names, "symbol", "left").cache()
    lake.write(df, "gold.market_snapshot", replace_where=f"trade_date = '{day.isoformat()}'")
    mongo = lake.to_mongo(df, "gold.market_snapshot")
    n = df.count()
    df.unpersist()
    return {"trade_date": day.isoformat(), "rows": n, "mongo": mongo, "session_fraction": session_fraction(day)}


def ex_date_refs(lake: Lake, bars: DataFrame, day: date) -> DataFrame:
    """Theoretical references for stocks with a price-adjusting event whose ex-date is ``day`` (few rows)."""
    events = [
        r.asDict()
        for r in lake.read("silver.corp_events")
        .where((F.col("ex_date") == F.lit(day)) & F.col("adjusts_price"))
        .select("symbol", "type", "complete", *TERMS)
        .collect()
    ]
    by_symbol: dict[str, list[dict]] = {}
    for e in events:
        by_symbol.setdefault(e["symbol"], []).append(e)
    prev = {
        r.symbol: r.close_vnd
        for r in latest_by(
            bars.where((F.col("trade_date") < F.lit(day)) & F.col("symbol").isin(list(by_symbol) or [""])),
            ["symbol"],
            "trade_date",
        ).collect()
    }
    rows = [(sym, _as_long(session_reference(evs, prev.get(sym))[0])) for sym, evs in by_symbol.items()]
    return lake.spark.createDataFrame(rows, "symbol string, event_ref_vnd long")


def _as_long(v: float | None) -> int | None:
    return None if v is None else round(v)


def job_volatility(lake: Lake, **_: Any) -> dict:
    df = sector_volatility(lake.read("gold.bars_1d")).cache()
    lake.write(df, "gold.sector_volatility")
    n = df.count()
    df.unpersist()
    return {"rows": n, "exports": lake.export_parquet("gold.sector_volatility")}


def job_compact(lake: Lake, retain_hours: int = 168, **_: Any) -> dict:
    """OPTIMIZE (bin-packing the sinks' small files) + VACUUM every existing Delta table declared in contracts."""
    done = {}
    for ds in lake.registry.of_kind("Dataset"):
        if (ds.spec.get("storage") or {}).get("system") != "hdfs-delta" or not lake.exists(ds.name):
            continue
        uri = lake.uri(ds.name)
        metrics = lake.spark.sql(f"OPTIMIZE delta.`{uri}`").first()
        lake.spark.sql(f"VACUUM delta.`{uri}` RETAIN {retain_hours} HOURS")
        m = metrics["metrics"] if metrics else None
        done[ds.name] = {"removed": m["numFilesRemoved"], "added": m["numFilesAdded"]} if m else {}
    return done


JOBS = {
    "sectors": job_sectors,
    "bars": job_bars,
    "market": job_market,
    "volatility": job_volatility,
    "compact": job_compact,
}


def default_since(days: int) -> date:
    return datetime.now(VN).date() - timedelta(days=days)
