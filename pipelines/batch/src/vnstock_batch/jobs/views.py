"""Batch views (Spark): pure DataFrame transforms + the jobs that read/write them through ``Lake``.

Lambda rule: a view is a function of ALL raw data, recomputed
(not incremented), and the latest ingest of a bar wins (DNSE adjusts history after ex-dates).

    sectors     bronze.dnse_sectors ⋈ bronze.dnse_instruments            → silver.sector_map (+ Mongo sectors)
    bars        bronze.dnse_bars (1D, stocks) ⋈ silver.sector_map         → gold.bars_1d (+ Parquet export)
    market      gold.bars_1d + bronze.dnse_refs of the day               → gold.market_snapshot (+ Mongo)
    volatility  gold.bars_1d                                              → gold.sector_volatility (+ Parquet export)
    compact     every Delta table in contracts                            → OPTIMIZE + VACUUM (7 days)
    reconcile   silver.tick (speed) vs gold.bars_1d (batch) of a day      → serving_batch.dq_runs (+ #stock-ops)

Units: bronze keeps DNSE units (price in thousand VND); gold is in VND / shares (docs/02-data-layer §3).
ATH, 20-day volume and the session summary are columns of gold.market_snapshot; ``refs`` is read directly from bronze.
"""

from __future__ import annotations

import json
import logging
import math
import os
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
MONGO_BARS_INDEXES = [["symbol", "trade_date"], ["trade_date"]]  # chart of one symbol · 7-day volume of the market
BAR = ["open_vnd", "high_vnd", "low_vnd", "close_vnd", "volume_shares"]


def latest_by(df: DataFrame, keys: list[str], order: str = "ingest_time", *ties: str) -> DataFrame:
    """One row per ``keys``: the highest ``order``, then the highest of each ``ties`` column."""
    w = Window.partitionBy(*keys).orderBy(*(F.col(c).desc_nulls_last() for c in (order, *ties)))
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
    """bronze.dnse_bars → one daily bar per (stock, trade_date) in VND, latest ingest wins, % vs previous close.

    When DNSE moved its daily stamp from 07:00 to 09:00 (27/12/2022, 07/04 and 10/04/2023) it returned both bars in one
    answer, so with one ``ingest_time``: the larger volume is the full session, 09:00 on a tie.
    """
    daily = bars.where((F.col("resolution") == "1D") & (F.col("asset_type") == "STOCK"))
    b = latest_by(daily, ["symbol", "trade_date"], "ingest_time", "volume", "bar_time")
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


def rewritten_symbols(new: DataFrame, old: DataFrame) -> list[str]:
    """Symbols whose daily bars in ``new`` are not the ones in ``old``: DNSE rescales a whole history after an ex-date
    (rest_ingest pulls it again), or the symbol is new. One order-free hash per symbol, cheaper than joining all bars.
    """

    def seal(df: DataFrame, name: str) -> DataFrame:
        return df.groupBy("symbol").agg(F.bit_xor(F.xxhash64("trade_date", *BAR)).alias(name))

    both = seal(new, "new").join(seal(old, "old"), "symbol", "left")
    return sorted(r.symbol for r in both.where(~F.col("new").eqNullSafe(F.col("old"))).select("symbol").collect())


def job_bars(lake: Lake, since: date | None = None, **_: Any) -> dict:
    """``since`` limits what is written (Delta + Mongo). Without it Delta gets everything and Mongo the last
    ``MONGO_BARS_DAYS`` days plus the full history of every symbol whose older bars changed: the price chart reads all
    days from Mongo, a rescaled history left on the old scale would show a jump that never happened."""
    df = bars_1d(lake.read("bronze.dnse_bars"), lake.read("silver.sector_map"), since).cache()
    older = F.col("trade_date") < F.lit(since or default_since(MONGO_BARS_DAYS))
    rewritten = []
    if since is None:  # compared before gold is replaced
        rewritten = rewritten_symbols(df.where(older), lake.read("gold.bars_1d").where(older))
    lake.write(df, "gold.bars_1d")
    mongo = lake.to_mongo(df.where(~older | F.col("symbol").isin(rewritten)), "gold.bars_1d", MONGO_BARS_INDEXES)
    n, last = df.count(), df.agg(F.max("trade_date")).first()[0]
    df.unpersist()
    exports = lake.export_parquet("gold.bars_1d")
    counts = {"rows": n, "last_trade_date": str(last), "mongo": mongo, "rewritten": len(rewritten)}
    log.info("bars: history rewritten for %d symbols %s", len(rewritten), rewritten[:20])
    return {**counts, "exports": exports}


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


def speed_vs_batch(ticks: DataFrame, bars: DataFrame, day: date, price_tol_pct: float, volume_tol_pct: float):
    """Lambda check for ``day``: last speed-layer tick (silver.tick) vs the batch daily bar (gold.bars_1d), per symbol
    present in both. A row is a mismatch when close or volume differ by more than the tolerances (in %)."""
    t = ticks.where(F.col("trade_date") == F.lit(day))
    w = Window.partitionBy("symbol").orderBy(F.col("ts").desc(), F.col("ingest_time").desc())
    rt = (
        t.withColumn("_rn", F.row_number().over(w))
        .groupBy("symbol")
        .agg(
            F.max(F.when(F.col("_rn") == 1, F.col("match_price_vnd"))).alias("rt_close_vnd"),
            F.max("total_volume_shares").alias("rt_volume_shares"),
        )
    )
    b = bars.where(F.col("trade_date") == F.lit(day)).select("symbol", "close_vnd", "volume_shares")

    def diff_pct(a: str, ref: str):
        return F.when(F.col(ref) > 0, F.abs(F.col(a) - F.col(ref)) / F.col(ref) * 100)

    return (
        rt.join(b, "symbol")
        .withColumn("close_diff_pct", diff_pct("rt_close_vnd", "close_vnd"))
        .withColumn("volume_diff_pct", diff_pct("rt_volume_shares", "volume_shares"))
        .withColumn(
            "mismatch",
            (F.coalesce(F.col("close_diff_pct"), F.lit(0.0)) > price_tol_pct)
            | (F.coalesce(F.col("volume_diff_pct"), F.lit(0.0)) > volume_tol_pct),
        )
    )


def job_reconcile(lake: Lake, day: date | None = None, **_: Any) -> dict:
    """Compare speed vs batch for ``day`` (default: latest trade_date in gold.bars_1d) → serving_batch.dq_runs, and
    #stock-ops when the mismatch ratio is above batch.reconcile.alert_ratio. Observability only: never fails."""
    cfg = {"price_tol_pct": 0.5, "volume_tol_pct": 5.0, "alert_ratio": 0.05}
    cfg |= lake.settings["batch"].get("reconcile", {})
    if not (lake.exists("silver.tick") and lake.exists("gold.bars_1d")):
        return {"skipped": "silver.tick or gold.bars_1d missing"}
    bars = lake.read("gold.bars_1d")
    day = day or bars.agg(F.max("trade_date")).first()[0]
    if day is None:
        return {"skipped": "no bars"}
    df = speed_vs_batch(lake.read("silver.tick"), bars, day, cfg["price_tol_pct"], cfg["volume_tol_pct"]).cache()
    compared, bad = df.count(), df.where("mismatch").count()
    worst = [
        r.asDict()
        for r in df.where("mismatch")
        .orderBy(F.col("close_diff_pct").desc_nulls_last())
        .select("symbol", "rt_close_vnd", "close_vnd", "close_diff_pct", "rt_volume_shares", "volume_shares")
        .limit(10)
        .collect()
    ]
    df.unpersist()
    ratio = bad / compared if compared else 0.0
    passed = ratio <= cfg["alert_ratio"]
    result = {"trade_date": day.isoformat(), "compared": compared, "mismatches": bad, "ratio": round(ratio, 4)}
    _save_reconcile(lake.settings, {**result, "passed": passed, "worst": worst, "tolerances": cfg})
    if not passed:
        from vnstock_common.slack import ops_alert

        ops_alert(
            f"⚠️ Đối soát speed↔batch {day}: {bad}/{compared} mã lệch",
            top=", ".join(f"{w['symbol']} {w['close_diff_pct']:.2f}%" for w in worst[:5] if w["close_diff_pct"]),
        )
    return {**result, "passed": passed}


def _save_reconcile(settings: dict, doc: dict) -> None:
    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    if not uri:
        return
    from pymongo import MongoClient

    db = settings["serving"]["mongo"]["databases"]["batch"]
    record = {"dataset": "reconcile.speed_vs_batch", "at": datetime.now(ZoneInfo("UTC")), **doc}  # UTC như quality
    with MongoClient(uri, serverSelectionTimeoutMS=10_000) as client:
        client[db]["dq_runs"].insert_one(json.loads(json.dumps(record, default=str)))


JOBS = {
    "sectors": job_sectors,
    "bars": job_bars,
    "market": job_market,
    "volatility": job_volatility,
    "compact": job_compact,
    "reconcile": job_reconcile,
}


def default_since(days: int) -> date:
    return datetime.now(VN).date() - timedelta(days=days)
