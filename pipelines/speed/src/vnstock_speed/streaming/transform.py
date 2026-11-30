"""bronze.dnse_tick → silver.tick: standard units (VND, shares), % vs reference, exchange + sector.

The same DataFrame function serves the stream (every micro-batch) and a batch recompute from bronze (Lambda): one
definition of silver.tick. Units follow ``producer_dnse.messages.unit_fields`` (verified 25/11/2026): price in
thousand VND, tick quantities in lots of 10 shares, traded value in billion VND.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F  # noqa: N812 (PySpark convention)

PRICE_UNIT = 1_000
TICK_LOT = 10
BILLION = 1_000_000_000
EXCHANGES = {"STO": "HOSE", "STX": "HNX", "UPX": "UPCOM"}


def _vnd(col: str) -> F.Column:
    return F.round(F.col(col) * PRICE_UNIT).cast("long")


def to_silver_tick(ticks: DataFrame, sectors: DataFrame | None = None) -> DataFrame:
    """Bronze tick rows (contract columns, maybe ``marketId`` from the raw message) → silver.tick columns."""
    market = F.col("marketId") if "marketId" in ticks.columns else F.lit(None)
    exchange = F.lit(None).cast("string")
    for mid, name in EXCHANGES.items():
        exchange = F.when(market == mid, name).otherwise(exchange)
    out = ticks.select(
        "event_id",
        "symbol",
        exchange.alias("_exchange"),
        F.col("time").alias("ts"),
        "trade_date",
        _vnd("matchPrice").alias("match_price_vnd"),
        (F.col("matchQtty") * TICK_LOT).cast("long").alias("match_volume_shares"),
        (F.col("totalVolumeTraded") * TICK_LOT).cast("long").alias("total_volume_shares"),
        F.round(F.col("grossTradeAmount") * BILLION).cast("long").alias("total_value_vnd"),
        _vnd("ref_price").alias("ref_price_vnd"),
        _vnd("ceiling_price").alias("ceiling_price_vnd"),
        _vnd("floor_price").alias("floor_price_vnd"),
        "ingest_time",
    ).withColumn("pct_change", F.round((F.col("match_price_vnd") / F.col("ref_price_vnd") - 1) * 100, 2))
    if sectors is None:
        return (
            out.withColumn("exchange", F.col("_exchange"))
            .withColumn("sector", F.lit(None).cast("string"))
            .drop("_exchange")
        )
    sm = sectors.select("symbol", F.col("exchange").alias("_sm_exchange"), "sector")
    return (
        out.join(F.broadcast(sm), "symbol", "left")
        .withColumn("exchange", F.coalesce("_sm_exchange", "_exchange"))
        .drop("_exchange", "_sm_exchange")
    )
