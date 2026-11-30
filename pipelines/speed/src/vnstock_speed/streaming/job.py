"""Speed layer (ADR-0005): Spark Structured Streaming on the Kafka topics, one foreachBatch per stream.

    dnse.tick.v1  → silver.tick (Delta, MERGE on event_id) + Mongo serving_rt.tick (TTL) + serving_rt.rt_symbols
    dnse.index.v1 → Mongo serving_rt.rt_index (latest value, breadth, 1-minute series of the session)

Per tick micro-batch: parse with the contract schema → drop redeliveries (event_id) → ``to_silver_tick`` →
quarantine rows failing the row-level ``error`` checks of contracts/rules/quality/silver_tick.yaml to
``ops.deadletter.v1`` (the stream never stops on bad data) → write. Checkpoints under ``lake._checkpoints``:
a restart resumes from the last committed offsets, and MERGE / upserts make a replayed batch harmless.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F  # noqa: N812 (PySpark convention)
from pyspark.sql import types as T  # noqa: N812

from vnstock_batch.jobs.spark_io import SPARK_TYPES, Lake
from vnstock_batch.quality.runner import quarantine_condition, rulesets_for
from vnstock_common.contracts import Contract
from vnstock_common.kafka_io import DEADLETTER_TOPIC
from vnstock_speed.streaming.transform import to_silver_tick

log = logging.getLogger(__name__)
VN = ZoneInfo("Asia/Ho_Chi_Minh")
PRODUCER = "pipelines/speed/streaming"
SECTORS_TTL_S = 3600


def contract_schema(dataset: Contract, extra: dict[str, T.DataType] | None = None) -> T.StructType:
    """Contract columns + raw source fields we use that the contract keeps only as extras (allow_extra_fields)."""
    fields = [T.StructField(f["name"], SPARK_TYPES[f["type"]]) for f in dataset.spec["schema"]]
    names = {f.name for f in fields}
    return T.StructType(fields + [T.StructField(n, t) for n, t in (extra or {}).items() if n not in names])


def parse(kafka_df: DataFrame, schema: T.StructType) -> DataFrame:
    return kafka_df.select(F.from_json(F.col("value").cast("string"), schema).alias("r")).select("r.*")


@dataclass
class Context:
    lake: Lake
    mongo: Any  # pymongo Database serving_rt (or None: no serving copy)
    deadletter: Any  # producer with send(topic, key, value) / flush()
    ttl_days: int = 7
    _sectors: DataFrame | None = None
    _sectors_at: float = 0.0
    counts: dict = field(default_factory=dict)

    def sectors(self) -> DataFrame | None:
        now = datetime.now(UTC).timestamp()
        if self._sectors is None or now - self._sectors_at > SECTORS_TTL_S:
            df = self.lake.read("silver.sector_map").select("symbol", "exchange", "sector")
            self._sectors = df.cache() if df.limit(1).count() else None
            self._sectors_at = now
        return self._sectors


def _dead(ctx: Context, rows: list[dict], reason: str) -> None:
    now = datetime.now(UTC).isoformat()
    for r in rows:
        ctx.deadletter.send(
            DEADLETTER_TOPIC,
            key="dnse.tick.v1",
            value={
                "source_topic": "dnse.tick.v1",
                "dataset": "silver.tick",
                "producer": PRODUCER,
                "errors": [reason],
                "payload": r,
                "at": now,
            },  # fmt: skip
        )
    ctx.deadletter.flush()


def process_ticks(batch: DataFrame, batch_id: int, ctx: Context) -> dict:
    """One micro-batch of parsed bronze ticks → quarantine / silver.tick / Mongo views. Returns counts."""
    ticks = batch.where(F.col("event_id").isNotNull()).dropDuplicates(["event_id"])
    silver = to_silver_tick(ticks, ctx.sectors()).cache()
    (rules,) = rulesets_for(ctx.lake.registry, "silver.tick") or [None]
    ok = quarantine_condition(rules) if rules else F.lit(True)
    bad_rows = [json.loads(r) for r in silver.where(~ok).toJSON().collect()]
    if bad_rows:
        _dead(ctx, bad_rows, "silver_tick quality (row-level error checks)")
    good = silver.where(ok)
    n = good.count()
    if n:
        ctx.lake.write(good, "silver.tick")
        if ctx.mongo is not None:
            ctx.lake.to_mongo(good, "silver.tick")
            upsert_symbols(ctx.mongo, good)
    silver.unpersist()
    out = {"batch": batch_id, "ticks": n, "quarantined": len(bad_rows)}
    log.info("tick batch %s", out)
    return out


def latest_per(df: DataFrame, key: str, order: str) -> DataFrame:
    w = Window.partitionBy(key).orderBy(F.col(order).desc())
    return df.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")


def upsert_symbols(db: Any, silver: DataFrame) -> int:
    """serving_rt.rt_symbols: latest tick per symbol (never moves back in time when batches arrive late)."""
    from pymongo import UpdateOne

    cols = ["symbol", "exchange", "sector", "ts", "match_price_vnd", "ref_price_vnd", "ceiling_price_vnd",
            "floor_price_vnd", "pct_change", "total_volume_shares", "total_value_vnd"]  # fmt: skip
    rows = latest_per(silver, "symbol", "ts").select(*cols).collect()
    now = datetime.now(UTC)
    ops = []
    for r in rows:
        doc = r.asDict()
        doc["ts"] = _utc(doc["ts"])
        ops.append(
            UpdateOne(
                {"_id": doc["symbol"], "$or": [{"ts": {"$lt": doc["ts"]}}, {"ts": {"$exists": False}}]},
                {"$set": {**doc, "as_of": now}},
                upsert=True,
            )
        )
    return _bulk_ignore_dupes(db["rt_symbols"], ops)


def _bulk_ignore_dupes(coll: Any, ops: list) -> int:
    """Upserts guarded by a ts filter raise DuplicateKey when the stored doc is newer — that is the intended no-op."""
    from pymongo.errors import BulkWriteError

    if not ops:
        return 0
    try:
        res = coll.bulk_write(ops, ordered=False)
        return res.upserted_count + res.modified_count
    except BulkWriteError as e:
        if any(w.get("code") != 11000 for w in e.details.get("writeErrors", [])):
            raise
        return e.details.get("nUpserted", 0) + e.details.get("nModified", 0)


def _utc(ts: datetime | None) -> datetime | None:
    """Spark collects timestamps as naive datetimes in the session time zone (Asia/Ho_Chi_Minh)."""
    if ts is None:
        return None
    return (ts.replace(tzinfo=VN) if ts.tzinfo is None else ts).astimezone(UTC)


BREADTH = {
    "up": "fluctuationUpIssueCount",
    "down": "fluctuationDownIssueCount",
    "flat": "fluctuationSteadinessIssueCount",
    "ceiling": "fluctuationUpperLimitIssueCount",
    "floor": "fluctuationLowerLimitIssueCount",
}


def process_index(batch: DataFrame, batch_id: int, db: Any) -> int:
    """serving_rt.rt_index: latest value/change/breadth per index + its 1-minute series for the current session."""
    from pymongo import UpdateOne

    if db is None:
        return 0
    rows = [r.asDict() for r in batch.where(F.col("index_name").isNotNull()).collect()]
    rows.sort(key=lambda r: r.get("transactTime") or datetime.min)
    latest: dict[str, dict] = {}
    ops = []
    for r in rows:
        ts = _utc(r.get("transactTime"))
        if ts is None:
            continue
        vn = ts.astimezone(VN)
        day, minute = vn.date().isoformat(), vn.strftime("%H:%M")
        ops.append(UpdateOne({"_id": r["index_name"], "day": {"$ne": day}}, {"$set": {"day": day, "series_1m": {}}}))
        ops.append(
            UpdateOne(
                {"_id": r["index_name"]},
                {"$set": {f"series_1m.{minute}": r.get("valueIndexes"), "day": day}},
                upsert=True,
            )
        )
        latest[r["index_name"]] = {**r, "ts": ts}
    for name, r in latest.items():
        doc = {"value": r.get("valueIndexes"), "change": r.get("changedValue"), "pct": r.get("changedRatio"),
               "prior": r.get("priorValueIndexes"), "breadth": {k: r.get(f) for k, f in BREADTH.items()},
               "ts": r["ts"], "as_of": datetime.now(UTC)}  # fmt: skip
        ops.append(
            UpdateOne({"_id": name, "$or": [{"ts": {"$lt": r["ts"]}}, {"ts": {"$exists": False}}]}, {"$set": doc})
        )
    if ops:
        _bulk_ignore_dupes(db["rt_index"], ops)
    return len(latest)


def ensure_indexes(db: Any, ttl_days: int) -> None:
    """TTL on serving_rt.tick (contract: serving retention 7 days) + lookups by symbol/time."""
    db["tick"].create_index("ts", name="ttl_ts", expireAfterSeconds=ttl_days * 86400)
    db["tick"].create_index([("symbol", 1), ("ts", -1)])


def start(lake: Lake, ctx: Context, settings: dict) -> list:
    """Start both streaming queries; returns them (the caller awaits termination)."""
    spark = lake.spark
    k = settings["kafka"]
    trigger = settings["speed"]["trigger_interval"]
    checkpoints = lake.root + "/" + settings["lake"]["checkpoints"].lstrip("/")
    reg = lake.registry

    def source(topic: str) -> DataFrame:
        return (
            spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", k["bootstrap"])
            .option("subscribe", topic)
            .option("startingOffsets", "earliest")
            .option("failOnDataLoss", "false")  # 7-day retention: a long outage must not wedge the stream
            .option("maxOffsetsPerTrigger", settings["speed"].get("max_offsets_per_trigger", 20000))
            .load()
        )

    tick_schema = contract_schema(reg.dataset("bronze.dnse_tick"), {"marketId": T.StringType()})
    index_extra = {f: T.LongType() for f in BREADTH.values()} | {
        "changedValue": T.DoubleType(),
        "priorValueIndexes": T.DoubleType(),
    }
    ticks = (
        parse(source("dnse.tick.v1"), tick_schema)
        .writeStream.queryName("speed_tick")
        .foreachBatch(lambda df, i: process_ticks(df, i, ctx))
        .option("checkpointLocation", f"{checkpoints}/speed_tick")
        .trigger(processingTime=trigger)
        .start()
    )
    index = (
        parse(source("dnse.index.v1"), contract_schema(reg.dataset("bronze.dnse_index"), index_extra))
        .writeStream.queryName("speed_index")
        .foreachBatch(lambda df, i: process_index(df, i, ctx.mongo))
        .option("checkpointLocation", f"{checkpoints}/speed_index")
        .trigger(processingTime=trigger)
        .start()
    )
    return [ticks, index]
