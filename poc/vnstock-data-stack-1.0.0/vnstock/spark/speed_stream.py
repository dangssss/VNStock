"""Speed layer: Spark Structured Streaming đọc Kafka (dnse.tick, dnse.index, dnse.secdef, predictions).

Các truy vấn có trạng thái trên event time (trigger SPEED_TRIGGER_SECONDS, mặc định 5 giây):
  bars_1m   nến 1 phút theo mã (tumbling 1 phút, watermark 2 phút)          -> rt_bars_1m
  day       trạng thái phiên theo mã (cửa sổ 1 ngày, watermark 1 giờ)      -> rt_symbols + phát hiện cảnh báo
  index_day chỉ số theo ngày; index_1m: chỉ số theo phút                   -> rt_index, rt_index_1m
  refs      giá tham chiếu chính thức trong ngày (secdef)                  -> rt_refs
  preds     dự báo mới nhất theo mã (ml-prediction)                        -> rt_predictions
Ghi MongoDB trong foreachBatch (mỗi lô chỉ vài nghìn dòng tổng hợp). Cảnh báo mới -> Mongo `alerts` + Kafka `alerts`.
Checkpoint trong CHECKPOINT_DIR: khởi động lại tiếp tục đúng offset và trạng thái.

    spark-submit --master local[2] --jars <kafka jars> vnstock/spark/speed_stream.py
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import sys
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F  # noqa: N812 - conventional PySpark alias
from pyspark.sql import types as T  # noqa: N812 - conventional PySpark alias

log = logging.getLogger("vnstock.speed_stream")
UTC = dt.UTC
TOPICS = "dnse.tick,dnse.index,dnse.secdef,predictions"
_D, _S = T.DoubleType(), T.StringType()
DATA = T.StructType(
    [
        T.StructField(n, t)
        for n, t in [
            ("symbol", _S),
            ("matchPrice", _D),
            ("matchQtty", _D),
            ("totalVolumeTraded", _D),
            ("grossTradeAmount", _D),
            ("highestPrice", _D),
            ("lowestPrice", _D),
            ("openPrice", _D),
            ("time", _S),
            ("indexName", _S),
            ("valueIndexes", _D),
            ("priorValueIndexes", _D),
            ("fluctuationUpIssueCount", _D),
            ("fluctuationDownIssueCount", _D),
            ("fluctuationSteadinessIssueCount", _D),
            ("fluctuationUpperLimitIssueCount", _D),
            ("fluctuationLowerLimitIssueCount", _D),
            ("transactTime", _S),
            ("basicPrice", _D),
            ("ceilingPrice", _D),
            ("floorPrice", _D),
            ("pred_vol", _D),
            ("pred_vol_sector", _D),
            ("sector", _S),
            ("model_version", _S),
            ("horizon_days", _D),
            ("as_of", _S),
        ]
    ]
)
ENVELOPE = T.StructType(
    [
        T.StructField("source", _S),
        T.StructField("received_at", _S),
        T.StructField("ref_price", _D),
        T.StructField("data", DATA),
    ]
)


def ts(col: str):
    """Thời gian DNSE: epoch (giây/mili/micro/nano) hoặc chuỗi ISO (không múi giờ thì hiểu là giờ VN)."""
    c = F.col(col)
    x = c.cast("double")
    seconds = F.when(x > 1e17, x / 1e9).when(x > 1e14, x / 1e6).when(x > 1e11, x / 1e3).otherwise(x)
    return F.when(x.isNotNull(), F.timestamp_seconds(seconds)).otherwise(F.to_timestamp(c))


def parse(raw: DataFrame) -> DataFrame:
    return raw.select("topic", F.from_json(F.col("value").cast("string"), ENVELOPE).alias("e"))


def ticks(p: DataFrame) -> DataFrame:
    return (
        p.where("topic = 'dnse.tick'")
        .select(
            F.col("e.data.symbol").alias("symbol"),
            F.col("e.data.matchPrice").alias("price"),
            F.col("e.data.matchQtty").alias("qty"),
            F.col("e.data.totalVolumeTraded").alias("cum_vol"),
            F.col("e.data.grossTradeAmount").alias("cum_val"),
            F.col("e.data.highestPrice").alias("hi"),
            F.col("e.data.lowestPrice").alias("lo"),
            F.col("e.data.openPrice").alias("op"),
            F.col("e.ref_price").alias("ref"),
            F.coalesce(ts("e.data.time"), ts("e.received_at")).alias("event_time"),
        )
        .where("symbol IS NOT NULL AND price IS NOT NULL AND event_time IS NOT NULL")
    )


def indexes(p: DataFrame) -> DataFrame:
    d = "e.data."
    return (
        p.where("topic = 'dnse.index'")
        .select(
            F.col(d + "indexName").alias("index"),
            F.col(d + "valueIndexes").alias("value"),
            F.col(d + "priorValueIndexes").alias("prior"),
            F.col(d + "fluctuationUpIssueCount").alias("up"),
            F.col(d + "fluctuationDownIssueCount").alias("down"),
            F.col(d + "fluctuationSteadinessIssueCount").alias("flat"),
            F.col(d + "fluctuationUpperLimitIssueCount").alias("ceil"),
            F.col(d + "fluctuationLowerLimitIssueCount").alias("floor"),
            F.col(d + "totalVolumeTraded").alias("cum_vol"),
            F.col(d + "grossTradeAmount").alias("cum_val"),
            F.coalesce(ts(d + "transactTime"), ts(d + "time"), ts("e.received_at")).alias("event_time"),
        )
        .where("index IS NOT NULL AND value IS NOT NULL AND event_time IS NOT NULL")
    )


def bars_1m(t: DataFrame) -> DataFrame:
    return (
        t.withWatermark("event_time", "2 minutes")
        .groupBy(F.window("event_time", "1 minute").alias("w"), "symbol")
        .agg(
            F.min_by("price", "event_time").alias("o"),
            F.max("price").alias("h"),
            F.min("price").alias("l"),
            F.max_by("price", "event_time").alias("c"),
            F.max("cum_vol").alias("vol_end"),
            F.min(F.col("cum_vol") - F.coalesce("qty", F.lit(0.0))).alias("vol_start"),
            F.count(F.lit(1)).alias("trades"),
        )
        .select("symbol", F.unix_micros("w.start").alias("t_us"), "o", "h", "l", "c", "vol_end", "vol_start", "trades")
    )


def day_state(t: DataFrame) -> DataFrame:
    return (
        t.withWatermark("event_time", "1 hour")
        .groupBy(F.window("event_time", "1 day").alias("d"), "symbol")
        .agg(
            F.max_by("price", "event_time").alias("price"),
            F.unix_micros(F.max("event_time")).alias("as_of_us"),
            F.max("cum_vol").alias("cum_vol"),
            F.max("cum_val").alias("cum_val"),
            F.count(F.lit(1)).alias("trades"),
            F.min_by(F.coalesce("op", "price"), "event_time").alias("open"),
            F.max(F.greatest("hi", "price")).alias("high"),
            F.min(F.least("lo", "price")).alias("low"),
            F.max_by("ref", "event_time").alias("ref"),
        )
    )


def index_day(i: DataFrame) -> DataFrame:
    return (
        i.withWatermark("event_time", "1 hour")
        .groupBy(F.window("event_time", "1 day").alias("d"), "index")
        .agg(
            *[
                F.max_by(c, "event_time").alias(c)
                for c in ("value", "prior", "up", "down", "flat", "ceil", "floor", "cum_vol", "cum_val")
            ],
            F.unix_micros(F.max("event_time")).alias("as_of_us"),
        )
    )


def index_1m(i: DataFrame) -> DataFrame:
    return (
        i.withWatermark("event_time", "2 minutes")
        .groupBy(F.window("event_time", "1 minute").alias("w"), "index")
        .agg(F.max_by("value", "event_time").alias("v"))
        .select("index", F.unix_micros("w.start").alias("t_us"), "v")
    )


def refs(p: DataFrame) -> DataFrame:
    return (
        p.where("topic = 'dnse.secdef'")
        .select(
            F.col("e.data.symbol").alias("symbol"),
            F.col("e.data.basicPrice").alias("ref"),
            F.col("e.data.ceilingPrice").alias("ceiling"),
            F.col("e.data.floorPrice").alias("floor"),
            F.coalesce(ts("e.data.time"), ts("e.received_at")).alias("event_time"),
        )
        .where("symbol IS NOT NULL AND ref IS NOT NULL")
        .select("*", F.unix_micros("event_time").alias("t_us"))
        .drop("event_time")
    )


def preds(p: DataFrame) -> DataFrame:
    d = "e.data."
    return (
        p.where("topic = 'predictions'")
        .select(
            F.col(d + "symbol").alias("symbol"),
            F.col(d + "pred_vol").alias("pred_vol"),
            F.col(d + "pred_vol_sector").alias("pred_vol_sector"),
            F.col(d + "sector").alias("sector"),
            F.col(d + "model_version").alias("model_version"),
            F.col(d + "horizon_days").alias("horizon_days"),
            F.col(d + "as_of").alias("as_of"),
        )
        .where("symbol IS NOT NULL")
    )


def _t(us) -> dt.datetime | None:
    return dt.datetime.fromtimestamp(us / 1e6, UTC) if us is not None else None


class MongoSinks:
    """foreachBatch: gom kết quả từng lô (nhỏ) về driver rồi ghi MongoDB; cảnh báo mới đẩy vào Kafka `alerts`."""

    def __init__(self, cfg, db, publish=None, context_ttl: float = 300, clock=time.monotonic):
        self.cfg, self.db, self.publish, self.ttl, self.clock = cfg, db, publish, context_ttl, clock
        self._ctx, self._ctx_at = {}, -1e9

    def context(self) -> dict:
        """Số liệu batch theo mã (sàn, KL TB 20 phiên, ATH) + dự báo + giá tham chiếu; làm mới mỗi 5 phút."""
        if self.clock() - self._ctx_at > self.ttl:
            ctx = {
                d["_id"]: {
                    "exchange": d.get("exchange"),
                    "avg_vol_20": d.get("avg_vol_20"),
                    "ath": d.get("ath"),
                    "ath_star": d.get("ath_star"),
                    "close": d.get("close"),
                }
                for d in self.db.batch_snapshot.find(
                    {}, {"exchange": 1, "avg_vol_20": 1, "ath": 1, "ath_star": 1, "close": 1}
                )
            }
            for p in self.db.rt_predictions.find({}, {"pred_vol": 1}):
                ctx.setdefault(p["_id"], {})["pred_vol"] = p.get("pred_vol")
            self._ctx, self._ctx_at = ctx, self.clock()
        return self._ctx

    def _upsert(self, coll: str, docs: list[dict]) -> int:
        from pymongo import ReplaceOne

        if docs:
            self.db[coll].bulk_write([ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs], ordered=False)
        return len(docs)

    def bars(self, df: DataFrame, batch_id: int) -> None:
        from ..timeutil import session_date, trading_minute

        qty, docs = self.cfg.tick_qty_unit, []
        for r in df.collect():
            t = _t(r.t_us)
            docs.append(
                {
                    "_id": f"{r.symbol}:{r.t_us // 1_000_000}",
                    "symbol": r.symbol,
                    "t": t,
                    "date": session_date(t),
                    "minute": trading_minute(t),
                    "o": r.o,
                    "h": r.h,
                    "l": r.l,
                    "c": r.c,
                    "vol_end": (r.vol_end or 0) * qty,
                    "v": max(((r.vol_end or 0) - (r.vol_start or 0)) * qty, 0),
                    "trades": r.trades,
                }
            )
        self._upsert("rt_bars_1m", docs)

    def day(self, df: DataFrame, batch_id: int) -> None:
        from ..alerts import symbol_alerts
        from ..timeutil import now, session_date, trading_minute

        rows = df.collect()
        if not rows:
            return
        ctx = self.context()
        official = {d["_id"]: d.get("ref") for d in self.db.rt_refs.find({}, {"ref": 1})}
        docs, alerts = [], []
        for r in rows:
            as_of = _t(r.as_of_us)
            c = ctx.get(r.symbol, {})
            ref = official.get(r.symbol) or r.ref or c.get("close")
            doc = {
                "_id": r.symbol,
                "symbol": r.symbol,
                "date": session_date(as_of),
                "price": r.price,
                "ref": ref,
                "pct": (r.price / ref - 1) if ref else None,
                "change": (r.price - ref) if ref else None,
                "open": r.open,
                "high": r.high,
                "low": r.low,
                "volume": (r.cum_vol or 0) * self.cfg.tick_qty_unit,
                "value": (r.cum_val or 0) * self.cfg.amount_unit_vnd,
                "trades": r.trades,
                "as_of": as_of,
                "updated_at": now(),
            }
            docs.append(doc)
            alerts += symbol_alerts(doc, c, self.cfg.alert_pct, self.cfg.alert_volume_x, trading_minute(as_of))
        today = max(d["date"] for d in docs)
        self._upsert("rt_symbols", [d for d in docs if d["date"] == today])  # bỏ trạng thái muộn của ngày cũ
        self.emit([a for a in alerts if a["date"] == today])

    def emit(self, alerts: list[dict]) -> list[dict]:
        """Ghi cảnh báo với _id cố định: trùng thì Mongo từ chối, chỉ cảnh báo mới được đẩy sang Kafka."""
        from pymongo.errors import BulkWriteError

        if not alerts:
            return []
        new_ids = {a["_id"] for a in alerts}
        try:
            self.db.alerts.insert_many(alerts, ordered=False)
        except BulkWriteError as exc:
            new_ids -= {alerts[e["index"]]["_id"] for e in exc.details.get("writeErrors", []) if e.get("code") == 11000}
        fresh = [a for a in alerts if a["_id"] in new_ids]
        if fresh and self.publish:
            for a in fresh:
                self.publish("alerts", a)
        return fresh

    def index_day(self, df: DataFrame, batch_id: int) -> None:
        from ..alerts import index_alerts
        from ..timeutil import now, session_date

        docs = []
        for r in df.collect():
            as_of = _t(r.as_of_us)
            docs.append(
                {
                    "_id": r["index"],
                    "index": r["index"],
                    "date": session_date(as_of),
                    "value": r.value,
                    "prior": r.prior,
                    "change": (r.value - r.prior) if r.prior else None,
                    "pct": (r.value / r.prior - 1) if r.prior else None,
                    "advances": r.up,
                    "declines": r.down,
                    "unchanged": r.flat,
                    "ceiling": r.ceil,
                    "floor": r.floor,
                    "volume": (r.cum_vol or 0) * self.cfg.tick_qty_unit if r.cum_vol is not None else None,
                    "value_traded": (r.cum_val or 0) * self.cfg.amount_unit_vnd if r.cum_val is not None else None,
                    "as_of": as_of,
                    "updated_at": now(),
                }
            )
        if docs:
            today = max(d["date"] for d in docs)
            self._upsert("rt_index", [d for d in docs if d["date"] == today])
            self.emit([a for d in docs if d["date"] == today for a in index_alerts(d)])

    def index_1m(self, df: DataFrame, batch_id: int) -> None:
        from ..timeutil import session_date, trading_minute

        docs = []
        for r in df.collect():
            t = _t(r.t_us)
            docs.append(
                {
                    "_id": f"{r['index']}:{r.t_us // 1_000_000}",
                    "index": r["index"],
                    "t": t,
                    "date": session_date(t),
                    "minute": trading_minute(t),
                    "v": r.v,
                }
            )
        self._upsert("rt_index_1m", docs)

    def refs(self, df: DataFrame, batch_id: int) -> None:
        from ..timeutil import session_date

        latest = {}
        for r in df.collect():
            if r.symbol not in latest or r.t_us >= latest[r.symbol].t_us:
                latest[r.symbol] = r
        self._upsert(
            "rt_refs",
            [
                {"_id": s, "ref": r.ref, "ceiling": r.ceiling, "floor": r.floor, "date": session_date(_t(r.t_us))}
                for s, r in latest.items()
            ],
        )

    def preds(self, df: DataFrame, batch_id: int) -> None:
        from ..timeutil import now

        self._upsert("rt_predictions", [{**r.asDict(), "_id": r.symbol, "updated_at": now()} for r in df.collect()])
        self._ctx_at = -1e9  # dự báo mới: làm mới ngữ cảnh cảnh báo


def start(raw: DataFrame, sinks: MongoSinks, checkpoint: str, trigger: dict | None = None) -> list:
    """Khởi chạy 6 truy vấn streaming trên cùng một nguồn; trả về danh sách StreamingQuery."""
    p = parse(raw)
    t, i = ticks(p), indexes(p)
    plan = [
        ("bars_1m", bars_1m(t), "update", sinks.bars),
        ("day", day_state(t), "update", sinks.day),
        ("index_day", index_day(i), "update", sinks.index_day),
        ("index_1m", index_1m(i), "update", sinks.index_1m),
        ("refs", refs(p), "append", sinks.refs),
        ("preds", preds(p), "append", sinks.preds),
    ]
    queries = []
    for name, df, mode, fn in plan:
        w = (
            df.writeStream.queryName(name)
            .outputMode(mode)
            .foreachBatch(fn)
            .option("checkpointLocation", f"{checkpoint}/{name}")
        )
        queries.append((w.trigger(**trigger) if trigger else w).start())
    return queries


def build_spark(cfg, app: str = "vnstock-speed") -> SparkSession:
    return (
        SparkSession.builder.appName(app)
        .master(os.environ.get("SPARK_MASTER", "local[2]"))
        .config("spark.sql.session.timeZone", "Asia/Ho_Chi_Minh")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.streaming.stateStore.stateSchemaCheck", "true")
        .config("spark.ui.port", "4040")
        .getOrCreate()
    )


def main() -> None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from vnstock import bus, config
    from vnstock import db as dbm

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # worker cùng phiên bản Python với driver
    cfg = config.load()
    spark = build_spark(cfg)
    producer = bus.producer(cfg)
    sinks = MongoSinks(cfg, dbm.connect(cfg), publish=lambda topic, a: producer.send(topic, key=a["symbol"], value=a))
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", cfg.kafka_bootstrap)
        .option("subscribe", TOPICS)
        .option("startingOffsets", os.environ.get("SPEED_STARTING_OFFSETS", "latest"))
        .option("failOnDataLoss", "false")
        .option("maxOffsetsPerTrigger", int(os.environ.get("SPEED_MAX_OFFSETS", "200000")))
        .load()
    )
    start(raw, sinks, cfg.checkpoint_dir, {"processingTime": f"{cfg.speed_trigger_seconds} seconds"})
    log.info("Speed layer đang chạy: %s, trigger %d giây", TOPICS, cfg.speed_trigger_seconds)
    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
