"""Kafka → bronze Delta on HDFS (replaces archive/v1-poc:pipeline/sink_hdfs.py + webhdfs.py).

v1 wrote raw JSON payloads to Parquet files over WebHDFS and relied on Spark to drop duplicates. Now:

- every topic whose ``consumers`` list ``pipelines/batch/sinks/hdfs_sink`` (contracts/topics.yaml) has its own
  Delta table with the contract's columns (``bronze_delta``);
- buffered rows are flushed when ``flush_records`` are pending or the oldest is ``flush_seconds`` old
  (few, larger files; the weekly ``compact_lake`` job OPTIMIZEs the rest);
- each table commit stores the Kafka offsets it contains, and on (re)assignment the consumer seeks right after them,
  so a crash or replay never writes a message twice. Kafka offsets are still committed after each flush so consumer
  lag shows up in the usual tools;
- HDFS down → the flush retries with backoff (nothing is committed, Kafka keeps the data for 7 days).
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from kafka import ConsumerRebalanceListener

from vnstock_batch.sinks.bronze_delta import BronzeTable
from vnstock_common.retry import until_ok

log = logging.getLogger(__name__)


@dataclass
class HdfsSinkConfig:
    group_id: str = "hdfs-sink"
    flush_records: int = 50_000
    flush_seconds: float = 120.0
    poll_timeout_ms: int = 1_000
    max_poll_records: int = 5_000

    @classmethod
    def from_settings(cls, settings: dict) -> HdfsSinkConfig:
        cfg = (settings.get("sinks") or {}).get("hdfs") or {}
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


class Status(Protocol):
    def flushed(self, dataset: str, topic: str, rows: int, offsets: dict[int, int], at: datetime) -> None: ...


class MongoStatus:
    """``ops.lake_sink``: 1 document per bronze dataset (last flush, rows written, last offsets)."""

    def __init__(self, db: Any) -> None:
        self.coll = db["lake_sink"]

    def flushed(self, dataset: str, topic: str, rows: int, offsets: dict[int, int], at: datetime) -> None:
        self.coll.update_one(
            {"_id": dataset},
            {
                "$set": {"topic": topic, "last_flush": at, **{f"offsets.{p}": o for p, o in offsets.items()}},
                "$inc": {"rows": rows, "commits": 1},
            },
            upsert=True,
        )


def decode(raw: bytes | None) -> Any:
    """Kafka value → JSON value; undecodable bytes are kept as text (they land in ``_extra._raw``)."""
    if raw is None:
        return None
    text = raw.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except ValueError:
        return text


class _Rebalance(ConsumerRebalanceListener):  # kafka-python only accepts instances of its listener class
    def __init__(self, sink: HdfsSink) -> None:
        self.sink = sink

    def on_partitions_revoked(self, revoked: Any) -> None:
        self.sink.on_partitions_revoked(revoked)

    def on_partitions_assigned(self, assigned: Any) -> None:
        self.sink.on_partitions_assigned(assigned)


class HdfsSink:
    def __init__(
        self,
        consumer: Any,
        tables: dict[str, BronzeTable],
        cfg: HdfsSinkConfig,
        status: Status | None = None,
        clock: Callable[[], float] = time.monotonic,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        self.consumer = consumer
        self.tables = tables
        self.cfg = cfg
        self.status = status
        self.clock = clock
        self.should_stop = should_stop
        self.buffers: dict[str, list[tuple[int, int, Any]]] = defaultdict(list)
        self.done: dict[tuple[str, int], int] = {}  # (topic, partition) → last offset already in Delta
        self.pending = 0
        self.oldest: float | None = None
        self.skipped: Counter[str] = Counter()

    # ── rebalance (kafka-python ConsumerRebalanceListener) ─────────────
    def on_partitions_revoked(self, revoked: Any) -> None:
        self.flush()  # rows of revoked partitions are written now, not by whoever gets them next

    def on_partitions_assigned(self, assigned: Any) -> None:
        by_topic: dict[str, list[Any]] = defaultdict(list)
        for tp in assigned:
            by_topic[tp.topic].append(tp)
        for topic, tps in by_topic.items():
            table = self.tables[topic]
            stored = until_ok(lambda t=table, ps=tps: t.offsets(tp.partition for tp in ps), f"read {topic} offsets")
            for tp in tps:
                if tp.partition in stored:
                    self.done[(topic, tp.partition)] = stored[tp.partition]
                    self.consumer.seek(tp, stored[tp.partition] + 1)
        log.info("assigned %d partitions; resuming from Delta offsets %s", len(assigned), self._done_summary())

    def _done_summary(self) -> dict[str, dict[int, int]]:
        out: dict[str, dict[int, int]] = defaultdict(dict)
        for (t, p), o in sorted(self.done.items()):
            out[t][p] = o
        return dict(out)

    # ── consume / flush ───────────────────────────────────────────────
    def add(self, msg: Any) -> None:
        if msg.offset <= self.done.get((msg.topic, msg.partition), -1):
            self.skipped[msg.topic] += 1  # already in Delta (redelivered after a crash before the Kafka commit)
            return
        self.buffers[msg.topic].append((msg.partition, msg.offset, decode(msg.value)))
        self.pending += 1
        if self.oldest is None:
            self.oldest = self.clock()

    def due(self) -> bool:
        if not self.pending:
            return False
        return self.pending >= self.cfg.flush_records or self.clock() - (self.oldest or 0) >= self.cfg.flush_seconds

    def flush(self) -> dict[str, int]:
        """Write every buffer (one Delta commit per table), then commit Kafka offsets. Returns rows per topic."""
        written: dict[str, int] = {}
        for topic, rows in sorted(self.buffers.items()):
            if not rows:
                continue
            table = self.tables[topic]
            done = {p: o for (t, p), o in self.done.items() if t == topic}
            before = dict(done)  # write() advances `done` after each commit so a retry skips committed rows
            what = f"write {table.dataset.name}"
            until_ok(lambda t=table, r=rows, d=done: t.write(r, d), what, self.should_stop)
            for p, o in done.items():
                self.done[(topic, p)] = o
            last = {p: o for p, o in done.items() if o > before.get(p, -1)}
            written[topic] = sum(1 for p, o, _ in rows if before.get(p, -1) < o <= done.get(p, -1))
            if self.status and last:
                try:
                    self.status.flushed(table.dataset.name, topic, written[topic], last, datetime.now(UTC))
                except Exception as e:  # status is best-effort, never blocks the lake
                    log.warning("lake_sink status update failed: %s", e)
        self.buffers.clear()
        self.pending, self.oldest = 0, None
        if written:
            try:
                self.consumer.commit()
            except Exception as e:  # e.g. rebalance in progress — Delta already has the offsets, nothing is lost
                log.warning("Kafka commit failed (%s); Delta offsets stay authoritative", e)
            log.info("flushed %d rows: %s", sum(written.values()), written)
        if self.skipped:
            log.info("skipped already-written messages: %s", dict(self.skipped))
            self.skipped.clear()
        return written

    def run(self) -> None:
        self.consumer.subscribe(sorted(self.tables), listener=_Rebalance(self))
        log.info("hdfs_sink: %d topics → %s", len(self.tables), sorted(t.uri for t in self.tables.values()))
        while not self.should_stop():
            batches = self.consumer.poll(timeout_ms=self.cfg.poll_timeout_ms, max_records=self.cfg.max_poll_records)
            for msgs in batches.values():
                for m in msgs:
                    self.add(m)
            if self.due():
                self.flush()
        self.flush()
        self.consumer.close()
        log.info("hdfs_sink stopped")
