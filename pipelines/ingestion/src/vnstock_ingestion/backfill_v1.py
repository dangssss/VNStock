"""Replay the v1 master dataset into the v2 topics (MIGRATION.md: ``pipeline/tools/seed_master.py`` → backfill).

v1 kept every Kafka message on HDFS as Parquet: ``/lake/master/<stream>/dt=<day>/part-*.parquet`` with columns
``id, key, event_time, ingest_time, topic, partition, offset, payload`` (payload = the JSON v1 put on Kafka).
This tool reads those files (WebHDFS of the v1 cluster, or a local copy), turns each payload back into what the v2
collectors produce, and sends it through the ``ContractRouter`` to the ``.v1`` topics — ``hdfs_sink`` then writes
bronze as for live data (exactly-once per message, contract violations → ``ops.deadletter.v1``).

    python -m vnstock_ingestion.backfill_v1 --webhdfs http://old-namenode:9870 [STREAM ...]
    python -m vnstock_ingestion.backfill_v1 --dir /backups/v1-master tick bars

Streams and mapping (v1 stream → v2 dataset):

- ``tick`` / ``quote`` / ``index`` / ``foreign`` / ``expected`` / ``session``: v1 stored the DNSE message plus its
  own fields (``_id``, ``@timestamp``, ``received_at``, ``source``, units, %); they are dropped and the original
  message goes through ``producer_dnse.messages.to_bronze`` (tick: the v1 reference/ceiling/floor are kept).
- ``bars``: one v1 message = up to 4 000 bars → one bronze record per bar (``kind=backfill``, ingest time = v1 fetch).
- ``news``: v1 ``news.tagged`` documents → ``bronze.news_raw`` **without the article body** (ADR-0009).

Not replayed: v1 ``refs`` / ``instruments`` (fields missing for the v2 contracts — fetch them again), ``ohlc``
(channel off in v2), ``events`` / ``results`` (v1 kept merged events, not observations — crawl again).
Files already replayed are recorded in Mongo ``ops.backfill_v1`` (with MONGO_URI) and skipped next time.
"""

from __future__ import annotations

import io
import json
import logging
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

from vnstock_ingestion.producer_dnse.messages import to_bronze
from vnstock_ingestion.rest_ingest.bars import RESOLUTIONS, bar_records

log = logging.getLogger(__name__)
VN = ZoneInfo("Asia/Ho_Chi_Minh")
WS_STREAMS = {
    "tick": "bronze.dnse_tick",
    "quote": "bronze.dnse_quote",
    "index": "bronze.dnse_index",
    "foreign": "bronze.dnse_foreign",
    "expected": "bronze.dnse_expected",
    "session": "bronze.dnse_session",
}
STREAMS = (*WS_STREAMS, "bars", "news")
V1_FIELDS = {  # added by v1 normalize()/unit_fields()/enrich_tick() — not part of the DNSE message
    "_id", "@timestamp", "received_at", "source", "match_volume_shares", "total_volume_shares", "total_value_vnd",
    "match_price_vnd", "ref_price", "ceiling_price", "floor_price", "change", "pct_change", "at_ceiling", "at_floor",
}  # fmt: skip
SUMMARY_MAX = 1000


# ── mapping (pure) ────────────────────────────────────────────────────
def from_ws(stream: str, payload: dict) -> tuple[str, str, dict]:
    """v1 WebSocket document → (dataset, kafka key, bronze record)."""
    dataset = WS_STREAMS[stream]
    msg = {k: v for k, v in payload.items() if k not in V1_FIELDS}
    ref = None
    if dataset == "bronze.dnse_tick" and payload.get("ref_price") is not None:
        ref = {"basicPrice": payload["ref_price"], "ceilingPrice": payload.get("ceiling_price"),
               "floorPrice": payload.get("floor_price")}  # fmt: skip
    received = payload.get("received_at")
    now = datetime.fromisoformat(received) if isinstance(received, str) else None
    key, rec = to_bronze(msg, dataset, ref, now=now)
    return dataset, key, rec


def from_bars(payload: dict) -> list[tuple[str, str, dict]]:
    """v1 ``dnse.bars`` message (≤ 4 000 bars) → one bronze.dnse_bars record per bar."""
    api_res = next((k for k, v in RESOLUTIONS.items() if v == payload.get("resolution")), payload.get("resolution"))
    if api_res not in RESOLUTIONS:
        return []
    fetched = payload.get("fetched_at")
    now = datetime.fromisoformat(fetched) if isinstance(fetched, str) else None
    recs = bar_records(
        payload["symbol"],
        api_res,
        payload.get("bars") or [],
        "backfill",
        payload.get("type") or "STOCK",
        f"v1:{payload.get('run_id') or 'migration'}",
        now,
    )
    return [("bronze.dnse_bars", r["symbol"], r) for r in recs]


def from_news(payload: dict) -> tuple[str, str, dict]:
    """v1 ``news.tagged`` document → bronze.news_raw (no body text: ADR-0009)."""
    crawled = payload.get("crawled_at") or payload.get("published_at")
    day = datetime.fromisoformat(crawled).astimezone(VN).date().isoformat() if crawled else None
    rec = {
        "article_id": str(payload["article_id"]),
        "url": payload["url"],
        "title": payload["title"],
        "summary": (payload.get("sapo") or None) and payload["sapo"][:SUMMARY_MAX],
        "published_at": payload.get("published_at"),
        "symbols_source": list(payload.get("symbols_source") or []),
        "seed_symbol": payload.get("primary_symbol") or payload.get("found_on"),
        "source": "senses.news",
        "crawled_at": crawled,
        "crawl_date": day,
    }
    return "bronze.news_raw", rec["article_id"], rec


def records(stream: str, payload: Any) -> list[tuple[str, str, dict]]:
    if not isinstance(payload, dict):
        return []
    if stream in WS_STREAMS:
        return [from_ws(stream, payload)]
    if stream == "bars":
        return from_bars(payload)
    if stream == "news":
        # the v1 crawler also stored "skipped" markers ({article_id, skipped: …}) — not articles
        return [from_news(payload)] if payload.get("url") and payload.get("title") else []
    raise ValueError(stream)


# ── sources ───────────────────────────────────────────────────────────
class LocalSource:
    """A local copy of /lake/master (``hdfs dfs -get``)."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)

    def files(self, stream: str) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in (self.root / stream).glob("dt=*/*.parquet"))

    def read(self, path: str) -> bytes:
        return (self.root / path).read_bytes()


class WebHdfsSource:
    """The v1 cluster's WebHDFS (namenode HTTP); datanode redirects are followed."""

    def __init__(self, url: str, root: str = "/lake/master", user: str = "hadoop") -> None:
        self.url, self.root, self.user = url.rstrip("/"), root.rstrip("/"), user

    def _get(self, path: str, op: str) -> bytes:
        q = urllib.parse.urlencode({"op": op, "user.name": self.user})
        with urllib.request.urlopen(f"{self.url}/webhdfs/v1{path}?{q}", timeout=120) as r:  # noqa: S310 (operator URL)
            return r.read()

    def _ls(self, path: str) -> list[dict]:
        return json.loads(self._get(path, "LISTSTATUS"))["FileStatuses"]["FileStatus"]

    def files(self, stream: str) -> list[str]:
        out = []
        for day in self._ls(f"{self.root}/{stream}"):
            if day["type"] == "DIRECTORY" and day["pathSuffix"].startswith("dt="):
                base = f"{stream}/{day['pathSuffix']}"
                out += [
                    f"{base}/{f['pathSuffix']}"
                    for f in self._ls(f"{self.root}/{base}")
                    if f["pathSuffix"].endswith(".parquet")
                ]
        return sorted(out)

    def read(self, path: str) -> bytes:
        return self._get(f"{self.root}/{path}", "OPEN")


BATCH_ROWS = 5_000  # rows decoded at a time and records in flight before a flush (memory + backpressure)


def payloads(data: bytes, batch_rows: int = BATCH_ROWS) -> Iterator[Any]:
    """Payloads of one v1 Parquet file, decoded batch by batch (a tick file is ~1 GB of JSON once decoded)."""
    for batch in pq.ParquetFile(io.BytesIO(data)).iter_batches(batch_size=batch_rows, columns=["payload"]):
        for p in batch.column(0).to_pylist():
            try:
                yield json.loads(p)
            except (TypeError, ValueError):
                yield None


class CheckedProducer:
    """Wrap a kafka-python producer so delivery failures are counted: ``flush()`` does not raise on them, and a file
    with lost messages must not be marked as replayed."""

    def __init__(self, producer: Any) -> None:
        self.producer = producer
        self.failed = 0

    def _fail(self, exc: Exception) -> None:
        self.failed += 1
        if self.failed in (1, 100) or self.failed % 10_000 == 0:
            log.error("Kafka delivery failed (%d so far): %s", self.failed, exc)

    def send(self, topic: str, key: Any = None, value: Any = None) -> Any:
        fut = self.producer.send(topic, key=key, value=value)
        if hasattr(fut, "add_errback"):
            fut.add_errback(self._fail)
        return fut

    def flush(self) -> None:
        self.producer.flush()

    def close(self) -> None:
        self.producer.close()


# ── replay ────────────────────────────────────────────────────────────
class Backfill:
    def __init__(self, source: Any, router: Any, done: Any = None) -> None:
        self.source = source
        self.router = router
        self.done = done  # Mongo collection (ops.backfill_v1) or None
        self.counts: Counter[str] = Counter()

    def is_done(self, path: str) -> bool:
        return bool(self.done is not None and self.done.find_one({"_id": path}))

    def replay_file(self, stream: str, path: str) -> dict:
        c: Counter[str] = Counter()
        producer = self.router.producer
        failed_before = getattr(producer, "failed", 0)
        in_flight = 0
        for payload in payloads(self.source.read(path)):
            recs = records(stream, payload)
            if not recs:
                c["skipped"] += 1
            for dataset, key, rec in recs:
                c["sent" if self.router.send(dataset, key, rec) else "deadletter"] += 1
                in_flight += 1
            if in_flight >= BATCH_ROWS:  # backpressure: never let the client buffer the whole file
                producer.flush()
                in_flight = 0
        producer.flush()
        if (lost := getattr(producer, "failed", 0) - failed_before) > 0:
            raise RuntimeError(f"{path}: {lost} messages not delivered to Kafka — not marked as replayed, run again")
        if self.done is not None:
            self.done.update_one({"_id": path}, {"$set": {"at": datetime.now(UTC), **c}}, upsert=True)
        self.counts.update(c)
        return dict(c)

    def run(self, streams: list[str]) -> dict:
        for stream in streams:
            files = [f for f in self.source.files(stream) if not self.is_done(f)]
            log.info("v1 %s: %d files to replay", stream, len(files))
            for f in files:
                log.info("%s: %s", f, self.replay_file(stream, f))
        return dict(self.counts)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os

    from vnstock_common.kafka_io import ContractRouter
    from vnstock_common.logs import setup_logging
    from vnstock_common.settings import load_settings
    from vnstock_ingestion.kafka_out import kafka_producer

    parser = argparse.ArgumentParser(prog="backfill_v1", description=__doc__.split("\n")[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--webhdfs", help="v1 namenode HTTP, e.g. http://namenode:9870")
    src.add_argument("--dir", help="local copy of /lake/master")
    parser.add_argument("streams", nargs="*", help=f"default: all of {list(STREAMS)}")
    args = parser.parse_args(argv)
    if bad := sorted(set(args.streams) - set(STREAMS)):
        parser.error(f"unknown streams {bad}; choose from {list(STREAMS)}")

    settings = load_settings()
    setup_logging(settings, "vnstock_ingestion.backfill_v1")
    source = WebHdfsSource(args.webhdfs) if args.webhdfs else LocalSource(args.dir)
    done = None
    if uri := os.getenv(settings["serving"]["mongo"]["uri_env"], ""):
        from pymongo import MongoClient

        done = MongoClient(uri, serverSelectionTimeoutMS=5000)[settings["serving"]["mongo"]["databases"]["ops"]][
            "backfill_v1"
        ]
    producer = CheckedProducer(kafka_producer(settings, "backfill-v1", max_request_size=4 * 1024 * 1024))
    result = Backfill(source, ContractRouter(producer, "pipelines/ingestion/backfill_v1"), done).run(
        args.streams or list(STREAMS)
    )
    log.info("backfill v1 done: %s", result)
    producer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
