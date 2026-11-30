"""backfill_v1: v1 master Parquet (archive/v1-poc sink_hdfs.py layout) → v2 bronze records via the ContractRouter."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from vnstock_common.kafka_io import ContractRouter
from vnstock_ingestion.backfill_v1 import Backfill, LocalSource, from_bars, from_news, from_ws, records

# v1 sink schema (archive/v1-poc:pipeline/sink_hdfs.py SCHEMA)
SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("key", pa.string()),
        ("event_time", pa.timestamp("us", tz="UTC")),
        ("ingest_time", pa.timestamp("us", tz="UTC")),
        ("topic", pa.string()),
        ("partition", pa.int32()),
        ("offset", pa.int64()),
        ("payload", pa.string()),
    ]
)
RAW_TICK = {"T": "t", "symbol": "FPT", "matchPrice": 46.9, "matchQtty": 120, "totalVolumeTraded": 3000,
            "grossTradeAmount": 1.4, "side": "B", "time": {"Seconds": 1795586400, "Nanos": 5}}  # fmt: skip
V1_TICK = {  # what v1 normalize() + unit_fields() + enrich_tick() put on Kafka
    **RAW_TICK,
    "@timestamp": "2026-11-25T06:00:00.000000+00:00",
    "received_at": "2026-11-25T06:00:00.400000+00:00",
    "_id": "abc",
    "source": "dnse",
    "match_volume_shares": 1200,
    "match_price_vnd": 46900,
    "ref_price": 46.85,
    "ceiling_price": 50.1,
    "floor_price": 43.6,
    "change": 0.05,
    "pct_change": 0.11,
    "at_ceiling": False,
    "at_floor": False,
}
V1_BARS = {"T": "bars", "_id": "FPT|1D|1|2|history-1", "symbol": "FPT", "resolution": "1D", "type": "STOCK",
           "source": "dnse", "run_id": "history-20261125", "fetched_at": "2026-11-25T10:00:00+00:00",
           "bars": [{"t": 1795392000, "o": 46.0, "h": 47.0, "l": 45.5, "c": 46.85, "v": 3_200_000},
                    {"t": 1795478400, "o": 46.85, "h": 47.2, "l": 46.1, "c": 46.9, "v": 2_900_000}]}  # fmt: skip
V1_NEWS = {"T": "news", "_id": "senses-35305295", "article_id": "35305295", "source": "senses.news",
           "url": "https://www.dnse.com.vn/senses/tin-tuc/vn-index-lui-ve-1687-diem-35305295", "title": "VN-Index lùi",
           "sapo": "Thanh khoản giảm", "content": "TOÀN VĂN KHÔNG ĐƯỢC LƯU", "@timestamp": "2026-11-25T08:44:00+00:00",
           "published_at": "2026-11-25T08:44:00+00:00", "crawled_at": "2026-11-25T17:30:00+00:00",
           "symbols": ["FPT"], "symbols_source": ["FPT"], "primary_symbol": "FPT",
           "topics": ["thi_truong"]}  # fmt: skip


class Producer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, dict]] = []

    def send(self, topic, key=None, value=None) -> None:
        self.sent.append((topic, key, value))

    def flush(self) -> None:
        pass


def router() -> ContractRouter:
    return ContractRouter(Producer(), "test")


def test_tick_drops_v1_fields_and_keeps_reference():
    dataset, key, rec = from_ws("tick", V1_TICK)
    assert dataset == "bronze.dnse_tick" and key == "FPT"
    assert rec["ref_price"] == 46.85 and rec["ceiling_price"] == 50.1
    assert not {"_id", "@timestamp", "match_price_vnd", "at_ceiling"} & set(rec)
    assert rec["time"].startswith("2026-11-25T06:00:00") and rec["ingest_time"].startswith("2026-11-25T06:00:00.4")
    assert router().errors(dataset, rec) == []
    _, _, live = from_ws("tick", RAW_TICK)
    assert live["event_id"] == rec["event_id"]  # same DNSE message ⇒ same id as the v2 producer would give


def test_bars_unpack_one_record_per_bar():
    recs = from_bars(V1_BARS)
    assert [r["trade_date"] for _, _, r in recs] == ["2026-11-23", "2026-11-24"]
    assert all(r["kind"] == "backfill" and r["run_id"] == "v1:history-20261125" for _, _, r in recs)
    assert recs[0][2]["ingest_time"] == "2026-11-25T10:00:00+00:00"
    assert all(router().errors(d, r) == [] for d, _, r in recs)
    assert from_bars({**V1_BARS, "resolution": "5m"}) == []


def test_news_without_body():
    dataset, key, rec = from_news(V1_NEWS)
    assert dataset == "bronze.news_raw" and key == "35305295" and "content" not in rec
    assert rec["summary"] == "Thanh khoản giảm" and rec["seed_symbol"] == "FPT" and rec["crawl_date"] == "2026-11-26"
    assert router().errors(dataset, rec) == []


def test_non_object_payloads_and_crawler_markers_are_skipped():
    assert records("tick", None) == [] and records("bars", "x") == []
    marker = {
        "article_id": "35047222",
        "skipped": "older than backfill window",
        "source": "senses.news",
        "_id": "senses-35047222",
    }
    assert records("news", marker) == []  # 56 of these in the real v1 master


def write_v1(root: Path, stream: str, day: str, payloads: list) -> None:
    rows = [
        {"id": str(i), "key": None, "event_time": None, "ingest_time": None, "topic": f"dnse.{stream}",
         "partition": 0, "offset": i, "payload": p if isinstance(p, str) else json.dumps(p, ensure_ascii=False)}
        for i, p in enumerate(payloads)
    ]  # fmt: skip
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), buf)
    path = root / stream / f"dt={day}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "part-20261125100000-aaaa.parquet").write_bytes(buf.getvalue())


class Done:
    def __init__(self) -> None:
        self.docs: dict[str, dict] = {}

    def find_one(self, q):
        return self.docs.get(q["_id"])

    def update_one(self, q, u, upsert=False):
        self.docs[q["_id"]] = u["$set"]


def test_replay_local_copy_is_idempotent(tmp_path: Path):
    write_v1(tmp_path, "tick", "2026-11-25", [V1_TICK, {**V1_TICK, "symbol": None}, "not json"])
    write_v1(tmp_path, "bars", "2026-11-25", [V1_BARS])
    write_v1(tmp_path, "news", "2026-11-26", [V1_NEWS])
    r, done = router(), Done()
    bf = Backfill(LocalSource(str(tmp_path)), r, done)
    assert bf.run(["tick", "bars", "news"]) == {"sent": 4, "deadletter": 1, "skipped": 1}
    topics = [t for t, _, _ in r.producer.sent]
    assert topics.count("dnse.tick.v1") == 1 and topics.count("dnse.bars.v1") == 2 and topics.count("news.raw.v1") == 1
    assert topics.count("ops.deadletter.v1") == 1  # tick without symbol: contract violation, not silently dropped
    assert sorted(done.docs) == [
        "bars/dt=2026-11-25/part-20261125100000-aaaa.parquet",
        "news/dt=2026-11-26/part-20261125100000-aaaa.parquet",
        "tick/dt=2026-11-25/part-20261125100000-aaaa.parquet",
    ]
    assert Backfill(LocalSource(str(tmp_path)), router(), done).run(["tick", "bars", "news"]) == {}  # already done


def test_payloads_are_read_in_batches(tmp_path: Path):
    from vnstock_ingestion.backfill_v1 import payloads

    write_v1(tmp_path, "tick", "2026-11-25", [V1_TICK] * 7)
    data = next((tmp_path / "tick").glob("dt=*/*.parquet")).read_bytes()
    assert len(list(payloads(data, batch_rows=3))) == 7


class FailingFuture:
    def __init__(self, ok: bool) -> None:
        self.ok = ok

    def add_errback(self, fn) -> None:
        if not self.ok:
            fn(RuntimeError("NotLeaderForPartitionError"))


class FlakyKafka:
    def __init__(self, fail_every: int) -> None:
        self.n, self.fail_every = 0, fail_every

    def send(self, topic, key=None, value=None):
        self.n += 1
        return FailingFuture(self.n % self.fail_every != 0)

    def flush(self) -> None:
        pass


def test_lost_messages_keep_the_file_unmarked(tmp_path: Path):
    """kafka-python's flush() does not raise on failed batches: the file must stay 'to do' (found replaying v1)."""
    import pytest

    from vnstock_ingestion.backfill_v1 import CheckedProducer

    write_v1(tmp_path, "tick", "2026-11-25", [V1_TICK] * 4)
    done = Done()
    bf = Backfill(LocalSource(str(tmp_path)), ContractRouter(CheckedProducer(FlakyKafka(fail_every=2)), "test"), done)
    with pytest.raises(RuntimeError, match="2 messages not delivered"):
        bf.run(["tick"])
    assert done.docs == {}
    ok = Backfill(
        LocalSource(str(tmp_path)), ContractRouter(CheckedProducer(FlakyKafka(fail_every=10**9)), "test"), done
    )
    assert ok.run(["tick"]) == {"sent": 4} and len(done.docs) == 1
