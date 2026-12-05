"""Batch layer đầu-cuối: dữ liệu crawl -> rest-ingest (Kafka giả) -> hdfs-sink -> master Parquet -> Spark -> MongoDB."""

from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from vnstock.hdfs_sink import HdfsSink
from vnstock.lake import LocalLake
from vnstock.rest_ingest import JsonState, Publisher, publish_crawl
from vnstock.spark import batch_views


class FakeProducer:
    def __init__(self):
        self.sent = []

    def send(self, topic, key=None, value=None):
        self.sent.append((topic, key, value))

    def flush(self):
        pass


class FakeConsumer:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1


def to_messages(sent, start=0):
    from vnstock.bus import encode

    return [
        SimpleNamespace(topic=t, partition=hash(k) % 3, offset=start + i, key=k.encode(), value=encode(v))
        for i, (t, k, v) in enumerate(sent)
    ]


def test_batch_dau_cuoi(spark, tmp_path, cfg, crawl, db, monkeypatch):
    lake_dir = tmp_path / "lake"
    cfg = cfg.__class__(**{**cfg.__dict__, "lake_uri": f"file://{lake_dir}"})
    prod, state = FakeProducer(), JsonState(tmp_path / "state.json")
    counts = publish_crawl(crawl, Publisher(prod, "crawl"), state)
    assert counts["dnse.bars"] > 2000 and counts["dnse.instruments"] == 16 and counts["dnse.refs"] == 5
    assert not publish_crawl(
        crawl, Publisher(prod, "crawl"), JsonState(tmp_path / "state.json")
    )  # chạy lại: không đẩy trùng
    consumer = FakeConsumer()
    sink = HdfsSink(LocalLake(str(lake_dir)), consumer, max_records=10_000)
    sink.add(to_messages(prod.sent))
    files = sink.flush()
    assert consumer.commits == 1 and all("/master/dnse." in f for f in files) and len(files) <= 4 * 3
    table = pq.read_table(next(f for f in files if "dnse.bars" in f))
    assert {"topic", "offset", "symbol", "event_time", "payload"} <= set(table.column_names)
    sink.add(to_messages(prod.sent[:50]))  # Kafka giao lại 50 message đầu (at-least-once)
    sink.flush()
    import pyarrow.dataset as ds

    bars = ds.dataset(str(lake_dir / "master" / "dnse.bars"), format="parquet", partitioning="hive").to_table(
        columns=["partition", "offset"]
    )
    keys = set(zip(bars.column("partition").to_pylist(), bars.column("offset").to_pylist(), strict=False))
    assert bars.num_rows > len(keys)  # có bản lặp trong master ...
    assert len(keys) == counts["dnse.bars"]  # ... nhưng khử trùng theo (partition, offset) ra đúng số gốc

    res = batch_views.run(spark, cfg, db)  # view vẫn đúng dù master có bản lặp
    assert res["as_of"] == "2025-11-27" and res["batch_snapshot"] == 11
    spk = db.batch_snapshot.find_one({"_id": "SPK"})
    assert spk["ref_source"] == "secdef" and spk["chg_1d"] == pytest.approx(0.068, abs=0.002) and spk["vol_ratio"] > 4
    assert spk["exchange"] == "HOSE" and len(spk["bars"]) == 14
    hpg = db.batch_snapshot.find_one({"_id": "HPG"})
    assert hpg["baskets"] == ["VN30"] and hpg["sessions"] > 200
    assert db.batch_stats.find_one({"_id": "ATH"})["ath_date"] == "2025-11-27"
    assert db.batch_stats.find_one({"_id": "OLD"})["ath_star"] is True
    assert db.top_lists.find_one({"_id": "spikes:24h"})["items"][0]["symbol"] == "SPK"
    summary = db.daily_summary.find_one({"_id": "2025-11-27"})
    assert sum(summary["breadth"].values()) == 11 and summary["indexes"][0]["index"] == "VNINDEX"
    assert db.sectors.find_one({"_id": "Chứng khoán"})["members"] == 2
    assert db.batch_meta.find_one({"_id": "batch"})["as_of"] == "2025-11-27"
    assert (lake_dir / "views" / "batch_snapshot").is_dir() and (lake_dir / "views" / "top_lists").is_dir()
    series = db.batch_series.find_one({"_id": "HPG"})["bars"]
    assert len(series) > 200 and series[-1]["date"] == "2025-11-27"  # nến 1 năm cho biểu đồ
