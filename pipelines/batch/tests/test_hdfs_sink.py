"""hdfs_sink on local-disk Delta tables: contract typing, _extra, exactly-once offsets, restart, schema merge."""

from __future__ import annotations

import json
from collections import namedtuple
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from deltalake import DeltaTable
from kafka.structs import TopicPartition

from vnstock_batch.sinks.bronze_delta import EXTRA, BronzeTable, arrow_schema, bronze_tables, to_columns
from vnstock_batch.sinks.hdfs_sink import HdfsSink, HdfsSinkConfig, decode
from vnstock_common.contracts import load_registry

REG = load_registry()
Msg = namedtuple("Msg", "topic partition offset value")

SAMPLE = {
    "string": "x",
    "int": 7,
    "long": 123_456_789_012,
    "double": 46.9,
    "decimal": 1.25,
    "boolean": True,
    "timestamp": "2026-11-30T03:05:00.123456+00:00",
    "date": "2026-11-30",
    "array<string>": ["a", "b"],
    "array<double>": [1.0, 2.5],
    "json": {"k": 1, "nested": {"v": "ừ"}},
    "array<json>": [{"k": 1}, {"k": 2}],
}

# A real dnse.tick.v1 record (producer_dnse.messages.to_bronze of a captured FPT tick) with DNSE fields that are
# not in the contract — they must survive in _extra.
TICK = {
    "symbol": "FPT",
    "matchPrice": 96.5,
    "matchQtty": 120,
    "totalVolumeTraded": 254_310,
    "grossTradeAmount": 245.47,
    "side": "B",
    "time": "2026-11-30T03:05:00.123000+00:00",
    "multicastReceiveTime": "2026-11-30T03:05:34.501000+00:00",
    "multicastReceiveTime_raw": "2026-11-30T10:05:34.501+07:00",
    "isin": "VN000000FPT1",
    "marketId": "STO",
    "boardId": "G1",
    "event_id": "a" * 40,
    "msg_type": "t",
    "ingest_time": "2026-11-30T03:05:34.600000+00:00",
    "trade_date": "2026-11-30",
    "ref_price": 95.0,
    "ceiling_price": 101.6,
    "floor_price": 88.4,
}


def sample_record(dataset) -> dict:
    out = {}
    for f in dataset.spec["schema"]:
        out[f["name"]] = (f.get("allowed_values") or [SAMPLE[f["type"]]])[0]
    return out


def read(uri: str) -> list[dict]:
    return DeltaTable(uri).to_pyarrow_dataset().to_table().to_pylist()


@pytest.fixture()
def tables(tmp_path: Path) -> dict[str, BronzeTable]:
    return bronze_tables(REG, f"file://{tmp_path}", "hdfs-sink")


def test_every_hdfs_sink_topic_is_a_bronze_table(tables):
    assert "dnse.tick.v1" in tables and "corp.events.v1" in tables
    assert all(t.dataset.name.startswith("bronze.") for t in tables.values())
    assert "news.tagged.v1" not in tables  # silver, written by enrichment — not hdfs_sink
    assert tables["dnse.bars.v1"].partition_by == ["resolution", "trade_date"]
    assert tables["dnse.tick.v1"].uri.endswith("/lake/bronze/dnse_tick")


def test_every_table_round_trips_its_contract_types(tables):
    for topic, table in tables.items():
        rec = sample_record(table.dataset)
        assert table.write([(0, 0, rec)], {}) == {0: 0}, topic
        (row,) = read(table.uri)
        assert row[EXTRA] is None, (topic, row[EXTRA])
        for f in table.dataset.spec["schema"]:
            got, want = row[f["name"]], rec[f["name"]]
            if f["type"] == "timestamp":
                want = datetime.fromisoformat(want)
            elif f["type"] == "date":
                want = date.fromisoformat(want)
            elif f["type"] == "json":
                want = json.loads(got) == want and got
            elif f["type"] == "array<json>":
                want = [json.loads(x) for x in got] == want and got
            assert got == want, (topic, f["name"], got, want)


def test_history_spanning_many_partitions_is_committed_in_chunks(tables, monkeypatch):
    table = tables["dnse.bars.v1"]
    table.max_partitions = 2
    bar = sample_record(table.dataset)
    rows = [(i % 2, i // 2, {**bar, "trade_date": f"2026-11-{1 + i // 2:02d}"}) for i in range(10)]  # 5 dates
    import vnstock_batch.sinks.bronze_delta as bd

    real, calls = bd.write_deltalake, []

    def flaky(*a, **kw):  # the 2nd commit fails once: the retry must not rewrite the 1st
        calls.append(1)
        if len(calls) == 2:
            raise OSError("datanode went away")
        return real(*a, **kw)

    monkeypatch.setattr(bd, "write_deltalake", flaky)
    done: dict[int, int] = {}
    with pytest.raises(OSError):
        table.write(rows, done)
    assert done == {0: 1, 1: 1}  # 1st commit (2 dates, 4 rows) recorded
    assert table.write(rows, done) == {0: 4, 1: 4}
    assert len(list(DeltaTable(table.uri).history())) == 3  # 3 commits of ≤ 2 dates
    assert sorted((r["trade_date"].day, r["volume"]) for r in read(table.uri)) == [
        (d, bar["volume"]) for d in (1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
    ]
    assert table.offsets([0, 1]) == {0: 4, 1: 4}


def test_tick_keeps_dnse_fields_outside_the_contract(tables):
    table = tables["dnse.tick.v1"]
    table.write([(0, 10, TICK)], {})
    (row,) = read(table.uri)
    assert row["matchPrice"] == 96.5 and row["time"] == datetime(2026, 11, 30, 3, 5, 0, 123000, tzinfo=UTC)
    assert row["trade_date"] == date(2026, 11, 30)
    assert json.loads(row[EXTRA]) == {
        "boardId": "G1",
        "isin": "VN000000FPT1",
        "marketId": "STO",
        "multicastReceiveTime_raw": "2026-11-30T10:05:34.501+07:00",
    }
    assert (Path(table.uri.removeprefix("file://")) / "trade_date=2026-11-30").is_dir()


def test_values_that_do_not_fit_the_contract_go_to_extra():
    ds = REG.dataset("bronze.dnse_tick")
    bad = {**TICK, "matchQtty": "120", "time": "2026-11-30T10:05:00", "side": None}
    cols = to_columns(ds, [bad, "not json", [1, 2], {}])
    assert cols["matchQtty"][0] is None and cols["time"][0] is None and cols["side"][0] is None
    extra = json.loads(cols[EXTRA][0])
    assert extra["matchQtty"] == "120" and extra["time"] == "2026-11-30T10:05:00"  # naive time: UTC or VN? keep raw
    assert "side" not in extra  # null stays null
    assert json.loads(cols[EXTRA][1]) == {"_raw": "not json"}
    assert json.loads(cols[EXTRA][2]) == {"_raw": [1, 2]}
    assert cols[EXTRA][3] is None and cols["symbol"][3] is None


def test_int_range_and_bool_are_not_numbers():
    ds = REG.dataset("bronze.dnse_tick")
    cols = to_columns(ds, [{**TICK, "matchQtty": True, "matchPrice": False, "totalVolumeTraded": 5.0}])
    assert cols["matchQtty"] == [None] and cols["matchPrice"] == [None] and cols["totalVolumeTraded"] == [5]
    assert {"matchQtty", "matchPrice"} <= set(json.loads(cols[EXTRA][0]))


def test_offsets_make_rewrites_idempotent(tables):
    table = tables["dnse.tick.v1"]
    rows = [(p, o, {**TICK, "event_id": f"{p}-{o}"}) for p in (0, 1) for o in range(3)]
    assert table.offsets([0, 1, 2]) == {}
    assert table.write(rows, {}) == {0: 2, 1: 2}
    assert table.offsets([0, 1, 2]) == {0: 2, 1: 2}
    # crash after the Delta commit, before the Kafka commit: the same rows come again
    assert table.write(rows + [(1, 3, {**TICK, "event_id": "1-3"})], table.offsets([0, 1])) == {1: 3}
    assert sorted(r["event_id"] for r in read(table.uri)) == ["0-0", "0-1", "0-2", "1-0", "1-1", "1-2", "1-3"]
    assert table.offsets([0, 1]) == {0: 2, 1: 3}


def test_new_optional_contract_field_adds_a_column(tmp_path: Path):
    ds = REG.dataset("bronze.dnse_session")
    table = BronzeTable(ds, "dnse.session.v1", f"file://{tmp_path}/s", "hdfs-sink")
    table.write([(0, 0, sample_record(ds))], {})
    evolved = type(ds)(ds.kind, ds.name, ds.path, json.loads(json.dumps(ds.doc)))
    evolved.doc["spec"]["schema"].append({"name": "newField", "type": "long", "description": "MINOR"})
    t2 = BronzeTable(evolved, "dnse.session.v1", table.uri, "hdfs-sink")
    t2.write([(0, 1, {**sample_record(ds), "newField": 5})], {0: 0})
    rows = read(table.uri)
    assert sorted((r["newField"] for r in rows), key=str) == [5, None]
    assert arrow_schema(evolved).names[-1] == EXTRA


# ── the Kafka loop ────────────────────────────────────────────────────
class FakeConsumer:
    def __init__(self, batches: list[list[Msg]]) -> None:
        self.batches = batches
        self.seeks: dict[tuple[str, int], int] = {}
        self.commits = 0
        self.fail_commit = False

    def poll(self, timeout_ms: int, max_records: int) -> dict:
        if not self.batches:
            return {}
        msgs = self.batches.pop(0)
        return {("t", 0): msgs}

    def seek(self, tp: TopicPartition, offset: int) -> None:
        self.seeks[(tp.topic, tp.partition)] = offset

    def commit(self) -> None:
        if self.fail_commit:
            raise RuntimeError("rebalance in progress")
        self.commits += 1

    def subscribe(self, topics, listener) -> None:
        self.listener = listener

    def close(self) -> None:
        pass


def msg(topic: str, partition: int, offset: int, record: dict) -> Msg:
    return Msg(topic, partition, offset, json.dumps(record).encode())


def ticks(partition: int, offsets: range) -> list[Msg]:
    return [msg("dnse.tick.v1", partition, o, {**TICK, "event_id": f"{partition}-{o}"}) for o in offsets]


class Status:
    def __init__(self) -> None:
        self.calls = []

    def flushed(self, dataset, topic, rows, offsets, at) -> None:
        self.calls.append((dataset, rows, offsets))


def test_sink_flushes_by_count_and_resumes_after_restart(tables):
    cfg = HdfsSinkConfig(flush_records=4)
    session = sample_record(REG.dataset("bronze.dnse_session"))
    consumer = FakeConsumer([ticks(0, range(3)), [*ticks(1, range(2)), msg("dnse.session.v1", 0, 0, session)]])
    status = Status()
    sink = HdfsSink(consumer, tables, cfg, status, should_stop=lambda: not consumer.batches)
    sink.on_partitions_assigned([TopicPartition("dnse.tick.v1", p) for p in (0, 1)])
    assert consumer.seeks == {}  # empty lake: Kafka's own position (earliest)
    sink.run()
    assert len(read(tables["dnse.tick.v1"].uri)) == 5 and len(read(tables["dnse.session.v1"].uri)) == 1
    assert consumer.commits == 1
    assert ("bronze.dnse_tick", 5, {0: 2, 1: 1}) in status.calls

    # restart: Kafka offsets were not committed (crash) → everything is redelivered, Delta offsets win
    consumer2 = FakeConsumer([ticks(0, range(5)), ticks(1, range(2))])
    sink2 = HdfsSink(consumer2, tables, cfg, should_stop=lambda: not consumer2.batches)
    sink2.on_partitions_assigned([TopicPartition("dnse.tick.v1", p) for p in (0, 1, 2)])
    assert consumer2.seeks == {("dnse.tick.v1", 0): 3, ("dnse.tick.v1", 1): 2}
    sink2.run()
    ids = sorted(r["event_id"] for r in read(tables["dnse.tick.v1"].uri))
    assert ids == ["0-0", "0-1", "0-2", "0-3", "0-4", "1-0", "1-1"]


def test_sink_flushes_by_age_and_survives_commit_failure(tables):
    now = [0.0]
    consumer = FakeConsumer([])
    consumer.fail_commit = True
    sink = HdfsSink(consumer, tables, HdfsSinkConfig(flush_records=1000, flush_seconds=60), clock=lambda: now[0])
    for m in ticks(0, range(2)):
        sink.add(m)
    assert not sink.due()
    now[0] = 61
    assert sink.due()
    assert sink.flush() == {"dnse.tick.v1": 2}
    assert sink.done == {("dnse.tick.v1", 0): 1} and sink.pending == 0
    assert not sink.due() and sink.flush() == {}


def test_revoke_flushes_pending_rows(tables):
    consumer = FakeConsumer([])
    sink = HdfsSink(consumer, tables, HdfsSinkConfig())
    sink.add(ticks(2, range(1))[0])
    sink.on_partitions_revoked([TopicPartition("dnse.tick.v1", 2)])
    assert len(read(tables["dnse.tick.v1"].uri)) == 1 and consumer.commits == 1


def test_decode_keeps_bad_bytes_as_text():
    assert decode(b'{"a": 1}') == {"a": 1}
    assert decode(b"\xffoops") == "�oops"
    assert decode(None) is None


def test_config_from_settings():
    from vnstock_common.settings import load_settings

    cfg = HdfsSinkConfig.from_settings(load_settings("dev", environ={}))
    assert cfg.group_id == "hdfs-sink" and cfg.flush_records == 50_000 and cfg.flush_seconds == 120
