"""Unit + in-process end-to-end tests for producer_dnse (ported from archive/v1-poc tests/test_m1.py, test_units.py)."""

from __future__ import annotations

import asyncio
import importlib.util
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from vnstock_common.contracts import load_registry, record_errors
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.settings import load_settings
from vnstock_ingestion.dnse_client import RestClient, pick_secdef, sign, to_iso
from vnstock_ingestion.producer_dnse.messages import event_id, to_bronze, unit_fields
from vnstock_ingestion.producer_dnse.producer import DnseConfig, Hub, assign

REG = load_registry()
SYMS = [f"S{i:02d}" for i in range(60)]


@pytest.fixture()
def cfg() -> DnseConfig:
    return DnseConfig.from_settings(load_settings("dev", environ={}), "k", "s")


class FakeKafka:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str, dict]] = []

    def send(self, topic, key=None, value=None):
        self.messages.append((topic, key, value))

    def topics(self) -> set[str]:
        return {t for t, _, _ in self.messages}


# ── config & sharding ────────────────────────────────────────────────
def test_routes_point_to_contracted_datasets(cfg):
    for msg_type, dataset in cfg.routes.items():
        assert REG.dataset(dataset).spec["topic"] in REG.topics(), msg_type


def test_capacity_respects_200_stream_limit(cfg):
    per = len(cfg.per_symbol_channels)
    assert cfg.capacity(0) * per + len(cfg.global_channels()) <= 200
    assert cfg.capacity(1) * per <= 200 and cfg.capacity(1) >= cfg.capacity(0)


def test_global_channels_carry_no_symbols(cfg):
    assert cfg.global_channels() and all(set(c) == {"name"} for c in cfg.global_channels())


def test_assign_splits_and_keeps_existing_placement(cfg):
    cfg.stream_budget = 60  # force several connections with 60 symbols
    shards, dropped = assign(cfg, [], SYMS)
    assert not dropped and sum(len(s) for s in shards) == 60 and len(shards) >= 2
    assert all(len(s) <= cfg.capacity(i) for i, s in enumerate(shards))
    keep = [s for s in SYMS if s not in sorted(shards[0])[:5]] + ["N1", "N2", "N3"]
    new, dropped = assign(cfg, shards, keep)
    for i, old in enumerate(shards):
        assert (old & set(keep)) <= new[i]  # existing symbols never move
    assert {"N1", "N2", "N3"} <= set().union(*new) and not dropped


def test_assign_drops_lowest_priority_when_full(cfg):
    cfg.stream_budget, cfg.max_connections = 60, 1
    shards, dropped = assign(cfg, [], SYMS)
    assert len(shards) == 1 and dropped == SYMS[cfg.capacity(0) :]


# ── protocol helpers ─────────────────────────────────────────────────
def test_vn_local_time_string_becomes_utc_iso():
    assert to_iso("2026-11-25 08:00:19.517") == "2026-11-25T01:00:19.517000+00:00"
    assert to_iso({"Seconds": 1795586400, "Nanos": 0}) == "2026-11-25T06:00:00+00:00"
    assert to_iso(1795586400000) == to_iso(1795586400)
    assert to_iso("garbage") is None and to_iso(True) is None


def test_pick_secdef_takes_latest_record_of_the_day():
    recs = [
        {"boardId": "G1", "basicPrice": 6.8, "time": "2026-05-14 08:00:11.186"},
        {"boardId": "G4", "basicPrice": 3.4, "time": "2026-11-25 08:00:10.380"},
        {"boardId": "G1", "basicPrice": 3.4, "time": "2026-11-25 08:00:10.380"},
    ]
    assert pick_secdef(recs, "G1")["basicPrice"] == 3.4
    assert pick_secdef(recs, "G1", date(2026, 11, 25))["basicPrice"] == 3.4
    assert pick_secdef(recs[:1], "G1", date(2026, 11, 25)) is None


def test_rest_signature_is_deterministic():
    client = RestClient("https://x", "key", "secret", "2026-07-23")
    now = datetime(2026, 11, 30, 2, 0, tzinfo=UTC)
    h1 = client.headers("GET", "/market/working-dates", now=now, nonce="abc")
    assert h1 == client.headers("GET", "/market/working-dates", now=now, nonce="abc")
    assert 'keyId="key"' in h1["X-Signature"] and h1["Date"] == "Mon, 30 Nov 2026 02:00:00 +0000"
    assert len(sign("k", "s", 1, "n")) == 64


# ── message → bronze ─────────────────────────────────────────────────
TICK = {
    "T": "t",
    "symbol": "FPT",
    "matchPrice": 46.9,
    "matchQtty": 120,
    "totalVolumeTraded": 3000,
    "grossTradeAmount": 1.4,
    "time": {"Seconds": 1795586400, "Nanos": 5},
}


def test_tick_to_bronze_matches_contract():
    key, rec = to_bronze(TICK, "bronze.dnse_tick", {"basicPrice": 46.85, "ceilingPrice": 50.1, "floorPrice": 43.6})
    assert key == "FPT" and rec["msg_type"] == "t" and "T" not in rec
    assert rec["time"].startswith("2026-11-25T06:00:00") and rec["time_raw"] == TICK["time"]
    assert rec["trade_date"] == "2026-11-25" and rec["ref_price"] == 46.85
    assert rec["event_id"] == event_id(TICK)
    assert record_errors(REG.dataset("bronze.dnse_tick"), rec) == []


def test_event_id_ignores_ingest_time():
    _, a = to_bronze(TICK, "bronze.dnse_tick", now=datetime(2026, 1, 1, tzinfo=UTC))
    _, b = to_bronze(TICK, "bronze.dnse_tick", now=datetime(2026, 1, 2, tzinfo=UTC))
    assert a["event_id"] == b["event_id"] and a["ingest_time"] != b["ingest_time"]


def test_index_to_bronze_matches_contract():
    msg = {"T": "mi", "indexName": "VNINDEX", "valueIndexes": 1250.5, "transactTime": 1795586400000}
    key, rec = to_bronze(msg, "bronze.dnse_index")
    assert key == "VNINDEX" and rec["index_name"] == "VNINDEX"
    assert record_errors(REG.dataset("bronze.dnse_index"), rec) == []


def test_quote_to_bronze_matches_contract():
    msg = {"T": "q", "symbol": "HPG", "bid": [{"price": 27, "qtty": 10}], "offer": [], "time": {"Seconds": 1}}
    _, rec = to_bronze(msg, "bronze.dnse_quote")
    assert record_errors(REG.dataset("bronze.dnse_quote"), rec) == []


def test_unparseable_time_is_dead_lettered():
    fake = FakeKafka()
    router = ContractRouter(fake, "test")
    _, rec = to_bronze({**TICK, "time": "not-a-time"}, "bronze.dnse_tick")
    assert rec["time_raw"] == "not-a-time"
    assert router.send("bronze.dnse_tick", "FPT", rec) is False
    ((topic, key, value),) = fake.messages
    assert topic == "ops.deadletter.v1" and key == "dnse.tick.v1" and any("time" in e for e in value["errors"])


def test_tick_units_match_exchange_units():
    u = unit_fields(TICK)
    assert u == {
        "match_volume_shares": 1200,
        "total_volume_shares": 30000,
        "total_value_vnd": 1_400_000_000,
        "match_price_vnd": 46900,
    }
    assert unit_fields({"T": "q", "matchPrice": 1}) == {}


# ── end to end against the mock server ──────────────────────────────
def _load_mock():
    path = Path(__file__).parent / "fixtures" / "mock_dnse_server.py"
    spec = importlib.util.spec_from_file_location("mock_dnse_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StaticSymbols:
    def tracked(self):
        return [("FPT", "test"), ("HPG", "test"), ("VCB", "test")]


def test_producer_end_to_end_with_mock_server(cfg):
    mock = _load_mock()
    websockets = pytest.importorskip("websockets")
    fake = FakeKafka()

    async def scenario():
        async with websockets.serve(lambda ws: mock.handler(ws, interval=0.05), "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            cfg.ws_url, cfg.api_key, cfg.api_secret = f"ws://127.0.0.1:{port}", mock.KEY, mock.SECRET
            hub = Hub(cfg, ContractRouter(fake, "test"), StaticSymbols(), rest=None)
            task = asyncio.create_task(hub.run())
            for _ in range(100):
                await asyncio.sleep(0.05)
                if {"dnse.tick.v1", "dnse.quote.v1", "dnse.index.v1"} <= fake.topics() and len(fake.messages) > 20:
                    break
            hub.stop.set()
            await asyncio.wait_for(task, 5)

    asyncio.run(scenario())
    assert {"dnse.tick.v1", "dnse.quote.v1", "dnse.index.v1"} <= fake.topics()
    assert "ops.deadletter.v1" not in fake.topics(), [m for m in fake.messages if m[0] == "ops.deadletter.v1"][:1]
    ticks = [v for t, _, v in fake.messages if t == "dnse.tick.v1"]
    assert all(v["ref_price"] for v in ticks)  # secdef from the sd channel was applied
    assert {k for t, k, _ in fake.messages if t == "dnse.tick.v1"} <= {"FPT", "HPG", "VCB"}
