"""rest_ingest: bar mapping, quota/history state, jobs end-to-end against fake REST + fake Kafka."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from vnstock_common import market_calendar as cal
from vnstock_common.contracts import load_registry, record_errors
from vnstock_common.settings import load_settings
from vnstock_ingestion.rest_ingest.bars import bar_records
from vnstock_ingestion.rest_ingest.jobs import RestIngest, RestIngestConfig
from vnstock_ingestion.rest_ingest.state import MemoryState

REG = load_registry()
DAY = 86_400
T0 = 1_795_478_400  # 2026-11-24T00:00:00Z


@dataclass
class Meta:
    topic: str
    partition: int
    offset: int


class Future:
    """Already-resolved kafka-python future: callbacks run as soon as they are added."""

    def __init__(self, md: Meta | None, exc: Exception | None = None) -> None:
        self.md, self.exc = md, exc

    def add_callback(self, fn) -> None:
        if self.exc is None:
            fn(self.md)

    def add_errback(self, fn) -> None:
        if self.exc is not None:
            fn(self.exc)


class FakeKafka:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str, dict]] = []
        self.lock = threading.Lock()

    def send(self, topic, key=None, value=None):
        with self.lock:
            self.messages.append((topic, key, value))
            return Future(Meta(topic, hash(key) % 3, len(self.messages) - 1))

    def flush(self):
        pass

    def on(self, topic: str) -> list[dict]:
        return [v for t, _, v in self.messages if t == topic]


class FakeRest:
    def __init__(self, fail: set[str] = frozenset(), n_bars: int = 3) -> None:
        self.fail, self.n_bars, self.calls = fail, n_bars, []
        self.lock = threading.Lock()

    def instruments(self):
        return [
            {"symbol": "FPT", "marketId": "STO", "securityGroupId": "ST"},
            {"symbol": "HPG", "marketId": "STO", "securityGroupId": "ST"},
            {"symbol": "E1VFVN30", "marketId": "STO", "securityGroupId": "EF"},  # ETF: not a stock
        ]

    def ohlc(self, symbol, resolution, start, end, kind="STOCK"):
        with self.lock:
            self.calls.append((symbol, resolution, kind))
        if symbol in self.fail:
            raise RuntimeError(f"OHLC {symbol} HTTP 500")
        return [
            {"t": T0 + i * DAY, "o": 46.0, "h": 47.1, "l": 45.5, "c": 46.9, "v": 1_200_000 + i}
            for i in range(self.n_bars)
        ]


@pytest.fixture()
def cfg() -> RestIngestConfig:
    c = RestIngestConfig.from_settings(load_settings("dev", environ={}))
    c.indexes = ["VNINDEX"]
    c.workers = 2
    return c


def make(cfg, rest=None, tracked=lambda: ["FPT"]):
    kafka, state = FakeKafka(), MemoryState()
    return RestIngest(cfg, rest or FakeRest(), kafka, state, tracked=tracked), kafka, state


# ── mapping ──────────────────────────────────────────────────────────
def test_bar_records_match_contract():
    bars = [{"t": T0, "o": 46.0, "h": 47.1, "l": 45.5, "c": 46.9, "v": 1200.0}]
    (rec,) = bar_records("FPT", "1", bars, "backfill", "STOCK", "run-1", datetime(2026, 11, 30, tzinfo=UTC))
    assert rec["resolution"] == "1m" and rec["volume"] == 1200 and isinstance(rec["volume"], int)
    assert rec["bar_time"] == "2026-11-24T00:00:00+00:00" and rec["trade_date"] == "2026-11-24"
    assert record_errors(REG.dataset("bronze.dnse_bars"), rec) == []


def test_history_start_parses_date_and_duration(cfg):
    now = datetime(2026, 11, 30, tzinfo=UTC)
    assert cfg.history_start("1D", now) == datetime(2000, 1, 1, tzinfo=UTC)
    assert (now - cfg.history_start("1m", now)).days == 92


# ── state ────────────────────────────────────────────────────────────
def test_quota_guard_blocks_over_budget():
    s = MemoryState()
    assert s.use_quota(80, guard=100) and not s.use_quota(30, guard=100) and s.use_quota(20, guard=100)


# ── jobs ─────────────────────────────────────────────────────────────
def test_snapshot_covers_stocks_and_indexes(cfg):
    ingest, kafka, state = make(cfg)
    doc = ingest.snapshot()
    bars = kafka.on("dnse.bars.v1")
    assert {b["symbol"] for b in bars} == {"FPT", "HPG", "VNINDEX"}  # ETF excluded
    assert {b["asset_type"] for b in bars if b["symbol"] == "VNINDEX"} == {"INDEX"}
    assert all(b["kind"] == "snapshot" and b["run_id"] == doc["_id"] for b in bars)
    assert doc["records"] == 9 and doc["rejected"] == 0 and doc["status"] == "produced"
    assert doc["offsets"]["dnse.bars.v1"] and state.runs == [doc]
    assert "ops.deadletter.v1" not in {t for t, _, _ in kafka.messages}


def test_snapshot_records_errors_and_keeps_going(cfg):
    ingest, kafka, _ = make(cfg, FakeRest(fail={"HPG"}))
    doc = ingest.snapshot()
    assert doc["errors"] == 1 and doc["error_sample"][0][0] == "HPG"
    assert {b["symbol"] for b in kafka.on("dnse.bars.v1")} == {"FPT", "VNINDEX"}


def test_snapshot_respects_quota(cfg):
    cfg.ohlc_quota_guard = 2  # 3 symbols needed
    ingest, kafka, state = make(cfg)
    assert ingest.snapshot() == {} and kafka.messages == [] and state.runs == []


def test_history_only_fetches_missing_and_marks_done(cfg):
    ingest, kafka, state = make(cfg)
    state.mark_have("FPT", "1D", 5000)
    doc = ingest.history()
    assert {b["symbol"] for b in kafka.on("dnse.bars.v1")} == {"HPG"}
    assert doc["symbols"] == 1 and state.have("1D") == {"FPT", "HPG"}
    assert ingest.history() == {}  # nothing left


def test_history_with_undelivered_messages_marks_nothing(cfg, monkeypatch):
    class LossyKafka(FakeKafka):
        def send(self, topic, key=None, value=None):
            super().send(topic, key, value)
            return Future(None, TimeoutError("Expiring 50 record(s)"))

    alerts = []
    monkeypatch.setattr("vnstock_ingestion.rest_ingest.jobs.ops_alert", lambda msg, **kw: alerts.append(msg))
    state = MemoryState()
    ingest = RestIngest(cfg, FakeRest(), LossyKafka(), state)
    with pytest.raises(RuntimeError, match="not delivered"):
        ingest.history()
    assert state.have("1D") == set()  # retried on the next run
    assert state.runs[-1]["status"] == "lost" and state.runs[-1]["lost"] > 0 and alerts


def test_backfill_fetches_every_resolution_until_complete(cfg):
    rest = FakeRest()
    ingest, kafka, state = make(cfg, rest, tracked=lambda: ["FPT"])
    ingest.backfill()
    assert {(s, r) for s, r, _ in rest.calls} == {(s, r) for s in ("FPT", "VNINDEX") for r in ("1D", "1H", "1")}
    assert {b["resolution"] for b in kafka.on("dnse.bars.v1")} == {"1D", "1H", "1m"}
    assert state.have("1m") == {"FPT", "VNINDEX"}
    rest.calls.clear()
    assert ingest.backfill() == {} and rest.calls == []  # complete → no more requests


def test_backfill_retries_symbol_missing_one_resolution(cfg):
    ingest, _, state = make(cfg, tracked=lambda: ["FPT"])
    for res in ("1D", "1H"):
        state.mark_have("FPT", res, 1)
    for res in ("1D", "1H", "1m"):
        state.mark_have("VNINDEX", res, 1)
    doc = ingest.backfill()
    assert doc["symbols"] == 1  # FPT lacks 1m → refetched; VNINDEX complete → skipped


def test_invalid_bar_is_dead_lettered(cfg):
    class BadRest(FakeRest):
        def ohlc(self, *a, **k):
            return [{"t": T0, "o": None, "h": 1, "l": 1, "c": 1, "v": 1}]

    ingest, kafka, _ = make(cfg, BadRest())
    doc = ingest.snapshot()
    assert doc["rejected"] == 3 and doc["records"] == 0 and doc["status"] == "empty"
    assert len(kafka.on("ops.deadletter.v1")) == 3


# ── reference data: instruments + refs ───────────────────────────────
class RefRest(FakeRest):
    """FakeRest plus /price/{sym}/secdef and the full instrument list of real payload shapes."""

    def __init__(self, statuses: dict[str, int] | None = None, **kw) -> None:
        super().__init__(**kw)
        self.statuses = statuses or {}
        self.secdef_calls: list[str] = []

    def instruments(self):
        return super().instruments() + [
            {"symbol": "VNINDEX", "marketId": "STO", "securityGroupId": "", "listedDate": "", "indexName": None},
        ]

    def get(self, path, query=None):
        sym = path.split("/")[2]
        self.secdef_calls.append(sym)
        status = self.statuses.get(sym, 200)
        today = cal.now_vn().strftime("%Y-%m-%d 08:00:10.380")
        rec = {"symbol": sym, "boardId": "G1", "marketId": "STO", "basicPrice": 44.6, "ceilingPrice": 47.7}
        return status, [rec | {"floorPrice": 41.5, "time": today}] if status == 200 else {"error": "x"}


def test_instruments_snapshot_all_groups_once_per_day(cfg):
    ingest, kafka, state = make(cfg, RefRest())
    doc = ingest.instruments()
    rows = kafka.on("dnse.instruments.v1")
    assert {r["symbol"] for r in rows} == {"FPT", "HPG", "E1VFVN30", "VNINDEX"}  # every group, not only ST
    vnindex = next(r for r in rows if r["symbol"] == "VNINDEX")
    assert vnindex["listedDate"] is None and doc["rejected"] == 0
    assert ingest.instruments() == {}  # already done today


def test_refs_validated_and_resumable(cfg):
    rest = RefRest()
    ingest, kafka, state = make(cfg, rest, tracked=lambda: ["HPG"])
    ingest.liquidity = {"FPT": 1e9}
    assert ingest.refs(limit=1, sleep=lambda s: None) == 1
    assert rest.secdef_calls == ["HPG"]  # tracked symbols first
    (rec,) = kafka.on("dnse.refs.v1")
    assert rec["symbol"] == "HPG" and rec["time_raw"].endswith("08:00:10.380") and rec["time"].endswith("+00:00")
    assert ingest.refs(sleep=lambda s: None) == 1  # resumes: only FPT left (HPG done today)
    assert rest.secdef_calls == ["HPG", "FPT"]
    assert ingest.refs(sleep=lambda s: None) == 0


def test_refs_rate_limit_pauses_and_errors_are_recorded(cfg):
    cfg.rate_limit_pause_seconds = 0
    rest = RefRest(statuses={"FPT": 429, "HPG": 500})
    ingest, kafka, state = make(cfg, rest, tracked=list)
    assert ingest.refs(sleep=lambda s: None) == 0
    assert kafka.on("dnse.refs.v1") == []
    assert state.runs[-1]["errors"] == 1 and state.runs[-1]["error_sample"][0][0] == "HPG"
    assert state.done_on("refs", cal.now_vn().date().isoformat()) == set()  # both retried next run


def test_refs_stop_event_interrupts(cfg):
    ingest, kafka, _ = make(cfg, RefRest())
    stop = threading.Event()
    stop.set()
    assert ingest.refs(stop=stop, sleep=lambda s: None) == 0 and kafka.on("dnse.refs.v1") == []
