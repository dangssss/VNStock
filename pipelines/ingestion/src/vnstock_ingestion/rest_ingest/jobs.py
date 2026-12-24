"""REST ingest jobs: DNSE OpenAPI → dnse.bars.v1, dnse.refs.v1, dnse.instruments.v1. No views computed here.

- snapshot  every ``snapshot_every_minutes`` during trading hours + once at ``close_snapshot_at``:
            last ``snapshot_lookback_days`` of 1D bars for every listed stock + every index (1 request/symbol).
            Past closes that differ from the recorded ones mean DNSE rescaled that symbol after an ex-date: its full
            history is pulled again in the same run, so bronze never joins two price scales (1D only).
- history   once a day outside trading hours: stocks without recorded closes → full 1D history (from 2000).
- backfill  every ``backfill_every_minutes``: tracked symbols without history → 1D / 1H / 1m at full depth.
- instruments  once a day: full symbol list (every security group) → bronze.dnse_instruments.
- refs      trading days from ``refs_start_at``, in a background thread throttled to the secdef quota
            (1 000/hour): official reference/ceiling/floor price of every stock → bronze.dnse_refs.
            Tracked symbols first, then by traded value from the latest snapshot; skips symbols done today.

Each run writes one ``ops.ingest_runs`` document with the last Kafka offset per partition, so a downstream
sensor (Airflow) can wait until the sink has committed past it. A daily OHLC request budget is enforced in
``ops.api_usage`` (DNSE allows 100 000/day).
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from datetime import time as dtime
from typing import Any

from vnstock_common import market_calendar as cal
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.slack import ops_alert
from vnstock_ingestion.dnse_client import RestClient, pick_secdef
from vnstock_ingestion.rest_ingest.bars import API_RESOLUTION, bar_records, finished_closes
from vnstock_ingestion.rest_ingest.reference import instrument_record, ref_record
from vnstock_ingestion.rest_ingest.state import State

log = logging.getLogger(__name__)
BARS, REFS, INSTRUMENTS = "bronze.dnse_bars", "bronze.dnse_refs", "bronze.dnse_instruments"
PRODUCER_NAME = "pipelines/ingestion/rest_ingest"
_DAYS = re.compile(r"^P(\d+)D$")
MAX_PENDING = 5_000  # messages without a broker ack before send() waits
CHECK_SESSIONS = 10  # finished sessions whose closes are recorded per symbol


@dataclass
class RestIngestConfig:
    snapshot_every_minutes: int = 6
    snapshot_lookback_days: int = 14
    close_snapshot_at: str = "15:05"
    backfill_every_minutes: int = 10
    ohlc_quota_guard: int = 90_000
    workers: int = 4
    refs_start_at: str = "08:01"
    secdef_per_minute: int = 15
    refs_batch: int = 100
    rate_limit_pause_seconds: int = 300
    history_depth: dict[str, str] = field(default_factory=lambda: {"1D": "2000-01-01", "1H": "P1096D", "1m": "P92D"})
    indexes: list[str] = field(default_factory=list)

    @classmethod
    def from_settings(cls, settings: dict) -> RestIngestConfig:
        return cls(**settings["rest_ingest"], indexes=list(settings["market"]["indexes"]))

    def history_start(self, resolution: str, now: datetime) -> datetime:
        depth = self.history_depth[resolution]
        if m := _DAYS.match(depth):
            return now - timedelta(days=int(m.group(1)))
        return datetime.fromisoformat(depth).replace(tzinfo=UTC)


class RecordingProducer:
    """Wraps a Kafka producer: last offset per (topic, partition) and failed deliveries, via send callbacks.

    No future is kept (a full 1D history is ~3.5M bars), and a message the client gives up on (expired batch,
    broker unreachable) is counted — kafka-python's ``flush()`` does not raise for those.
    ``send`` waits while ``max_pending`` messages have no ack: kafka-python 3 has no ``buffer_memory``, so the worker
    threads would queue faster than its sender thread ships, until the container is out of memory.
    """

    def __init__(self, producer: Any, max_pending: int = MAX_PENDING) -> None:
        self.producer = producer
        self.offsets: dict[str, dict[str, int]] = {}
        self.failed = 0
        self.last_error = ""
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(max_pending)

    def check(self) -> None:
        """Raise once a message was lost: the run has to be redone (``Run.finish``), so nothing more is spent on it."""
        if self.failed:
            raise RuntimeError(f"run already lost messages: {self.last_error}")

    def send(self, topic: str, key: Any = None, value: Any = None) -> Any:
        self.check()
        self._slots.acquire()
        try:
            future = self.producer.send(topic, key=key, value=value)
        except Exception:
            self._slots.release()
            raise
        if future is None:
            self._slots.release()
        else:
            future.add_callback(self._delivered)
            future.add_errback(self._failed)
        return future

    def _delivered(self, md: Any) -> None:
        with self._lock:
            part = self.offsets.setdefault(md.topic, {})
            part[str(md.partition)] = max(part.get(str(md.partition), -1), md.offset)
        self._slots.release()

    def _failed(self, exc: Exception) -> None:
        with self._lock:
            self.failed += 1
            self.last_error = str(exc)[:120]
        self._slots.release()

    def flush(self) -> None:
        if hasattr(self.producer, "flush"):
            self.producer.flush()


class Run:
    """One ingest run: validated sends, offsets per (topic, partition), one ops.ingest_runs document."""

    def __init__(self, kind: str, producer: Any, state: State) -> None:
        self.kind, self.state = kind, state
        self.id = f"{kind}-{cal.now_vn():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.started = datetime.now(UTC)
        self.out = RecordingProducer(producer)
        self.router = ContractRouter(self.out, PRODUCER_NAME)
        self.records, self.rejected = 0, 0
        self.errors: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    def send(self, dataset: str, records: list[dict]) -> None:
        with self.lock:
            for rec in records:
                if self.router.send(dataset, rec.get("symbol"), rec):
                    self.records += 1
                else:
                    self.rejected += 1

    def error(self, what: str, exc: Exception) -> None:
        with self.lock:
            self.errors.append((what, str(exc)[:120]))

    def finish(self, **extra: Any) -> dict:
        self.out.flush()
        offsets, lost = self.out.offsets, self.out.failed
        doc = {
            "_id": self.id,
            "kind": self.kind,
            "started_at": self.started,
            "finished_at": datetime.now(UTC),
            "records": self.records,
            "rejected": self.rejected,
            "errors": len(self.errors),
            "error_sample": self.errors[:3],
            "offsets": offsets,
            "lost": lost,
            "status": "lost" if lost else "produced" if self.records else "empty",
            **extra,
        }
        self.state.record_run(doc)
        log.info("%s: %d records, %d rejected, %d errors", self.id, self.records, self.rejected, len(self.errors))
        if lost:  # nothing is marked done (history/refs/instruments) → the next run sends them again
            ops_alert(f"⚠️ rest_ingest {self.kind}: {lost}/{self.records} messages not delivered to Kafka",
                      sample=[self.out.last_error])  # fmt: skip
            raise RuntimeError(f"{self.id}: {lost} of {self.records} messages not delivered to Kafka")
        return doc


class RestIngest:
    def __init__(
        self,
        cfg: RestIngestConfig,
        rest: RestClient,
        producer: Any,
        state: State,
        tracked: Callable[[], list[str]] = list,
    ) -> None:
        self.cfg, self.rest, self.producer, self.state, self.tracked = cfg, rest, producer, state, tracked
        self._universe: dict[str, Any] = {"day": None, "symbols": [], "all": []}
        self.liquidity: dict[str, float] = {}  # traded value of the last snapshot bar, orders the refs job

    # ── universe ──────────────────────────────────────────────────────
    def stock_universe(self) -> list[str]:
        """Listed stocks (securityGroupId=ST) from /market/instruments, reloaded once a day."""
        day = cal.now_vn().date()
        if self._universe["day"] != day:
            everything = self.rest.instruments()
            symbols = sorted(x["symbol"] for x in everything if x.get("securityGroupId") == "ST")
            if not symbols:
                raise RuntimeError("/market/instruments returned no stocks")
            self._universe.update(day=day, symbols=symbols, all=everything)
        return self._universe["symbols"]

    def asset_type(self, symbol: str) -> str:
        return "INDEX" if symbol in self.cfg.indexes else "STOCK"

    def fetch(self, run: Run, symbol: str, resolution: str, start: datetime, kind: str) -> list[dict]:
        run.out.check()
        now = datetime.now(UTC)
        api_res = API_RESOLUTION[resolution]
        bars = self.rest.ohlc(symbol, api_res, int(start.timestamp()), int(now.timestamp()), self.asset_type(symbol))
        run.send(BARS, bar_records(symbol, api_res, bars, kind, self.asset_type(symbol), run.id, now))
        if kind == "snapshot" and bars and bars[-1].get("v") is not None:
            self.liquidity[symbol] = float(bars[-1]["c"]) * float(bars[-1]["v"])
        return bars

    # ── jobs ──────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        """Last N days of 1D bars for all stocks + indexes (feeds 24h/7d views and top-volume in batch).

        A symbol whose last recorded session is older than N days is read from that session on: a lake that was off for
        weeks gets no gap, and there is always a recorded close to compare with.
        """
        symbols = self.stock_universe() + sorted(self.cfg.indexes)
        if not self.state.use_quota(len(symbols), self.cfg.ohlc_quota_guard):
            return {}
        run = Run("snapshot", self.producer, self.state)
        midnight = cal.now_vn().replace(hour=0, minute=0, second=0, microsecond=0)
        start = midnight - timedelta(days=self.cfg.snapshot_lookback_days)
        t0 = time.time()
        recorded = self.state.closes()
        same_scale: dict[str, dict[str, float]] = {}
        rescaled: list[str] = []

        def one(sym: str) -> None:
            old, since = recorded.get(sym), start
            if old:
                since = min(start, datetime.fromisoformat(max(old)).replace(tzinfo=midnight.tzinfo))
            try:
                new = finished_closes(self.fetch(run, sym, "1D", since, "snapshot"))
            except Exception as e:
                run.error(sym, e)
                return
            if old is None or not new:  # history() has not recorded it yet · DNSE answered nothing: keep the record
                return
            first = since.date().isoformat()
            if any(new.get(day) != close for day, close in old.items() if day >= first):
                rescaled.append(sym)
            else:
                same_scale[sym] = dict(sorted(new.items())[-CHECK_SESSIONS:])

        with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
            list(pool.map(one, symbols))
        if len(run.errors) > len(symbols) * 0.05:
            ops_alert(f"⚠️ rest_ingest snapshot: {len(run.errors)}/{len(symbols)} symbols failed", sample=run.errors[:3])
        doc = run.finish(symbols=len(symbols), seconds=round(time.time() - t0), rescaled=sorted(rescaled))
        self.state.save_closes({s: c for s, c in same_scale.items() if c != recorded[s]})
        if rescaled:
            log.info("DNSE rescaled %s: pulling their full history again", ", ".join(sorted(rescaled)))
            self.history(sorted(rescaled))
        return doc

    def history(self, only: list[str] | None = None) -> dict:
        """Full 1D history of ``only``, or of every stock without recorded closes: a new symbol, or a history pulled
        before closes were recorded, whose price scale nobody can vouch for."""
        recorded = self.state.closes()
        symbols = only or [s for s in self.stock_universe() if s not in recorded]
        if not symbols or not self.state.use_quota(len(symbols), self.cfg.ohlc_quota_guard):
            return {}
        run = Run("history", self.producer, self.state)
        start = self.cfg.history_start("1D", datetime.now(UTC))

        def one(sym: str) -> tuple[int, dict[str, float]] | None:
            try:
                bars = self.fetch(run, sym, "1D", start, "history")
                if not bars and recorded.get(sym):
                    raise RuntimeError("no bars for a symbol that had some")
                return len(bars), finished_closes(bars[-CHECK_SESSIONS - 1 :])
            except Exception as e:
                run.error(sym, e)
                return None

        with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
            done = {s: r for s, r in zip(symbols, pool.map(one, symbols), strict=True) if r}
        doc = run.finish(symbols=len(done))
        for sym, (n, _) in done.items():
            self.state.mark_have(sym, "1D", n)
        self.state.save_closes({sym: closes for sym, (_, closes) in done.items()})
        return doc

    def backfill(self, only: list[str] | None = None) -> dict:
        """Tracked symbols (or ``only``) without history → every resolution in history_depth."""
        targets = only or list(dict.fromkeys(self.tracked() + sorted(self.cfg.indexes)))
        if not only:  # done = history present for EVERY configured resolution
            done = set.intersection(*(self.state.have(res) for res in self.cfg.history_depth))
            targets = [s for s in targets if s not in done]
        n_requests = len(targets) * len(self.cfg.history_depth)
        if not targets or not self.state.use_quota(n_requests, self.cfg.ohlc_quota_guard):
            return {}
        run, now, counts = Run("backfill", self.producer, self.state), datetime.now(UTC), {}
        closes = {}
        for sym in targets:
            for res in self.cfg.history_depth:
                try:
                    bars = self.fetch(run, sym, res, self.cfg.history_start(res, now), "backfill")
                except Exception as e:
                    run.error(f"{sym}:{res}", e)
                    continue
                counts[(sym, res)] = len(bars)
                if res == "1D":
                    closes[sym] = finished_closes(bars[-CHECK_SESSIONS - 1 :])
        doc = run.finish(symbols=len(targets))
        for (sym, res), n in counts.items():
            self.state.mark_have(sym, res, n)
        self.state.save_closes(closes)
        return doc

    def instruments(self) -> dict:
        """Daily snapshot of the whole symbol list (every security group), once per VN day."""
        day = cal.now_vn().date()
        if "*" in self.state.done_on("instruments", day.isoformat()):
            return {}
        self.stock_universe()
        run = Run("instruments", self.producer, self.state)
        run.send(INSTRUMENTS, [instrument_record(x, day, run.id) for x in self._universe["all"]])
        doc = run.finish(symbols=len(self._universe["all"]))
        if run.records:
            self.state.mark_done("instruments", "*", day.isoformat())
        return doc

    def refs_order(self, day: str) -> list[str]:
        """Stocks still missing today's refs: tracked first, then by traded value, then the rest."""
        done = self.state.done_on("refs", day)
        stocks = self.stock_universe()
        universe = set(stocks)
        by_value = sorted(stocks, key=lambda s: -self.liquidity.get(s, 0.0))
        ordered = [s for s in self.tracked() if s in universe] + by_value
        return [s for s in dict.fromkeys(ordered) if s not in done]

    def refs(
        self,
        stop: threading.Event | None = None,
        limit: int | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> int:
        """Official refs of the day → bronze.dnse_refs, throttled to the secdef quota; one run per batch."""
        stop = stop or threading.Event()
        today = cal.now_vn().date()
        todo = self.refs_order(today.isoformat())[: limit or None]
        interval = 60 / self.cfg.secdef_per_minute
        run, sent = Run("refs", self.producer, self.state), 0
        for i, sym in enumerate(todo):
            if stop.is_set():
                break
            t0 = time.monotonic()
            status, body = self.rest.get(f"/price/{sym}/secdef", {"boardId": "G1"})
            if status == 429:
                log.warning("secdef rate limited — pause %ss", self.cfg.rate_limit_pause_seconds)
                stop.wait(self.cfg.rate_limit_pause_seconds)
                continue
            rec = pick_secdef(body, "G1", today) if status == 200 else None
            if rec:
                before = run.records
                run.send(REFS, [ref_record(rec, run.id)])
                if run.records > before:
                    self.state.mark_done("refs", sym, today.isoformat())
                    sent += 1
            elif status != 200:
                run.error(sym, RuntimeError(f"secdef HTTP {status}"))
            if (i + 1) % self.cfg.refs_batch == 0:
                run.finish()
                run = Run("refs", self.producer, self.state)
            sleep(max(interval - (time.monotonic() - t0), 0))
        run.finish(symbols=len(todo))
        log.info("refs %s: %d/%d symbols", today, sent, len(todo))
        return sent

    # ── service loop ──────────────────────────────────────────────────
    def run_forever(self, stop: threading.Event, tick_seconds: float = 20) -> None:
        snap_every = timedelta(minutes=self.cfg.snapshot_every_minutes)
        backfill_every = timedelta(minutes=self.cfg.backfill_every_minutes)
        close_at = dtime.fromisoformat(self.cfg.close_snapshot_at)
        last_snap = self.state.last_run("snapshot")
        last = {"snap": cal.now_vn() if last_snap and datetime.now(UTC) - last_snap < snap_every else None}
        last["backfill"] = None
        done_today: dict[str, str] = {}
        refs_at = dtime.fromisoformat(self.cfg.refs_start_at)
        refs_thread: threading.Thread | None = None
        log.info("rest_ingest started")
        while not stop.is_set():
            now = cal.now_vn()
            today = now.date().isoformat()
            try:
                if done_today.get("instruments") != today:
                    done_today["instruments"] = today
                    self.instruments()
                refs_due = cal.is_trading_day(now.date()) and now.time() >= refs_at
                if refs_due and done_today.get("refs") != today and not (refs_thread and refs_thread.is_alive()):
                    done_today["refs"] = today
                    refs_thread = threading.Thread(target=self.refs, args=(stop,), name="refs", daemon=True)
                    refs_thread.start()
                if cal.is_trading_time(now) and (last["snap"] is None or now - last["snap"] >= snap_every):
                    last["snap"] = now
                    self.snapshot()
                if cal.is_trading_day(now.date()) and now.time() >= close_at and done_today.get("close") != today:
                    done_today["close"] = today  # closing bars → batch computes the daily summary
                    self.snapshot()
                if not cal.is_trading_time(now) and done_today.get("history") != today:
                    done_today["history"] = today
                    self.history()
                if last["backfill"] is None or now - last["backfill"] >= backfill_every:
                    last["backfill"] = now
                    self.backfill()
            except Exception as e:
                log.exception("rest_ingest job failed")
                ops_alert("⚠️ rest_ingest: REST job failed", error=f"{type(e).__name__}: {e}")
            stop.wait(tick_seconds)
        if refs_thread:
            refs_thread.join(timeout=10)
        log.info("rest_ingest stopped")
