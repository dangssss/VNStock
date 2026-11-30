"""REST ingest jobs: DNSE OpenAPI OHLC → dnse.bars.v1 (bronze.dnse_bars). No views are computed here.

- snapshot  every ``snapshot_every_minutes`` during trading hours + once at ``close_snapshot_at``:
            last ``snapshot_lookback_days`` of 1D bars for every listed stock + every index (1 request/symbol).
- history   once a day outside trading hours: stocks without 1D history → full 1D history (from 2000).
- backfill  every ``backfill_every_minutes``: tracked symbols without history → 1D / 1H / 1m at full depth.

Each run writes one ``ops.ingest_runs`` document with the last Kafka offset per partition, so a downstream
sensor (Airflow) can wait until the sink has committed past it. A daily OHLC request budget is enforced in
``ops.api_usage`` (DNSE allows 100 000/day).

Not ported yet (no contract): dnse.refs (official reference prices) and dnse.instruments (symbol universe)
— see MIGRATION.md. Ported from archive/v1-poc:pipeline/jobs.py.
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
from vnstock_ingestion.dnse_client import RestClient
from vnstock_ingestion.rest_ingest.bars import API_RESOLUTION, bar_records
from vnstock_ingestion.rest_ingest.state import State

log = logging.getLogger(__name__)
DATASET = "bronze.dnse_bars"
PRODUCER_NAME = "pipelines/ingestion/rest_ingest"
_DAYS = re.compile(r"^P(\d+)D$")


@dataclass
class RestIngestConfig:
    snapshot_every_minutes: int = 6
    snapshot_lookback_days: int = 14
    close_snapshot_at: str = "15:05"
    backfill_every_minutes: int = 10
    ohlc_quota_guard: int = 90_000
    workers: int = 4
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
    """Wraps a Kafka producer and keeps the send futures so a run can report its last offsets."""

    def __init__(self, producer: Any) -> None:
        self.producer = producer
        self.futures: list[Any] = []

    def send(self, topic: str, key: Any = None, value: Any = None) -> Any:
        future = self.producer.send(topic, key=key, value=value)
        if future is not None:
            self.futures.append(future)
        return future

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

    def send_bars(self, records: list[dict]) -> None:
        with self.lock:
            for rec in records:
                if self.router.send(DATASET, rec["symbol"], rec):
                    self.records += 1
                else:
                    self.rejected += 1

    def error(self, what: str, exc: Exception) -> None:
        with self.lock:
            self.errors.append((what, str(exc)[:120]))

    def finish(self, **extra: Any) -> dict:
        self.out.flush()
        offsets: dict[str, dict[str, int]] = {}
        for f in self.out.futures:
            md = f.get(timeout=30)
            part = offsets.setdefault(md.topic, {})
            part[str(md.partition)] = max(part.get(str(md.partition), -1), md.offset)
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
            "status": "produced" if self.records else "empty",
            **extra,
        }
        self.state.record_run(doc)
        log.info("%s: %d bars, %d rejected, %d errors", self.id, self.records, self.rejected, len(self.errors))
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
        self._universe: dict[str, Any] = {"day": None, "symbols": []}

    # ── universe ──────────────────────────────────────────────────────
    def stock_universe(self) -> list[str]:
        """Listed stocks (securityGroupId=ST) from /market/instruments, reloaded once a day."""
        day = cal.now_vn().date()
        if self._universe["day"] != day:
            symbols = sorted(x["symbol"] for x in self.rest.instruments() if x.get("securityGroupId") == "ST")
            if not symbols:
                raise RuntimeError("/market/instruments returned no stocks")
            self._universe.update(day=day, symbols=symbols)
        return self._universe["symbols"]

    def asset_type(self, symbol: str) -> str:
        return "INDEX" if symbol in self.cfg.indexes else "STOCK"

    def fetch(self, run: Run, symbol: str, resolution: str, start: datetime, kind: str) -> int:
        now = datetime.now(UTC)
        api_res = API_RESOLUTION[resolution]
        bars = self.rest.ohlc(symbol, api_res, int(start.timestamp()), int(now.timestamp()), self.asset_type(symbol))
        run.send_bars(bar_records(symbol, api_res, bars, kind, self.asset_type(symbol), run.id, now))
        return len(bars)

    # ── jobs ──────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        """Last N days of 1D bars for all stocks + indexes (feeds 24h/7d views and top-volume in batch)."""
        symbols = self.stock_universe() + sorted(self.cfg.indexes)
        if not self.state.use_quota(len(symbols), self.cfg.ohlc_quota_guard):
            return {}
        run = Run("snapshot", self.producer, self.state)
        midnight = cal.now_vn().replace(hour=0, minute=0, second=0, microsecond=0)
        start = midnight - timedelta(days=self.cfg.snapshot_lookback_days)
        t0 = time.time()

        def one(sym: str) -> None:
            try:
                self.fetch(run, sym, "1D", start, "snapshot")
            except Exception as e:
                run.error(sym, e)

        with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
            list(pool.map(one, symbols))
        if len(run.errors) > len(symbols) * 0.05:
            ops_alert(f"⚠️ rest_ingest snapshot: {len(run.errors)}/{len(symbols)} symbols failed", sample=run.errors[:3])
        return run.finish(symbols=len(symbols), seconds=round(time.time() - t0))

    def history(self, only: list[str] | None = None) -> dict:
        """Stocks without 1D history → full 1D history."""
        symbols = only or [s for s in self.stock_universe() if s not in self.state.have("1D")]
        if not symbols or not self.state.use_quota(len(symbols), self.cfg.ohlc_quota_guard):
            return {}
        run = Run("history", self.producer, self.state)
        start = self.cfg.history_start("1D", datetime.now(UTC))

        def one(sym: str) -> tuple[str, int | None]:
            try:
                return sym, self.fetch(run, sym, "1D", start, "history")
            except Exception as e:
                run.error(sym, e)
                return sym, None

        with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
            done = [(s, n) for s, n in pool.map(one, symbols) if n is not None]
        doc = run.finish(symbols=len(done))
        for sym, n in done:
            self.state.mark_have(sym, "1D", n)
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
        for sym in targets:
            for res in self.cfg.history_depth:
                try:
                    counts[(sym, res)] = self.fetch(run, sym, res, self.cfg.history_start(res, now), "backfill")
                except Exception as e:
                    run.error(f"{sym}:{res}", e)
        doc = run.finish(symbols=len(targets))
        for (sym, res), n in counts.items():
            self.state.mark_have(sym, res, n)
        return doc

    # ── service loop ──────────────────────────────────────────────────
    def run_forever(self, stop: threading.Event, tick_seconds: float = 20) -> None:
        snap_every = timedelta(minutes=self.cfg.snapshot_every_minutes)
        backfill_every = timedelta(minutes=self.cfg.backfill_every_minutes)
        close_at = dtime.fromisoformat(self.cfg.close_snapshot_at)
        last_snap = self.state.last_run("snapshot")
        last = {"snap": cal.now_vn() if last_snap and datetime.now(UTC) - last_snap < snap_every else None}
        last["backfill"] = None
        done_today: dict[str, str] = {}
        log.info("rest_ingest started")
        while not stop.is_set():
            now = cal.now_vn()
            today = now.date().isoformat()
            try:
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
        log.info("rest_ingest stopped")
