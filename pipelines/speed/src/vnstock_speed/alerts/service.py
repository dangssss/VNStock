"""Alert engine service (ADR-0010): Kafka → ``Engine`` → Mongo ``app.alerts`` + topic ``alerts.fired.v1``.

- Inputs: dnse.tick.v1 (AL-01..05), dnse.foreign.v1 (AL-06), dnse.index.v1 (AL-07), news.tagged.v1 (AL-08/09),
  corp.results.v1 (BR-03); silver.corp_events from Mongo serving_batch every ``events_every_s`` (AL-10).
- Rules reloaded every ``rules_every_s`` (contract defaults + app.watchlists + app.alert_rules); 20-session average
  volume from serving_batch.market_snapshot (latest day) every ``stats_every_s``.
- An alert is first inserted in ``app.alerts`` (``_id`` = alert_id): a duplicate key means it fired before a restart
  and is not published again (AL-31). Then it goes to ``alerts.fired.v1`` through the ContractRouter. Kafka offsets are
  committed after both (at-least-once, idempotent).
- Cooldowns are rebuilt from the last 24 h of ``app.alerts`` at start (AL-30).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from vnstock_common.market_calendar import now_vn, session_fraction
from vnstock_speed.alerts.engine import VN, Alert, Engine, parse_ts
from vnstock_speed.alerts.rules import compile_rules

log = logging.getLogger(__name__)
TOPICS = ("dnse.tick.v1", "dnse.foreign.v1", "dnse.index.v1", "news.tagged.v1", "corp.results.v1")
DATASET = "gold.alerts_fired"


@dataclass
class AlertConfig:
    group_id: str = "alert-engine"
    rules_every_s: float = 30
    stats_every_s: float = 600
    events_every_s: float = 600
    events_horizon_days: int = 31
    poll_timeout_ms: int = 1000
    max_poll_records: int = 2000

    @classmethod
    def from_settings(cls, settings: dict) -> AlertConfig:
        cfg = settings.get("alerts") or {}
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def to_doc(rec: dict) -> dict:
    """gold.alerts_fired record → app.alerts document (dates as BSON dates, delivery status for the notifier)."""
    doc = {"_id": rec["alert_id"], **rec, "status": "queued"}
    for k in ("event_time", "fired_at"):
        doc[k] = parse_ts(rec[k])
    return doc


class AlertService:
    def __init__(
        self,
        app_db: Any,
        batch_db: Any,
        router: Any,
        ruleset: dict,
        cfg: AlertConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.app, self.batch, self.router, self.ruleset, self.cfg, self.clock = (
            app_db,
            batch_db,
            router,
            ruleset,
            cfg,
            clock,
        )
        self.engine = Engine(self.load_rules(), self.load_avg_vol(), self.load_last())
        self.t_rules = self.t_stats = clock()
        self.t_events: float | None = None
        self.fired = 0

    # ── state from Mongo ──────────────────────────────────────────────
    def load_rules(self) -> dict:
        return compile_rules(
            self.ruleset, list(self.app["watchlists"].find({})), list(self.app["alert_rules"].find({}))
        )

    def load_avg_vol(self) -> dict[str, float]:
        latest = self.batch["market_snapshot"].find_one({}, {"trade_date": 1}, sort=[("trade_date", -1)])
        if not latest:
            return {}
        rows = self.batch["market_snapshot"].find(
            {"trade_date": latest["trade_date"], "avg_volume_20d": {"$gt": 0}}, {"symbol": 1, "avg_volume_20d": 1}
        )
        return {r["symbol"]: r["avg_volume_20d"] for r in rows}

    def load_last(self) -> dict:
        since = datetime.now(UTC) - timedelta(days=1)
        last: dict = {}
        for a in self.app["alerts"].find(
            {"event_time": {"$gte": since}}, {"rule_id": 1, "symbol": 1, "variant": 1, "event_time": 1}
        ):
            key = (a["rule_id"], a.get("symbol"), a.get("variant") or "")
            t = parse_ts(a["event_time"])
            if t and (key not in last or t > last[key]):
                last[key] = t
        return last

    def due_events(self) -> list[Alert]:
        today = now_vn().date()
        horizon = (today + timedelta(days=self.cfg.events_horizon_days)).isoformat()
        evs = list(
            self.batch["corp_events"].find(
                {
                    "symbol": {"$in": sorted(self.engine.watch)},
                    "event_date": {"$gte": today.isoformat(), "$lte": horizon},
                },
                {"history": 0},
            )
        )
        return self.engine.corp_events(evs, today, datetime.now(UTC))

    def refresh(self) -> list[Alert]:
        now = self.clock()
        if now - self.t_rules > self.cfg.rules_every_s:
            self.engine.set_rules(self.load_rules())
            self.t_rules = now
        if now - self.t_stats > self.cfg.stats_every_s:
            self.engine.avg_vol = self.load_avg_vol()
            self.t_stats = now
        if self.t_events is None or now - self.t_events > self.cfg.events_every_s:
            self.t_events = now
            return self.due_events()
        return []

    # ── evaluation ────────────────────────────────────────────────────
    def handle(self, topic: str, value: dict, record_ms: int | None, now: datetime) -> list[Alert]:
        e = self.engine
        if topic == "dnse.tick.v1":
            vn_now = now.astimezone(VN)
            return e.on_tick(value, now, session_fraction(vn_now.date(), vn_now))
        if topic == "dnse.foreign.v1":
            return e.on_foreign(value, now)
        if topic == "dnse.index.v1":
            return e.on_index(value, now)
        if topic == "news.tagged.v1":
            received = datetime.fromtimestamp(record_ms / 1000, UTC) if record_ms else None
            return e.on_news(value, now, received)
        if topic == "corp.results.v1":
            return e.on_result(value, now)
        return []

    def emit(self, alerts: list[Alert]) -> int:
        from pymongo.errors import DuplicateKeyError

        n = 0
        for a in alerts:
            rec = a.record()
            try:
                self.app["alerts"].insert_one(to_doc(rec))
            except DuplicateKeyError:
                continue  # fired before a restart (AL-31): not published twice
            if self.router.send(DATASET, rec["symbol"] or "-", rec):
                n += 1
                log.info("ALERT %s %s", rec["code"], rec["title"])
        self.router.producer.flush()
        self.fired += n
        return n

    def run(self, consumer: Any, should_stop: Callable[[], bool]) -> None:
        consumer.subscribe(list(TOPICS))
        log.info(
            "alert engine: %d watched symbols, %d rules for every symbol",
            len(self.engine.watch),
            len(self.engine.rules.get("*", [])),
        )
        while not should_stop():
            fired = self.refresh()
            batch = consumer.poll(timeout_ms=self.cfg.poll_timeout_ms, max_records=self.cfg.max_poll_records)
            now = datetime.now(UTC)
            for tp, recs in batch.items():
                for r in recs:
                    try:
                        value = json.loads(r.value)
                    except (TypeError, ValueError):
                        continue  # not our job: producers dead-letter bad records
                    if isinstance(value, dict):
                        fired += self.handle(tp.topic, value, r.timestamp, now)
            if fired:
                self.emit(fired)
            if batch:
                consumer.commit()
        consumer.close()
        log.info("alert engine stopped (%d alerts)", self.fired)
