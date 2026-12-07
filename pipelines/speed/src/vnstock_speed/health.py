"""Speed-layer health check, run by Airflow (``vnstock_speed_health``) every few minutes during the session.

    python -m vnstock_speed.health          # exit 0 = healthy, 1 = at least one check failed

Checks (thresholds: configs → speed.health):
- freshness of the realtime views the streaming job writes (Mongo serving_rt.tick, serving_rt.rt_index) — only
  inside trading hours (lunch break and closed days would always look stale);
- Kafka consumer lag of the long-running consumers that commit offsets to Kafka (groups without committed offsets,
  e.g. hdfs-sink which keeps its offsets in Delta, are reported as ``n/a`` and do not fail).

A failure posts once to #stock-ops per ``cooldown_seconds`` (state in Mongo ops.health_state), so a 5-minute schedule
does not spam the channel; the task still fails so the Airflow grid shows the outage.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta

from vnstock_common import market_calendar as cal
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings
from vnstock_common.slack import ops_alert

log = logging.getLogger("vnstock_speed.health")
DEFAULTS = {
    "max_tick_age_seconds": 300,
    "max_index_age_seconds": 300,
    "max_lag": 50_000,
    "groups": ["es-sink", "alert-engine", "alert-notifier", "news-processor"],
    "cooldown_seconds": 1800,
}


@dataclass
class Check:
    name: str
    ok: bool
    value: str


def freshness(name: str, latest: datetime | None, now: datetime, max_age_s: int) -> Check:
    if latest is None:
        return Check(name, False, "no data")
    if latest.tzinfo is None:  # pymongo returns naive UTC datetimes
        latest = latest.replace(tzinfo=UTC)
    age = (now - latest).total_seconds()
    return Check(name, age <= max_age_s, f"{age:.0f}s old (max {max_age_s}s)")


def lag_check(group: str, committed: dict, end: dict, max_lag: int) -> Check:
    """``committed``/``end``: {TopicPartition: offset}. No committed offsets → n/a (not a failure)."""
    if not committed:
        return Check(f"lag {group}", True, "n/a (no committed offsets)")
    lag = sum(max(end.get(tp, off) - off, 0) for tp, off in committed.items())
    return Check(f"lag {group}", lag <= max_lag, f"{lag} msgs (max {max_lag})")


def mongo_checks(settings: dict, cfg: dict, now: datetime) -> list[Check]:
    from pymongo import DESCENDING, MongoClient

    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    if not uri:
        return [Check("mongo", False, "MONGO_URI missing")]
    db = MongoClient(uri, serverSelectionTimeoutMS=5000)[settings["serving"]["mongo"]["databases"]["realtime"]]
    tick = db["tick"].find_one({}, {"ts": 1}, sort=[("ts", DESCENDING)])
    index = db["rt_index"].find_one({}, {"ts": 1}, sort=[("ts", DESCENDING)])
    return [
        freshness("serving_rt.tick", tick and tick.get("ts"), now, cfg["max_tick_age_seconds"]),
        freshness("serving_rt.rt_index", index and index.get("ts"), now, cfg["max_index_age_seconds"]),
    ]


def group_offsets(admin, groups: list[str], attempts: int = 3, wait_s: float = 2.0) -> dict:
    """{group: {TopicPartition: OffsetAndMetadata} | Exception} — kafka-python 3.x ``list_group_offsets``, 2.x
    ``list_consumer_group_offsets``. Retriable broker errors (e.g. CoordinatorLoadInProgress right after a Kafka
    restart) are retried; a group that still fails maps to the exception instead of crashing the whole check."""

    def fetch(group: str) -> dict:
        if hasattr(admin, "list_group_offsets"):
            return admin.list_group_offsets([group]).get(group) or {}
        return admin.list_consumer_group_offsets(group)

    out: dict = {}
    for group in groups:
        for attempt in range(attempts):
            try:
                out[group] = fetch(group)
                break
            except Exception as e:
                out[group] = e
                if attempt + 1 < attempts and getattr(e, "retriable", False):
                    time.sleep(wait_s)
                    continue
                break
    return out


def end_offsets(admin, partitions: list) -> dict:
    """Latest offset per partition via the admin client (KafkaConsumer.end_offsets raises KeyError in kafka-python 3
    for partitions it has no metadata for)."""
    if not partitions:
        return {}
    from kafka.admin import OffsetSpec

    return {
        tp: o.offset for tp, o in admin.list_partition_offsets(dict.fromkeys(partitions, OffsetSpec.LATEST)).items()
    }


def kafka_checks(settings: dict, cfg: dict) -> list[Check]:
    from kafka import KafkaAdminClient

    k = settings["kafka"]
    admin = KafkaAdminClient(bootstrap_servers=k["bootstrap"], client_id=f"{k['client_id_prefix']}-health")
    try:
        out = []
        for group, offsets in group_offsets(admin, cfg["groups"]).items():
            if isinstance(offsets, Exception):
                out.append(Check(f"lag {group}", False, f"error {type(offsets).__name__}"))
                continue
            committed = {tp: m.offset for tp, m in offsets.items() if m.offset >= 0}
            out.append(lag_check(group, committed, end_offsets(admin, list(committed)), cfg["max_lag"]))
        return out
    finally:
        admin.close()


def alert_with_cooldown(settings: dict, failed: list[Check], cooldown_s: int, now: datetime) -> bool:
    """Post to #stock-ops unless an alert went out less than ``cooldown_s`` ago. Returns True if it posted."""
    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    state = None
    if uri:
        from pymongo import MongoClient

        state = MongoClient(uri, serverSelectionTimeoutMS=5000)[settings["serving"]["mongo"]["databases"]["ops"]][
            "health_state"
        ]
        last = (state.find_one({"_id": "speed"}) or {}).get("alerted_at")
        if last and now - last.replace(tzinfo=UTC) < timedelta(seconds=cooldown_s):
            return False
    ops_alert("⚠️ Speed layer không khỏe", **{c.name: c.value for c in failed})
    if state is not None:
        state.update_one({"_id": "speed"}, {"$set": {"alerted_at": now}}, upsert=True)
    return True


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    setup_logging(settings, "vnstock_speed.health")
    cfg = {**DEFAULTS, **settings.get("speed", {}).get("health", {})}
    now = datetime.now(UTC)
    checks: list[Check] = []
    if cal.is_trading_time(now):
        checks += mongo_checks(settings, cfg, now)
    else:
        log.info("outside trading hours — freshness checks skipped")
    checks += kafka_checks(settings, cfg)
    failed = [c for c in checks if not c.ok]
    if failed:
        alert_with_cooldown(settings, failed, cfg["cooldown_seconds"], now)
    print("RESULT speed_health " + json.dumps([asdict(c) for c in checks], ensure_ascii=False), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
