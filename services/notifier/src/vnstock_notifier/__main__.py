"""Entry point (compose: notifier).

    python -m vnstock_notifier            # alerts.fired.v1 + ops.deadletter.v1 → Slack, status in app.alerts
    python -m vnstock_notifier digest     # print today's digest (AL-34) without sending

Env: MONGO_URI (required), SLACK_WEBHOOK_ALERTS / SLACK_WEBHOOK_OPS (without them alerts stay on the dashboard).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import sys
import time

from vnstock_common import market_calendar as cal
from vnstock_common.contracts import load_registry
from vnstock_common.logs import setup_logging
from vnstock_common.retry import until_ok
from vnstock_common.settings import load_settings
from vnstock_common.slack import send, webhook

log = logging.getLogger("vnstock_notifier")
TOPICS = ("alerts.fired.v1", "ops.deadletter.v1")


def main(argv: list[str] | None = None) -> int:
    from kafka import KafkaConsumer
    from pymongo import MongoClient

    from vnstock_notifier.notifier import Notifier, NotifierConfig, build_digest

    args = sys.argv[1:] if argv is None else argv
    settings = load_settings()
    setup_logging(settings, "vnstock_notifier")
    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    if not uri:
        raise SystemExit("MONGO_URI missing: the notifier records delivery status in Mongo app.alerts")
    dbs = settings["serving"]["mongo"]["databases"]
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    until_ok(lambda: client.admin.command("ping"), "Mongo ping")
    app, rt = client[dbs["app"]], client[dbs["realtime"]]
    if args[:1] == ["digest"]:
        title, fields = build_digest(rt, app, cal.now_vn().date())
        print("\n".join([title, "", *(f"{k}: {v}" for k, v in fields.items())]))
        return 0

    defaults = load_registry().get("AlertRuleSet", "default").spec.get("defaults") or {}
    cfg = NotifierConfig.from_settings(settings, defaults)
    k = settings["kafka"]
    consumer = KafkaConsumer(
        *TOPICS,
        bootstrap_servers=k["bootstrap"],
        client_id=f"{k['client_id_prefix']}-{cfg.group_id}",
        group_id=cfg.group_id,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
    )
    n = Notifier(app, rt, cfg, send, lambda ch: bool(webhook(ch)), is_trading_day=cal.is_trading_day)
    log.info(
        "notifier started (Slack alerts %s, ops %s; group %ss, quiet %s)",
        "on" if webhook("alerts") else "OFF — dashboard only", "on" if webhook("ops") else "OFF",
        cfg.group_window_s, cfg.quiet_hours or "off",
    )  # fmt: skip
    log.info("recovered %d pending alerts", n.recover())
    stop = {"v": False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.update(v=True))
    t_sched = 0.0
    while not stop["v"]:
        try:
            batch = consumer.poll(timeout_ms=1000, max_records=100)
            now_vn = cal.now_vn()
            for tp, recs in batch.items():
                for r in recs:
                    try:
                        value = json.loads(r.value)
                    except (TypeError, ValueError):
                        continue
                    if tp.topic == "alerts.fired.v1":
                        n.handle(value, now_vn)
                    else:
                        n.on_deadletter(value)
            if batch:
                consumer.commit()  # held alerts are 'held' in Mongo → recover() picks them up after a crash
            n.flush_due()
            if time.monotonic() - t_sched > 30:
                t_sched = time.monotonic()
                n.scheduled(now_vn)
        except Exception as e:  # noqa: BLE001 — keep the notifier alive; ops gets told
            log.exception("notifier loop")
            if webhook("ops"):
                with contextlib.suppress(Exception):
                    send("ops", "⚠️ notifier lỗi", fields={"error": f"{type(e).__name__}: {e}"[:300]})
            time.sleep(5)
    n.flush_due(force=True)  # stopping: send what is being grouped
    consumer.close()
    log.info("notifier stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
