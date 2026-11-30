"""Entry point (compose: alert-engine): ``python -m vnstock_speed.alerts``.

Env: MONGO_URI (required: rules in ``app``, averages/events in ``serving_batch``, fired alerts in ``app.alerts``).
"""

from __future__ import annotations

import logging
import os
import signal
import sys

from vnstock_common.contracts import load_registry
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.logs import setup_logging
from vnstock_common.retry import until_ok
from vnstock_common.settings import load_settings

log = logging.getLogger("vnstock_speed.alerts")
RULESET = "default"


def main() -> int:
    from kafka import KafkaConsumer
    from pymongo import ASCENDING, DESCENDING, MongoClient

    from vnstock_batch.kafka_util import json_producer
    from vnstock_speed.alerts.service import AlertConfig, AlertService

    settings = load_settings()
    setup_logging(settings, "vnstock_speed.alerts")
    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    if not uri:
        raise SystemExit("MONGO_URI missing: the alert engine reads its rules from Mongo app")
    dbs = settings["serving"]["mongo"]["databases"]
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    until_ok(lambda: client.admin.command("ping"), "Mongo ping")
    app = client[dbs["app"]]
    app["alerts"].create_index([("fired_at", DESCENDING)])
    app["alerts"].create_index([("symbols", ASCENDING), ("fired_at", DESCENDING)])
    reg = load_registry()
    cfg = AlertConfig.from_settings(settings)
    k = settings["kafka"]
    consumer = KafkaConsumer(
        bootstrap_servers=k["bootstrap"],
        client_id=f"{k['client_id_prefix']}-{cfg.group_id}",
        group_id=cfg.group_id,
        auto_offset_reset="latest",  # alerts are about now: a new group does not replay the 7-day backlog
        enable_auto_commit=False,
    )
    router = ContractRouter(json_producer(settings, cfg.group_id), "pipelines/speed/alerts", reg)
    stop = {"v": False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.update(v=True))
    service = AlertService(app, client[dbs["batch"]], router, reg.get("AlertRuleSet", RULESET).spec, cfg)
    service.run(consumer, lambda: stop["v"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
