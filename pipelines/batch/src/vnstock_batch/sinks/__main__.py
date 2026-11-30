"""Entry point.

    python -m vnstock_batch.sinks hdfs      # Kafka → bronze Delta on HDFS (compose: hdfs-sink)
    python -m vnstock_batch.sinks es        # Kafka → Elasticsearch (compose: es-sink)

Env: MONGO_URI (optional: per-dataset flush status in ``ops.lake_sink``). Lake location from settings ``lake.uri``
(``VNSTOCK__LAKE__URI=file:///tmp/lake`` writes to local disk instead of HDFS).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal

from vnstock_common.contracts import load_registry
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings

log = logging.getLogger("vnstock_batch.sinks")


def run_hdfs(settings: dict) -> int:
    from kafka import KafkaConsumer

    from vnstock_batch.sinks.bronze_delta import bronze_tables
    from vnstock_batch.sinks.hdfs_sink import HdfsSink, HdfsSinkConfig, MongoStatus

    cfg = HdfsSinkConfig.from_settings(settings)
    lake = settings["lake"]
    tables = bronze_tables(load_registry(), lake["uri"], cfg.group_id, lake.get("storage_options") or None)

    status = None
    if uri := os.getenv(settings["serving"]["mongo"]["uri_env"], ""):
        from pymongo import MongoClient

        ops_db = settings["serving"]["mongo"]["databases"]["ops"]
        status = MongoStatus(MongoClient(uri, serverSelectionTimeoutMS=5000)[ops_db])

    k = settings["kafka"]
    consumer = KafkaConsumer(
        bootstrap_servers=k["bootstrap"],
        client_id=f"{k['client_id_prefix']}-{cfg.group_id}",
        group_id=cfg.group_id,
        auto_offset_reset=k["consumer"]["auto_offset_reset"],
        enable_auto_commit=False,
        max_poll_interval_ms=600_000,  # a flush may wait on HDFS for minutes
    )
    stop = {"v": False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.update(v=True))
    HdfsSink(consumer, tables, cfg, status, should_stop=lambda: stop["v"]).run()
    return 0


def run_es(settings: dict) -> int:
    from elasticsearch import Elasticsearch, helpers
    from kafka import KafkaConsumer, KafkaProducer

    from vnstock_batch.sinks.es_sink import EsSink, EsSinkConfig, es_targets, setup
    from vnstock_common.retry import until_ok

    cfg = EsSinkConfig.from_settings(settings)
    targets = es_targets(load_registry())
    es = Elasticsearch(settings["serving"]["elasticsearch"]["url"], request_timeout=60)
    until_ok(lambda: setup(es, targets.values(), cfg), "ES setup")
    k = settings["kafka"]
    consumer = KafkaConsumer(
        bootstrap_servers=k["bootstrap"],
        client_id=f"{k['client_id_prefix']}-{cfg.group_id}",
        group_id=cfg.group_id,
        auto_offset_reset=k["consumer"]["auto_offset_reset"],
        enable_auto_commit=False,
    )
    deadletter = KafkaProducer(
        bootstrap_servers=k["bootstrap"],
        client_id=f"{k['client_id_prefix']}-{cfg.group_id}-dlq",
        key_serializer=lambda v: v.encode() if v is not None else None,
        value_serializer=lambda v: json.dumps(v, ensure_ascii=False, default=str).encode(),
        acks=k["producer"]["acks"],
    )
    stop = {"v": False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.update(v=True))

    def bulk(actions: list[dict]) -> tuple[int, list[dict]]:
        return helpers.bulk(es, actions, raise_on_error=False, raise_on_exception=True)

    EsSink(consumer, targets, bulk, deadletter, cfg, should_stop=lambda: stop["v"]).run()
    deadletter.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vnstock_batch.sinks", description=__doc__.split("\n")[0])
    parser.add_argument(
        "sink", choices=["hdfs", "es", "tables"], help="tables: print the topic → Delta table / ES index map"
    )
    args = parser.parse_args(argv)
    settings = load_settings()
    if args.sink == "es":
        setup_logging(settings, "vnstock_batch.sinks.es")
        return run_es(settings)
    if args.sink == "tables":
        from vnstock_batch.sinks.bronze_delta import bronze_tables
        from vnstock_batch.sinks.es_sink import es_targets

        reg = load_registry()
        tables = bronze_tables(reg, settings["lake"]["uri"], "hdfs-sink")
        out = {"hdfs": {t: [b.dataset.name, b.uri, b.partition_by] for t, b in tables.items()}}
        out["es"] = {t: [e.dataset.name, e.target] for t, e in es_targets(reg).items()}
        print(json.dumps(out, indent=2))
        return 0
    setup_logging(settings, "vnstock_batch.sinks.hdfs")
    return run_hdfs(settings)


if __name__ == "__main__":
    raise SystemExit(main())
