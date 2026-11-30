"""Entry point.

    python -m vnstock_batch.sinks hdfs      # Kafka → bronze Delta on HDFS (compose: hdfs-sink)
    python -m vnstock_batch.sinks es        # Kafka → Elasticsearch (chưa port — xem MIGRATION.md)

Env: MONGO_URI (optional: per-dataset flush status in ``ops.lake_sink``). Lake location from settings ``lake.uri``
(``VNSTOCK__LAKE__URI=file:///tmp/lake`` writes to local disk instead of HDFS).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vnstock_batch.sinks", description=__doc__.split("\n")[0])
    parser.add_argument("sink", choices=["hdfs", "es", "tables"], help="tables: print the topic → Delta table map")
    args = parser.parse_args(argv)
    settings = load_settings()
    if args.sink == "es":
        print("vnstock_batch.sinks es: chưa migrate — xem MIGRATION.md", file=sys.stderr)
        return 2
    if args.sink == "tables":
        from vnstock_batch.sinks.bronze_delta import bronze_tables

        tables = bronze_tables(load_registry(), settings["lake"]["uri"], "hdfs-sink")
        print(json.dumps({t: [b.dataset.name, b.uri, b.partition_by] for t, b in tables.items()}, indent=2))
        return 0
    setup_logging(settings, "vnstock_batch.sinks.hdfs")
    return run_hdfs(settings)


if __name__ == "__main__":
    raise SystemExit(main())
