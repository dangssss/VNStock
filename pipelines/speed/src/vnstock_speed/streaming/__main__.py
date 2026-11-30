"""Entry point (compose: spark-streaming).

    spark-submit --master spark://spark-master:7077 --conf spark.cores.max=1 …/vnstock_speed/streaming/__main__.py
    python -m vnstock_speed.streaming --local        # laptop: local Spark + Delta + Kafka connector from pip

Env: MONGO_URI (serving_rt views; without it only silver.tick is written).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from vnstock_common.contracts import load_registry
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings

log = logging.getLogger("vnstock_speed.streaming")


def main(argv: list[str] | None = None) -> int:
    from vnstock_batch.jobs.spark_io import Lake, spark_session
    from vnstock_batch.kafka_util import json_producer
    from vnstock_speed.streaming.job import Context, ensure_indexes, start

    parser = argparse.ArgumentParser(prog="vnstock_speed.streaming", description=__doc__.split("\n")[0])
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args(argv)

    settings = load_settings()
    setup_logging(settings, "vnstock_speed.streaming")
    spark = spark_session("speed", local=args.local, kafka=True)
    spark.sparkContext.setLogLevel("WARN")
    lake = Lake(spark, settings, load_registry())
    mongo = None
    if uri := os.getenv(settings["serving"]["mongo"]["uri_env"], ""):
        from pymongo import MongoClient

        mongo = MongoClient(uri, serverSelectionTimeoutMS=10_000)[settings["serving"]["mongo"]["databases"]["realtime"]]
        ensure_indexes(mongo, settings["speed"]["rt_ttl_days"])
    else:
        log.warning("no MONGO_URI — serving_rt views are not written")
    ctx = Context(lake, mongo, json_producer(settings, "speed-deadletter"), settings["speed"]["rt_ttl_days"])
    queries = start(lake, ctx, settings)
    log.info("speed layer running: %s", [q.name for q in queries])
    spark.streams.awaitAnyTermination()
    return 0


if __name__ == "__main__":
    sys.exit(main())
