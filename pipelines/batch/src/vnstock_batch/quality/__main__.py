"""Entry point: scheduled data quality on lake tables (Spark).

    spark-submit …/vnstock_batch/quality/__main__.py [DATASET ...]   # default: rulesets run_on schedule/both
    python -m vnstock_batch.quality silver.news_tagged --local

Each run → one document per dataset in Mongo ``serving_batch.dq_runs`` (Kibana "Data health") and, on failure, a
Slack #stock-ops alert. Exit code 1 when a ruleset with ``on_failure: block`` has an ``error`` check failing.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import UTC, datetime

from vnstock_common.contracts import load_registry
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings
from vnstock_common.slack import ops_alert

log = logging.getLogger("vnstock_batch.quality")


def main(argv: list[str] | None = None) -> int:
    from vnstock_batch.jobs.spark_io import Lake, spark_session
    from vnstock_batch.quality.runner import failed_errors, run_checks

    parser = argparse.ArgumentParser(prog="vnstock_batch.quality", description=__doc__.split("\n")[0])
    parser.add_argument("datasets", nargs="*")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args(argv)

    settings = load_settings()
    setup_logging(settings, "vnstock_batch.quality")
    registry = load_registry()
    rulesets = [
        r
        for r in registry.of_kind("QualityRuleSet")
        if r.spec.get("run_on", "schedule") in ("schedule", "both")
        and (not args.datasets or r.spec["dataset"] in args.datasets)
    ]
    spark = spark_session("quality", local=args.local)
    spark.sparkContext.setLogLevel("WARN")
    lake = Lake(spark, settings, registry)
    docs, exit_code = [], 0
    try:
        for rs in rulesets:
            name = rs.spec["dataset"]
            if not lake.exists(name):
                log.warning("DQ %s: no table yet — skipped", name)
                continue
            results = run_checks(lake.read(name), rs, registry.dataset(name))
            failed = [r for r in results if not r.passed]
            doc = {
                "dataset": name,
                "ruleset": rs.name,
                "on_failure": rs.spec.get("on_failure", "alert"),
                "at": datetime.now(UTC),
                "passed": not failed,
                "checks": [r.as_dict() for r in results],
            }
            docs.append(doc)
            if failed:
                ops_alert(
                    f"⚠️ DQ {name}: {len(failed)} check lỗi",
                    checks=", ".join(f"{r.name} {r.failed}/{r.total}" for r in failed),
                )
            if failed_errors(results) and doc["on_failure"] == "block":
                exit_code = 1
    finally:
        spark.stop()
    _save(settings, docs)
    print("RESULT quality " + json.dumps([{d["dataset"]: d["passed"]} for d in docs], ensure_ascii=False), flush=True)
    return exit_code


def _save(settings: dict, docs: list[dict]) -> None:
    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    if not uri or not docs:
        return
    from pymongo import MongoClient

    db = settings["serving"]["mongo"]["databases"]["batch"]
    MongoClient(uri, serverSelectionTimeoutMS=10_000)[db]["dq_runs"].insert_many(
        json.loads(json.dumps(docs, default=str))
    )


if __name__ == "__main__":
    sys.exit(main())
