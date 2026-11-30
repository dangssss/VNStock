"""Entry point (Airflow runs it with spark-submit in the vnstock/spark image; also ``python -m`` locally).

    spark-submit …/vnstock_batch/jobs/__main__.py <job> [--day YYYY-MM-DD] [--since YYYY-MM-DD]
    python -m vnstock_batch.jobs <job> --local      # laptop: local Spark + Delta jars, lake from settings

Jobs: sectors · bars · market · volatility · compact · corp_events · business_results (see views.py / corp.py).
Prints one ``RESULT <job> {json}`` line for the DAG logs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date

from vnstock_common.contracts import load_registry
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings

log = logging.getLogger("vnstock_batch.jobs")


def main(argv: list[str] | None = None) -> int:
    from vnstock_batch.jobs.registry import ALL_JOBS
    from vnstock_batch.jobs.spark_io import Lake, spark_session

    parser = argparse.ArgumentParser(prog="vnstock_batch.jobs", description=__doc__.split("\n")[0])
    parser.add_argument("job", choices=sorted(ALL_JOBS))
    parser.add_argument("--day", type=date.fromisoformat, help="market: trading day (default: latest in gold.bars_1d)")
    parser.add_argument("--since", type=date.fromisoformat, help="bars: only write trade_date >= since")
    parser.add_argument("--local", action="store_true", help="local Spark master with Delta from pip")
    args = parser.parse_args(argv)

    settings = load_settings()
    setup_logging(settings, "vnstock_batch.jobs")
    spark = spark_session(args.job, local=args.local)
    spark.sparkContext.setLogLevel("WARN")
    try:
        result = ALL_JOBS[args.job](Lake(spark, settings, load_registry()), day=args.day, since=args.since)
    finally:
        spark.stop()
    print(f"RESULT {args.job} {json.dumps(result, default=str, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
