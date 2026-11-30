"""Scheduled data quality (run_on: schedule|both rulesets) → serving_batch.dq_runs + #stock-ops on failure."""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import DEFAULT_ARGS, quality, schedule

with DAG(
    dag_id="vnstock_quality_daily",
    description="contracts/rules/quality on lake tables",
    schedule=schedule("quality_daily", "45 16 * * 1-5"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["quality"],
) as dag:
    quality()
