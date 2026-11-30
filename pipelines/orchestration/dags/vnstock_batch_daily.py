"""After the close: silver corp events/results → daily bars → market snapshot + sector volatility.

corp_events runs first because the market job needs ex-date reference prices from it. Writes to gold are checked by
the dataset's run_on:write quality rules inside the job (a failing error check fails the task, the old data stays).
Owner: data-engineering (DE-lake). Port from archive/v1-poc:batch/scheduler.py.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import DEFAULT_ARGS, batch_job, schedule, spark_job

with DAG(
    dag_id="vnstock_batch_daily",
    description="corp_events, business_results → bars_1d → market_snapshot, sector_volatility",
    schedule=schedule("bars_daily", "30 15 * * 1-5"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["batch", "silver", "gold"],
) as dag:
    corp = batch_job("corp_events")
    results = batch_job("business_results")
    bars = spark_job("bars")
    market = spark_job("market")
    volatility = spark_job("volatility")

    [corp, results] >> bars >> [market, volatility]
