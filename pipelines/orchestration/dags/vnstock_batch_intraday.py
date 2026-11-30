"""During the session: refresh today's daily bars from the REST snapshots, then the market snapshot (serving_batch)."""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import DEFAULT_ARGS, schedule, spark_job

with DAG(
    dag_id="vnstock_batch_intraday",
    description="bars_1d (today) → market_snapshot, every few minutes in the session",
    schedule=schedule("market_snapshot", "*/6 9-15 * * 1-5"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULT_ARGS, "retries": 0},  # the next run is minutes away
    tags=["batch", "gold", "intraday"],
) as dag:
    today = "{{ data_interval_end.in_timezone('Asia/Ho_Chi_Minh').to_date_string() }}"
    spark_job("bars", "--since", today, task_id="bars_today") >> spark_job("market", "--day", today)
