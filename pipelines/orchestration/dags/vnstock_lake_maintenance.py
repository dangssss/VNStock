"""Weekly lake maintenance: OPTIMIZE (bin-pack the sinks' small files) + VACUUM (7 days) on every Delta table."""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import DEFAULT_ARGS, schedule, spark_job

with DAG(
    dag_id="vnstock_lake_maintenance",
    description="compact: OPTIMIZE + VACUUM",
    schedule=schedule("compact_lake", "0 2 * * 6"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["lake", "maintenance"],
) as dag:
    spark_job("compact")
