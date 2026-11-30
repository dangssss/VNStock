"""Weekly: crawl DNSE sector pages (Playwright) → dnse.sectors.v1 → (hdfs_sink) → silver.sector_map + Mongo."""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import DEFAULT_ARGS, ingestion_job, schedule, spark_job

with DAG(
    dag_id="vnstock_sectors_weekly",
    description="sector_loader → (hdfs_sink flush) → sectors",
    schedule=schedule("sectors_weekly", "0 7 * * 1"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["ingestion", "silver"],
) as dag:
    from airflow.providers.standard.sensors.time_delta import TimeDeltaSensor

    load = ingestion_job("sector_loader", image="crawler")
    # hdfs_sink flushes at most every sinks.hdfs.flush_seconds (120 s): give it time before reading bronze
    flushed = TimeDeltaSensor(task_id="wait_hdfs_sink_flush", delta=pendulum.duration(minutes=4), mode="reschedule")
    load >> flushed >> spark_job("sectors")
