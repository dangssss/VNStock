"""After the close: closing REST snapshot → silver corp events/results → daily bars → market snapshot + volatility.

Non-trading days stop at the gate (DNSE working dates). The closing snapshot replaces rest-ingest's 15:05 loop step and
pulls the full history of stocks DNSE rescaled after an ex-date; bars waits for hdfs_sink to flush it to bronze.
corp_events runs before market because the market job needs ex-date reference prices from it. ``history`` (1D of stocks
without a recorded history, off-hours) runs alongside, it feeds tomorrow.
The gold writes are Airflow assets: vnstock_quality_daily starts when market_snapshot and sector_volatility land,
vnstock_ml_daily when bars_1d lands.
Writes to gold are checked by the dataset's run_on:write quality rules inside the job (a failing error check fails
the task, the old data stays). Owner: data-engineering (DE-lake).
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import (
    ASSETS,
    DEFAULT_ARGS,
    batch_job,
    rest_ingest,
    schedule,
    spark_job,
    trading_day_gate,
    wait_for_hdfs_sink,
)

with DAG(
    dag_id="vnstock_batch_daily",
    description="close snapshot, corp_events, business_results → bars_1d → market_snapshot, sector_volatility",
    schedule=schedule("bars_daily", "10 15 * * 1-5"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["batch", "silver", "gold", "ingestion"],
) as dag:
    gate = trading_day_gate()
    snap = rest_ingest("snapshot", task_id="close_snapshot")
    flushed = wait_for_hdfs_sink()
    corp = batch_job("corp_events")
    results = batch_job("business_results")
    bars = spark_job("bars", outlets=[ASSETS["bars_1d"]])
    market = spark_job("market", outlets=[ASSETS["market_snapshot"]])
    volatility = spark_job("volatility", outlets=[ASSETS["sector_volatility"]])
    history = rest_ingest("history")

    gate >> snap >> flushed >> bars
    gate >> [corp, results] >> bars
    bars >> [market, volatility]
    gate >> history
