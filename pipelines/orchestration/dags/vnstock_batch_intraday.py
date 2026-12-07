"""During the session: REST snapshot (today's 1D bars) → bars_1d (today) → market snapshot (serving_batch).

Replaces rest-ingest's every-6-minutes loop step. Runs only inside trading hours (gate ``--time``: lunch break and
holidays are skipped). No asset outlets: quality/ML wait for the end-of-day run, not every refresh.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import (
    DEFAULT_ARGS,
    VN_TODAY,
    rest_ingest,
    schedule,
    spark_job,
    trading_day_gate,
    wait_for_hdfs_sink,
)

with DAG(
    dag_id="vnstock_batch_intraday",
    description="snapshot → bars_1d (today) → market_snapshot, every few minutes in the session",
    schedule=schedule("market_snapshot", "*/6 9-14 * * 1-5"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULT_ARGS, "retries": 0},  # the next run is minutes away
    tags=["batch", "gold", "intraday", "ingestion"],
) as dag:
    (
        trading_day_gate("--time", task_id="in_session")
        >> rest_ingest("snapshot")
        >> wait_for_hdfs_sink()
        >> spark_job("bars", "--since", VN_TODAY, task_id="bars_today")
        >> spark_job("market", "--day", VN_TODAY)
    )
