"""After vnstock_batch_daily lands its gold tables (assets, not a clock time):

quality     scheduled rulesets (run_on: schedule|both) → serving_batch.dq_runs + #stock-ops on failure
reconcile   Lambda check: speed layer (silver.tick) vs batch (gold.bars_1d) of the day → dq_runs + #stock-ops
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import ASSETS, DEFAULT_ARGS, quality, spark_job

with DAG(
    dag_id="vnstock_quality_daily",
    description="contracts/rules/quality on lake tables + speed↔batch reconciliation",
    schedule=[ASSETS["market_snapshot"], ASSETS["sector_volatility"]],
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["quality"],
) as dag:
    quality() >> spark_job("reconcile")
