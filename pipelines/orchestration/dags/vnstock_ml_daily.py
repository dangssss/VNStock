"""When gold.bars_1d of the day lands: score with the MLflow @champion, then measure (ADR-0013 §7, §9).

predict     @champion (naive fallback when it cannot be loaded or fails its checks) + @challenger in shadow
            → gold.price_predictions, serving_batch.predictions
monitor     PSI, live skill on lagged labels, data quality, system → gold.ml_monitoring + #stock-ops

Features are built inside predict until the Spark job for gold.ml_features exists (T080); it then goes between the
gate and predict. Both tasks get the day of the vnstock_batch_daily run that wrote the asset. A failure here stops
nothing else: no other DAG waits on this one. Design and measurements: docs/log/2026-12-21-ml-dags-t083.md.
Owner: data-science.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import ASSET_DAY, ASSETS, DEFAULT_ARGS, ml_job, run_day, trading_day_gate

with DAG(
    dag_id="vnstock_ml_daily",
    description="predict (@champion, shadow @challenger) → monitor",
    schedule=[ASSETS["bars_1d"]],
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULT_ARGS, "owner": "data-science"},
    user_defined_macros={"run_day": run_day},
    tags=["ml", "serving"],
) as dag:
    (
        trading_day_gate(ASSET_DAY)
        >> ml_job("predict", "--asof", ASSET_DAY, mem_limit="2g")
        >> ml_job("monitor", "--asof", ASSET_DAY, mem_limit="2g")
    )
