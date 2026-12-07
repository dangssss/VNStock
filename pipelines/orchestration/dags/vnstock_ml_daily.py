"""When gold.bars_1d of the day lands: predict 5-session volatility with the MLflow @champion model.

vnstock_ml.predict builds the features itself and writes gold.price_predictions (Delta), Mongo
serving_batch.predictions and ml.predictions.v1. Training stays a manual job (make job J=ml-train) — a new
champion is a reviewed decision, not a nightly side effect. Owner: data-science.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import ASSETS, DEFAULT_ARGS, ml_job

with DAG(
    dag_id="vnstock_ml_daily",
    description="predict (@champion) → gold.price_predictions, serving_batch.predictions, ml.predictions.v1",
    schedule=[ASSETS["bars_1d"]],
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULT_ARGS, "owner": "data-science"},
    tags=["ml", "serving"],
) as dag:
    ml_job("predict", mem_limit="1g")
