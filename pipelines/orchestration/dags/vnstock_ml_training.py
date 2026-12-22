"""Weekly: retrain LightGBM on the latest bars and register it as @challenger (ADR-0013 §11). Never promotes.

One container: baselines → LightGBM walk-forward → MLflow run → registry. The run is always logged; the registry only
changes when the current @challenger has been shadow-scored for ml.registry.challenger_hold_days, otherwise no version
would ever reach the two weeks ADR-0013 asks for before a promotion PR. The HAR champion needs no retraining: predict
refits it every session. Promotion stays manual: train governance → PR → train registry promote.
ml_features rebuilds gold.ml_features first (no --asof: Sunday has no session to check freshness against), so a new
feature_set_version deployed during the week has its partition before training reads it (T080).
Design and measurements: docs/log/2026-12-21-ml-dags-t083.md, docs/log/2026-12-22-ml-features-spark-t080.md.
Owner: data-science.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import DEFAULT_ARGS, ml_job, schedule

with DAG(
    dag_id="vnstock_ml_training",
    description="gold.ml_features → baselines → LightGBM walk-forward → @challenger (no promotion)",
    schedule=schedule("ml_training", "0 3 * * 0"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULT_ARGS, "owner": "data-science", "retries": 1},
    tags=["ml", "training"],
) as dag:
    (
        ml_job("features.job", "build", task_id="ml_features", image="spark", mem_limit="3584m")
        >> ml_job("train", "challenger", task_id="train_challenger", mem_limit="4g", max_minutes=90)
    )
