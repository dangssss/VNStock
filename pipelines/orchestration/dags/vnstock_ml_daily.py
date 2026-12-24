"""When gold.bars_1d of the day lands: build features, score with the @champion, measure (ADR-0013 §3, §7, §9).

ml_features DQ gate on the bars, then Spark (image vnstock/spark) → gold.ml_features, partition of the current
            feature_set_version (T080)
predict     @champion (naive fallback when it cannot be loaded or fails its checks) + @challenger in shadow
            → gold.price_predictions; its published rows averaged by sector → gold.sector_predictions; both also to
            Mongo serving_batch
monitor     PSI, live skill on lagged labels, data quality, system → gold.ml_monitoring + #stock-ops

predict and monitor read gold.ml_features (one feature logic for train and serving); predict fails, and publishes
nothing, when the table has no row for the day. All tasks get the day of the vnstock_batch_daily run that wrote the
asset. A failure here stops nothing else: no other DAG waits on this one. Design and measurements:
docs/log/2026-12-21-ml-dags-t083.md, docs/log/2026-12-22-ml-features-spark-t080.md.
Owner: data-science.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import ASSET_DAY, ASSETS, DEFAULT_ARGS, ml_job, run_day, trading_day_gate

with DAG(
    dag_id="vnstock_ml_daily",
    description="gold.ml_features → predict (@champion, shadow @challenger) → monitor",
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
        >> ml_job("features.job", "build", "--asof", ASSET_DAY, task_id="ml_features", image="spark", mem_limit="3584m")
        >> ml_job("predict", "--asof", ASSET_DAY, mem_limit="2g")
        >> ml_job("monitor", "--asof", ASSET_DAY, mem_limit="2g")
    )
