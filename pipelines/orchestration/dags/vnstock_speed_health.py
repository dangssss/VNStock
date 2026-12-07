"""Speed layer watch (Airflow does not run the streaming services, compose does — it checks them):
freshness of serving_rt.tick / rt_index and Kafka lag of the long-running consumers, every 5 minutes in the session.

vnstock_speed.health posts to #stock-ops itself with a 30-minute cooldown, so this DAG has no failure callback
(otherwise a 2-hour outage would be 24 messages). Thresholds: configs → speed.health.
"""

from __future__ import annotations

import pendulum
from airflow.sdk import DAG
from vnstock_common_tasks import DEFAULT_ARGS, schedule, speed_job, trading_day_gate

with DAG(
    dag_id="vnstock_speed_health",
    description="serving_rt freshness + consumer lag",
    schedule=schedule("speed_health", "*/5 9-14 * * 1-5"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULT_ARGS, "retries": 0, "on_failure_callback": None},
    dagrun_timeout=pendulum.duration(minutes=4),
    tags=["speed", "monitoring"],
) as dag:
    trading_day_gate("--time", task_id="in_session") >> speed_job("health")
