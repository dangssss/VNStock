"""Batch layer DAG — recompute gold views from the Delta lake after the session closes.

Schedules come from configs/env/*.yaml (batch.schedules), so changing a schedule is a config PR,
not a code change. Each task starts a short-lived container from a project image (vnstock/spark,
vnstock/batch) on the compose network via DockerOperator — Airflow itself needs no Spark/Java.

Owner: data-engineering (DE-lake). Port from archive/v1-poc:batch/scheduler.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import pendulum
import yaml
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG

VNSTOCK_HOME = Path(os.getenv("VNSTOCK_HOME", "/opt/vnstock"))
ENV = os.getenv("VNSTOCK_ENV", "dev")
NETWORK = os.getenv("VNSTOCK_DOCKER_NETWORK", "vnstock_default")


def _settings() -> dict:
    cfg: dict = {}
    for name in ("base", ENV):
        path = VNSTOCK_HOME / "configs" / "env" / f"{name}.yaml"
        if path.exists():
            cfg |= yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return cfg


SCHEDULES = _settings().get("batch", {}).get("schedules", {})
JOBS_ENTRY = "/opt/venv/lib/python3.12/site-packages/vnstock_batch/jobs/__main__.py"


def spark_job(task_id: str, job: str) -> DockerOperator:
    return DockerOperator(
        task_id=task_id,
        image="vnstock/spark:dev",
        command=["spark-submit", "--master", "spark://spark-master:7077", JOBS_ENTRY, job],
        network_mode=NETWORK,
        environment={"VNSTOCK_ENV": ENV},
        auto_remove="success",
        mount_tmp_dir=False,
    )


with DAG(
    dag_id="vnstock_batch_daily",
    description="bars_1d → market_snapshot / sector_volatility → data quality",
    schedule=SCHEDULES.get("bars_daily", "30 15 * * 1-5"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "data-engineering", "retries": 2, "retry_delay": pendulum.duration(minutes=5)},
    tags=["batch", "gold"],
) as dag:
    bars = spark_job("bars_1d", "bars")
    market = spark_job("market_snapshot", "market")
    volatility = spark_job("sector_volatility", "volatility")
    quality = DockerOperator(
        task_id="quality_gold",
        image="vnstock/batch:dev",
        command=["python", "-m", "vnstock_batch.quality", "gold.bars_1d"],
        network_mode=NETWORK,
        environment={"VNSTOCK_ENV": ENV},
        auto_remove="success",
        mount_tmp_dir=False,
    )

    bars >> [market, volatility] >> quality
