"""Shared task factories for the VNStock DAGs (not a DAG itself).

Each task starts a short-lived container from a project image on the compose network (DockerOperator), so Airflow
needs no Spark/Java and every job runs exactly as it does by hand:

    spark_job("bars")            → vnstock/spark  spark-submit --master spark://spark-master:7077 …/jobs bars
    batch_job("corp_events")     → vnstock/batch  python -m vnstock_batch.jobs corp_events   (delta-rs, no JVM)
    quality()                    → vnstock/spark  spark-submit …/quality/__main__.py
    ingestion_job("sector_loader") → vnstock/crawler python -m vnstock_ingestion.sector_loader

Schedules come from configs/env/*.yaml → batch.schedules (a schedule change is a config PR, not code).
Secrets reach the task containers from the Airflow container's environment (compose env_file: .env).
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from airflow.providers.docker.operators.docker import DockerOperator

VNSTOCK_HOME = Path(os.getenv("VNSTOCK_HOME", "/opt/vnstock"))
ENV = os.getenv("VNSTOCK_ENV", "dev")
NETWORK = os.getenv("VNSTOCK_DOCKER_NETWORK", "vnstock_default")
TAG = os.getenv("VNSTOCK_IMAGE_TAG", "dev")
SPARK_MASTER = os.getenv("SPARK_MASTER", "spark://spark-master:7077")
SITE = "/opt/venv/lib/python3.12/site-packages"
PASS_ENV = ("MONGO_URI", "SLACK_WEBHOOK_OPS", "SLACK_WEBHOOK_ALERTS", "DNSE_API_KEY", "DNSE_API_SECRET")
DEFAULT_ARGS = {"owner": "data-engineering", "retries": 2, "retry_delay": 300}


def settings() -> dict:
    cfg: dict = {}
    for name in ("base", ENV):
        path = VNSTOCK_HOME / "configs" / "env" / f"{name}.yaml"
        if path.exists():
            cfg |= yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return cfg


def schedule(key: str, default: str) -> str:
    return settings().get("batch", {}).get("schedules", {}).get(key, default)


def _env() -> dict:
    return {"VNSTOCK_ENV": ENV, **{k: os.environ[k] for k in PASS_ENV if os.environ.get(k)}}


def _docker(task_id: str, image: str, command: list[str], **kw) -> DockerOperator:
    return DockerOperator(
        task_id=task_id,
        image=f"vnstock/{image}:{TAG}",
        command=command,
        network_mode=NETWORK,
        environment=_env(),
        auto_remove="success",
        mount_tmp_dir=False,
        mem_limit=os.getenv("VNSTOCK_TASK_MEM", "2g"),  # VM Docker 8 GB: a job never takes the whole VM
        **kw,
    )


def spark_job(job: str, *args: str, task_id: str | None = None) -> DockerOperator:
    entry = f"{SITE}/vnstock_batch/jobs/__main__.py"
    return _docker(task_id or job, "spark", ["spark-submit", "--master", SPARK_MASTER, entry, job, *args])


def batch_job(job: str, *args: str) -> DockerOperator:
    return _docker(job, "batch", ["python", "-m", "vnstock_batch.jobs", job, *args])


def quality(*datasets: str, task_id: str = "quality") -> DockerOperator:
    entry = f"{SITE}/vnstock_batch/quality/__main__.py"
    return _docker(task_id, "spark", ["spark-submit", "--master", SPARK_MASTER, entry, *datasets])


def ingestion_job(module: str, *args: str, image: str = "ingestion") -> DockerOperator:
    return _docker(module, image, ["python", "-m", f"vnstock_ingestion.{module}", *args], shm_size=512 * 1024 * 1024)
