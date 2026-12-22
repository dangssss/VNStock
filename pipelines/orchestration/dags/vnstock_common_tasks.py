"""Shared task factories for the VNStock DAGs (not a DAG itself).

Each task starts a short-lived container from a project image on the compose network (DockerOperator), so Airflow
needs no Spark/Java and every job runs exactly as it does by hand:

    spark_job("bars")              → vnstock/spark     spark-submit …/jobs bars            (pool "spark", 1 slot)
    batch_job("corp_events")       → vnstock/batch     python -m vnstock_batch.jobs corp_events (delta-rs, no JVM)
    quality()                      → vnstock/spark     spark-submit …/quality/__main__.py   (pool "spark")
    ingestion_job("sector_loader") → vnstock/ingestion python -m vnstock_ingestion.sector_loader
    rest_ingest("snapshot")        → vnstock/ingestion python -m vnstock_ingestion.rest_ingest snapshot
    ml_job("predict")              → vnstock/ml        python -m vnstock_ml.predict   (pool "spark", volume ml-state)
    speed_job("health")            → vnstock/speed     python -m vnstock_speed.health
    trading_day_gate()             → vnstock/ingestion python -m vnstock_ingestion.trading_day <day>
                                     exit 99 = not a trading day → task skipped, and everything after it

Schedules come from configs/env/*.yaml → batch.schedules (a schedule change is a config PR, not code).
Assets (``ASSETS``) link DAGs by data instead of by clock: a task that writes a gold table declares it in
``outlets``; the downstream DAG is scheduled on that asset.
Failures post to #stock-ops (``on_failure_callback`` in DEFAULT_ARGS) when SLACK_WEBHOOK_OPS is set.
Secrets reach the task containers from the Airflow container's environment (compose env_file: .env).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import Asset
from docker.types import Mount

log = logging.getLogger(__name__)
VNSTOCK_HOME = Path(os.getenv("VNSTOCK_HOME", "/opt/vnstock"))
ENV = os.getenv("VNSTOCK_ENV", "dev")
NETWORK = os.getenv("VNSTOCK_DOCKER_NETWORK", "vnstock_default")
TAG = os.getenv("VNSTOCK_IMAGE_TAG", "dev")
SPARK_MASTER = os.getenv("SPARK_MASTER", "spark://spark-master:7077")
SITE = "/opt/venv/lib/python3.12/site-packages"
PASS_ENV = (
    "MONGO_URI",
    "SLACK_WEBHOOK_OPS",
    "SLACK_WEBHOOK_ALERTS",
    "DNSE_API_KEY",
    "DNSE_API_SECRET",
)
SPARK_POOL = "spark"  # 1 slot (created at Airflow start-up): two Spark drivers do not fit an 8 GB Docker VM
# Files the ML tasks share (predict's manifest.json, read by monitor; last good DQ snapshot). A named volume, not a
# bind mount: DockerOperator talks to the host's daemon, which would need the repo's absolute path on that host.
ML_STATE_VOLUME = os.getenv("VNSTOCK_ML_VOLUME", "vnstock_ml-state")
SKIP_EXIT = 99  # vnstock_ingestion.trading_day: not a trading day
VN_TODAY = "{{ data_interval_end.in_timezone('Asia/Ho_Chi_Minh').to_date_string() }}"
# Asset-triggered runs have no data interval (Airflow 3: logical_date is None), so VN_TODAY does not render there.
# Needs ``user_defined_macros={"run_day": run_day}`` on the DAG.
ASSET_DAY = "{{ run_day(dag_run, triggering_asset_events) }}"

# Gold tables written by vnstock_batch_daily: quality + ML run when they change, not at a guessed time.
ASSETS = {
    name: Asset(f"vnstock://lake/gold/{name}", group="gold")
    for name in ("bars_1d", "market_snapshot", "sector_volatility")
}


def run_day(dag_run, triggering_asset_events=None) -> str:
    """VN date an asset-triggered run is about: the day of the run that wrote the asset, not the trigger time (a failed
    vnstock_batch_daily re-run the next morning still writes the previous session). Manual run: its own day."""
    events = [e for evs in (triggering_asset_events or {}).values() for e in evs]
    sources = [run for run in (e.source_dag_run for e in events) if run is not None] or [dag_run]
    at = max(run.data_interval_end or run.run_after for run in sources)
    return at.astimezone(ZoneInfo("Asia/Ho_Chi_Minh")).date().isoformat()


def notify_failure(context: dict) -> None:
    """on_failure_callback: one #stock-ops message per failed task (never raises)."""
    hook = os.getenv("SLACK_WEBHOOK_OPS", "")
    if not hook:
        return
    ti = context.get("task_instance")
    dag = context.get("dag")
    owner = (dag.default_args or {}).get("owner", "?") if dag else "?"
    text = f"❌ Airflow: {ti.dag_id}.{ti.task_id} failed (try {ti.try_number}) · owner {owner}"
    body = {
        "text": text,
        "blocks": [
            {"type": "section", "text": {"type": "mrkdwn", "text": f"*{text}*"}},
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": f"run `{ti.run_id}` · <{ti.log_url}|log>"}],
            },
        ],
    }
    try:
        req = urllib.request.Request(hook, json.dumps(body).encode(), {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).close()
    except Exception as e:  # Slack down must not hide the real failure
        log.error("slack failure alert failed: %s", e)


DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": 300,
    "on_failure_callback": notify_failure,
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = _deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def settings() -> dict:
    """base.yaml deep-merged with <env>.yaml (as vnstock_common.settings: dev.yaml may override one schedule)."""
    cfg: dict = {}
    for name in ("base", ENV):
        path = VNSTOCK_HOME / "configs" / "env" / f"{name}.yaml"
        if path.exists():
            cfg = _deep_merge(cfg, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    return cfg


def schedule(key: str, default: str) -> str:
    return settings().get("batch", {}).get("schedules", {}).get(key, default)


def _env(extra: dict | None = None) -> dict:
    return {"VNSTOCK_ENV": ENV, **{k: os.environ[k] for k in PASS_ENV if os.environ.get(k)}, **(extra or {})}


def _docker(task_id: str, image: str, command: list[str], env: dict | None = None, **kw) -> DockerOperator:
    return DockerOperator(
        task_id=task_id,
        image=f"vnstock/{image}:{TAG}",
        command=command,
        network_mode=NETWORK,
        environment=_env(env),
        auto_remove=kw.pop("auto_remove", "success"),
        mount_tmp_dir=False,
        mem_limit=kw.pop("mem_limit", os.getenv("VNSTOCK_TASK_MEM", "2g")),  # VM Docker 8 GB
        **kw,
    )


def _spark_submit(entry: str, args: tuple, driver_mem: str) -> list[str]:
    # In local mode the whole job lives in the driver JVM: heap = driver_mem, and the container (mem_limit) needs
    # ~0.5 GB more for metaspace, off-heap and the Python side, or the kernel kills it (exit 137).
    return ["spark-submit", "--master", SPARK_MASTER, "--driver-memory", driver_mem, entry, *args]


def spark_job(job: str, *args: str, task_id: str | None = None, driver_mem: str = "1g", **kw) -> DockerOperator:
    cmd = _spark_submit(f"{SITE}/vnstock_batch/jobs/__main__.py", (job, *args), driver_mem)
    return _docker(task_id or job, "spark", cmd, pool=SPARK_POOL, **kw)


def batch_job(job: str, *args: str, **kw) -> DockerOperator:
    return _docker(job, "batch", ["python", "-m", "vnstock_batch.jobs", job, *args], **kw)


def quality(*datasets: str, task_id: str = "quality", driver_mem: str = "1536m", **kw) -> DockerOperator:
    """Every scheduled ruleset (or only ``datasets``). Scans silver.tick too: 2 GB was OOM-killed (exit 137)."""
    cmd = _spark_submit(f"{SITE}/vnstock_batch/quality/__main__.py", datasets, driver_mem)
    return _docker(task_id, "spark", cmd, pool=SPARK_POOL, mem_limit=kw.pop("mem_limit", "2560m"), **kw)


def ingestion_job(module: str, *args: str, image: str = "ingestion", task_id: str | None = None, **kw):
    cmd = ["python", "-m", f"vnstock_ingestion.{module}", *args]
    return _docker(task_id or module, image, cmd, shm_size=512 * 1024 * 1024, **kw)


def rest_ingest(cmd: str, *args: str, task_id: str | None = None, **kw) -> DockerOperator:
    """One run of a rest_ingest command (snapshot · history · backfill · instruments · refs) — DNSE REST → Kafka."""
    return ingestion_job("rest_ingest", cmd, *args, task_id=task_id or cmd, **kw)


def ml_job(
    module: str, *args: str, task_id: str | None = None, max_minutes: int = 30, image: str = "ml", **kw
) -> DockerOperator:
    """``python -m vnstock_ml.<module>``. Shares the 1-slot pool with Spark: bars_1d lands while market, volatility and
    quality (2-2.5 GB each) still run. ``max_minutes``: a hung ML task must not hold that slot.

    ``image="spark"``: the gold.ml_features job (T080) needs Java 17 + pyspark; it writes the table the ML tasks read
    from the same volume (dev: ml.features.path; staging/prod: the lake).

    ``auto_remove="force"``: with "success", a timeout makes the operator remove a container that still runs; Docker
    answers 409, that error replaces the timeout, ``on_kill`` is skipped and the container keeps its memory."""
    env = {"MLFLOW_TRACKING_URI": "http://mlflow:5000", "GIT_PYTHON_REFRESH": "quiet"}
    if os.getenv("MLFLOW_ADMIN_PASSWORD"):  # basic-auth on (staging/prod) — same mapping as compose ml-predict
        env |= {
            "MLFLOW_TRACKING_USERNAME": os.getenv("MLFLOW_ADMIN_USER", "admin"),
            "MLFLOW_TRACKING_PASSWORD": os.environ["MLFLOW_ADMIN_PASSWORD"],
        }
    return _docker(
        task_id or module,
        image,
        ["python", "-m", f"vnstock_ml.{module}", *args],
        env=env,
        pool=SPARK_POOL,
        mounts=[Mount(target="/opt/vnstock/data", source=ML_STATE_VOLUME, type="volume")],
        execution_timeout=timedelta(minutes=max_minutes),
        auto_remove="force",
        **kw,
    )


def speed_job(module: str, *args: str, task_id: str | None = None, **kw) -> DockerOperator:
    cmd = ["python", "-m", f"vnstock_speed.{module}", *args]
    return _docker(task_id or module, "speed", cmd, mem_limit="512m", **kw)


def trading_day_gate(*args: str, task_id: str = "is_trading_day") -> DockerOperator:
    """Skip the rest of the run on non-trading days (DNSE working dates; Mon–Fri without DNSE).

    Default: the run's day (VN). ``trading_day_gate("--time")``: only inside trading hours (now)."""
    return ingestion_job(
        "trading_day",
        *(args or (VN_TODAY,)),
        task_id=task_id,
        skip_on_exit_code=SKIP_EXIT,
        retries=1,
        mem_limit="256m",
    )


def wait_for_hdfs_sink(task_id: str = "wait_hdfs_sink_flush", seconds: int = 150):
    """hdfs_sink writes Kafka → bronze at most every sinks.hdfs.flush_seconds (120 s): wait before reading bronze.

    WaitSensor counts from when the task starts (TimeDeltaSensor counts from the data interval end, which a slow
    upstream task would already have passed)."""
    from airflow.providers.standard.sensors.time_delta import WaitSensor

    return WaitSensor(task_id=task_id, time_to_wait=timedelta(seconds=seconds), mode="reschedule")
