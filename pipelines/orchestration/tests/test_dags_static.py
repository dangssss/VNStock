"""DAG checks that need no Airflow (CI's test job): every schedule key a DAG reads exists in configs, every
DockerOperator job/module named in a DAG exists in the package it runs. The full load (DagBag, pools) runs inside
the Airflow container: ``make airflow-check``."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DAGS = ROOT / "pipelines" / "orchestration" / "dags"
DAG_FILES = sorted(p for p in DAGS.glob("vnstock_*.py") if p.name != "vnstock_common_tasks.py")
BASE = yaml.safe_load((ROOT / "configs" / "env" / "base.yaml").read_text(encoding="utf-8"))


def calls(path: Path, name: str) -> list[list]:
    """Positional string arguments of every ``name(...)`` call in a DAG file."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == name:
            out.append([a.value for a in node.args if isinstance(a, ast.Constant)])
    return out


def test_dag_files_exist_and_ids_match_file_names():
    assert DAG_FILES
    for path in DAG_FILES:
        assert re.search(rf'dag_id="{path.stem}"', path.read_text(encoding="utf-8")), path.name


def test_schedule_keys_are_in_config():
    keys = BASE["batch"]["schedules"]
    for path in DAG_FILES:
        for args in calls(path, "schedule"):
            assert args[0] in keys, f"{path.name}: batch.schedules.{args[0]} missing in configs/env/base.yaml"


def test_spark_and_python_jobs_exist():
    from vnstock_batch.jobs.corp_jobs import JOBS as PY_JOBS
    from vnstock_batch.jobs.registry import SPARK_JOB_NAMES

    for path in DAG_FILES:
        for args in calls(path, "spark_job"):
            assert args[0] in SPARK_JOB_NAMES, f"{path.name}: unknown spark job {args[0]}"
        for args in calls(path, "batch_job"):
            assert args[0] in PY_JOBS, f"{path.name}: unknown batch job {args[0]}"


def test_rest_ingest_commands_and_modules_exist():
    import importlib.util

    commands = {"snapshot", "history", "backfill", "instruments", "refs"}
    for path in DAG_FILES:
        for args in calls(path, "rest_ingest"):
            assert args[0] in commands, f"{path.name}: unknown rest_ingest command {args[0]}"
        for fn, pkg in (
            ("ingestion_job", "vnstock_ingestion"),
            ("speed_job", "vnstock_speed"),
            ("ml_job", "vnstock_ml"),
        ):
            for args in calls(path, fn):
                assert importlib.util.find_spec(f"{pkg}.{args[0]}"), f"{path.name}: {pkg}.{args[0]} not found"
