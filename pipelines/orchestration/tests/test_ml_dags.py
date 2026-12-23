"""T083: the two ML DAGs, loaded with a stand-in Airflow (CI has none; the real load is ``make airflow-check``).

The stand-in records what each DAG hands to ``DAG`` and ``DockerOperator``, so the test sees the exact container a task
would start: command, memory, pool, volume. Why each value: docs/log/2026-12-21-ml-dags-t083.md §1.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
DAGS = ROOT / "pipelines" / "orchestration" / "dags"
DAG_IDS = sorted(p.stem for p in DAGS.glob("vnstock_*.py") if p.stem != "vnstock_common_tasks")


class Task:
    def __init__(self, **kw):
        self.kw, self.task_id, self.upstream = kw, kw["task_id"], []
        StandInDag.current.tasks.append(self)

    def __rshift__(self, other):
        for t in other if isinstance(other, list) else [other]:
            t.upstream.append(self.task_id)
        return other

    def __rrshift__(self, others):
        for t in others:
            _ = t >> self
        return self


class StandInDag:
    current: StandInDag

    def __init__(self, **kw):
        self.kw, self.tasks = kw, []

    def __enter__(self):
        StandInDag.current = self
        return self

    def __exit__(self, *_):
        return False

    def task(self, task_id: str) -> Task:
        return next(t for t in self.tasks if t.task_id == task_id)


@pytest.fixture
def load(monkeypatch) -> Callable[..., ModuleType]:
    """``load("vnstock_ml_daily", ENV="value")`` → the DAG module, imported against the stand-in."""
    modules = {
        "airflow": {},
        "airflow.sdk": {
            "Asset": lambda uri, group=None: uri,
            "DAG": StandInDag,
            "Param": lambda default, **kw: default,
        },
        "airflow.providers": {},
        "airflow.providers.docker": {},
        "airflow.providers.docker.operators": {},
        "airflow.providers.docker.operators.docker": {"DockerOperator": Task},
        "airflow.providers.standard": {},
        "airflow.providers.standard.sensors": {},
        "airflow.providers.standard.sensors.time_delta": {"WaitSensor": Task},
        "docker": {},
        "docker.types": {"Mount": lambda **kw: kw},
        "pendulum": {"datetime": lambda *a, tz: datetime(*a), "duration": timedelta},
    }
    for name, attrs in modules.items():
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setenv("VNSTOCK_HOME", str(ROOT))
    for k in ("MLFLOW_ADMIN_PASSWORD", "MLFLOW_ADMIN_USER", "VNSTOCK_ML_VOLUME", "VNSTOCK_TASK_MEM"):
        monkeypatch.delenv(k, raising=False)

    def _import(name: str) -> ModuleType:
        spec = importlib.util.spec_from_file_location(name, DAGS / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, mod)
        spec.loader.exec_module(mod)
        return mod

    def _load(name: str, **env: str) -> ModuleType:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        _import("vnstock_common_tasks")
        return _import(name)

    return _load


@pytest.mark.parametrize("dag_id", DAG_IDS)
def test_every_dag_loads(load, dag_id):
    dag = load(dag_id).dag
    assert dag.kw["dag_id"] == dag_id and dag.tasks


def test_daily_order_schedule_and_day(load):
    dag = load("vnstock_ml_daily").dag
    assert dag.kw["schedule"] == ["vnstock://lake/gold/bars_1d"]
    assert [(t.task_id, t.upstream) for t in dag.tasks] == [
        ("is_trading_day", []),
        ("ml_features", ["is_trading_day"]),
        ("predict", ["ml_features"]),
        ("monitor", ["predict"]),
    ]
    day = "{{ run_day(dag_run, triggering_asset_events) }}"
    for task_id in ("predict", "monitor"):
        assert dag.task(task_id).kw["command"] == ["python", "-m", f"vnstock_ml.{task_id}", "--asof", day]
    assert dag.task("ml_features").kw["command"] == ["python", "-m", "vnstock_ml.features.job", "build", "--asof", day]
    assert dag.task("is_trading_day").kw["command"][-1] == day
    assert "run_day" in dag.kw["user_defined_macros"]


def test_asset_dags_do_not_use_the_data_interval(load):
    """Airflow 3 gives asset-triggered runs no data interval: a template reading it fails before the container runs."""
    for dag_id in DAG_IDS:
        dag = load(dag_id).dag
        if isinstance(dag.kw["schedule"], list):
            for t in dag.tasks:
                assert not re.search(r"data_interval|logical_date|\bds\b", str(t.kw.get("command"))), t.task_id


def test_training_is_weekly_and_never_promotes(load):
    dag = load("vnstock_ml_training").dag
    base = yaml.safe_load((ROOT / "configs" / "env" / "base.yaml").read_text(encoding="utf-8"))
    assert dag.kw["schedule"] == base["batch"]["schedules"]["ml_training"] == "0 3 * * 0"
    assert [(t.task_id, t.upstream) for t in dag.tasks] == [
        ("ml_features", []),
        ("train_challenger", ["ml_features"]),
    ]
    assert [t.kw["command"] for t in dag.tasks] == [
        ["python", "-m", "vnstock_ml.features.job", "build"],  # Sunday: no session to check freshness against
        ["python", "-m", "vnstock_ml.train", "challenger"],
    ]


def test_ml_tasks_get_compose_memory_the_spark_slot_and_the_shared_volume(load):
    services = yaml.safe_load((ROOT / "infra" / "compose" / "ml.yml").read_text(encoding="utf-8"))["services"]
    limit = {k: services[k]["deploy"]["resources"]["limits"]["memory"] for k in ("ml-predict", "ml-monitor")}
    limit["ml-train"] = services["ml-train"]["deploy"]["resources"]["limits"]["memory"]
    limit["ml-features"] = services["ml-features"]["deploy"]["resources"]["limits"]["memory"]
    daily, weekly = load("vnstock_ml_daily").dag, load("vnstock_ml_training").dag
    tasks = {
        "ml-predict": daily.task("predict"),
        "ml-monitor": daily.task("monitor"),
        "ml-train": weekly.task("train_challenger"),
        "ml-features": daily.task("ml_features"),
    }
    assert weekly.task("ml_features").kw["mem_limit"] == limit["ml-features"]
    for service, t in tasks.items():
        assert t.kw["mem_limit"] == limit[service], service
        assert t.kw["pool"] == "spark"
        assert t.kw["mounts"] == [{"target": "/opt/vnstock/data", "source": "vnstock_ml-state", "type": "volume"}]
        assert timedelta(0) < t.kw["execution_timeout"] <= timedelta(minutes=90)
        assert t.kw["auto_remove"] == "force"  # "success" leaves a timed-out container running
        image = services[service].get("image", services["ml-train"]["image"]).split(":")[0]
        assert t.kw["image"] == f"{image}:dev"  # ml-features: vnstock/spark (Java 17 + pyspark), the rest vnstock/ml
        assert "MLFLOW_TRACKING_PASSWORD" not in t.kw["environment"]


def test_mlflow_login_only_reaches_ml_tasks(load):
    dag = load("vnstock_ml_daily", MLFLOW_ADMIN_PASSWORD="test-only").dag  # pragma: allowlist secret
    env = {t.task_id: t.kw["environment"] for t in dag.tasks}
    assert env["predict"]["MLFLOW_TRACKING_USERNAME"] == "admin"
    assert env["predict"]["MLFLOW_TRACKING_PASSWORD"] == "test-only"  # pragma: allowlist secret
    assert not any(k.startswith("MLFLOW") for k in env["is_trading_day"])


# 15:10 in Viet Nam on 21/12, and a re-run at 08:30 the next morning
CLOSE, NEXT_MORNING = datetime(2026, 12, 21, 8, 10, tzinfo=UTC), datetime(2026, 12, 22, 1, 30, tzinfo=UTC)


def _run(run_after: datetime, interval_end: datetime | None = None):
    return SimpleNamespace(run_after=run_after, data_interval_end=interval_end)


@pytest.mark.parametrize(
    ("dag_run", "sources", "day"),
    [
        (_run(CLOSE + timedelta(minutes=40)), [_run(CLOSE, CLOSE)], "2026-12-21"),  # normal day
        (_run(NEXT_MORNING), [_run(CLOSE, CLOSE)], "2026-12-21"),  # batch re-run next morning: still the 21st
        (_run(NEXT_MORNING), [_run(CLOSE, CLOSE), _run(NEXT_MORNING, NEXT_MORNING)], "2026-12-22"),  # two writes queued
        (_run(NEXT_MORNING), [], "2026-12-22"),  # manual trigger
        (_run(NEXT_MORNING), [None], "2026-12-22"),  # asset event created by hand: no source run
        (_run(datetime(2026, 12, 21, 18, 0, tzinfo=UTC)), [], "2026-12-22"),  # 01:00 in Viet Nam, still the 21st in UTC
    ],
)
def test_run_day(load, dag_run, sources, day):
    load("vnstock_ml_daily")
    run_day = sys.modules["vnstock_common_tasks"].run_day
    events = {"vnstock://lake/gold/bars_1d": [SimpleNamespace(source_dag_run=s) for s in sources]} if sources else {}
    assert run_day(dag_run, events) == day
