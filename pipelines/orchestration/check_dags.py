"""Load every DAG the way the scheduler does and check the wiring (run inside the Airflow container).

    make airflow-check      # = docker compose exec -T airflow python - < pipelines/orchestration/check_dags.py

Fails on: import errors, a dag_id that is not its file name, a task in a pool that does not exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

from airflow.models import DagBag, Pool

bag = DagBag(dag_folder="/opt/airflow/dags")  # examples: off via AIRFLOW__CORE__LOAD_EXAMPLES
problems = [f"import {path}: {err.strip().splitlines()[-1]}" for path, err in bag.import_errors.items()]
pools = {p.pool for p in Pool.get_pools()}
for dag_id, dag in sorted(bag.dags.items()):
    if Path(dag.fileloc).stem != dag_id:
        problems.append(f"{dag_id}: file is {Path(dag.fileloc).name}")
    for task in dag.tasks:
        if task.pool not in pools:
            problems.append(f"{dag_id}.{task.task_id}: pool '{task.pool}' does not exist")
    when = getattr(dag.timetable, "description", None) or type(dag.timetable).__name__
    print(f"ok  {dag_id:28} {len(dag.tasks):2} tasks · {when}")
for p in problems:
    print("ERR", p)
sys.exit(1 if problems else 0)
