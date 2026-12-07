"""Every batch job, by the name Airflow and ``python -m vnstock_batch.jobs`` use.

SPARK_JOBS get a ``Lake`` (Spark session); PY_JOBS are small and run in plain Python with delta-rs
(``python -m vnstock_batch.jobs corp_events`` in the vnstock/batch image, no JVM).
"""

from __future__ import annotations

from vnstock_batch.jobs.corp_jobs import JOBS as PY_JOBS

SPARK_JOB_NAMES = ("sectors", "bars", "market", "volatility", "compact", "reconcile")
ALL_NAMES = (*SPARK_JOB_NAMES, *PY_JOBS)


def spark_jobs() -> dict:
    from vnstock_batch.jobs.views import JOBS  # imports pyspark — only where Spark is installed

    return JOBS
