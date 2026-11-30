"""Every batch job, by the name Airflow and ``python -m vnstock_batch.jobs`` use."""

from __future__ import annotations

from vnstock_batch.jobs.views import JOBS as VIEW_JOBS

ALL_JOBS = {**VIEW_JOBS}
