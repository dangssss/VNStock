"""Morning REST ingestion (DNSE → Kafka → bronze), replacing the rest-ingest service loop's daily steps.

    instruments   listed instruments (universe for enrichment, sectors, refs)
    refs          official reference/ceiling/floor prices of the day (throttled to the secdef quota: ~2 h)
    backfill      tracked symbols that still have no 1D/1H/1m history

The intraday snapshots live in vnstock_batch_intraday, the closing snapshot and ``history`` in vnstock_batch_daily.
Backfill for one symbol by hand: trigger this DAG with conf {"symbols": ["FPT"]}.
Owner: data-engineering (DE-ingest).
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow.sdk import DAG, Param
from vnstock_common_tasks import DEFAULT_ARGS, rest_ingest, schedule, trading_day_gate

with DAG(
    dag_id="vnstock_ingestion_daily",
    description="instruments → refs, backfill (DNSE REST)",
    schedule=schedule("ingestion_daily", "1 8 * * 1-5"),
    start_date=pendulum.datetime(2026, 12, 1, tz="Asia/Ho_Chi_Minh"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    params={"symbols": Param([], type="array", description="backfill: only these symbols (empty = all tracked)")},
    tags=["ingestion"],
) as dag:
    gate = trading_day_gate()
    instruments = rest_ingest("instruments")
    refs = rest_ingest("refs", execution_timeout=timedelta(hours=4))
    backfill = rest_ingest(
        "backfill",
        "{{ params.symbols | join(' ') }}",
        execution_timeout=timedelta(hours=2),
    )
    gate >> instruments >> [refs, backfill]
