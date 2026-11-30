"""Jobs ``corp_events`` and ``business_results``: bronze → silver (Delta merge) + Mongo (Python, delta-rs)."""

from __future__ import annotations

import json
from typing import Any

from vnstock_batch import lake
from vnstock_batch.jobs.corp import silver_events, silver_results
from vnstock_batch.serving import mongo_upsert
from vnstock_common.contracts import ContractRegistry


def json_rows(table: Any) -> list[dict]:
    """Arrow rows (datetime/date objects) → JSON-shaped dicts, as the records were on Kafka."""
    return [json.loads(json.dumps(r, default=lambda v: v.isoformat())) for r in table.to_pylist()]


def _run(settings: dict, registry: ContractRegistry, src: str, dst: str, build: Any) -> dict:
    opts = lake.storage_options(settings)
    src_uri = lake.dataset_uri(settings, registry.dataset(src))
    if not lake.exists(src_uri, opts):
        return {"observations": 0, "rows": 0}
    rows = json_rows(lake.read_table(src_uri, opts))
    out = build(rows)
    silver = registry.dataset(dst)
    if out:
        lake.merge_records(silver, lake.dataset_uri(settings, silver), out, opts)
    return {"observations": len(rows), "rows": len(out), "mongo": mongo_upsert(settings, silver, out)}


def job_corp_events(settings: dict, registry: ContractRegistry, **_: Any) -> dict:
    res = _run(settings, registry, "bronze.corp_events", "silver.corp_events", silver_events)
    return res


def job_business_results(settings: dict, registry: ContractRegistry, **_: Any) -> dict:
    return _run(settings, registry, "bronze.business_results", "silver.business_results", silver_results)


JOBS = {"corp_events": job_corp_events, "business_results": job_business_results}
