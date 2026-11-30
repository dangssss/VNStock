"""Small delta-rs helpers for Python services that read/write the lake without Spark.

Spark jobs (``vnstock_batch.jobs``) use delta-spark; services that run continuously (sinks, enrichment) use these.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from vnstock_batch.sinks.bronze_delta import arrow_schema, to_columns
from vnstock_common.contracts import Contract


def dataset_uri(settings: dict, dataset: Contract) -> str:
    return settings["lake"]["uri"].rstrip("/") + "/" + dataset.spec["storage"]["location"].lstrip("/")


def storage_options(settings: dict) -> dict[str, str] | None:
    return settings["lake"].get("storage_options") or None


def exists(uri: str, options: dict[str, str] | None = None) -> bool:
    return DeltaTable.is_deltatable(uri, storage_options=options)


def read_table(
    uri: str, options: dict[str, str] | None = None, filters: Any = None, columns: list[str] | None = None
) -> pa.Table:
    """Whole table (or partitions matching ``filters``, pyarrow DNF like ``[("snapshot_date", "=", d)]``)."""
    dt = DeltaTable(uri, storage_options=options)
    return dt.to_pyarrow_dataset().to_table(filter=_expr(filters), columns=columns)


def _expr(filters: Any) -> Any:
    if not filters:
        return None
    import pyarrow.compute as pc

    expr = None
    for col, op, val in filters:
        f = {"=": pc.field(col) == val, ">=": pc.field(col) >= val, "<=": pc.field(col) <= val}[op]
        expr = f if expr is None else expr & f
    return expr


def merge_records(dataset: Contract, uri: str, records: list[dict], options: dict[str, str] | None = None) -> None:
    """Upsert contract records into the dataset's Delta table on its primary key (``write_mode: merge``).

    The partition columns are part of the join so delta-rs only rewrites the touched partitions. Later records win
    within one call (deduplicated before the merge, Delta rejects several source rows for one target row).
    """
    keys = list(dataset.spec["primary_key"])
    parts = list(dataset.spec["storage"].get("partition_by") or [])
    latest = {tuple(r.get(k) for k in keys): r for r in records}
    table = pa.Table.from_pydict(
        to_columns(dataset, latest.values(), extra=False), schema=arrow_schema(dataset, extra=False)
    )
    if not exists(uri, options):
        write_deltalake(
            uri, table, mode="append", partition_by=parts or None, name=dataset.name, storage_options=options
        )
        return
    on = " AND ".join(f"t.{c} = s.{c}" for c in dict.fromkeys(keys + parts))
    (
        DeltaTable(uri, storage_options=options)
        .merge(table, predicate=on, source_alias="s", target_alias="t", merge_schema=True)
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )
