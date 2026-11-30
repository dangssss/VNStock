"""Contract → Delta table for one bronze dataset (see docs/02-data-layer/README.md §1 "Bảng bronze do hdfs_sink ghi").

- Columns are the dataset's ``spec.schema`` with the contract types, partitioned by ``storage.partition_by``.
- One technical column ``_extra`` (JSON string): fields not in the schema (``allow_extra_fields``) and values that do
  not convert to their contract type, so bronze never drops data. A message that is not a JSON object becomes a row
  of nulls with ``_extra = {"_raw": "<text>"}``.
- Exactly-once from Kafka: every commit carries a Delta ``SetTransaction`` per topic partition
  (app id ``<group>/<topic>/<partition>``, version = last Kafka offset written). Rows at or below the stored offset
  are skipped, and the sink resumes reading after it.

Written with delta-rs (``deltalake``): no JVM in the sink container; Spark (delta-spark) reads the same tables.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pyarrow as pa
from deltalake import CommitProperties, DeltaTable, Transaction, write_deltalake

from vnstock_common.contracts import Contract, ContractRegistry

log = logging.getLogger(__name__)

EXTRA = "_extra"
RAW = "_raw"  # key inside _extra for a payload that is not a JSON object
INT32 = (-(2**31), 2**31 - 1)

ARROW_TYPES: dict[str, pa.DataType] = {
    "string": pa.string(),
    "int": pa.int32(),
    "long": pa.int64(),
    "double": pa.float64(),
    "decimal": pa.float64(),
    "boolean": pa.bool_(),
    "timestamp": pa.timestamp("us", tz="UTC"),
    "date": pa.date32(),
    "array<string>": pa.list_(pa.string()),
    "array<double>": pa.list_(pa.float64()),
    "json": pa.string(),
    "array<json>": pa.list_(pa.string()),
}


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _number(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise TypeError(type(v).__name__)
    return float(v)


def _integer(lo: int | None = None, hi: int | None = None) -> Callable[[Any], int]:
    def conv(v: Any) -> int:
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError(type(v).__name__)
        if lo is not None and hi is not None and not lo <= v <= hi:
            raise ValueError(f"{v} out of range")
        return v

    return conv


def _string(v: Any) -> str:
    if not isinstance(v, str):
        raise TypeError(type(v).__name__)
    return v


def _boolean(v: Any) -> bool:
    if not isinstance(v, bool):
        raise TypeError(type(v).__name__)
    return v


def _timestamp(v: Any) -> datetime:
    ts = datetime.fromisoformat(_string(v).replace("Z", "+00:00"))
    if ts.tzinfo is None:
        raise ValueError("timestamp without offset")  # ambiguous (UTC or VN?) — keep the raw text in _extra
    return ts


def _date(v: Any) -> date:
    return date.fromisoformat(_string(v))


def _list(item: Callable[[Any], Any]) -> Callable[[Any], list]:
    def conv(v: Any) -> list:
        if not isinstance(v, list):
            raise TypeError(type(v).__name__)
        return [item(x) for x in v]

    return conv


CONVERTERS: dict[str, Callable[[Any], Any]] = {
    "string": _string,
    "int": _integer(*INT32),
    "long": _integer(),
    "double": _number,
    "decimal": _number,
    "boolean": _boolean,
    "timestamp": _timestamp,
    "date": _date,
    "array<string>": _list(_string),
    "array<double>": _list(_number),
    "json": _dumps,
    "array<json>": _list(_dumps),
}


def arrow_schema(dataset: Contract, extra: bool = True) -> pa.Schema:
    """Arrow schema of the dataset's Delta table: contract columns (all nullable) [+ ``_extra`` for bronze]."""
    fields = [pa.field(f["name"], ARROW_TYPES[f["type"]]) for f in dataset.spec["schema"]]
    return pa.schema([*fields, pa.field(EXTRA, pa.string())] if extra else fields)


def to_columns(dataset: Contract, values: Iterable[Any], extra: bool = True) -> dict[str, list]:
    """Kafka values (decoded JSON, or raw text when not an object) → column lists for ``arrow_schema``."""
    schema = [(f["name"], CONVERTERS[f["type"]]) for f in dataset.spec["schema"]]
    names = {n for n, _ in schema}
    cols: dict[str, list] = {n: [] for n, _ in schema} | {EXTRA: []}
    for value in values:
        is_record = isinstance(value, dict)
        record = value if is_record else {}
        leftover = {k: v for k, v in record.items() if k not in names} if is_record else {RAW: value}
        for name, conv in schema:
            raw = record.get(name)
            try:
                cols[name].append(None if raw is None else conv(raw))
            except (TypeError, ValueError):
                cols[name].append(None)
                leftover[name] = raw
        cols[EXTRA].append(_dumps(leftover) if leftover else None)
    if not extra:
        cols.pop(EXTRA)
    return cols


@dataclass
class BronzeTable:
    """One bronze dataset ↔ one Kafka topic ↔ one Delta table."""

    dataset: Contract
    topic: str
    uri: str
    app_prefix: str  # usually the consumer group id
    storage_options: dict[str, str] | None = None
    max_partitions: int = 200  # table partitions per Delta commit (bounds writer memory)
    schema: pa.Schema = field(init=False)

    def __post_init__(self) -> None:
        self.schema = arrow_schema(self.dataset)

    @property
    def partition_by(self) -> list[str]:
        return list(self.dataset.spec["storage"].get("partition_by") or [])

    def app_id(self, partition: int) -> str:
        return f"{self.app_prefix}/{self.topic}/{partition}"

    def offsets(self, partitions: Iterable[int]) -> dict[int, int]:
        """Last Kafka offset already in the table, per topic partition (partitions never written are absent)."""
        if not DeltaTable.is_deltatable(self.uri, storage_options=self.storage_options):
            return {}
        # only the log's SetTransaction actions are needed: without the file list a table with many files loads
        # in ~0.2 s instead of ~12 s — this runs inside the rebalance listener, which blocks Kafka heartbeats
        dt = DeltaTable(self.uri, storage_options=self.storage_options, without_files=True)
        out = {}
        for p in partitions:
            if (v := dt.transaction_version(self.app_id(p))) is not None:
                out[p] = v
        return out

    def write(self, rows: list[tuple[int, int, Any]], done: dict[int, int]) -> dict[int, int]:
        """Append ``(partition, offset, value)`` rows not yet in the table. Returns the new last offset per partition.

        ``done`` = last offset already written per partition (from ``offsets`` / previous writes); rows at or below
        it are dropped, so a replay after a crash never duplicates. ``rows`` are in arrival order (offset order per
        Kafka partition). One Delta commit per ``max_partitions`` table partitions: a 1D history spans thousands
        of trade dates and delta-rs keeps one open writer per partition. Each commit is a prefix of the remaining
        rows and ``done`` is updated after it, so a retry after a failed commit skips the committed ones.
        """
        fresh = [r for r in rows if r[1] > done.get(r[0], -1)]
        last_all: dict[int, int] = {}
        for chunk in self._chunks(fresh):
            last = self._commit(chunk)
            done.update(last)
            last_all.update(last)
        return last_all

    def _chunks(self, rows: list[tuple[int, int, Any]]) -> Iterator[list[tuple[int, int, Any]]]:
        keys = self.partition_by
        chunk: list[tuple[int, int, Any]] = []
        seen: set[tuple] = set()
        for r in rows:
            value = r[2] if isinstance(r[2], dict) else {}
            key = tuple(str(value.get(k)) for k in keys)
            if key not in seen and len(seen) >= self.max_partitions:
                yield chunk
                chunk, seen = [], set()
            seen.add(key)
            chunk.append(r)
        if chunk:
            yield chunk

    def _commit(self, rows: list[tuple[int, int, Any]]) -> dict[int, int]:
        last: dict[int, int] = {}
        for p, off, _ in rows:
            last[p] = max(off, last.get(p, -1))
        table = pa.Table.from_pydict(to_columns(self.dataset, (v for _, _, v in rows)), schema=self.schema)
        write_deltalake(
            self.uri,
            table,
            mode="append",
            partition_by=self.partition_by or None,
            schema_mode="merge",  # a new optional contract field (MINOR) adds the column
            name=self.dataset.name,
            description=self.dataset.metadata.get("description"),
            storage_options=self.storage_options,
            commit_properties=CommitProperties(
                app_transactions=[Transaction(app_id=self.app_id(p), version=off) for p, off in sorted(last.items())],
                custom_metadata={"writer": "pipelines/batch/sinks/hdfs_sink", "topic": self.topic},
            ),
        )
        return last


CONSUMER = "pipelines/batch/sinks/hdfs_sink"


def bronze_tables(
    registry: ContractRegistry,
    lake_uri: str,
    app_prefix: str,
    storage_options: dict[str, str] | None = None,
) -> dict[str, BronzeTable]:
    """Topic → table for every topic that lists hdfs_sink as a consumer in contracts/topics.yaml."""
    out = {}
    for name, topic in registry.topics().items():
        if CONSUMER not in topic.get("consumers", []):
            continue
        ds = registry.dataset(topic["dataset"])
        storage = ds.spec.get("storage") or {}
        if storage.get("system") != "hdfs-delta" or storage.get("write_mode") != "append":
            raise ValueError(f"{name}: hdfs_sink only appends to hdfs-delta tables ({ds.name} has {storage})")
        uri = lake_uri.rstrip("/") + "/" + storage["location"].lstrip("/")
        out[name] = BronzeTable(ds, name, uri, app_prefix, storage_options)
    return out
