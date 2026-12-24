"""Contract-aware Spark I/O for batch jobs: read/write Delta by dataset name, Parquet exports, Mongo serving copies.

Every write goes through ``conform`` (exactly the contract's columns and types), then the dataset's ``run_on: write``
quality rules (an ``error`` failure raises before anything is written, so the previous version stays), and honours
``storage.write_mode``:

- ``append``    → Delta append;
- ``overwrite`` → whole table, or only the partitions in ``replace_where`` (e.g. one trade_date);
- ``merge``     → Delta MERGE on ``primary_key`` (update + insert), creating the table on first run.

Serving copies come from ``spec.serving``: ``parquet`` targets are overwritten snapshots under the lake (DA/DS read
them with DuckDB), ``mongo`` targets (``<db>.<collection>``) are upserted with ``_id`` = primary key joined by '|'.
Mongo is a cache the API reads in milliseconds: lose it and rerun the job (Lambda).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F  # noqa: N812 (PySpark convention)
from pyspark.sql import types as T  # noqa: N812

from vnstock_common.contracts import Contract, ContractRegistry

log = logging.getLogger(__name__)

SPARK_TYPES: dict[str, T.DataType] = {
    "string": T.StringType(),
    "int": T.IntegerType(),
    "long": T.LongType(),
    "double": T.DoubleType(),
    "decimal": T.DoubleType(),
    "boolean": T.BooleanType(),
    "timestamp": T.TimestampType(),
    "date": T.DateType(),
    "array<string>": T.ArrayType(T.StringType()),
    "array<double>": T.ArrayType(T.DoubleType()),
    "json": T.StringType(),
    "array<json>": T.ArrayType(T.StringType()),
}


def spark_session(app: str, local: bool = False, kafka: bool = False) -> SparkSession:
    """In the vnstock/spark image Delta (+ Kafka connector) come from spark-defaults.conf and $SPARK_HOME/jars;
    ``local`` (tests, laptop) adds them here (``kafka``: the Structured Streaming Kafka source)."""
    builder = SparkSession.builder.appName(f"vnstock-{app}")
    if local:
        from delta import configure_spark_with_delta_pip

        builder = configure_spark_with_delta_pip(
            builder.master("local[2]")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
            .config("spark.sql.session.timeZone", "Asia/Ho_Chi_Minh")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.ui.enabled", "false")
            .config("spark.ui.showConsoleProgress", "false"),
            extra_packages=["org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.0"] if kafka else None,
        )
    return builder.getOrCreate()


def conform(df: DataFrame, dataset: Contract) -> DataFrame:
    """Exactly the contract's columns, in order, cast to the contract types (missing columns → null)."""
    cols = []
    for f in dataset.spec["schema"]:
        typ = SPARK_TYPES[f["type"]]
        col = F.col(f["name"]) if f["name"] in df.columns else F.lit(None)
        cols.append(col.cast(typ).alias(f["name"]))
    return df.select(*cols)


class Lake:
    def __init__(self, spark: SparkSession, settings: dict, registry: ContractRegistry) -> None:
        self.spark = spark
        self.settings = settings
        self.registry = registry
        self.root = settings["lake"]["uri"].rstrip("/")
        self.quality: dict[str, list] = {}

    def _enforce(self, df: DataFrame, name: str) -> list:
        from vnstock_batch.quality.runner import enforce, rulesets_for

        if not rulesets_for(self.registry, name, "write"):
            return []
        results = enforce(df, self.registry, name)
        for r in results:
            if not r.passed:
                log.warning(
                    "DQ %s.%s (%s): %d/%d failed %s", name, r.name, r.severity, r.failed, r.total, r.samples[:2]
                )
        return results

    def dataset(self, name: str) -> Contract:
        return self.registry.dataset(name)

    def uri(self, name: str) -> str:
        return self.root + "/" + self.dataset(name).spec["storage"]["location"].lstrip("/")

    def exists(self, name: str) -> bool:
        from delta.tables import DeltaTable

        return DeltaTable.isDeltaTable(self.spark, self.uri(name))

    def read(self, name: str) -> DataFrame:
        if not self.exists(name):
            log.warning("%s has no Delta table yet (%s) — empty frame", name, self.uri(name))
            return self.empty(name)
        return self.spark.read.format("delta").load(self.uri(name))

    def empty(self, name: str) -> DataFrame:
        schema = T.StructType(
            [T.StructField(f["name"], SPARK_TYPES[f["type"]]) for f in self.dataset(name).spec["schema"]]
        )
        return self.spark.createDataFrame([], schema)

    def write(self, df: DataFrame, name: str, replace_where: str | None = None) -> None:
        ds = self.dataset(name)
        storage = ds.spec["storage"]
        mode, parts = storage.get("write_mode", "append"), list(storage.get("partition_by") or [])
        out = conform(df, ds)
        self.quality[name] = self._enforce(out, name)  # run_on: write rules — an error failure raises, nothing written
        uri = self.uri(name)
        if mode == "merge" and self.exists(name):
            from delta.tables import DeltaTable

            on = " AND ".join(f"t.`{c}` <=> s.`{c}`" for c in dict.fromkeys(ds.spec["primary_key"] + parts))
            (
                DeltaTable.forPath(self.spark, uri)
                .alias("t")
                .merge(out.alias("s"), on)
                .whenMatchedUpdateAll()
                .whenNotMatchedInsertAll()
                .execute()
            )
            return
        writer = out.write.format("delta").option("mergeSchema", "true")
        if parts:
            writer = writer.partitionBy(*parts)
        if mode == "append":
            writer.mode("append").save(uri)
        elif replace_where and self.exists(name):
            writer.mode("overwrite").option("replaceWhere", replace_where).save(uri)
        else:  # overwrite (whole table) or the first merge
            writer.mode("overwrite").save(uri)

    # ── serving copies ────────────────────────────────────────────────
    def serving(self, name: str, system: str) -> list[str]:
        return [s["target"] for s in self.dataset(name).spec.get("serving", []) if s["system"] == system]

    def export_parquet(self, name: str) -> list[str]:
        """Overwrite the dataset's parquet export(s) with the current table (DA/DS read these, not Delta)."""
        out = []
        for target in self.serving(name, "parquet"):
            path = self.root + "/" + target.lstrip("/")
            self.read(name).write.mode("overwrite").parquet(path)
            out.append(path)
        return out

    def to_mongo(self, df: DataFrame, name: str, indexes: Sequence[Sequence[str]] = ()) -> int:
        """Upsert ``df`` (contract columns) into the dataset's mongo serving target(s). Returns documents written.

        ``indexes``: column lists the API filters on. Built after the first write, then left as they are."""
        targets = self.serving(name, "mongo")
        uri = os.getenv(self.settings["serving"]["mongo"]["uri_env"], "")
        if not targets or not uri:
            if targets:
                log.warning("no %s — skipping mongo copy of %s", self.settings["serving"]["mongo"]["uri_env"], name)
            return 0
        ds = self.dataset(name)
        keys = list(ds.spec["primary_key"])
        types = {f["name"]: f["type"] for f in ds.spec["schema"]}
        rows = conform(df, ds).select(*[_mongo_ready(c, t) for c, t in types.items()])
        n = 0
        for target in targets:
            db, coll = target.split(".", 1)
            n = _upsert_partitions(rows, uri, db, coll, keys, [c for c, t in types.items() if t == "timestamp"])
            _ensure_indexes(uri, db, coll, indexes)
        return n


def _mongo_ready(name: str, typ: str) -> Column:
    """Timestamps → ISO UTC strings (parsed back to BSON dates on the executor), dates → 'YYYY-MM-DD'."""
    c = F.col(name)
    if typ == "timestamp":
        return F.date_format(c, "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXX").alias(name)
    if typ == "date":
        return F.date_format(c, "yyyy-MM-dd").alias(name)
    return c


def _ensure_indexes(uri: str, db: str, coll: str, indexes: Sequence[Sequence[str]]) -> None:
    if not indexes:
        return
    from pymongo import MongoClient

    target = MongoClient(uri, serverSelectionTimeoutMS=10_000)[db][coll]
    for cols in indexes:
        target.create_index([(c, 1) for c in cols])


def _upsert_partitions(df: DataFrame, uri: str, db: str, coll: str, keys: list[str], ts_cols: list[str]) -> int:
    def write(rows: Iterable[Any]) -> None:
        from pymongo import MongoClient, ReplaceOne

        target = MongoClient(uri, serverSelectionTimeoutMS=10_000)[db][coll]
        now = datetime.now(UTC)
        ops = []
        for r in rows:
            doc = r.asDict(recursive=True)
            for c in ts_cols:
                if doc.get(c):
                    doc[c] = datetime.fromisoformat(doc[c])
            doc["computed_at"] = now
            ops.append(ReplaceOne({"_id": "|".join(str(doc[k]) for k in keys)}, doc, upsert=True))
            if len(ops) >= 2000:
                target.bulk_write(ops, ordered=False)
                ops = []
        if ops:
            target.bulk_write(ops, ordered=False)

    df.foreachPartition(write)
    return df.count()
