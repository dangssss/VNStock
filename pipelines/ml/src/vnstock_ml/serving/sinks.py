"""Ghi dự báo (T081; log 2026-12-21-ml-predict-t081 mục 1.7): mỗi lần chạy **thay trọn các dòng của một
``prediction_date``**.

Merge thuần theo khoá chính (``symbol, prediction_date, model_version``) giữ lại dòng fallback của lần chạy hỏng trước,
nên API sẽ trả cả fallback lẫn champion cho cùng ngày. Thay theo ngày thì chạy lại luôn ra đúng một bộ.

- **Delta** (lake): ``write_deltalake(mode="overwrite", predicate=...)`` của delta-rs, một commit. Đường dẫn, schema
  Arrow và cách đổi kiểu lấy từ ``vnstock_batch`` (cùng cách ``hdfs_sink`` ghi bronze).
- **Mongo** (serving): ``vnstock_batch.serving.mongo_upsert`` rồi mới xoá dòng cũ cùng ngày → không có lúc ngày rỗng.
- **Parquet** (dev): một file mỗi bảng mỗi ngày, cùng schema Arrow với bảng Delta; ghi file tạm rồi đổi tên.

Danh sách bản ghi rỗng thì ngày đó cũng thành rỗng: bảng theo ngành dùng cách này khi không gộp được, để không còn dòng
của lần chạy trước.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from vnstock_common.contracts import Contract

log = logging.getLogger(__name__)


def to_table(dataset: Contract, records: Sequence[Mapping[str, Any]]) -> pa.Table:
    """Bản ghi JSON → bảng Arrow đúng kiểu contract (ngày → date32, timestamp → us UTC)."""
    from vnstock_batch.sinks.bronze_delta import arrow_schema, to_columns

    return pa.Table.from_pydict(to_columns(dataset, records, extra=False), schema=arrow_schema(dataset, extra=False))


def parquet_path(root: Path, prediction_date: str, name: str = "predictions") -> Path:
    return root / f"prediction_date={prediction_date}" / f"{name}.parquet"


def manifest_path(root: Path, prediction_date: str) -> Path:
    return parquet_path(root, prediction_date).with_name("manifest.json")


def write_parquet_file(dataset: Contract, records: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Ghi file tạm rồi ``os.replace``: người đọc không thấy file ghi dở."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(to_table(dataset, records), tmp)
    os.replace(tmp, path)
    return path


def write_delta(
    dataset: Contract,
    records: Sequence[Mapping[str, Any]],
    uri: str,
    prediction_date: str,
    options: Mapping[str, str] | None = None,
) -> int:
    """Thay các dòng của ``prediction_date`` trong bảng Delta bằng ``records`` (một commit)."""
    from deltalake import write_deltalake

    from vnstock_batch.lake import exists

    table = to_table(dataset, records)
    parts = list(dataset.spec["storage"].get("partition_by") or []) or None
    opts = dict(options) if options else None
    if not exists(uri, opts):
        write_deltalake(uri, table, mode="append", partition_by=parts, name=dataset.name, storage_options=opts)
    else:
        write_deltalake(
            uri,
            table,
            mode="overwrite",
            predicate=f"prediction_date = '{prediction_date}'",
            partition_by=parts,
            storage_options=opts,
        )
    return table.num_rows


def write_mongo(
    settings: Mapping,
    dataset: Contract,
    records: Sequence[Mapping[str, Any]],
    prediction_date: str,
    client: Any = None,
) -> dict[str, int]:
    """Upsert bản ghi mới rồi xoá các dòng cùng ngày không còn trong bản mới. Không có ``MONGO_URI`` thì bỏ qua."""
    from vnstock_batch.serving import mongo_targets, mongo_upsert, to_bson

    if client is None:
        uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
        if not uri:
            log.warning("không có %s: bỏ qua bản Mongo", settings["serving"]["mongo"]["uri_env"])
            return {"upserted": 0, "deleted": 0}
        from pymongo import MongoClient

        client = MongoClient(uri, serverSelectionTimeoutMS=10_000)
    n = mongo_upsert(dict(settings), dataset, list(records), client=client)
    ids = [to_bson(dataset, r)["_id"] for r in records]
    deleted = 0
    for target in mongo_targets(dataset):
        db, coll = target.split(".", 1)
        res = client[db][coll].delete_many({"prediction_date": prediction_date, "_id": {"$nin": ids}})
        deleted += int(getattr(res, "deleted_count", 0) or 0)
    return {"upserted": n, "deleted": deleted}
