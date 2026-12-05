"""MongoDB: master dataset, batch views, realtime views và trạng thái vận hành trong database `market`."""

from __future__ import annotations

from pymongo import ASCENDING, MongoClient, ReplaceOne
from pymongo.errors import OperationFailure

MASTER = (
    "tick",
    "quote",
    "market_index",
    "security",
    "foreign",
    "bars_raw",
    "bars_dnse",
    "news",
    "watchlists",
    "instruments",
    "expected",
    "session",
)
BATCH_VIEWS = ("batch_snapshot", "batch_stats", "batch_refs", "top_lists", "daily_summary", "sectors", "batch_meta")
RT_VIEWS = ("rt_symbols", "rt_index")
OPS = ("dead_letter", "job_runs", "api_usage", "ingest_state")


def connect(cfg, client: MongoClient | None = None):
    client = client or MongoClient(cfg.mongo_uri, tz_aware=True, serverSelectionTimeoutMS=5000)
    return client[cfg.mongo_db]


def ensure_indexes(db, tick_ttl_days: int = 90) -> None:
    ttl = tick_ttl_days * 86400
    for name in ("tick", "quote"):
        try:
            db[name].create_index("time", expireAfterSeconds=ttl, name="ttl_time")
        except OperationFailure as exc:
            if exc.code not in (85, 86):  # đổi TICK_TTL_DAYS: cập nhật TTL thay vì báo xung đột chỉ mục
                raise
            db.command("collMod", name, index={"name": "ttl_time", "expireAfterSeconds": ttl})
        db[name].create_index([("symbol", ASCENDING), ("time", ASCENDING)], name="symbol_time")
    db.bars_dnse.create_index(
        [("symbol", ASCENDING), ("bar_type", ASCENDING), ("resolution", ASCENDING), ("time", ASCENDING)],
        name="symbol_type_res_time",
    )
    db.bars_dnse.create_index("date", name="date")
    db.market_index.create_index([("symbol", ASCENDING), ("time", ASCENDING)], name="index_time")
    db.security.create_index([("symbol", ASCENDING), ("date", ASCENDING)], name="symbol_date")
    db.dead_letter.create_index("at", name="at")
    db.job_runs.create_index([("job", ASCENDING), ("started", ASCENDING)], name="job_started")


def upsert_many(collection, docs, batch: int = 2000) -> int:
    """Ghi đè theo _id: nạp lại cùng dữ liệu không sinh bản trùng."""
    ops, total = [], 0
    for d in docs:
        ops.append(ReplaceOne({"_id": d["_id"]}, d, upsert=True))
        if len(ops) >= batch:
            collection.bulk_write(ops, ordered=False)
            total += len(ops)
            ops = []
    if ops:
        collection.bulk_write(ops, ordered=False)
        total += len(ops)
    return total


def replace_view(collection, docs: list[dict]) -> int:
    """Thay toàn bộ một batch view: ghi bản mới rồi xóa các _id không còn trong lần tính này."""
    n = upsert_many(collection, docs)
    collection.delete_many({"_id": {"$nin": [d["_id"] for d in docs]}})
    return n
