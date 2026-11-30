"""Mongo serving copies for Python (non-Spark) jobs: upsert contract records, ``_id`` = primary key joined by '|'."""

from __future__ import annotations

import logging
import os
from datetime import UTC, date, datetime
from typing import Any

from vnstock_common.contracts import Contract

log = logging.getLogger(__name__)


def mongo_targets(dataset: Contract) -> list[str]:
    return [s["target"] for s in dataset.spec.get("serving", []) if s["system"] == "mongo"]


def to_bson(dataset: Contract, rec: dict) -> dict:
    """Contract record → Mongo document: timestamps as datetimes, dates as 'YYYY-MM-DD', the rest unchanged."""
    types = {f["name"]: f["type"] for f in dataset.spec["schema"]}
    doc: dict[str, Any] = {}
    for name, typ in types.items():
        v = rec.get(name)
        if typ == "timestamp" and isinstance(v, str):
            v = datetime.fromisoformat(v.replace("Z", "+00:00"))
        elif typ == "date" and isinstance(v, date):
            v = v.isoformat()
        doc[name] = v
    doc["_id"] = "|".join(str(rec.get(k)) for k in dataset.spec["primary_key"])
    return doc


def mongo_upsert(settings: dict, dataset: Contract, records: list[dict], client: Any = None) -> int:
    targets = mongo_targets(dataset)
    if not targets or not records:
        return 0
    if client is None:
        uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
        if not uri:
            log.warning("no MONGO_URI — skipping mongo copy of %s", dataset.name)
            return 0
        from pymongo import MongoClient

        client = MongoClient(uri, serverSelectionTimeoutMS=10_000)
    from pymongo import ReplaceOne

    now = datetime.now(UTC)
    docs = [to_bson(dataset, r) | {"computed_at": now} for r in records]
    for target in targets:
        db, coll = target.split(".", 1)
        for i in range(0, len(docs), 1000):
            client[db][coll].bulk_write([ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs[i : i + 1000]])
    return len(docs)
