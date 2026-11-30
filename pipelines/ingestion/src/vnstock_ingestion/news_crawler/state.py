"""Crawler operational state in Mongo DB ``ops``: seen article ids, extraction failures, per-adapter run status.

v1 used the serving ``news`` collection to know which articles exist; v2 keeps that in ops so the crawler does
not depend on the serving layer. ``MemoryCrawlerState`` is the same interface in memory (tests, dry runs).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


class MongoCrawlerState:
    def __init__(self, db: Any) -> None:
        self.db = db

    def seen(self) -> set[str]:
        return {x["_id"] for x in self.db["crawler_seen"].find({}, {"_id": 1})}

    def mark_seen(self, article_id: str, status: str) -> None:
        self.db["crawler_seen"].update_one(
            {"_id": article_id}, {"$setOnInsert": {"status": status, "at": datetime.now(UTC)}}, upsert=True
        )

    def record_failure(self, url: str, error: str) -> None:
        self.db["crawler_failures"].insert_one({"url": url, "error": error, "at": datetime.now(UTC)})

    def record_run(self, source: str, stats: dict, new_content: bool) -> dict:
        now = datetime.now(UTC)
        update: dict[str, Any] = {"last_run": now, "last_stats": stats}
        if new_content:
            update["last_new_at"] = now
        self.db["crawler_state"].update_one({"_id": source}, {"$set": update}, upsert=True)
        doc = self.db["crawler_state"].find_one({"_id": source}) or {}
        if doc.get("last_new_at"):
            doc["last_new_at"] = doc["last_new_at"].replace(tzinfo=UTC)
        return doc


class MemoryCrawlerState:
    def __init__(self) -> None:
        self.articles: dict[str, str] = {}
        self.failures: list[tuple[str, str]] = []
        self.status: dict[str, dict] = {}

    def seen(self) -> set[str]:
        return set(self.articles)

    def mark_seen(self, article_id: str, status: str) -> None:
        self.articles.setdefault(article_id, status)

    def record_failure(self, url: str, error: str) -> None:
        self.failures.append((url, error))

    def record_run(self, source: str, stats: dict, new_content: bool) -> dict:
        doc = self.status.setdefault(source, {})
        doc.update(last_run=datetime.now(UTC), last_stats=stats)
        if new_content:
            doc["last_new_at"] = datetime.now(UTC)
        return doc
