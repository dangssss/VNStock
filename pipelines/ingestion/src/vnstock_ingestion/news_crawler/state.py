"""Crawler operational state in Mongo DB ``ops``: seen ids, extraction failures, per-adapter run status.

Seen ids per kind: ``news`` article ids (``crawler_seen``), ``events`` observation ids already published
(``corp_events_seen``), ``event_details`` event article ids whose detail page was read, ``results`` BCTC
article ids (``corp_results_seen``).

v1 used the serving ``news`` collection to know which articles exist; v2 keeps that in ops so the crawler does
not depend on the serving layer. ``MemoryCrawlerState`` is the same interface in memory (tests, dry runs).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

SEEN = {
    "news": "crawler_seen",
    "events": "corp_events_seen",
    "event_details": "corp_event_details_seen",
    "results": "corp_results_seen",
}


class MongoCrawlerState:
    def __init__(self, db: Any) -> None:
        self.db = db

    def seen(self, kind: str = "news") -> set[str]:
        return {x["_id"] for x in self.db[SEEN[kind]].find({}, {"_id": 1})}

    def mark_seen(self, item_id: str, status: str, kind: str = "news") -> None:
        self.db[SEEN[kind]].update_one(
            {"_id": item_id}, {"$setOnInsert": {"status": status, "at": datetime.now(UTC)}}, upsert=True
        )

    def last_run(self, source: str) -> datetime | None:
        last = (self.db["crawler_state"].find_one({"_id": source}) or {}).get("last_run")
        return last.replace(tzinfo=UTC) if last else None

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
        self.items: dict[str, dict[str, str]] = {k: {} for k in SEEN}
        self.failures: list[tuple[str, str]] = []
        self.status: dict[str, dict] = {}

    @property
    def articles(self) -> dict[str, str]:
        return self.items["news"]

    def seen(self, kind: str = "news") -> set[str]:
        return set(self.items[kind])

    def mark_seen(self, item_id: str, status: str, kind: str = "news") -> None:
        self.items[kind].setdefault(item_id, status)

    def last_run(self, source: str) -> datetime | None:
        return self.status.get(source, {}).get("last_run")

    def record_failure(self, url: str, error: str) -> None:
        self.failures.append((url, error))

    def record_run(self, source: str, stats: dict, new_content: bool) -> dict:
        doc = self.status.setdefault(source, {})
        doc.update(last_run=datetime.now(UTC), last_stats=stats)
        if new_content:
            doc["last_new_at"] = datetime.now(UTC)
        return doc
