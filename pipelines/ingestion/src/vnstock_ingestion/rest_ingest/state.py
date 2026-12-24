"""Operational state of the REST ingest (not data): API quota, symbols with history, run log.

Lives in Mongo DB ``ops`` (collections api_usage, ingest_state, ingest_runs). ``MemoryState`` is the same
interface in memory for tests and dry runs.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any, Protocol

from vnstock_common.market_calendar import now_vn

log = logging.getLogger(__name__)


class State(Protocol):
    def use_quota(self, n: int, guard: int) -> bool: ...
    def have(self, resolution: str) -> set[str]: ...
    def mark_have(self, symbol: str, resolution: str, n: int) -> None: ...
    def closes(self) -> dict[str, dict[str, float]]: ...
    def save_closes(self, closes: dict[str, dict[str, float]]) -> None: ...
    def record_run(self, doc: dict) -> None: ...
    def last_run(self, kind: str) -> datetime | None: ...
    def done_on(self, task: str, day: str) -> set[str]: ...
    def mark_done(self, task: str, key: str, day: str) -> None: ...


class MongoState:
    def __init__(self, db: Any) -> None:
        self.db = db
        db["ingest_runs"].create_index([("kind", 1), ("finished_at", -1)])

    def use_quota(self, n: int, guard: int) -> bool:
        """Count n OHLC requests for today; False (and no API call) above the safety guard."""
        day = now_vn().date().isoformat()
        used = (self.db["api_usage"].find_one({"_id": day}) or {}).get("ohlc", 0)
        if used + n > guard:
            log.warning("OHLC quota guard: %d used + %d > %d — skip", used, n, guard)
            return False
        self.db["api_usage"].update_one({"_id": day}, {"$inc": {"ohlc": n}}, upsert=True)
        return True

    def have(self, resolution: str) -> set[str]:
        pattern = f"\\|{re.escape(resolution)}$"
        return {x["_id"].split("|")[0] for x in self.db["ingest_state"].find({"_id": {"$regex": pattern}}, {"_id": 1})}

    def mark_have(self, symbol: str, resolution: str, n: int) -> None:
        self.db["ingest_state"].update_one(
            {"_id": f"{symbol}|{resolution}"}, {"$set": {"bars": n, "fetched_at": datetime.now(UTC)}}, upsert=True
        )

    def closes(self) -> dict[str, dict[str, float]]:
        """symbol → ``{trade_date: close}`` of the last finished sessions, on the scale its 1D history is stored in."""
        rows = self.db["ingest_state"].find({"closes": {"$exists": True}}, {"closes": 1})
        return {x["_id"].split("|")[0]: x["closes"] for x in rows}

    def save_closes(self, closes: dict[str, dict[str, float]]) -> None:
        for sym, c in closes.items():
            self.db["ingest_state"].update_one({"_id": f"{sym}|1D"}, {"$set": {"closes": c}}, upsert=True)

    def record_run(self, doc: dict) -> None:
        self.db["ingest_runs"].insert_one(doc)

    def last_run(self, kind: str) -> datetime | None:
        doc = self.db["ingest_runs"].find_one({"kind": kind}, sort=[("finished_at", -1)])
        return doc["finished_at"].replace(tzinfo=UTC) if doc else None

    def done_on(self, task: str, day: str) -> set[str]:
        """Keys (symbols, or "*") already processed by ``task`` on ``day``."""
        pattern = f"\\|{re.escape(task)}$"
        rows = self.db["ingest_state"].find({"_id": {"$regex": pattern}, "date": day}, {"_id": 1})
        return {x["_id"].rsplit("|", 1)[0] for x in rows}

    def mark_done(self, task: str, key: str, day: str) -> None:
        self.db["ingest_state"].update_one({"_id": f"{key}|{task}"}, {"$set": {"date": day}}, upsert=True)


class MemoryState:
    def __init__(self) -> None:
        self.quota: dict[str, int] = {}
        self.history: dict[str, int] = {}
        self.recorded: dict[str, dict[str, float]] = {}
        self.runs: list[dict] = []
        self.markers: dict[tuple[str, str], str] = {}

    def use_quota(self, n: int, guard: int) -> bool:
        day = now_vn().date().isoformat()
        if self.quota.get(day, 0) + n > guard:
            return False
        self.quota[day] = self.quota.get(day, 0) + n
        return True

    def have(self, resolution: str) -> set[str]:
        return {k.split("|")[0] for k in self.history if k.endswith(f"|{resolution}")}

    def mark_have(self, symbol: str, resolution: str, n: int) -> None:
        self.history[f"{symbol}|{resolution}"] = n

    def closes(self) -> dict[str, dict[str, float]]:
        return dict(self.recorded)

    def save_closes(self, closes: dict[str, dict[str, float]]) -> None:
        self.recorded.update(closes)

    def record_run(self, doc: dict) -> None:
        self.runs.append(doc)

    def last_run(self, kind: str) -> datetime | None:
        times = [r["finished_at"] for r in self.runs if r["kind"] == kind]
        return max(times) if times else None

    def done_on(self, task: str, day: str) -> set[str]:
        return {k for (t, k), d in self.markers.items() if t == task and d == day}

    def mark_done(self, task: str, key: str, day: str) -> None:
        self.markers[(task, key)] = day
