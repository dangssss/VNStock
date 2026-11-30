"""Tracked realtime symbols = watchlists ∪ baskets (VN30…) ∪ top search ∪ top volume ∪ extra symbols.

Priority (when connections are full, the lowest priority is dropped first):
watchlist > basket > top_search > top_volume > market.extra_symbols.

Mongo layout (ADR-0006): watchlists in DB ``app``, top lists in DB ``serving_batch``.
Ported from archive/v1-poc:pipeline/symbols.py.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from vnstock_ingestion.dnse_client import RestClient

log = logging.getLogger(__name__)
BASKET_TTL = 6 * 3600  # basket members change quarterly — reload every 6 h is plenty
TOP_LIST_MAX_AGE = timedelta(days=1)


class SymbolSource:
    def __init__(
        self, rest: RestClient, baskets: list[str], extra: list[str], app_db: Any = None, batch_db: Any = None
    ):
        self.rest, self.baskets, self.extra = rest, baskets, [s.upper() for s in extra]
        self.app_db, self.batch_db = app_db, batch_db
        self._basket_cache: dict[str, Any] = {"at": 0.0, "members": {}}

    def basket_members(self) -> dict[str, list[str]]:
        cache = self._basket_cache
        if time.time() - cache["at"] < BASKET_TTL and cache["members"]:
            return cache["members"]
        out = {}
        for basket in self.baskets:
            status, body = self.rest.get("/market/instruments", {"indexName": basket, "limit": 500, "page": 1})
            rows = body.get("data", []) if isinstance(body, dict) else []
            members = sorted(x["symbol"] for x in rows if basket in (x.get("indexName") or []))
            if status != 200 or not members:
                if cache["members"].get(basket):  # keep the cached basket rather than lose it
                    log.warning("basket %s refresh failed (HTTP %s) — keep cached", basket, status)
                    out[basket] = cache["members"][basket]
                    continue
                raise RuntimeError(f"cannot load basket {basket} (HTTP {status}): {str(body)[:200]}")
            out[basket] = members
        cache.update(at=time.time(), members=out)
        return out

    def from_mongo(self) -> dict[str, list[str]]:
        res: dict[str, list[str]] = {"watchlist": [], "top_search": [], "top_volume": []}
        if self.app_db is not None:
            wl: set[str] = set()
            for w in self.app_db["watchlists"].find({}, {"symbols": 1}):
                wl |= {s.upper() for s in w.get("symbols", [])}
            res["watchlist"] = sorted(wl)
        if self.batch_db is not None:
            fresh_after = datetime.now(UTC) - TOP_LIST_MAX_AGE
            for name in ("top_search", "top_volume"):
                doc = self.batch_db["top_lists"].find_one({"list": name}, sort=[("captured_at", -1)])
                if doc and doc.get("captured_at") and doc["captured_at"].replace(tzinfo=UTC) >= fresh_after:
                    res[name] = [s.upper() for s in doc.get("symbols", [])]
        return res

    def tracked(self) -> list[tuple[str, str]]:
        """[(symbol, source)] in priority order, without duplicates."""
        groups = self.from_mongo()
        ordered: list[tuple[str, str]] = []
        seen: set[str] = set()

        def add(symbols: list[str], src: str) -> None:
            for s in symbols:
                if s not in seen:
                    seen.add(s)
                    ordered.append((s, src))

        add(groups["watchlist"], "watchlist")
        for basket, members in self.basket_members().items():
            add(members, basket)
        add(groups["top_search"], "top_search")
        add(groups["top_volume"], "top_volume")
        add(self.extra, "config")
        return ordered
