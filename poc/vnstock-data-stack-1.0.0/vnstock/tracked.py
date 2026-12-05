"""Tập mã theo dõi realtime (UC9): watchlist ∪ thành phần rổ (VN30) ∪ Top KLGD (∪ Top tìm kiếm ở đợt 2)."""

from __future__ import annotations


def tracked_symbols(db, cfg) -> list[str]:
    syms: set[str] = set()
    for w in db.watchlists.find({}, {"symbols": 1}):
        syms |= {s.upper() for s in w.get("symbols", [])}
    syms |= {d["_id"] for d in db.instruments.find({"baskets": {"$in": list(cfg.baskets)}}, {"_id": 1})}
    top = db.top_lists.find_one({"_id": "volume:24h"}) or {}
    syms |= {i["symbol"] for i in top.get("items", [])[: cfg.tracked_top_volume]}
    return sorted(syms)
