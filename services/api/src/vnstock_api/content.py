# ruff: noqa: E501 — query dictionaries kept on one line each, as in v1
"""News (Elasticsearch vnstock-news) and corporate events / business results (serving_batch)."""

from __future__ import annotations

from datetime import timedelta
from typing import Literal

from elasticsearch import ConnectionError as ESConnectionError
from elasticsearch import ConnectionTimeout
from fastapi import APIRouter, Depends, HTTPException, Query

from vnstock_api.deps import cached, db, es, es_enabled, now_vn, require_key, respond
from vnstock_api.market import known_symbols

router = APIRouter(dependencies=[Depends(require_key)])
TYPE_LABEL = {"cash_dividend": "Cổ tức tiền mặt", "stock_dividend": "Cổ tức cổ phiếu", "bonus_shares": "Thưởng cổ phiếu",
              "rights_issue": "Phát hành thêm / quyền mua", "agm": "ĐHCĐ thường niên", "egm": "ĐHCĐ bất thường",
              "written_opinion": "Lấy ý kiến cổ đông", "other": "Sự kiện khác"}  # fmt: skip
TEXT_FIELDS = ["title^3", "summary^2"]  # no article body in v2 (ADR-0009)


@router.get("/api/v1/news", tags=["news"], operation_id="listNews")
def news(
    symbols: str = "",
    topic: str = "",
    q: str = "",
    days: int = Query(7, ge=1, le=90),
    limit: int = Query(30, ge=1, le=100),
) -> dict:
    """DB-50: news by symbol/topic; Vietnamese search with or without marks (vi_fold analyzer)."""
    flt: list[dict] = [{"range": {"published_at": {"gte": f"now-{days}d"}}}]
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()]
    if syms:
        flt.append({"terms": {"symbols": syms}})
    if topic:
        flt.append({"term": {"topics": topic}})
    query: dict = {"bool": {"filter": flt}}
    if q:
        # phrase first: without marks "hòa/hóa/họa" all become "hoa", so loose word matches would return
        # "Khánh Hòa … phát hành" for "hoa phat"; several words ⇒ the phrase is required (v1 rule)
        should = [{"multi_match": {"query": q, "type": "phrase", "slop": 1, "fields": TEXT_FIELDS, "boost": 10}},
                  {"multi_match": {"query": q, "fields": TEXT_FIELDS, "operator": "and"}}]  # fmt: skip
        query["bool"]["should"] = should[:1] if len(q.split()) > 1 else should
        query["bool"]["minimum_should_match"] = 1

    def compute() -> dict:
        if not es_enabled():
            raise HTTPException(503, "Dịch vụ tìm kiếm tin tức tạm thời chưa sẵn sàng.")
        try:
            r = es().search(
                index="vnstock-news",
                ignore_unavailable=True,  # The sink creates the index when the first article arrives.
                query=query,
                size=limit,
                track_total_hits=True,
                sort=None if q else [{"published_at": "desc"}],
                source=["article_id", "title", "summary", "url", "published_at", "symbols", "topics", "seed_symbol"],
                highlight={"fields": {"summary": {"fragment_size": 160, "number_of_fragments": 1}}} if q else None,
            )
        except (ESConnectionError, ConnectionTimeout) as exc:
            raise HTTPException(503, "Dịch vụ tìm kiếm tin tức tạm thời chưa sẵn sàng.") from exc
        items = [
            {**h["_source"], "snippet": (h.get("highlight", {}).get("summary") or [None])[0]} for h in r["hits"]["hits"]
        ]
        return respond(items, {"total": r["hits"]["total"]["value"], "source": "DNSE Senses"})

    return cached(("news", symbols, topic, q, days, limit), 30, compute)


def _scope_symbols(scope: str) -> list[str] | None:
    if scope == "watchlist":
        return sorted({s for w in db("app")["watchlists"].find({}, {"symbols": 1}) for s in w.get("symbols") or []})
    if scope == "tracked":
        return sorted(db("realtime")["rt_symbols"].distinct("_id"))
    return None


def _ev_out(e: dict) -> dict:
    e = dict(e)
    e["id"] = e.pop("_id")
    return e


@router.get("/api/v1/corp-events", tags=["events"], operation_id="corpEvents")
def corp_events(start: str | None = None, end: str | None = None, symbols: str = "", types: str = "",
                scope: Literal["all", "watchlist", "tracked"] = "all", limit: int = Query(500, ge=1, le=2000)) -> dict:  # fmt: skip
    """EV-05: calendar by date range or symbol. Event date = ex-date (rights) or meeting date (AGM/EGM)."""
    today = now_vn().date()
    q: dict = {
        "event_date": {"$gte": start or today.isoformat(), "$lte": end or (today + timedelta(days=30)).isoformat()}
    }
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or _scope_symbols(scope)
    if syms is not None:
        q["symbol"] = {"$in": syms}
    if types:
        q["type"] = {"$in": [t.strip() for t in types.split(",")]}
    names = known_symbols()
    items = []
    for e in db("batch")["corp_events"].find(q, {"history": 0}).sort([("event_date", 1), ("symbol", 1)]).limit(limit):
        items.append(
            {**_ev_out(e), "name": names.get(e["symbol"]), "type_label": TYPE_LABEL.get(e.get("type"), e.get("type"))}
        )
    return respond(
        items,
        {
            "count": len(items),
            "start": q["event_date"]["$gte"],
            "end": q["event_date"]["$lte"],
            "scope": scope,
            "types": TYPE_LABEL,
            "source": "DNSE Senses",
        },
    )


@router.get("/api/v1/symbols/{symbol}/events", tags=["events"], operation_id="symbolEvents")
def symbol_events(symbol: str, limit: int = Query(30, ge=1, le=200)) -> dict:
    sym, today = symbol.upper(), now_vn().date().isoformat()
    coll = db("batch")["corp_events"]
    up = [_ev_out(e) for e in coll.find({"symbol": sym, "event_date": {"$gte": today}}).sort("event_date", 1)]
    past = [
        _ev_out(e)
        for e in coll.find(
            {"symbol": sym, "$or": [{"event_date": {"$lt": today}}, {"event_date": None}]}, {"history": 0}
        )
        .sort("event_date", -1)
        .limit(limit)
    ]
    return respond({"upcoming": up, "past": past})


@router.get("/api/v1/symbols/{symbol}/results", tags=["events"], operation_id="symbolResults")
def symbol_results(symbol: str, limit: int = Query(8, ge=1, le=40)) -> dict:
    """DB-44 / BR-01: results by period (bn VND, % YoY) + history of changed numbers (BR-02)."""
    items = [
        _ev_out(r)
        for r in db("batch")["business_results"]
        .find({"symbol": symbol.upper()}, {"article_ids": 0})
        .sort("period", -1)
        .limit(limit)
    ]
    return respond(items, {"unit": "tỷ đồng · % so với cùng kỳ", "source": "DNSE Senses"})
