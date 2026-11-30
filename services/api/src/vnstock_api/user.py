# ruff: noqa: E501 — response dictionaries kept on one line each, as in v1
"""Watchlists (PRD-06), alert rules + fired alerts (PRD-03), portfolios (PF-05/06) — Mongo ``app``.

Thresholds in watchlists use the rule names/types of contracts/rules/alerts/default.yaml (the alert engine reads
them as-is); prices there and portfolio costs are in thousand VND/share like the v1 data kept in ``app``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from functools import cache
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from vnstock_api import portfolio as pf
from vnstock_api.deps import clean, db, now_vn, pick, require_key, respond
from vnstock_api.market import INDEXES, ROW_KEYS, known_symbols, merged_rows
from vnstock_common.contracts import load_registry

router = APIRouter(dependencies=[Depends(require_key)])
DEFAULT_USER = "team"  # Q17: shared demo account; user_id kept for NF-33


@cache
def contract_defaults() -> list[dict]:
    """Watchlist-scope rules of the default AlertRuleSet (what a new watchlist gets)."""
    spec = load_registry().get("AlertRuleSet", "default").spec
    return [{k: r.get(k) for k in ("name", "type", "threshold", "window", "cooldown_min", "severity", "channel", "description")}
            for r in spec["rules"] if r.get("scope") == "watchlist" and r.get("enabled", True)]  # fmt: skip


class AlertConfig(BaseModel):
    """Per-watchlist overrides; a key is a rule type (or name) of the contract; ``false`` turns the rule off."""

    enabled: bool | None = None
    pct_change: float | bool | None = Field(None, description="AL-02 ±% vs reference")
    ceiling_floor: bool | None = None
    volume_spike: float | bool | None = Field(None, description="AL-04 volume ≥ N × expected")
    fast_move: float | bool | None = Field(None, description="AL-05 ±% within the rule window")
    foreign_net: float | bool | None = Field(None, description="AL-06 foreign net ≥ (bn VND) per level")
    news_mention: bool | None = None
    corp_event: int | bool | None = Field(None, description="AL-10 days before the event")
    business_result: bool | None = None
    price_above: float | None = Field(None, gt=0, description="AL-01 price ≥ (thousand VND)")
    price_below: float | None = Field(None, gt=0, description="AL-01 price ≤ (thousand VND)")
    cooldown_min: int | None = Field(None, ge=1, le=1440)


class WatchlistIn(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=60)
    symbols: list[str] | None = None
    alert_defaults: AlertConfig | None = None
    overrides: dict[str, AlertConfig] | None = None


class SymbolsIn(BaseModel):
    symbols: list[str] = Field(..., min_length=1)


def check_symbols(syms: list[str]) -> list[str]:
    out = list(dict.fromkeys(s.strip().upper() for s in syms if s.strip()))
    bad = [s for s in out if s not in known_symbols()]
    if bad:
        raise HTTPException(422, f"mã không có trong danh mục: {', '.join(bad)}")
    return out


def _cfg(c: AlertConfig | None) -> dict:
    return {k: v for k, v in (c.model_dump() if c else {}).items() if v is not None}


def _out(d: dict) -> dict:
    d = dict(d)
    d["id"] = d.pop("_id")
    return d


def _wl_get(wid: str) -> dict:
    d = db("app")["watchlists"].find_one({"_id": wid})
    if not d:
        raise HTTPException(404, f"không có watchlist {wid}")
    return d


@router.get("/api/v1/watchlists", tags=["watchlists"], operation_id="listWatchlists")
def watchlists_list(user_id: str = DEFAULT_USER) -> dict:
    docs = db("app")["watchlists"].find({"user_id": user_id}).sort("created_at", 1)
    return respond([_out(d) for d in docs], {"defaults": contract_defaults()})


@router.post("/api/v1/watchlists", status_code=201, tags=["watchlists"], operation_id="createWatchlist")
def watchlists_create(body: WatchlistIn, user_id: str = DEFAULT_USER) -> dict:
    if not body.name:
        raise HTTPException(422, "cần tên watchlist")
    if db("app")["watchlists"].find_one({"user_id": user_id, "name": body.name}):
        raise HTTPException(409, f"đã có watchlist tên '{body.name}'")
    now = datetime.now(UTC)
    doc = {"_id": uuid4().hex[:12], "user_id": user_id, "name": body.name, "symbols": check_symbols(body.symbols or []),
           "alert_defaults": _cfg(body.alert_defaults), "overrides": {k.upper(): _cfg(v) for k, v in (body.overrides or {}).items()},
           "created_at": now, "updated_at": now}  # fmt: skip
    db("app")["watchlists"].insert_one(doc)
    return respond(_out(doc))


@router.get("/api/v1/watchlists/{wid}", tags=["watchlists"], operation_id="getWatchlist")
def watchlists_get(wid: str) -> dict:
    return respond(_out(_wl_get(wid)))


@router.patch("/api/v1/watchlists/{wid}", tags=["watchlists"], operation_id="updateWatchlist")
def watchlists_update(wid: str, body: WatchlistIn) -> dict:
    cur = _wl_get(wid)
    upd: dict = {"updated_at": datetime.now(UTC)}
    if body.name is not None:
        if db("app")["watchlists"].find_one({"user_id": cur.get("user_id"), "name": body.name, "_id": {"$ne": wid}}):
            raise HTTPException(409, f"đã có watchlist tên '{body.name}'")
        upd["name"] = body.name
    if body.symbols is not None:
        upd["symbols"] = check_symbols(body.symbols)
    if body.alert_defaults is not None:
        upd["alert_defaults"] = _cfg(body.alert_defaults)
    if body.overrides is not None:
        upd["overrides"] = {k.upper(): _cfg(v) for k, v in body.overrides.items() if _cfg(v)}
    db("app")["watchlists"].update_one({"_id": wid}, {"$set": upd})
    return respond(_out(_wl_get(wid)))


@router.delete("/api/v1/watchlists/{wid}", status_code=204, tags=["watchlists"], operation_id="deleteWatchlist")
def watchlists_delete(wid: str) -> None:
    if not db("app")["watchlists"].delete_one({"_id": wid}).deleted_count:
        raise HTTPException(404, f"không có watchlist {wid}")


@router.post("/api/v1/watchlists/{wid}/symbols", tags=["watchlists"], operation_id="addWatchlistSymbols")
def watchlists_add(wid: str, body: SymbolsIn) -> dict:
    _wl_get(wid)
    db("app")["watchlists"].update_one(
        {"_id": wid},
        {"$addToSet": {"symbols": {"$each": check_symbols(body.symbols)}}, "$set": {"updated_at": datetime.now(UTC)}},
    )
    return respond(_out(_wl_get(wid)))


@router.delete("/api/v1/watchlists/{wid}/symbols/{symbol}", tags=["watchlists"], operation_id="removeWatchlistSymbol")
def watchlists_remove(wid: str, symbol: str) -> dict:
    _wl_get(wid)
    sym = symbol.upper()
    db("app")["watchlists"].update_one(
        {"_id": wid},
        {"$pull": {"symbols": sym}, "$unset": {f"overrides.{sym}": ""}, "$set": {"updated_at": datetime.now(UTC)}},
    )
    return respond(_out(_wl_get(wid)))


@router.get("/api/v1/watchlists/{wid}/board", tags=["watchlists"], operation_id="watchlistBoard")
def watchlists_board(wid: str, min_value: float = Query(0, ge=0)) -> dict:
    """DB-30: price, ±%, volume, value + ceiling/floor/reference of the session (batch + speed, like rankings)."""
    wl = _wl_get(wid)
    rows, meta = merged_rows("24h", now_vn())
    by = {r["symbol"]: r for r in rows}
    rts = {d["_id"]: d for d in db("realtime")["rt_symbols"].find({"_id": {"$in": wl["symbols"]}})}
    out = []
    for s in wl["symbols"]:
        r = by.get(s) or {"symbol": s, "name": known_symbols().get(s)}
        rt = rts.get(s) or {}
        same_day = bool(rt.get("ts")) and rt["ts"].astimezone(now_vn().tzinfo).date().isoformat() == meta["session_day"]
        ceil, floor = (rt.get("ceiling_price_vnd"), rt.get("floor_price_vnd")) if same_day else (None, None)
        row = pick(r, ROW_KEYS)
        price = r.get("price_vnd")
        row.update(
            ceiling_price_vnd=ceil,
            floor_price_vnd=floor,
            at_ceiling=bool(price and ceil and price >= ceil),
            at_floor=bool(price and floor and price <= floor),
        )
        out.append(row)
    hidden = sum(1 for r in out if (r.get("value_vnd") or 0) < min_value)
    out = [r for r in out if (r.get("value_vnd") or 0) >= min_value]
    return respond(out, {**meta, "watchlist": wl["name"], "hidden_by_min_value": hidden, "min_value_vnd": min_value})


# ── alert rules + alerts ──────────────────────────────────────────────
class RuleIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    type: Literal[
        "price_above",
        "price_below",
        "pct_change",
        "ceiling_floor",
        "volume_spike",
        "fast_move",
        "foreign_net",
        "index_move",
        "breadth_down",
        "important_news",
    ]
    symbols: list[str] | None = Field(None, description="null = every symbol")
    threshold: float | None = None
    cooldown_min: int = Field(30, ge=1, le=1440)
    enabled: bool = True


def _rule_check(body: RuleIn) -> dict:
    if body.type not in ("ceiling_floor", "important_news") and not body.threshold:
        raise HTTPException(422, f"luật {body.type} cần threshold")
    if body.type in ("price_above", "price_below") and not body.symbols:
        raise HTTPException(422, "ngưỡng giá phải gắn với mã cụ thể")
    d = body.model_dump()
    if body.type in ("index_move", "breadth_down"):  # AL-07: the scope is an index, not a stock
        idx = [x.strip().upper() for x in body.symbols or ["VNINDEX"]]
        if bad := [x for x in idx if x not in INDEXES]:
            raise HTTPException(422, f"chỉ số không hỗ trợ: {', '.join(bad)} (có: {', '.join(INDEXES)})")
        d["symbols"] = idx
        return d
    d["symbols"] = check_symbols(body.symbols) if body.symbols else None
    return d


@router.get("/api/v1/alert-rules", tags=["alerts"], operation_id="listAlertRules")
def rules_list() -> dict:
    return respond(
        [_out(d) for d in db("app")["alert_rules"].find({}).sort("created_at", 1)], {"defaults": contract_defaults()}
    )


@router.post("/api/v1/alert-rules", status_code=201, tags=["alerts"], operation_id="createAlertRule")
def rules_create(body: RuleIn) -> dict:
    doc = {"_id": uuid4().hex[:12], **_rule_check(body), "created_at": datetime.now(UTC)}
    db("app")["alert_rules"].insert_one(doc)
    return respond(_out(doc))


@router.put("/api/v1/alert-rules/{rid}", tags=["alerts"], operation_id="updateAlertRule")
def rules_update(rid: str, body: RuleIn) -> dict:
    if (
        not db("app")["alert_rules"]
        .update_one({"_id": rid}, {"$set": {**_rule_check(body), "updated_at": datetime.now(UTC)}})
        .matched_count
    ):
        raise HTTPException(404, f"không có luật {rid}")
    return respond(_out(db("app")["alert_rules"].find_one({"_id": rid})))


@router.delete("/api/v1/alert-rules/{rid}", status_code=204, tags=["alerts"], operation_id="deleteAlertRule")
def rules_delete(rid: str) -> None:
    if not db("app")["alert_rules"].delete_one({"_id": rid}).deleted_count:
        raise HTTPException(404, f"không có luật {rid}")


@router.get("/api/v1/alerts", tags=["alerts"], operation_id="listAlerts")
def alerts_list(symbol: str = "", hours: int = Query(24, ge=1, le=720), limit: int = Query(50, ge=1, le=500)) -> dict:
    """AL-20: fired alerts (gold.alerts_fired + delivery status) and the Slack latency p95 (AL-35)."""
    q: dict = {"fired_at": {"$gte": datetime.now(UTC) - timedelta(hours=hours)}}
    if symbol:
        q["symbols"] = symbol.upper()
    coll = db("app")["alerts"]
    items = [_out(a) for a in coll.find(q, {"alert_id": 0}).sort("fired_at", -1).limit(limit)]
    lat = sorted(a["latency_s"] for a in coll.find({**q, "latency_s": {"$ne": None}}, {"latency_s": 1}))
    p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None
    return respond(items, {"count": len(items), "latency_p95_s": p95, "latency_n": len(lat)})


@router.get("/api/v1/alerts/unread", tags=["alerts"], operation_id="unreadAlerts")
def alerts_unread(user_id: str = DEFAULT_USER, limit: int = Query(10, ge=1, le=50)) -> dict:
    seen = (db("app")["alert_seen"].find_one({"_id": user_id}) or {}).get("last_seen")
    floor = datetime.now(UTC) - timedelta(hours=24)
    since = max(seen, floor) if seen else floor
    latest = [
        _out(a) for a in db("app")["alerts"].find({}, {"alert_id": 0, "fields": 0}).sort("fired_at", -1).limit(limit)
    ]
    for a in latest:
        fired = a.get("fired_at")
        a["unread"] = bool(fired and (fired if fired.tzinfo else fired.replace(tzinfo=UTC)) > since)
    return respond(
        {"unread": db("app")["alerts"].count_documents({"fired_at": {"$gt": since}}), "latest": latest},
        {"last_seen": seen},
    )


@router.post("/api/v1/alerts/seen", tags=["alerts"], operation_id="markAlertsSeen")
def alerts_seen(user_id: str = DEFAULT_USER) -> dict:
    now = datetime.now(UTC)
    db("app")["alert_seen"].update_one({"_id": user_id}, {"$set": {"last_seen": now}}, upsert=True)
    return respond({"last_seen": now})


# ── portfolios ────────────────────────────────────────────────────────
class PositionIn(BaseModel):
    symbol: str
    qty: int = Field(..., gt=0)
    avg_cost: float = Field(..., gt=0, description="thousand VND/share")
    note: str | None = Field(None, max_length=200)


class PortfolioIn(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=60)
    positions: list[PositionIn] | None = None


def _positions(items: list[PositionIn]) -> list[dict]:
    check_symbols([p.symbol for p in items])
    return pf.merge([{**p.model_dump(), "symbol": p.symbol.strip().upper()} for p in items])


def _pf_get(pid: str) -> dict:
    d = db("app")["portfolios"].find_one({"_id": pid})
    if not d:
        raise HTTPException(404, f"không có danh mục {pid}")
    return d


def quotes_for(symbols: list[str]) -> tuple[dict, dict]:
    """Current price + reference in thousand VND (portfolio unit) from the serving layer; symbols without a session
    today → last close, reference = the close before (serving_batch.bars_1d)."""
    rows, meta = merged_rows("24h", now_vn())
    by = {r["symbol"]: r for r in rows}
    out = {}
    for s in symbols:
        r = by.get(s)
        if r and r.get("price_vnd"):
            out[s] = {"price": r["price_vnd"] / 1000, "ref_price": (r.get("ref_price_vnd") or 0) / 1000 or None}
    for s in [s for s in symbols if s not in out]:
        bars = list(
            db("batch")["bars_1d"]
            .find({"symbol": s}, {"close_vnd": 1, "trade_date": 1})
            .sort("trade_date", -1)
            .limit(2)
        )
        if bars:
            out[s] = {
                "price": bars[0]["close_vnd"] / 1000,
                "ref_price": bars[1]["close_vnd"] / 1000 if len(bars) > 1 else None,
                "stale_since": bars[0]["trade_date"],
            }
    return out, meta


@router.get("/api/v1/portfolios", tags=["portfolios"], operation_id="listPortfolios")
def portfolios_list(user_id: str = DEFAULT_USER) -> dict:
    return respond([_out(d) for d in db("app")["portfolios"].find({"user_id": user_id}).sort("created_at", 1)])


@router.post("/api/v1/portfolios", status_code=201, tags=["portfolios"], operation_id="createPortfolio")
def portfolios_create(body: PortfolioIn, user_id: str = DEFAULT_USER) -> dict:
    if not body.name:
        raise HTTPException(422, "cần tên danh mục")
    if db("app")["portfolios"].find_one({"user_id": user_id, "name": body.name}):
        raise HTTPException(409, f"đã có danh mục tên '{body.name}'")
    now = datetime.now(UTC)
    doc = {
        "_id": uuid4().hex[:12],
        "user_id": user_id,
        "name": body.name,
        "positions": _positions(body.positions or []),
        "created_at": now,
        "updated_at": now,
    }
    db("app")["portfolios"].insert_one(doc)
    return respond(_out(doc))


@router.patch("/api/v1/portfolios/{pid}", tags=["portfolios"], operation_id="updatePortfolio")
def portfolios_update(pid: str, body: PortfolioIn) -> dict:
    cur = _pf_get(pid)
    upd: dict = {"updated_at": datetime.now(UTC)}
    if body.name is not None:
        if db("app")["portfolios"].find_one({"user_id": cur.get("user_id"), "name": body.name, "_id": {"$ne": pid}}):
            raise HTTPException(409, f"đã có danh mục tên '{body.name}'")
        upd["name"] = body.name
    if body.positions is not None:
        upd["positions"] = _positions(body.positions)
    db("app")["portfolios"].update_one({"_id": pid}, {"$set": upd})
    return respond(_out(_pf_get(pid)))


@router.delete("/api/v1/portfolios/{pid}", status_code=204, tags=["portfolios"], operation_id="deletePortfolio")
def portfolios_delete(pid: str) -> None:
    if not db("app")["portfolios"].delete_one({"_id": pid}).deleted_count:
        raise HTTPException(404, f"không có danh mục {pid}")


@router.get("/api/v1/portfolios/{pid}/valuation", tags=["portfolios"], operation_id="portfolioValuation")
def portfolios_valuation(pid: str) -> dict:
    d = _pf_get(pid)
    quotes, meta = quotes_for([p["symbol"] for p in d["positions"]])
    rows, totals = pf.valuation(d["positions"], quotes)
    names = known_symbols()
    for r in rows:
        r["name"] = names.get(r["symbol"])
        r["stale_since"] = (quotes.get(r["symbol"]) or {}).get("stale_since")
    return respond([{k: clean(v) for k, v in r.items()} for r in rows],
                   {**meta, "portfolio": d["name"], "totals": {k: clean(v) for k, v in totals.items()},
                    "note": "Giá & giá vốn: nghìn đ/cp · giá trị: đồng · chưa điều chỉnh giá vốn theo cổ tức cổ phiếu"})  # fmt: skip


@router.get(
    "/api/v1/portfolios/{pid}/export",
    response_class=PlainTextResponse,
    tags=["portfolios"],
    operation_id="exportPortfolio",
)
def portfolios_export(pid: str) -> PlainTextResponse:
    d = _pf_get(pid)
    return PlainTextResponse(
        pf.to_csv(d["positions"]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="portfolio-{pid}.csv"'},
    )


@router.post("/api/v1/portfolios/{pid}/import", tags=["portfolios"], operation_id="importPortfolio")
def portfolios_import(
    pid: str,
    csv_text: str = Body(..., media_type="text/csv"),
    mode: Literal["replace", "merge"] = "replace",
    dry_run: bool = False,
) -> dict:
    """PF-06: an error on any row → nothing is written (the errors are returned)."""
    d = _pf_get(pid)
    positions, errors = pf.parse_csv(csv_text, set(known_symbols()))
    if errors:
        raise HTTPException(422, {"errors": errors[:50], "valid_rows": len(positions)})
    if mode == "merge":
        positions = pf.merge(d["positions"] + positions)
    if not dry_run:
        db("app")["portfolios"].update_one(
            {"_id": pid}, {"$set": {"positions": positions, "updated_at": datetime.now(UTC)}}
        )
    return respond({"positions": positions, "count": len(positions), "mode": mode, "dry_run": dry_run})
