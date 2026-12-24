# ruff: noqa: E501 — row dictionaries kept on one line each
"""Market, symbols, health, predictions on the serving views.

Merge (LA-01): for each symbol the batch view (serving_batch.market_snapshot, Spark every few minutes, whole market)
is replaced by the speed view (serving_rt.rt_symbols, Spark Structured Streaming) when the latter is from the current
session and newer than the batch computation (or batch has no bar for the session yet).

- 24h: price / % vs reference / volume / value of the latest session; volume_ratio vs the 20-session average scaled
  to the elapsed session (gold.market_snapshot.volume_ratio, or recomputed for realtime rows).
- 7d: % vs the close 7 sessions back (pct_change_7d), volume summed from serving_batch.bars_1d.
- 1h: realtime symbols only; base = last tick before the 60 trading minutes window (serving_rt.tick).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from vnstock_api import calc
from vnstock_api.deps import VN, cached, clean, db, es, es_enabled, now_vn, pick, require_key, respond
from vnstock_common.market_calendar import is_trading_time, session_fraction

Window = Literal["1h", "24h", "7d"]
Exchange = Literal["ALL", "HOSE", "HNX", "UPCOM"]
CACHE_TTL = {"1h": 5, "24h": 30, "7d": 300}
INDEXES = ["VNINDEX", "VN30", "HNX", "HNX30", "UPCOM"]
ROW_KEYS = [
    "symbol",
    "name",
    "exchange",
    "sector",
    "price_vnd",
    "pct",
    "ref_price_vnd",
    "ref_source",
    "volume",
    "value_vnd",
    "volume_ratio",
    "source",
    "realtime",
]
NEWS_COVERAGE_DAYS = 30
router = APIRouter(dependencies=[Depends(require_key)])
public = APIRouter()


# ── data loading ──────────────────────────────────────────────────────
def load_state() -> dict:
    b, rt = db("batch"), db("realtime")
    latest = b["market_snapshot"].find_one({}, {"trade_date": 1}, sort=[("trade_date", -1)])
    day = latest["trade_date"] if latest else None
    snaps = {d["symbol"]: d for d in b["market_snapshot"].find({"trade_date": day})} if day else {}
    names = {d["_id"]: d for d in b["sectors"].find({}, {"name": 1, "exchange": 1, "sector": 1})}
    rts = {d["_id"]: d for d in rt["rt_symbols"].find({})}
    batch_as_of = max((d.get("computed_at") for d in snaps.values() if d.get("computed_at")), default=None)
    speed_as_of = max((d.get("as_of") for d in rts.values() if d.get("as_of")), default=None)
    return {
        "day": day,
        "snaps": snaps,
        "names": names,
        "rt": rts,
        "batch_as_of": batch_as_of,
        "speed_as_of": speed_as_of,
    }


def _vn_date(ts: datetime | None) -> str | None:
    return ts.astimezone(VN).date().isoformat() if ts else None


def week_volumes(since: str) -> dict[str, int]:
    pipe = [
        {"$match": {"trade_date": {"$gte": since}}},
        {"$group": {"_id": "$symbol", "v": {"$sum": "$volume_shares"}, "n": {"$sum": 1}}},
    ]
    return {d["_id"]: (d["v"], d["n"]) for d in db("batch")["bars_1d"].aggregate(pipe)}


def hour_window(start: datetime) -> dict[str, dict]:
    """Per symbol: base price (last tick before ``start``), last price and volume since ``start`` (serving_rt.tick)."""
    tick = db("realtime")["tick"]
    after = {d["_id"]: d for d in tick.aggregate([
        {"$match": {"ts": {"$gte": start.astimezone(UTC)}}}, {"$sort": {"ts": 1}},
        {"$group": {"_id": "$symbol", "first": {"$first": "$match_price_vnd"}, "last": {"$last": "$match_price_vnd"},
                    "v": {"$sum": "$match_volume_shares"}}}])}  # fmt: skip
    before = {d["_id"]: d["p"] for d in tick.aggregate([
        {"$match": {"ts": {"$gte": (start - timedelta(hours=1)).astimezone(UTC), "$lt": start.astimezone(UTC)}}},
        {"$sort": {"ts": 1}}, {"$group": {"_id": "$symbol", "p": {"$last": "$match_price_vnd"}}}])}  # fmt: skip
    return {s: {"base": before.get(s, a["first"]), "last": a["last"], "volume": a["v"]} for s, a in after.items()}


def news_counts(window: str, now: datetime) -> tuple[dict, set]:
    """Articles per symbol in the window + symbols the crawler covers (seed pages in 30 days); ES down → empty."""
    start = {"1h": calc.trading_minutes_back(now, 60), "24h": calc.session_start(calc.last_session_day(now)),
             "7d": now - timedelta(days=7)}[window]  # fmt: skip
    if not es_enabled():
        return {}, set()
    try:
        r = es().search(index="vnstock-news", size=0, query={"range": {"published_at": {"gte": start.isoformat()}}},
                        aggs={"s": {"terms": {"field": "symbols", "size": 3000}}})  # fmt: skip
        cov = es().search(index="vnstock-news", size=0, query={"range": {"published_at": {"gte": f"now-{NEWS_COVERAGE_DAYS}d"}}},
                          aggs={"s": {"terms": {"field": "seed_symbol", "size": 3000}}})  # fmt: skip
    except Exception:  # noqa: BLE001 — news is one input of trending; the ranking works without it
        return {}, set()
    counts = {b["key"]: b["doc_count"] for b in r["aggregations"]["s"]["buckets"]}
    return counts, {b["key"] for b in cov["aggregations"]["s"]["buckets"]}


def merged_rows(window: str, now: datetime) -> tuple[list[dict], dict]:
    st = cached(("state",), 5, load_state)
    session_day = calc.last_session_day(now).isoformat()
    frac = session_fraction(calc.last_session_day(now), now)
    rows = []
    hour = cached(("hour",), 5, lambda: hour_window(calc.trading_minutes_back(now, 60))) if window == "1h" else {}
    week = (
        cached(("week",), 300, lambda: week_volumes((now - timedelta(days=7)).date().isoformat()))
        if window == "7d"
        else {}
    )
    for sym in sorted(set(st["snaps"]) | set(st["rt"])):
        s, r, nm = st["snaps"].get(sym) or {}, st["rt"].get(sym), st["names"].get(sym) or {}
        rt_today = bool(r and _vn_date(r.get("ts")) == session_day)
        batch_today = s.get("trade_date") == session_day
        use_rt = rt_today and (not batch_today or not s.get("computed_at") or r["ts"] >= s["computed_at"])
        avg20 = s.get("avg_volume_20d")
        row = {"symbol": sym, "name": s.get("name") or nm.get("name"), "exchange": s.get("exchange") or (r or {}).get("exchange") or nm.get("exchange"),
               "sector": s.get("sector") or (r or {}).get("sector") or nm.get("sector"), "realtime": r is not None,
               "source": "speed" if use_rt else "batch", "ath_vnd": s.get("ath_vnd"), "ath_date": s.get("ath_date"), "is_ath": s.get("is_ath")}  # fmt: skip
        if window == "1h":
            h = hour.get(sym)
            if not h or not r:
                continue
            exp = avg20 / calc.SESSION_MINUTES * 60 if avg20 else None
            row.update(price_vnd=h["last"], ref_price_vnd=h["base"], ref_source="1h_base", pct=calc.pct(h["last"], h["base"]),
                       volume=h["volume"], value_vnd=(h["volume"] or 0) * (h["last"] or 0), source="speed",
                       volume_ratio=round(h["volume"] / exp, 2) if exp and h["volume"] else None)  # fmt: skip
        elif window == "24h":
            if use_rt:
                price, ref = r.get("match_price_vnd"), r.get("ref_price_vnd")
                vol, val = r.get("total_volume_shares"), r.get("total_value_vnd")
                row.update(price_vnd=price, ref_price_vnd=ref, ref_source="realtime", pct=r.get("pct_change") if r.get("pct_change") is not None else calc.pct(price, ref),
                           volume=vol, value_vnd=val, volume_ratio=round(vol / (avg20 * frac), 2) if avg20 and vol else None)  # fmt: skip
            elif batch_today or s:
                close, p = s.get("close_vnd"), s.get("pct_change")
                ref = round(close / (1 + p / 100)) if close and p is not None and p > -100 else None
                row.update(price_vnd=close, ref_price_vnd=ref, ref_source="batch", pct=p, volume=s.get("volume_shares"),
                           value_vnd=s.get("value_vnd"), volume_ratio=s.get("volume_ratio"))  # fmt: skip
            else:
                continue
        else:  # 7d
            close, p7 = s.get("close_vnd"), s.get("pct_change_7d")
            if close is None or p7 is None:
                continue
            base = close / (1 + p7 / 100) if p7 > -100 else None
            price = r.get("match_price_vnd") if use_rt and r.get("match_price_vnd") else close
            vol, n = week.get(sym, (s.get("volume_shares"), 1))
            row.update(price_vnd=price, ref_price_vnd=round(base) if base else None, ref_source="7d_base", pct=calc.pct(price, base),
                       volume=vol, value_vnd=(vol or 0) * (price or 0),
                       volume_ratio=round(vol / (avg20 * max(n - 1 + frac, frac)), 2) if avg20 and vol else None)  # fmt: skip
        rows.append(row)
    counts, covered = cached(("news", window), 60, lambda: news_counts(window, now))
    for row in rows:
        row["news_count"] = counts.get(row["symbol"], 0) if row["symbol"] in covered else None
    meta = {"window": window, "session_day": session_day, "batch_as_of": st["batch_as_of"], "speed_as_of": st["speed_as_of"], "universe": len(rows),
            "scope": "mã có realtime" if window == "1h" else "toàn thị trường (batch) + realtime"}  # fmt: skip
    return rows, meta


def _filter(rows: list[dict], exchange: str, min_value: float) -> list[dict]:
    return [
        r
        for r in rows
        if (exchange == "ALL" or r.get("exchange") == exchange) and (r.get("value_vnd") or 0) >= min_value
    ]


# ── endpoints ─────────────────────────────────────────────────────────
@public.get("/api/v1/health", tags=["system"], operation_id="health")
def health() -> dict:
    now = datetime.now(UTC)
    try:
        b, rt, app = db("batch"), db("realtime"), db("app")
        snap = b["market_snapshot"].find_one({}, {"computed_at": 1}, sort=[("computed_at", -1)]) or {}
        speed = rt["rt_symbols"].find_one({}, {"as_of": 1}, sort=[("as_of", -1)]) or {}
        alert = app["alerts"].find_one({}, {"fired_at": 1}, sort=[("fired_at", -1)]) or {}
        dq = b["dq_runs"].find_one({}, {"at": 1}, sort=[("at", -1)]) or {}
        layers = {
            "batch": snap.get("computed_at"),
            "speed": speed.get("as_of"),
            "alerts": alert.get("fired_at"),
            "quality": dq.get("at"),
        }
        status = "ok"
    except Exception:  # noqa: BLE001 — health must answer even when Mongo is down
        layers, status = {}, "down"
    if not es_enabled():  # search not deployed here (staging): no news layer, not a degradation
        layers["news"] = None
        return {"status": status, "layers": layers, "trading_time": is_trading_time(), "checked_at": now}
    try:
        r = es().search(
            index="vnstock-news",
            ignore_unavailable=True,
            size=1,
            sort=[{"published_at": "desc"}],
            source=["published_at"],
        )
        hits = r["hits"]["hits"]
        layers["news"] = hits[0]["_source"]["published_at"] if hits else None
    except Exception:  # noqa: BLE001
        layers["news"] = None
        status = "degraded" if status == "ok" else status
    return {"status": status, "layers": layers, "trading_time": is_trading_time(), "checked_at": now}


@router.get("/api/v1/rankings/{kind}", tags=["market"], operation_id="rankings")
def rankings(kind: Literal["gainers", "losers", "volume", "value", "trending", "ath"], window: Window = "24h", exchange: Exchange = "ALL",
             limit: int = Query(10, ge=1, le=100), min_value: float | None = Query(None, ge=0)) -> dict:  # fmt: skip
    def compute() -> dict:
        rows, meta = merged_rows(window, now_vn())
        mv = min_value if min_value is not None else (1e9 if kind in ("gainers", "losers") and window != "1h" else 0)
        rows = _filter(rows, exchange, mv)
        meta["min_value_vnd"] = mv
        keys = ROW_KEYS
        if kind == "gainers":
            out = sorted([r for r in rows if r.get("pct") is not None], key=lambda r: -r["pct"])
        elif kind == "losers":
            out = sorted([r for r in rows if r.get("pct") is not None], key=lambda r: r["pct"])
        elif kind == "volume":
            out = sorted(rows, key=lambda r: -(r.get("volume") or 0))
        elif kind == "value":
            out = sorted(rows, key=lambda r: -(r.get("value_vnd") or 0))
        elif kind == "trending":
            liquid = [r for r in rows if (r.get("value_vnd") or 0) >= 1e9 or window == "1h"]
            out = calc.trending(liquid, with_news=any(r.get("news_count") is not None for r in rows))
            meta["formula"] = "0,5·z(log KL/KL kỳ vọng) + 0,3·z(|%|) + 0,2·z(số tin); thiếu tin → 0,625/0,375"
            keys = [*ROW_KEYS, "score", "z_volume", "z_change", "z_news", "news_count", "components"]
        else:  # ath
            for r in rows:
                r["pct_from_ath"] = calc.pct(r.get("price_vnd"), r.get("ath_vnd"))
                r["new_ath_in_window"] = bool(
                    r.get("ath_vnd") and r.get("price_vnd") and r["price_vnd"] >= r["ath_vnd"]
                )
            out = sorted([r for r in rows if r.get("pct_from_ath") is not None], key=lambda r: -r["pct_from_ath"])
            meta["note"] = "ATH = giá cao nhất (high) trên giá đã điều chỉnh DNSE, lịch sử từ 2000"
            keys = [*ROW_KEYS, "ath_vnd", "ath_date", "pct_from_ath", "new_ath_in_window"]
        return respond([pick(r, keys) for r in out[:limit]], meta)

    return cached(("rank", kind, window, exchange, limit, min_value), CACHE_TTL[window], compute)


@router.get("/api/v1/categories/trending", tags=["market"], operation_id="categoriesTrending")
def categories(window: Window = "24h", exchange: Exchange = "ALL") -> dict:
    def compute() -> dict:
        rows, meta = merged_rows(window, now_vn())
        rows = _filter(rows, exchange, 0)
        scored = {
            r["symbol"]: r["score"]
            for r in calc.trending(rows, with_news=any(r.get("news_count") is not None for r in rows))
        }
        for r in rows:
            r["score"] = scored.get(r["symbol"])
        return respond(calc.categories(rows), meta)

    return cached(("cat", window, exchange), CACHE_TTL[window], compute)


@router.get("/api/v1/market/insight", tags=["market"], operation_id="marketInsight")
def market_insight(window: Window = "24h") -> dict:
    def compute() -> dict:
        now = now_vn()
        rows, meta = merged_rows(window, now)
        idx = {d["_id"]: d for d in db("realtime")["rt_index"].find({"_id": {"$in": INDEXES}})}
        out = []
        for name in INDEXES:
            d = idx.get(name)
            if not d:
                continue
            day = d.get("day")
            series = sorted(
                (datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=VN), v)
                for hhmm, v in (d.get("series_1m") or {}).items()
                if v is not None
            )
            value, pct_w = d.get("value"), d.get("pct")
            if window == "1h":
                start = calc.trading_minutes_back(now, 60)
                base = [v for t, v in series if t < start]
                series = [(t, v) for t, v in series if t >= start]
                pct_w = calc.pct(value, base[-1] if base else (series[0][1] if series else None))
            elif window == "24h":
                series = [(t, v) for t, v in series if t.minute % 5 == 0]
            else:
                series = []  # 7d: no intraday index history in v2 (DNSE index bars are not loaded)
            out.append({"index": name, "value": value, "change": d.get("change"), "pct_session": d.get("pct"), "pct_window": pct_w,
                        "breadth": d.get("breadth"), "series": [[t.isoformat(), v] for t, v in series], "ts": d.get("ts")})  # fmt: skip
        adv = sum(1 for r in rows if (r.get("pct") or 0) > 0)
        dec = sum(1 for r in rows if (r.get("pct") or 0) < 0)
        spikes = sum(1 for r in rows if (r.get("volume_ratio") or 0) >= 2)
        totals = {"volume_shares": sum(int(r.get("volume") or 0) for r in rows), "value_vnd": sum(int(r.get("value_vnd") or 0) for r in rows),
                  "advancers": adv, "decliners": dec, "unchanged": len(rows) - adv - dec, "symbols": len(rows),
                  "breadth_ratio": round(adv / (adv + dec), 4) if adv + dec else None, "volume_spike_count": spikes}  # fmt: skip
        meta["metrics"] = (
            "contracts/metrics/market.yaml: advancers, decliners, breadth_ratio, total_value, volume_spike_count"
        )
        return respond({"indexes": out, "totals": totals}, meta)

    return cached(("insight", window), CACHE_TTL[window], compute)


@router.get("/api/v1/highlights", tags=["market"], operation_id="highlights")
def highlights(window: Window = "24h", limit: int = Query(10, ge=1, le=50)) -> dict:
    def compute() -> dict:
        rows, meta = merged_rows(window, now_vn())
        liquid = [r for r in rows if (r.get("value_vnd") or 0) >= 1e9 or window == "1h"]
        spikes = sorted([r for r in liquid if (r.get("volume_ratio") or 0) >= 2], key=lambda r: -r["volume_ratio"])
        for r in rows:
            r["pct_from_ath"] = calc.pct(r.get("price_vnd"), r.get("ath_vnd"))
        near_ath = sorted(
            [r for r in liquid if r.get("pct_from_ath") is not None and r["pct_from_ath"] >= -3],
            key=lambda r: -r["pct_from_ath"],
        )
        movers = sorted(
            [r for r in liquid if abs(r.get("pct") or 0) >= (3 if window == "1h" else 5)], key=lambda r: -abs(r["pct"])
        )
        keys = [*ROW_KEYS, "pct_from_ath", "ath_vnd", "ath_date"]
        return respond({"volume_spikes": [pick(r, keys) for r in spikes[:limit]], "near_ath": [pick(r, keys) for r in near_ath[:limit]],
                        "big_moves": [pick(r, keys) for r in movers[:limit]]},
                       {**meta, "rules": {"volume_spike": "KL ≥ 2× KL kỳ vọng (TB 20 phiên theo thời lượng khung)", "near_ath": "giá trong 3% dưới ATH (hoặc vượt)",
                                          "big_move": "|%| ≥ 3% (1h) / 5% (24h, 7d)", "liquidity": "GT ≥ 1 tỷ (24h, 7d)"}})  # fmt: skip

    return cached(("hl", window, limit), CACHE_TTL[window], compute)


@router.get("/api/v1/top-lists", tags=["market"], operation_id="topLists")
def top_lists() -> dict:
    st = cached(("state",), 5, load_state)
    top = sorted(st["snaps"].values(), key=lambda d: -(d.get("volume_shares") or 0))[:20]
    items = [{"symbol": d["symbol"], "volume": d.get("volume_shares"), "close_vnd": d.get("close_vnd")} for d in top]
    return respond({"top_volume": {"trading_date": st["day"], "symbols": [i["symbol"] for i in items], "items": items}, "top_search": None},
                   {"batch_as_of": st["batch_as_of"], "note": "top_search: chưa có bản phục vụ (dữ liệu ở bronze.senses_top_search)"})  # fmt: skip


@router.get("/api/v1/tracked", tags=["market"], operation_id="tracked")
def tracked() -> dict:
    return respond(sorted(db("realtime")["rt_symbols"].distinct("_id")))


def known_symbols() -> dict[str, str | None]:
    def load() -> dict:
        names = {d["_id"]: d.get("name") for d in db("batch")["sectors"].find({}, {"name": 1})}
        latest = db("batch")["market_snapshot"].find_one({}, {"trade_date": 1}, sort=[("trade_date", -1)])
        if latest:
            for d in db("batch")["market_snapshot"].find(
                {"trade_date": latest["trade_date"]}, {"symbol": 1, "name": 1}
            ):
                names.setdefault(d["symbol"], d.get("name"))
        return names

    return cached(("universe",), 600, load)


@router.get("/api/v1/symbols", tags=["symbols"], operation_id="searchSymbols")
def symbol_search(q: str = "", limit: int = Query(20, ge=1, le=2000)) -> dict:
    uni = known_symbols()
    qq = calc.fold(q.strip())
    hits = [(s, n) for s, n in uni.items() if not qq or qq in s.lower() or qq in calc.fold(n)]
    hits.sort(key=lambda x: (not x[0].lower().startswith(qq), x[0]))
    return respond([{"symbol": s, "name": n} for s, n in hits[:limit]], {"total": len(hits)})


@router.get("/api/v1/symbols/{symbol}", tags=["symbols"], operation_id="symbolDetail")
def symbol_detail(symbol: str) -> dict:
    sym = symbol.upper()
    snap = db("batch")["market_snapshot"].find_one({"symbol": sym}, sort=[("trade_date", -1)]) or {}
    rt = db("realtime")["rt_symbols"].find_one({"_id": sym}) or {}
    sec = db("batch")["sectors"].find_one({"_id": sym}) or {}
    if not (snap or rt or sec):
        raise HTTPException(404, f"không có dữ liệu cho mã {sym}")
    price = rt.get("match_price_vnd") or snap.get("close_vnd")
    data = {"symbol": sym, "name": snap.get("name") or sec.get("name"), "exchange": snap.get("exchange") or sec.get("exchange"),
            "sector": snap.get("sector") or sec.get("sector"), "realtime": bool(rt), "price_vnd": price, "ref_price_vnd": rt.get("ref_price_vnd"),
            "ceiling_price_vnd": rt.get("ceiling_price_vnd"), "floor_price_vnd": rt.get("floor_price_vnd"),
            "pct": rt.get("pct_change") if rt else snap.get("pct_change"), "pct_7d": snap.get("pct_change_7d"),
            "volume": rt.get("total_volume_shares") or snap.get("volume_shares"), "value_vnd": rt.get("total_value_vnd") or snap.get("value_vnd"),
            "avg_volume_20d": snap.get("avg_volume_20d"), "volume_ratio": snap.get("volume_ratio"), "ath_vnd": snap.get("ath_vnd"),
            "ath_date": snap.get("ath_date"), "pct_from_ath": calc.pct(price, snap.get("ath_vnd")), "trade_date": snap.get("trade_date"),
            "ts": rt.get("ts")}  # fmt: skip
    return respond(
        {k: clean(v) for k, v in data.items()}, {"batch_as_of": snap.get("computed_at"), "speed_as_of": rt.get("as_of")}
    )


@router.get("/api/v1/symbols/{symbol}/series", tags=["symbols"], operation_id="symbolSeries")
def symbol_series(symbol: str, window: Window = "24h", resolution: Literal["auto", "1D"] = "auto") -> dict:
    sym = symbol.upper()
    now = now_vn()
    if resolution == "1D" or window == "7d":
        q: dict = {"symbol": sym}
        if resolution != "1D":
            q["trade_date"] = {"$gte": (now - timedelta(days=10)).date().isoformat()}
        docs = (
            db("batch")["bars_1d"]
            .find(
                q,
                {
                    "_id": 0,
                    "trade_date": 1,
                    "open_vnd": 1,
                    "high_vnd": 1,
                    "low_vnd": 1,
                    "close_vnd": 1,
                    "volume_shares": 1,
                },
            )
            .sort("trade_date", 1)
        )
        bars = [{"t": datetime.fromisoformat(d["trade_date"]).replace(tzinfo=VN), "o": d.get("open_vnd"), "h": d.get("high_vnd"),
                 "l": d.get("low_vnd"), "c": d.get("close_vnd"), "v": d.get("volume_shares")} for d in docs]  # fmt: skip
    else:
        day = calc.last_session_day(now)
        start = calc.trading_minutes_back(now, 60) if window == "1h" else calc.session_start(day)
        ticks = (
            db("realtime")["tick"]
            .find(
                {"symbol": sym, "ts": {"$gte": start.astimezone(UTC)}},
                {"_id": 0, "ts": 1, "match_price_vnd": 1, "match_volume_shares": 1},
            )
            .sort("ts", 1)
        )
        bars = minute_bars(ticks)
    return respond(
        bars,
        {
            "window": window,
            "symbol": sym,
            "points": len(bars),
            "resolution": "1D" if resolution == "1D" or window == "7d" else "1m",
        },
    )


def minute_bars(ticks: object) -> list[dict]:
    """Ticks (time-ordered) → 1-minute OHLCV bars."""
    out: list[dict] = []
    for t in ticks:
        ts, p = t["ts"], t.get("match_price_vnd")
        if p is None:
            continue
        minute = ts.replace(second=0, microsecond=0)
        if out and out[-1]["t"] == minute:
            b = out[-1]
            b["h"], b["l"], b["c"] = max(b["h"], p), min(b["l"], p), p
            b["v"] += t.get("match_volume_shares") or 0
        else:
            out.append({"t": minute, "o": p, "h": p, "l": p, "c": p, "v": t.get("match_volume_shares") or 0})
    return out


@router.get("/api/v1/predictions", tags=["ml"], operation_id="listPredictions")
def predictions(
    symbol: str | None = None,
    target: Literal["volatility", "direction"] | None = None,
    model_alias: Literal["champion", "challenger", "fallback"] | None = None,
) -> dict:
    # each day holds the published run (champion, or fallback when it failed) and the challenger's shadow run
    q: dict = {"model_alias": model_alias or {"$in": ["champion", "fallback"]}}
    if symbol:
        q["symbol"] = symbol.upper()
    if target:
        q["target"] = target
    coll = db("batch")["predictions"]
    latest = coll.find_one(q, {"prediction_date": 1}, sort=[("prediction_date", -1)])
    items = list(coll.find({**q, "prediction_date": latest["prediction_date"]}, {"_id": 0})) if latest else []
    return respond(
        items, {"count": len(items), "note": None if items else "chưa có dự báo (pipelines/ml chưa publish)"}
    )
