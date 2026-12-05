"""ds-api (FastAPI): API nội bộ ghép batch + speed cho Streamlit.

Header X-API-Key · /docs · /openapi.json · window = 1h | 24h | 7d (sai -> 422) · cache 5 s / 30 s / 300 s
· mọi phản hồi có meta {as_of, batch_as_of, speed_as_of}.
LA-01: mã có số liệu speed mới hơn batch_as_of thì dùng speed, còn lại dùng batch view.
"""

from __future__ import annotations

import datetime as dt
import time
from collections import defaultdict
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query

from . import config as config_mod
from . import db as dbm
from .tracked import tracked_symbols
from .views import trending_scores

Window = Literal["1h", "24h", "7d"]
Kind = Literal["gainers", "losers", "volume", "value", "trending", "ath"]
UTC = dt.UTC
EXPECTED_1H = 60 / 255  # tỷ lệ KL kỳ vọng của 60 phút trong 255 phút giao dịch


def _aware(x):
    return x.replace(tzinfo=UTC) if isinstance(x, dt.datetime) and x.tzinfo is None else x


def h1_map(db) -> dict:
    """1h = 60 phút giao dịch gần nhất (bỏ nghỉ trưa), tính từ nến 1 phút rt_bars_1m của speed layer."""
    last = db.rt_bars_1m.find_one({}, {"date": 1}, sort=[("t", -1)])
    if not last:
        return {}
    by = defaultdict(list)
    for b in db.rt_bars_1m.find(
        {"date": last["date"], "minute": {"$ne": None}},
        {"symbol": 1, "minute": 1, "o": 1, "c": 1, "v": 1, "vol_end": 1},
    ):
        by[b["symbol"]].append(b)
    out = {}
    for sym, bars in by.items():
        bars.sort(key=lambda b: b["minute"])
        cur = bars[-1]["minute"]
        inside = [b for b in bars if b["minute"] > cur - 60]
        before = [b for b in bars if b["minute"] <= cur - 60]
        base_p = before[-1]["c"] if before else inside[0]["o"]
        base_v = before[-1]["vol_end"] if before else inside[0]["vol_end"] - inside[0]["v"]
        out[sym] = {
            "pct": bars[-1]["c"] / base_p - 1 if base_p else None,
            "volume": bars[-1]["vol_end"] - base_v,
            "minutes": len(inside),
        }
    return out


def intraday(db, coll: str, field: str, key: str, values: tuple) -> list[dict]:
    """Chuỗi 1 phút của phiên gần nhất cho một mã (rt_bars_1m) hoặc một chỉ số (rt_index_1m)."""
    last = db[coll].find_one({field: key}, {"date": 1}, sort=[("t", -1)])
    if not last:
        return []
    return [
        {"t": d["t"], **{k: d.get(k) for k in values}}
        for d in db[coll].find({field: key, "date": last["date"]}).sort("t", 1)
    ]


class TTLCache:
    def __init__(self):
        self.data: dict = {}

    def get(self, key, ttl: float, fn):
        t = time.monotonic()
        hit = self.data.get(key)
        if hit and hit[0] > t:
            return hit[1]
        value = fn()
        if len(self.data) > 2000:
            self.data.clear()
        self.data[key] = (t + ttl, value)
        return value


def create_app(db=None, cfg=None) -> FastAPI:
    cfg = cfg or config_mod.load()
    app = FastAPI(
        title="VNStock ds-api",
        version="0.1.0",
        description="API nội bộ ghép batch view và realtime view (LA-01). Không phải khuyến nghị đầu tư.",
    )
    app.state.db, app.state.cache = db, TTLCache()
    cache = app.state.cache

    def get_db():
        if app.state.db is None:
            app.state.db = dbm.connect(cfg)
        return app.state.db

    def auth(x_api_key: str | None = Header(default=None)):
        if cfg.api_key and x_api_key != cfg.api_key:
            raise HTTPException(status_code=401, detail="Sai hoặc thiếu X-API-Key")

    secured = [Depends(auth)]

    def meta(db) -> dict:
        b = db.batch_meta.find_one({"_id": "batch"}) or {}
        times = [
            _aware((db[c].find_one({}, {"as_of": 1}, sort=[("as_of", -1)]) or {}).get("as_of"))
            for c in ("rt_symbols", "rt_index")
        ]
        speed = max([t for t in times if t], default=None)
        batch = _aware(b.get("batch_as_of"))
        return {
            "as_of": max([t for t in (batch, speed) if t], default=None),
            "batch_as_of": batch,
            "speed_as_of": speed,
            "batch_date": b.get("as_of"),
        }

    def merged_rows(db, m) -> list[dict]:
        rows = {d["_id"]: d for d in db.batch_snapshot.find({}, {"bars": 0})}
        for rt in db.rt_symbols.find({}, {"m1": 0}):
            as_of = _aware(rt.get("as_of"))
            if not as_of or (m["batch_as_of"] and as_of <= m["batch_as_of"]) or rt.get("price") is None:
                continue  # LA-01: speed cũ hơn batch thì bỏ
            base = rows.get(rt["_id"], {"symbol": rt["_id"]})
            ref = rt.get("ref") or base.get("close")
            price = rt["price"]
            rows[rt["_id"]] = {
                **base,
                "close": price,
                "ref": ref,
                "chg_1d": price / ref - 1 if ref else None,
                "volume_1d": rt.get("volume"),
                "value_1d": rt.get("value"),
                "vol_ratio": rt.get("volume") / base["avg_vol_20"] if base.get("avg_vol_20") else None,
                "pct_from_ath": price / base["ath"] - 1 if base.get("ath") else None,
                "new_ath": bool(base.get("ath") and price >= base["ath"]),
                "h1": rt.get("h1"),
                "source": "speed",
                "as_of": as_of,
            }
        for r in rows.values():
            r.setdefault("source", "batch")
        return list(rows.values())

    def window_values(r: dict, window: str, unit: float) -> dict:
        if window == "1h":
            h1 = r.get("h1") or {}
            vol = h1.get("volume")
            return {
                "chg": h1.get("pct"),
                "volume": vol,
                "value": (vol or 0) * (r.get("close") or 0) * unit,
                "vol_ratio": (vol / (r["avg_vol_20"] * EXPECTED_1H))
                if vol is not None and r.get("avg_vol_20")
                else None,
            }
        if window == "24h":
            return {
                "chg": r.get("chg_1d"),
                "volume": r.get("volume_1d"),
                "value": r.get("value_1d"),
                "vol_ratio": r.get("vol_ratio"),
            }
        return {
            "chg": r.get("chg_7d"),
            "volume": r.get("volume_7d"),
            "value": r.get("value_7d"),
            "vol_ratio": (r["volume_7d"] / (r["avg_vol_20"] * 5))
            if r.get("volume_7d") and r.get("avg_vol_20")
            else None,
        }

    def item(r: dict, w: dict, **extra) -> dict:
        return {
            "symbol": r.get("symbol"),
            "exchange": r.get("exchange"),
            "close": r.get("close"),
            "ref": r.get("ref"),
            "chg": w["chg"],
            "volume": w["volume"],
            "value": w["value"],
            "vol_ratio": w["vol_ratio"],
            "pct_from_ath": r.get("pct_from_ath"),
            "ath": r.get("ath"),
            "ath_star": r.get("ath_star"),
            "source": r.get("source"),
            **extra,
        }

    def rankings_data(db, kind, window, exchange, min_value, limit) -> dict:
        m = meta(db)
        rows = merged_rows(db, m)
        if exchange:
            rows = [r for r in rows if (r.get("exchange") or "").upper() == exchange.upper()]
        if window == "1h":
            h1 = h1_map(db)
            rows = [{**r, "h1": h1[r["symbol"]]} for r in rows if r.get("source") == "speed" and r.get("symbol") in h1]
        pairs = [(r, window_values(r, window, cfg.price_unit_vnd)) for r in rows]
        floor = cfg.min_value_vnd if min_value is None else min_value
        liquid = [(r, w) for r, w in pairs if (r.get("value_1d") or 0) >= floor]  # lọc thanh khoản: GT phiên >= 1 tỷ
        if kind in ("gainers", "losers"):
            pool = [(r, w) for r, w in liquid if w["chg"] is not None]
            ranked = sorted(pool, key=lambda p: p[1]["chg"], reverse=kind == "gainers")
            items = [item(r, w) for r, w in ranked]
        elif kind in ("volume", "value"):
            items = [item(r, w) for r, w in sorted(pairs, key=lambda p: -(p[1][kind] or 0))]
        elif kind == "ath":
            pool = [(r, w) for r, w in liquid if r.get("pct_from_ath") is not None]
            items = [item(r, w) for r, w in sorted(pool, key=lambda p: -p[0]["pct_from_ath"])]
        else:
            proxy = [{**r, "vol_ratio": w["vol_ratio"], "chg_1d": w["chg"], "_w": w} for r, w in liquid]
            items = [item(r, r["_w"], score=round(s, 4)) for s, r in trending_scores(proxy)]
        return {"kind": kind, "window": window, "items": items[:limit], "meta": m}

    @app.get("/health")
    def health():
        db = get_db()
        db.command("ping")
        return {
            "status": "ok",
            "meta": meta(db),
            "counts": {
                c: db[c].estimated_document_count()
                for c in ("bars_dnse", "instruments", "tick", "batch_snapshot", "rt_symbols", "dead_letter")
            },
        }

    @app.get("/rankings/{kind}", dependencies=secured)
    def rankings(
        kind: Kind,
        window: Window = "24h",
        exchange: str | None = None,
        min_value: float | None = None,
        limit: int = Query(20, ge=1, le=200),
    ):
        db = get_db()
        return cache.get(
            ("rank", kind, window, exchange, min_value, limit),
            5 if window == "1h" else 30,
            lambda: rankings_data(db, kind, window, exchange, min_value, limit),
        )

    @app.get("/market/insight", dependencies=secured)
    def market_insight():
        def build():
            db = get_db()
            m = meta(db)
            summary = db.daily_summary.find_one({}, sort=[("_id", -1)]) or {}
            daily = {i["index"]: i for i in summary.get("indexes", [])}
            indexes = []
            for name in cfg.indexes:
                rt = db.rt_index.find_one({"_id": name}) or {}
                newer = rt.get("as_of") and (not m["batch_as_of"] or _aware(rt["as_of"]) > m["batch_as_of"])
                if newer:
                    indexes.append(
                        {
                            "index": name,
                            "value": rt.get("value"),
                            "pct": rt.get("pct"),
                            "change": rt.get("change"),
                            "advances": rt.get("advances"),
                            "declines": rt.get("declines"),
                            "m1": intraday(db, "rt_index_1m", "index", name, ("v",)),
                            "source": "speed",
                        }
                    )
                elif name in daily:
                    d = daily[name]
                    indexes.append(
                        {
                            "index": name,
                            "value": d.get("close"),
                            "pct": d.get("chg"),
                            "date": d.get("date"),
                            "source": "batch",
                        }
                    )
            rows = merged_rows(db, m)
            breadth = {
                "advances": sum(
                    1
                    for r in rows
                    if (r.get("chg_1d") or 0) > 0
                    and r.get("date") == m["batch_date"]
                    or (r.get("source") == "speed" and (r.get("chg_1d") or 0) > 0)
                ),
                "declines": sum(
                    1
                    for r in rows
                    if (r.get("chg_1d") or 0) < 0 and (r.get("date") == m["batch_date"] or r.get("source") == "speed")
                ),
            }
            breadth["unchanged"] = (
                sum(1 for r in rows if (r.get("date") == m["batch_date"] or r.get("source") == "speed"))
                - breadth["advances"]
                - breadth["declines"]
            )
            return {
                "indexes": indexes,
                "breadth": breadth,
                "exchanges": summary.get("exchanges", {}),
                "volume": summary.get("volume"),
                "value": summary.get("value"),
                "date": summary.get("date"),
                "meta": m,
            }

        return cache.get(("insight",), 5, build)

    @app.get("/top-lists", dependencies=secured)
    def top_lists(window: Literal["24h", "7d"] = "24h"):
        db = get_db()
        return cache.get(
            ("lists", window),
            30,
            lambda: {"lists": {d["name"]: d["items"] for d in db.top_lists.find({"window": window})}, "meta": meta(db)},
        )

    @app.get("/highlights", dependencies=secured)
    def highlights(limit: int = Query(20, ge=1, le=100)):
        def build():
            db = get_db()
            m = meta(db)
            rows = [r for r in merged_rows(db, m) if (r.get("value_1d") or 0) >= cfg.min_value_vnd]
            w = lambda r: window_values(r, "24h", cfg.price_unit_vnd)  # noqa: E731
            spikes = sorted([r for r in rows if (r.get("vol_ratio") or 0) >= 2], key=lambda r: -r["vol_ratio"])
            movers = sorted([r for r in rows if abs(r.get("chg_1d") or 0) >= 0.03], key=lambda r: -abs(r["chg_1d"]))
            near = sorted(
                [r for r in rows if r.get("new_ath") or (r.get("pct_from_ath") or -1) >= -0.03],
                key=lambda r: -(r.get("pct_from_ath") or 0),
            )
            return {
                "volume_spikes": [item(r, w(r)) for r in spikes[:limit]],
                "big_moves": [item(r, w(r)) for r in movers[:limit]],
                "near_ath": [item(r, w(r)) for r in near[:limit]],
                "meta": m,
            }

        return cache.get(("highlights", limit), 30, build)

    @app.get("/categories/trending", dependencies=secured)
    def categories(window: Literal["24h", "7d"] = "24h"):
        def build():
            db = get_db()
            secs = [
                {
                    "sector": d["name"],
                    "pct": (d.get("perf") or {}).get(window, {}).get("pct"),
                    "value": (d.get("perf") or {}).get(window, {}).get("value"),
                    "members": d.get("members"),
                    "top": d.get("top", []),
                }
                for d in db.sectors.find({})
            ]
            secs.sort(key=lambda s: -(s["pct"] if s["pct"] is not None else -9))
            return {"window": window, "sectors": secs, "meta": meta(db)}

        return cache.get(("sectors", window), 300, build)

    @app.get("/symbols", dependencies=secured)
    def symbols(q: str = "", limit: int = Query(50, ge=1, le=2000)):
        db = get_db()
        found = sorted(
            d["_id"] for d in db.batch_snapshot.find({"_id": {"$regex": f"^{q.upper()}"}} if q else {}, {"_id": 1})
        )
        return {"symbols": found[:limit]}

    @app.get("/symbols/{symbol}", dependencies=secured)
    def symbol_detail(symbol: str):
        def build():
            db = get_db()
            sym = symbol.upper()
            m = meta(db)
            snap = db.batch_snapshot.find_one({"_id": sym})
            rt = db.rt_symbols.find_one({"_id": sym})
            if rt:
                rt["m1"] = intraday(db, "rt_bars_1m", "symbol", sym, ("o", "h", "l", "c", "v"))
            if not snap and not rt:
                raise HTTPException(status_code=404, detail=f"Không có dữ liệu cho mã {sym}")
            row = next((r for r in merged_rows(db, m) if r.get("symbol") == sym), snap or {})
            info = snap or {}
            return {
                "symbol": sym,
                "name": info.get("name"),
                "exchange": info.get("exchange"),
                "baskets": info.get("baskets", []),
                "quote": {
                    k: row.get(k)
                    for k in (
                        "close",
                        "ref",
                        "chg_1d",
                        "chg_7d",
                        "volume_1d",
                        "value_1d",
                        "vol_ratio",
                        "open",
                        "high",
                        "low",
                        "ceiling",
                        "floor",
                        "source",
                    )
                },
                "stats": db.batch_stats.find_one({"_id": sym}) or {},
                "refs": db.batch_refs.find_one({"_id": sym}) or {},
                "realtime": rt,
                "meta": m,
            }

        return cache.get(("symbol", symbol.upper()), 5, build)

    @app.get("/symbols/{symbol}/series", dependencies=secured)
    def symbol_series(symbol: str, days: int = Query(365, ge=5, le=400)):
        def build():
            db = get_db()
            sym = symbol.upper()
            series = db.batch_series.find_one({"_id": sym}) or {}  # 252 phiên gần nhất, do Spark batch xuất
            if not series.get("bars"):
                raise HTTPException(status_code=404, detail=f"Không có nến 1D cho mã {sym}")
            # Tính lùi từ phiên gần nhất có dữ liệu (không phải hôm nay): dữ liệu cũ hay nghỉ lễ dài vẫn có biểu đồ.
            since = (dt.date.fromisoformat(series["bars"][-1]["date"]) - dt.timedelta(days=days)).isoformat()
            bars = [b for b in series["bars"] if b["date"] >= since]
            return {
                "symbol": sym,
                "daily": bars,
                "intraday": intraday(db, "rt_bars_1m", "symbol", sym, ("o", "h", "l", "c", "v")),
                "meta": meta(db),
            }

        return cache.get(("series", symbol.upper(), days), 300, build)

    @app.get("/tracked", dependencies=secured)
    def tracked():
        return {"symbols": tracked_symbols(get_db(), cfg)}

    @app.get("/alerts", dependencies=secured)
    def alerts(limit: int = Query(50, ge=1, le=500), symbol: str | None = None, channel: str = "stock-alerts"):
        db = get_db()
        q = {"channel": channel, **({"symbol": symbol.upper()} if symbol else {})}
        return cache.get(
            ("alerts", limit, symbol, channel),
            5,
            lambda: {
                "alerts": [{k: v for k, v in a.items()} for a in db.alerts.find(q).sort("at", -1).limit(limit)],
                "meta": meta(db),
            },
        )

    @app.get("/predictions", dependencies=secured)
    def predictions(limit: int = Query(30, ge=1, le=2000)):
        def build():
            db = get_db()
            rows = list(db.rt_predictions.find({}, {"_id": 0}).sort("pred_vol", -1))
            sectors = defaultdict(list)
            for r in rows:
                if r.get("sector"):
                    sectors[r["sector"]].append(r.get("pred_vol") or 0)
            return {
                "top": rows[:limit],
                "sectors": sorted(
                    ({"sector": s, "pred_vol": sum(v) / len(v), "symbols": len(v)} for s, v in sectors.items()),
                    key=lambda x: -x["pred_vol"],
                ),
                "model_version": rows[0].get("model_version") if rows else None,
                "as_of": rows[0].get("as_of") if rows else None,
            }

        return cache.get(("predictions", limit), 60, build)

    @app.get("/news", dependencies=secured)
    def news():
        raise HTTPException(
            status_code=503, detail="Tin tức thuộc đợt 2 (crawler Senses + news-processor + Elasticsearch)."
        )

    return app


app = create_app()
