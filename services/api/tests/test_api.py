# ruff: noqa: E501 — fixture rows kept on one line each
"""API v1.1 on mongomock + a fake Elasticsearch: merge rules, rankings, user data CRUD, portfolio, events."""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta

import mongomock
import pytest
from fastapi.testclient import TestClient

from vnstock_api import calc, deps
from vnstock_api.main import app

KEY = {"X-API-Key": "k"}
NOW = datetime.now(UTC)


class FakeES:
    def __init__(self) -> None:
        self.calls = []

    def search(self, **kw):
        self.calls.append(kw)
        if kw.get("aggs"):
            field = kw["aggs"]["s"]["terms"]["field"]
            buckets = [{"key": "FPT", "doc_count": 3}] if field == "symbols" else [{"key": "FPT", "doc_count": 9}]
            return {"aggregations": {"s": {"buckets": buckets}}}
        src = {"article_id": "1", "title": "Hòa Phát lãi lớn", "summary": "s", "url": "https://x", "published_at": NOW.isoformat(),
               "symbols": ["HPG"], "topics": ["ket_qua_kinh_doanh"]}  # fmt: skip
        return {"hits": {"total": {"value": 1}, "hits": [{"_source": src}]}}


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", "k")
    mc = mongomock.MongoClient(tz_aware=True)
    deps.set_handles(mc, FakeES())
    # data belongs to the latest session (before 9:00 or on a weekend that is an earlier day): tests must not depend
    # on the hour they run (CI at 00:04 VN found it)
    session = calc.last_session_day(deps.now_vn())
    today = session.isoformat()
    in_session = datetime.combine(session, time(10, 0), deps.VN).astimezone(UTC)
    b, rt, a = mc["serving_batch"], mc["serving_rt"], mc["app"]
    computed = in_session - timedelta(minutes=10)
    b["sectors"].insert_many([{"_id": "FPT", "name": "CTCP FPT", "exchange": "HOSE", "sector": "Phần mềm"},
                              {"_id": "HPG", "name": "CTCP Tập đoàn Hòa Phát", "exchange": "HOSE", "sector": "Thép"},
                              {"_id": "VNM", "name": "CTCP Sữa Việt Nam", "exchange": "HOSE", "sector": "Thực phẩm"}])  # fmt: skip
    for sym, close, pct, vol, ratio, ath in (("FPT", 46_300, 3.81, 17_323_800, 1.5, 47_000), ("HPG", 20_050, 0.75, 10_332_400, 0.55, 30_000),
                                             ("VNM", 60_000, -6.2, 2_000_000, 2.5, 80_000)):  # fmt: skip
        b["market_snapshot"].insert_one({"_id": f"{sym}|{today}", "symbol": sym, "trade_date": today, "close_vnd": close, "pct_change": pct,
                                         "pct_change_7d": 1.0, "volume_shares": vol, "value_vnd": close * vol, "avg_volume_20d": 1_000_000,
                                         "volume_ratio": ratio, "ath_vnd": ath, "ath_date": "2025-01-02", "is_ath": False,
                                         "computed_at": computed, "name": None, "exchange": "HOSE", "sector": None})  # fmt: skip
        b["bars_1d"].insert_one({"_id": f"{sym}|{today}", "symbol": sym, "trade_date": today, "open_vnd": close, "high_vnd": close,
                                 "low_vnd": close, "close_vnd": close, "volume_shares": vol})  # fmt: skip
    rt["rt_symbols"].insert_one({"_id": "HPG", "symbol": "HPG", "ts": in_session, "as_of": in_session, "match_price_vnd": 21_000,
                                 "ref_price_vnd": 19_900, "pct_change": 5.53, "total_volume_shares": 12_000_000,
                                 "total_value_vnd": 252_000_000_000, "ceiling_price_vnd": 21_290, "floor_price_vnd": 18_510})  # fmt: skip
    rt["tick"].insert_many([{"symbol": "HPG", "ts": NOW - timedelta(seconds=s), "match_price_vnd": 21_000 - s, "match_volume_shares": 100}
                            for s in (130, 70, 10)])  # fmt: skip
    rt["rt_index"].insert_one({"_id": "VNINDEX", "day": today, "value": 1650.5, "pct": 0.4, "change": 6.5,
                               "breadth": {"up": 200, "down": 100, "flat": 50}, "series_1m": {"09:00": 1640.0, "09:05": 1645.0}})  # fmt: skip
    b["corp_events"].insert_one({"_id": "VNM|cash_dividend|2099-01-02", "event_key": "VNM|cash_dividend|2099-01-02", "symbol": "VNM",
                                 "type": "cash_dividend", "event_date": deps.now_vn().date().isoformat(), "cash_per_share": 2850.0})  # fmt: skip
    b["business_results"].insert_one(
        {"_id": "FPT|2026Q3", "symbol": "FPT", "period": "2026Q3", "npat_parent_bn": 2723.12}
    )
    a["alerts"].insert_one({"_id": "a1", "alert_id": "a1", "rule_id": "contract:pct_change_5", "type": "pct_change", "severity": "warning",
                            "title": "🔺 HPG", "symbols": ["HPG"], "fired_at": NOW, "event_time": NOW, "latency_s": 2.5, "status": "sent"})  # fmt: skip
    yield TestClient(app)
    deps.set_handles()


def test_health_is_public_and_reports_layers(client):
    r = client.get("/api/v1/health").json()
    assert r["status"] == "ok" and r["layers"]["speed"] and r["layers"]["batch"] and r["layers"]["news"]


def test_news_before_first_index(client, monkeypatch):
    def search(**kwargs):
        assert kwargs["index"] == "vnstock-news" and kwargs["ignore_unavailable"]
        return {"hits": {"total": {"value": 0}, "hits": []}}

    monkeypatch.setattr(deps.es(), "search", search)
    for params in ({"days": 7, "limit": 10, "symbols": "FPT"}, {"q": "hoa phat"}):
        response = client.get("/api/v1/news", params=params, headers=KEY)
        assert response.status_code == 200
        assert response.json()["data"] == [] and response.json()["meta"]["total"] == 0
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok" and health["layers"]["news"] is None


def test_news_when_search_service_is_offline(client, monkeypatch):
    from elasticsearch import ConnectionError as ESConnectionError

    def search(**kwargs):
        raise ESConnectionError("unavailable")

    monkeypatch.setattr(deps.es(), "search", search)
    assert client.get("/api/v1/news", headers=KEY).status_code == 503
    assert client.get("/api/v1/health").json()["status"] == "degraded"


def test_search_not_deployed_is_not_degraded(client, monkeypatch):
    """staging: serving.elasticsearch.enabled = false → ES is never called, health stays ok, news answers 503 at once."""

    def search(**kwargs):
        raise AssertionError("ES must not be called when search is disabled")

    monkeypatch.setattr(deps.es(), "search", search)
    for mod in ("market", "content"):
        monkeypatch.setattr(f"vnstock_api.{mod}.es_enabled", lambda: False)
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok" and health["layers"]["news"] is None and health["layers"]["speed"]
    assert client.get("/api/v1/news", headers=KEY).status_code == 503
    assert client.get("/api/v1/rankings/trending", headers=KEY).status_code == 200


def test_staging_config_disables_search():
    from vnstock_common.settings import load_settings

    assert load_settings("staging")["serving"]["elasticsearch"]["enabled"] is False
    assert load_settings("dev")["serving"]["elasticsearch"]["enabled"] is True
    assert load_settings("prod")["serving"]["elasticsearch"]["enabled"] is True


def test_api_key_required(client):
    assert client.get("/api/v1/rankings/gainers").status_code == 401
    assert client.get("/api/v1/rankings/gainers", headers={"X-API-Key": "wrong"}).status_code == 401
    # non-ASCII key (vd dính comment tiếng Việt từ .env) → 401, không phải 500
    assert client.get("/api/v1/rankings/gainers", headers={"X-API-Key": "dev # khoá".encode()}).status_code == 401


def test_rankings_merge_speed_over_batch(client):
    r = client.get("/api/v1/rankings/gainers", headers=KEY).json()
    by = {x["symbol"]: x for x in r["data"]}
    assert r["data"][0]["symbol"] == "HPG" and by["HPG"]["source"] == "speed" and by["HPG"]["price_vnd"] == 21_000
    assert by["FPT"]["source"] == "batch" and by["FPT"]["ref_price_vnd"] == round(46_300 / 1.0381)
    assert by["HPG"]["name"] == "CTCP Tập đoàn Hòa Phát" and r["meta"]["as_of"] and r["meta"]["universe"] == 3
    losers = client.get("/api/v1/rankings/losers?limit=1", headers=KEY).json()["data"]
    assert losers[0]["symbol"] == "VNM"
    ath = client.get("/api/v1/rankings/ath", headers=KEY).json()["data"]
    assert ath[0]["symbol"] == "FPT" and ath[0]["pct_from_ath"] == round((46_300 / 47_000 - 1) * 100, 2)
    trend = client.get("/api/v1/rankings/trending", headers=KEY).json()
    assert {x["symbol"] for x in trend["data"]} == {"FPT", "HPG", "VNM"} and "formula" in trend["meta"]


def test_insight_categories_highlights(client):
    ins = client.get("/api/v1/market/insight", headers=KEY).json()["data"]
    assert (
        ins["totals"]["advancers"] == 2
        and ins["totals"]["decliners"] == 1
        and ins["totals"]["volume_spike_count"] == 2  # VNM (batch 2.5×) + HPG (realtime 12M vs 1M/day)
    )
    assert ins["indexes"][0]["index"] == "VNINDEX" and len(ins["indexes"][0]["series"]) == 2
    cats = client.get("/api/v1/categories/trending", headers=KEY).json()["data"]
    assert {c["category"] for c in cats} == {"Phần mềm", "Thép", "Thực phẩm"}
    hl = client.get("/api/v1/highlights", headers=KEY).json()["data"]
    assert [x["symbol"] for x in hl["volume_spikes"]][-1] == "VNM" and [x["symbol"] for x in hl["near_ath"]] == ["FPT"]
    assert {x["symbol"] for x in hl["big_moves"]} == {"HPG", "VNM"}


def test_one_hour_window_uses_ticks(client):
    rows = client.get("/api/v1/rankings/volume?window=1h", headers=KEY).json()["data"]
    assert rows == [] or rows[0]["symbol"] == "HPG"  # outside trading hours the 1h window ends at the last close


def test_symbols_search_detail_series(client):
    s = client.get("/api/v1/symbols?q=hoa phat", headers=KEY).json()["data"]
    assert s == [{"symbol": "HPG", "name": "CTCP Tập đoàn Hòa Phát"}]
    d = client.get("/api/v1/symbols/hpg", headers=KEY).json()["data"]
    assert d["price_vnd"] == 21_000 and d["ceiling_price_vnd"] == 21_290 and d["sector"] == "Thép"
    assert client.get("/api/v1/symbols/XYZ", headers=KEY).status_code == 404
    daily = client.get("/api/v1/symbols/FPT/series?resolution=1D", headers=KEY).json()
    assert daily["meta"]["resolution"] == "1D" and daily["data"][0]["c"] == 46_300


def test_news_events_results_tracked_predictions(client):
    n = client.get("/api/v1/news?q=hoa phat&symbols=HPG", headers=KEY).json()
    assert n["data"][0]["title"] == "Hòa Phát lãi lớn" and n["meta"]["total"] == 1
    ev = client.get("/api/v1/corp-events", headers=KEY).json()
    assert ev["data"][0]["symbol"] == "VNM" and ev["data"][0]["type_label"] == "Cổ tức tiền mặt"
    assert (
        client.get("/api/v1/symbols/VNM/events", headers=KEY).json()["data"]["upcoming"][0]["cash_per_share"] == 2850.0
    )
    assert client.get("/api/v1/symbols/FPT/results", headers=KEY).json()["data"][0]["period"] == "2026Q3"
    assert client.get("/api/v1/tracked", headers=KEY).json()["data"] == ["HPG"]
    assert client.get("/api/v1/predictions", headers=KEY).json()["data"] == []
    top = client.get("/api/v1/top-lists", headers=KEY).json()["data"]
    assert top["top_volume"]["symbols"][0] == "FPT"


def test_predictions_default_is_the_published_run(client):
    """No model_alias: champion (or fallback) of the latest published day, one row per symbol; shadow run only on request."""
    coll = deps.db("batch")["predictions"]

    def add(day: str, alias: str) -> None:
        coll.insert_many([{"_id": f"{s}|{day}|{alias}", "symbol": s, "prediction_date": day, "target": "volatility",
                           "score": 30.0, "horizon_days": 5, "model_version": alias, "model_alias": alias} for s in ("FPT", "HPG")])  # fmt: skip

    def got(query: str = "") -> set[tuple]:
        r = client.get(f"/api/v1/predictions{query}", headers=KEY).json()
        assert r["meta"]["count"] == len(r["data"])
        return {(d["symbol"], d["prediction_date"][-2:], d["model_alias"]) for d in r["data"]}

    for day in ("2026-12-21", "2026-12-22"):
        add(day, "champion")
        add(day, "challenger")
    assert got() == {("FPT", "22", "champion"), ("HPG", "22", "champion")}
    assert got("?symbol=fpt&target=volatility") == {("FPT", "22", "champion")}
    assert got("?symbol=FPT&model_alias=challenger") == {("FPT", "22", "challenger")}
    assert got("?model_alias=fallback") == set()
    add("2026-12-23", "fallback")  # champion failed that day
    add("2026-12-24", "challenger")  # nothing published that day: the shadow run must not take its place
    assert got() == {("FPT", "23", "fallback"), ("HPG", "23", "fallback")}
    assert got("?symbol=FPT&model_alias=champion") == {("FPT", "22", "champion")}
    assert client.get("/api/v1/predictions?model_alias=previous", headers=KEY).status_code == 422


def test_watchlist_crud_and_board(client):
    r = client.post("/api/v1/watchlists", headers=KEY, json={"name": "Của tôi", "symbols": ["fpt", "hpg"],
                                                              "alert_defaults": {"pct_change": 3, "news_mention": False}})  # fmt: skip
    assert r.status_code == 201
    wid = r.json()["data"]["id"]
    assert r.json()["data"]["alert_defaults"] == {"pct_change": 3.0, "news_mention": False}
    assert client.post("/api/v1/watchlists", headers=KEY, json={"name": "Của tôi"}).status_code == 409
    assert client.post("/api/v1/watchlists", headers=KEY, json={"name": "x", "symbols": ["NOPE"]}).status_code == 422
    assert client.post(f"/api/v1/watchlists/{wid}/symbols", headers=KEY, json={"symbols": ["VNM"]}).json()["data"][
        "symbols"
    ] == ["FPT", "HPG", "VNM"]
    assert client.delete(f"/api/v1/watchlists/{wid}/symbols/fpt", headers=KEY).json()["data"]["symbols"] == [
        "HPG",
        "VNM",
    ]
    board = client.get(f"/api/v1/watchlists/{wid}/board", headers=KEY).json()
    hpg = next(x for x in board["data"] if x["symbol"] == "HPG")
    assert hpg["ceiling_price_vnd"] == 21_290 and hpg["at_ceiling"] is False and board["meta"]["watchlist"] == "Của tôi"
    lst = client.get("/api/v1/watchlists", headers=KEY).json()
    assert len(lst["data"]) == 1 and any(d["name"] == "pct_change_5" for d in lst["meta"]["defaults"])
    assert client.patch(f"/api/v1/watchlists/{wid}", headers=KEY, json={"name": "Mới"}).json()["data"]["name"] == "Mới"
    assert client.delete(f"/api/v1/watchlists/{wid}", headers=KEY).status_code == 204
    assert client.get(f"/api/v1/watchlists/{wid}", headers=KEY).status_code == 404


def test_alert_rules_and_alerts(client):
    assert client.post("/api/v1/alert-rules", headers=KEY, json={"name": "x", "type": "pct_change"}).status_code == 422
    assert (
        client.post(
            "/api/v1/alert-rules", headers=KEY, json={"name": "x", "type": "price_above", "threshold": 50}
        ).status_code
        == 422
    )
    r = client.post(
        "/api/v1/alert-rules", headers=KEY, json={"name": "VNINDEX", "type": "index_move", "threshold": 1.5}
    )
    assert r.status_code == 201 and r.json()["data"]["symbols"] == ["VNINDEX"]
    rid = r.json()["data"]["id"]
    assert client.put(
        f"/api/v1/alert-rules/{rid}",
        headers=KEY,
        json={"name": "y", "type": "price_below", "symbols": ["fpt"], "threshold": 40},
    ).json()["data"]["symbols"] == ["FPT"]
    assert len(client.get("/api/v1/alert-rules", headers=KEY).json()["data"]) == 1
    al = client.get("/api/v1/alerts?symbol=hpg", headers=KEY).json()
    assert al["data"][0]["id"] == "a1" and al["meta"]["latency_p95_s"] == 2.5
    assert client.get("/api/v1/alerts/unread", headers=KEY).json()["data"]["unread"] == 1
    client.post("/api/v1/alerts/seen", headers=KEY)
    assert client.get("/api/v1/alerts/unread", headers=KEY).json()["data"]["unread"] == 0
    assert client.delete(f"/api/v1/alert-rules/{rid}", headers=KEY).status_code == 204


def test_portfolio_valuation_export_import(client):
    r = client.post("/api/v1/portfolios", headers=KEY, json={"name": "P", "positions": [{"symbol": "hpg", "qty": 1000, "avg_cost": 20.0},
                                                                                       {"symbol": "HPG", "qty": 1000, "avg_cost": 22.0}]})  # fmt: skip
    pid = r.json()["data"]["id"]
    assert r.json()["data"]["positions"] == [{"symbol": "HPG", "qty": 2000, "avg_cost": 21.0, "note": None}]
    v = client.get(f"/api/v1/portfolios/{pid}/valuation", headers=KEY).json()
    row = v["data"][0]
    assert (
        row["price"] == 21.0
        and row["value_vnd"] == 42_000_000
        and row["pnl_vnd"] == 0
        and row["name"] == "CTCP Tập đoàn Hòa Phát"
    )
    assert row["day_pnl_vnd"] == round(2000 * (21.0 - 19.9) * 1000)
    csv = client.get(f"/api/v1/portfolios/{pid}/export", headers=KEY).text
    assert csv.splitlines() == ["symbol,qty,avg_cost,note", "HPG,2000,21.0,"]
    bad = client.post(
        f"/api/v1/portfolios/{pid}/import",
        headers={**KEY, "content-type": "text/csv"},
        content="Mã,Số lượng,Giá vốn\nXYZ,10,5\n",
    )
    assert bad.status_code == 422
    ok = client.post(
        f"/api/v1/portfolios/{pid}/import?mode=merge",
        headers={**KEY, "content-type": "text/csv"},
        content="Mã,Số lượng,Giá vốn\nFPT,100,45.000\n",
    )
    assert ok.json()["data"]["count"] == 2
