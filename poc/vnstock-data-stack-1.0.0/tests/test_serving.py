"""ds-api (FastAPI) và giao diện Streamlit."""

import datetime as dt

import pytest
from conftest import py_batch_views
from fastapi.testclient import TestClient
from vnstock.api import create_app

H = {"X-API-Key": "khoa-api"}


@pytest.fixture
def client(db, cfg, crawl):
    py_batch_views(crawl, cfg, db)
    return TestClient(create_app(db=db, cfg=cfg))


def test_xac_thuc_va_kiem_tra_tham_so(client):
    assert client.get("/rankings/gainers").status_code == 401
    assert client.get("/rankings/gainers", headers=H).status_code == 200
    assert client.get("/rankings/gainers?window=2h", headers=H).status_code == 422
    assert client.get("/rankings/abc", headers=H).status_code == 422
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/news", headers=H).status_code == 503


def test_xep_hang_va_ghep_speed_LA01(client, db):
    data = client.get("/rankings/gainers?window=24h", headers=H).json()
    chg = [i["chg"] for i in data["items"]]
    assert chg == sorted(chg, reverse=True) and data["meta"]["batch_date"] == "2025-11-27"
    assert client.get("/rankings/gainers?window=1h", headers=H).json()["items"] == []  # chưa có speed
    now = dt.datetime.now(dt.UTC)
    db.rt_symbols.insert_one(
        {"_id": "VNM", "symbol": "VNM", "price": 999.0, "ref": 500.0, "volume": 2e6, "value": 2e12, "as_of": now}
    )
    for minute, (c, vol_end) in enumerate([(990.0, 1e6), (999.0, 2e6)]):  # nến 1 phút của speed layer
        db.rt_bars_1m.insert_one(
            {
                "_id": f"VNM:{minute}",
                "symbol": "VNM",
                "t": now,
                "date": "2026-11-30",
                "minute": 100 + minute,
                "o": c,
                "c": c,
                "v": 1e6,
                "vol_end": vol_end,
            }
        )
    db.rt_symbols.insert_one(
        {
            "_id": "FPT",
            "symbol": "FPT",
            "price": 1.0,
            "ref": 100.0,
            "volume": 1,
            "value": 1,
            "as_of": now - dt.timedelta(days=3650),
        }
    )  # cũ hơn batch: bỏ qua
    client.app.state.cache.data.clear()
    top = client.get("/rankings/gainers?window=24h", headers=H).json()
    assert top["items"][0]["symbol"] == "VNM" and top["items"][0]["source"] == "speed"
    assert "FPT" not in [i["symbol"] for i in top["items"][:1]] and top["meta"]["speed_as_of"] is not None
    h1 = client.get("/rankings/volume?window=1h", headers=H).json()["items"]
    assert [i["symbol"] for i in h1] == ["VNM"] and h1[0]["volume"] == 2e6  # 1h từ nến 1 phút


def test_cac_endpoint_phuc_vu(client):
    d = client.get("/symbols/HPG", headers=H).json()
    assert d["exchange"] == "HOSE" and d["stats"]["avg_vol_20"] > 0 and d["quote"]["source"] == "batch"
    assert client.get("/symbols/XYZ", headers=H).status_code == 404
    year = client.get("/symbols/HPG/series?days=365", headers=H).json()["daily"]  # tính lùi từ phiên gần nhất
    assert year[-1]["date"] == "2025-11-27" and len(year) > 200
    assert client.get("/market/insight", headers=H).json()["indexes"][0]["index"] == "VNINDEX"
    assert client.get("/highlights", headers=H).json()["volume_spikes"][0]["symbol"] == "SPK"
    assert client.get("/categories/trending", headers=H).json()["sectors"]
    assert (
        client.get("/tracked", headers=H).json()["symbols"][:5]
        == sorted(client.get("/tracked", headers=H).json()["symbols"])[:5]
    )
    assert "VNM" in client.get("/tracked", headers=H).json()["symbols"]  # thuộc VN30
    db = client.app.state.db
    db.alerts.insert_one(
        {
            "_id": "2026-11-30:SPK:price_up:2",
            "symbol": "SPK",
            "type": "price_up",
            "level": 2,
            "title": "SPK tăng 6,80%",
            "price": 26.7,
            "pct": 0.068,
            "at": dt.datetime.now(dt.UTC),
            "channel": "stock-alerts",
        }
    )
    db.rt_predictions.insert_many(
        [
            {
                "_id": s,
                "symbol": s,
                "pred_vol": v,
                "sector": "Thép",
                "model_version": "vnstock-volatility/1",
                "as_of": "2025-11-27",
            }
            for s, v in (("HPG", 0.021), ("SPK", 0.034))
        ]
    )
    assert client.get("/alerts", headers=H).json()["alerts"][0]["symbol"] == "SPK"
    pred = client.get("/predictions", headers=H).json()
    assert pred["top"][0]["symbol"] == "SPK" and pred["sectors"][0]["symbols"] == 2


def test_giao_dien_streamlit(client, monkeypatch):
    import requests
    from streamlit.testing.v1 import AppTest

    def fake_get(url, params=None, headers=None, timeout=None):
        r = client.get(url.split("8000", 1)[1], params=params, headers=headers)

        class Resp:
            status_code = r.status_code

            def json(self):
                return r.json()

            def raise_for_status(self):
                if r.status_code >= 400:
                    raise requests.HTTPError(r.text)

        return Resp()

    monkeypatch.setattr(requests, "get", fake_get)
    at = AppTest.from_file("../vnstock/app.py", default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.metric) >= 1
    for page in ("Xu hướng", "Nổi bật", "Mã cổ phiếu", "Cảnh báo", "Dự báo", "Tin tức"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, at.exception)
