# ruff: noqa: E501 — canned API responses kept on one line each
"""Every page renders against canned Serving API responses (streamlit.testing AppTest, no network)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from streamlit.testing.v1 import AppTest

from vnstock_app import common

NOW = datetime.now(UTC).isoformat()
ROW = {"symbol": "FPT", "name": "CTCP FPT", "exchange": "HOSE", "sector": "Phần mềm", "price_vnd": 46300, "pct": 3.81, "ref_price_vnd": 44600,
       "volume": 17_323_800, "value_vnd": 802_092_000_000, "volume_ratio": 1.5, "source": "batch", "realtime": False, "score": 1.2,
       "news_count": 3, "pct_from_ath": -1.49, "ath_vnd": 47000, "ath_date": "2025-01-02", "new_ath_in_window": False}  # fmt: skip
META = {"as_of": NOW, "scope": "toàn thị trường", "window": "24h", "formula": "f", "session_day": "2026-11-30"}
EVENT = {"id": "VNM|cash_dividend|2026-11-30", "symbol": "VNM", "type": "cash_dividend", "type_label": "Cổ tức tiền mặt", "event_date": "2026-11-30",
         "ex_date": "2026-11-30", "cash_per_share": 2850.0, "adjusts_price": True, "title": "Cổ tức"}  # fmt: skip
RESPONSES = {
    "/health": {"status": "ok", "layers": {"batch": NOW, "speed": NOW}, "trading_time": False},
    "/market/insight": {"meta": META, "data": {"indexes": [{"index": "VNINDEX", "value": 1650.5, "pct_window": 0.4, "series": [[NOW, 1650.5]], "breadth": {}}],
                                                "totals": {"advancers": 2, "decliners": 1, "unchanged": 0, "volume_shares": 1, "value_vnd": 1e12, "volume_spike_count": 1}}},
    "/rankings/": {"meta": META, "data": [ROW]},
    "/categories/trending": {"meta": META, "data": [{"category": "Phần mềm", "pct": 3.8, "value_vnd": 8e11, "symbols": 1, "advancers": 1, "decliners": 0, "unchanged": 0, "score": 1.2}]},
    "/highlights": {"meta": {**META, "rules": {"volume_spike": "a", "big_move": "b", "near_ath": "c"}}, "data": {"volume_spikes": [ROW], "near_ath": [ROW], "big_moves": [ROW]}},
    "/symbols/FPT/series": {"meta": {}, "data": [{"t": NOW, "o": 46000, "h": 46500, "l": 45900, "c": 46300, "v": 1000}]},
    "/symbols/FPT/events": {"meta": {}, "data": {"upcoming": [EVENT], "past": []}},
    "/symbols/FPT/results": {"meta": {}, "data": [{"id": "FPT|2026Q3", "period": "2026Q3", "npat_parent_bn": 2723.12, "npat_yoy_pct": 11.84, "url": "https://x"}]},
    "/symbols/FPT": {"meta": {}, "data": {**ROW, "ceiling_price_vnd": 49500, "floor_price_vnd": 43000}},
    "/symbols": {"meta": {}, "data": [{"symbol": "FPT", "name": "CTCP FPT"}, {"symbol": "VNM", "name": "Vinamilk"}]},
    "/news": {"meta": {"total": 1, "source": "DNSE Senses"}, "data": [{"article_id": "1", "title": "FPT lãi lớn", "url": "https://x", "published_at": NOW, "symbols": ["FPT"], "topics": ["ket_qua_kinh_doanh"], "summary": "s"}]},
    "/tracked": {"meta": {}, "data": ["FPT"]},
    "/watchlists/w1/board": {"meta": {**META, "watchlist": "W"}, "data": [{**ROW, "ceiling_price_vnd": 49500, "floor_price_vnd": 43000, "at_ceiling": False, "at_floor": False}]},
    "/watchlists": {"meta": {"defaults": [{"name": "pct_change_5", "type": "pct_change", "threshold": 5}, {"name": "fast_move_2_in_5m", "type": "fast_move", "threshold": 2, "window": "PT5M"}]},
                    "data": [{"id": "w1", "name": "W", "symbols": ["FPT"], "alert_defaults": {"pct_change": 3}, "overrides": {}}]},
    "/alerts/unread": {"meta": {}, "data": {"unread": 1, "latest": [{"id": "a1", "title": "🔺 FPT", "code": "AL-02", "fired_at": NOW, "unread": True}]}},
    "/alerts": {"meta": {"count": 1, "latency_p95_s": 2.5, "latency_n": 1}, "data": [{"id": "a1", "title": "🔺 FPT", "code": "AL-02", "severity": "warning", "fired_at": NOW, "status": "sent", "rule_id": "contract:pct_change_5"}]},
    "/alert-rules": {"meta": {}, "data": [{"id": "r1", "name": "VNINDEX", "type": "index_move", "threshold": 1.5, "symbols": ["VNINDEX"], "cooldown_min": 30, "enabled": True}]},
    "/portfolios/p1/valuation": {"meta": {**META, "totals": {"value_vnd": 4.2e7, "cost_vnd": 4e7, "pnl_vnd": 2e6, "pnl_pct": 5.0, "day_pnl_vnd": 1e5, "day_pct": 0.2, "unpriced": []}},
                                 "data": [{"symbol": "FPT", "qty": 1000, "avg_cost": 40.0, "price": 42.0, "day_pct": 0.2, "value_vnd": 42_000_000, "pnl_vnd": 2_000_000, "pnl_pct": 5.0, "weight_pct": 100.0}]},
    "/portfolios": {"meta": {}, "data": [{"id": "p1", "name": "P", "positions": [{"symbol": "FPT", "qty": 1000, "avg_cost": 40.0, "note": None}]}]},
    "/corp-events": {"meta": {"count": 1, "start": "2026-11-01", "end": "2026-11-30"}, "data": [EVENT]},
}  # fmt: skip


def fake_fetch(path: str, params: tuple) -> dict:
    for prefix in sorted(RESPONSES, key=len, reverse=True):
        if path == prefix or (prefix.endswith("/") and path.startswith(prefix)):
            return RESPONSES[prefix]
    raise AssertionError(f"unexpected API call {path}")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(common, "fetch", fake_fetch)

    class NoRaw:
        status_code, content, text = 200, b"symbol,qty,avg_cost,note\n", ""

    monkeypatch.setattr(common, "raw", lambda *a, **kw: NoRaw())


@pytest.mark.parametrize(
    "page", ["market", "trends", "highlights", "symbol", "news", "watchlist", "alerts", "portfolio", "events"]
)
def test_page_renders(page):
    def script(page_name: str) -> None:
        import importlib

        from vnstock_app.views import Ctx

        importlib.import_module(f"vnstock_app.views.{page_name}").render(Ctx())

    at = AppTest.from_function(script, args=(page,), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    errors = [e.value for e in at.error]
    assert not errors, errors


def test_formatters():
    assert (
        common.fmt_price(46300) == "46,30"
        and common.fmt_pct(3.814) == "+3,81%"
        and common.fmt_vol(17_323_800) == "17,3 tr"
    )
    assert (
        common.fmt_bn(802_092_000_000) == "802,1 tỷ đ"
        and common.fmt_money(42_000_000) == "42,00 tr đ"
        and common.fmt_price(None) == "—"
    )
    assert common.event_terms({"cash_per_share": 2850.0}) == "2.850 đ/cp"


def test_news_with_empty_tracked_list(monkeypatch):
    news_requests = []

    def fetch(path, params):
        if path == "/tracked":
            return {"data": []}
        news_requests.append(path)
        return fake_fetch(path, params)

    monkeypatch.setattr(common, "_cached", fetch)
    at = AppTest.from_string("from vnstock_app.views import Ctx, news\nnews.render(Ctx())").run()
    news_requests.clear()
    at.radio[0].set_value("Tin danh mục").run()
    assert not at.exception and not at.error
    assert any("Chưa có mã nào" in info.value for info in at.info)
    assert not news_requests


def test_entry_script_with_navigation_and_login(monkeypatch):
    from pathlib import Path

    import vnstock_app

    path = str(Path(vnstock_app.__file__).parent / "streamlit_app.py")
    at = AppTest.from_file(path, default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("Thị trường" in h.value for h in at.header)  # default page
    monkeypatch.setenv("APP_PASSWORD", "pw")
    import importlib

    importlib.reload(importlib.import_module("vnstock_app.common"))
    gated = AppTest.from_file(path, default_timeout=30)
    gated.run()
    assert not gated.exception and gated.text_input[0].label == "Mật khẩu"
