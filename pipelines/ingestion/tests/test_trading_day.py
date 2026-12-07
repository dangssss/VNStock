from datetime import date

import pytest

from vnstock_common import market_calendar as cal
from vnstock_ingestion import trading_day


@pytest.fixture(autouse=True)
def calendar():
    cal.set_fetcher(lambda: ["2026-12-04", "2026-12-07", "2026-12-08"])  # 2026-12-05/06 weekend
    yield
    cal.set_fetcher(None)


def test_trading_day_exits_zero():
    assert trading_day.decide(date(2026, 12, 7), during_session=False) == 0


def test_non_trading_day_exits_skip_code():
    assert trading_day.decide(date(2026, 12, 5), during_session=False) == trading_day.SKIP == 99


def test_without_dnse_falls_back_to_weekdays(monkeypatch):
    cal.set_fetcher(None)
    monkeypatch.delenv("DNSE_API_KEY", raising=False)
    trading_day.register_dnse_fetcher()  # no credentials: no fetcher, no crash
    assert trading_day.decide(date(2026, 12, 9), during_session=False) == 0
    assert trading_day.decide(date(2026, 12, 12), during_session=False) == trading_day.SKIP


def test_session_check_uses_now(monkeypatch):
    monkeypatch.setattr(cal, "is_trading_time", lambda *_: False)
    assert trading_day.decide(None, during_session=True) == trading_day.SKIP
