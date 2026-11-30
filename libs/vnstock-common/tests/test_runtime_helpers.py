from datetime import date, datetime

import pytest

from vnstock_common import market_calendar as cal
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.retry import until_ok
from vnstock_common.slack import build_payload


class FakeKafka:
    def __init__(self):
        self.messages = []

    def send(self, topic, key=None, value=None):
        self.messages.append((topic, key, value))


VALID_INDEX = {
    "event_id": "x",
    "index_name": "VNINDEX",
    "valueIndexes": 1250.0,
    "transactTime": "2026-11-25T02:40:00+00:00",
    "ingest_time": "2026-11-25T02:40:00.1+00:00",
    "trade_date": "2026-11-25",
}


def test_router_sends_valid_record_to_contract_topic():
    fake = FakeKafka()
    router = ContractRouter(fake, "test")
    assert router.send("bronze.dnse_index", "VNINDEX", VALID_INDEX)
    assert fake.messages == [("dnse.index.v1", "VNINDEX", VALID_INDEX)]
    assert router.take_counts() == {"sent": {"dnse.index.v1": 1}, "rejected": {}}
    assert router.take_counts() == {"sent": {}, "rejected": {}}


def test_router_dead_letters_invalid_record():
    fake = FakeKafka()
    router = ContractRouter(fake, "test")
    assert not router.send("bronze.dnse_index", "VNINDEX", {**VALID_INDEX, "valueIndexes": "high"})
    topic, key, value = fake.messages[0]
    assert topic == "ops.deadletter.v1" and key == "dnse.index.v1" and value["producer"] == "test"


def test_router_refuses_dataset_without_topic():
    with pytest.raises(ValueError, match="no registered Kafka topic"):
        ContractRouter(FakeKafka(), "test").send("gold.bars_1d", None, {})


def test_trading_time_uses_working_dates():
    dates = {date(2026, 11, 25), date(2026, 11, 26)}

    def at(s):
        return datetime.fromisoformat(s).replace(tzinfo=cal.VN)

    assert cal.is_trading_time(at("2026-11-25T10:00"), dates)
    assert not cal.is_trading_time(at("2026-11-25T12:00"), dates)  # lunch break
    assert not cal.is_trading_time(at("2026-11-25T15:30"), dates)
    assert cal.is_trading_day(date(2026, 11, 26), dates) and not cal.is_trading_day(date(2026, 11, 28), dates)


def test_trade_date_is_vietnam_date():
    assert cal.trade_date("2026-11-25T18:30:00+00:00") == "2026-11-26"


def test_working_dates_falls_back_when_fetch_fails():
    cal.set_fetcher(lambda: (_ for _ in ()).throw(RuntimeError("down")))
    try:
        assert cal.working_dates() == set()
        assert cal.is_trading_day(date(2026, 11, 30))  # Monday, weekday fallback
    finally:
        cal.set_fetcher(None)


def test_until_ok_retries_then_succeeds_and_respects_fatal():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "ok"

    assert until_ok(flaky, "store", sleep=waits.append) == "ok" and waits == [1.0, 2.0]
    with pytest.raises(ValueError):
        until_ok(lambda: (_ for _ in ()).throw(ValueError("bad row")), "store", fatal=(ValueError,), sleep=waits.append)


def test_slack_payload_has_disclaimer_and_button():
    p = build_payload("FPT +5%", fields={"Giá": "47,9"}, url="http://x")
    assert p["text"] == "FPT +5%"
    assert any(b["type"] == "actions" for b in p["blocks"])
    assert "Không phải khuyến nghị đầu tư" in p["blocks"][-1]["elements"][0]["text"]
