"""news_crawler: parsing (ported from v1 tests/test_news.py) + crawl logic against a fake browser."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from vnstock_common import market_calendar as cal
from vnstock_common.contracts import load_registry, record_errors
from vnstock_ingestion.news_crawler.crawl import Crawler, CrawlerConfig
from vnstock_ingestion.news_crawler.parse import (
    ARTICLE_JS,
    article_id,
    canonical,
    news_record,
    parse_top_search,
    parse_vn_datetime,
    top_search_record,
)
from vnstock_ingestion.news_crawler.state import MemoryCrawlerState

REG = load_registry()
URL = "https://www.dnse.com.vn/senses/tin-tuc/vn-index-lui-ve-1687-diem-35305295?from=HVN"


def vn_time(dt: datetime) -> str:
    return (dt + timedelta(hours=7)).strftime("%H:%M %d/%m/%Y")


# ── parse ────────────────────────────────────────────────────────────
def test_article_id_and_canonical():
    assert article_id(URL) == "35305295" and canonical(URL).endswith("-35305295")
    assert article_id("https://www.dnse.com.vn/senses/co-phieu-FPT") is None


def test_parse_vn_datetime_to_utc():
    assert parse_vn_datetime("15:44 25/11/2026").isoformat() == "2026-11-25T08:44:00+00:00"
    assert parse_vn_datetime("không có ngày") is None


def test_news_record_matches_contract_and_keeps_no_body_text():
    extracted = {"time": "15:44 25/11/2026", "title": "T", "sapo": " S ", "symbols": ["FPT", "FPT", "HPG"]}
    rec, err = news_record(URL, "FPT", extracted | {"has_body": True})
    assert err is None and rec["article_id"] == "35305295" and rec["summary"] == "S"
    assert rec["symbols_source"] == ["FPT", "HPG"] and rec["seed_symbol"] == "FPT"
    assert "content" not in rec and record_errors(REG.dataset("bronze.news_raw"), rec) == []


def test_news_record_requires_title_time_body():
    _, err = news_record(URL, "FPT", {"time": None, "title": "T", "has_body": False})
    assert err == "missing time,body"
    assert news_record(URL, "FPT", None) == (None, "no <article>")


def test_summary_is_truncated():
    rec, _ = news_record(URL, "FPT", {"time": "15:44 25/11/2026", "title": "T", "sapo": "x" * 5000, "has_body": True})
    assert len(rec["summary"]) == 1000


def test_article_js_never_returns_body_text():
    assert "content" not in ARTICLE_JS and "has_body" in ARTICLE_JS  # ADR-0009


def test_top_search_keeps_only_stocks_in_order():
    cards = [["FPT", "HOSE"], ["41I1GC000", "HNX"], ["HPG", "HOSE"], ["FPT", "HOSE"], ["CVNM2501", "HOSE"]]
    assert parse_top_search(cards) == ["FPT", "HPG"]
    assert parse_top_search(None) == []
    assert record_errors(REG.dataset("bronze.senses_top_search"), top_search_record(["FPT", "HPG"])) == []


# ── crawl logic against a fake browser ───────────────────────────────
class FakePage:
    def __init__(self, hrefs=None, extracted=None, cards=None):
        self.hrefs, self.extracted, self.cards = hrefs or [], extracted, cards

        class Mouse:
            async def wheel(self, x, y):
                pass

        self.mouse = Mouse()

    async def eval_on_selector_all(self, selector, js):
        return self.hrefs

    async def evaluate(self, js):
        return self.cards if "Top tìm kiếm" in js else self.extracted

    async def wait_for_timeout(self, ms):
        pass

    async def wait_for_selector(self, selector, timeout=None):
        if self.extracted is not None and not self.extracted.get("symbols"):
            raise TimeoutError(selector)  # article without symbols: the wait times out

    async def close(self):
        pass


class FakeBrowser:
    def __init__(self, pages: dict[str, FakePage], broken: set[str] = frozenset()):
        self.pages, self.broken, self.opened = pages, broken, []

    async def open(self, url, wait_for, retries=3):
        self.opened.append(url)
        if url in self.broken:
            raise RuntimeError("timeout")
        return self.pages[url]


class FakeKafka:
    def __init__(self):
        self.messages, self.flushed = [], 0

    def send(self, topic, key=None, value=None):
        self.messages.append((topic, key, value))

    def flush(self):
        self.flushed += 1

    def on(self, topic):
        return [v for t, _, v in self.messages if t == topic]


BASE = "https://www.dnse.com.vn/senses"
NOW = datetime.now(UTC)


def article(aid: str) -> str:
    return f"{BASE}/tin-tuc/bai-{aid}"


def site(published=NOW, extra=None):
    ok = {"time": vn_time(published), "title": "FPT lãi lớn", "sapo": "Sapo", "symbols": ["FPT"], "has_body": True}
    pages = {
        f"{BASE}/co-phieu-FPT/tin-tuc": FakePage(hrefs=[article("1"), article("2") + "?ref=x", article("1")]),
        f"{BASE}/co-phieu-HPG/tin-tuc": FakePage(hrefs=[article("2"), article("3")]),
        article("1"): FakePage(extracted=ok),
        article("2"): FakePage(extracted=ok | {"symbols": ["FPT", "HPG"]}),
        article("3"): FakePage(extracted={"time": None, "title": "x", "has_body": False}),  # broken article
        BASE: FakePage(cards=[["FPT", "HOSE"], ["HPG", "HOSE"], ["VCB", "HOSE"], ["41I1GC000", "HNX"]]),
    }
    return pages | (extra or {})


def make(pages, broken=frozenset(), cfg=None):
    alerts = []
    state, kafka = MemoryCrawlerState(), FakeKafka()
    crawler = Crawler(
        cfg or CrawlerConfig(), FakeBrowser(pages, broken), kafka, state, alert=lambda t, **k: alerts.append(t)
    )
    return crawler, kafka, state, alerts


def test_crawl_news_sends_new_articles_once():
    crawler, kafka, state, _ = make(site())
    stats = asyncio.run(crawler.crawl_news(["FPT", "HPG"]))
    assert stats["new"] == 3 and stats["ok"] == 2 and stats["fail"] == 1
    assert [v["article_id"] for v in kafka.on("news.raw.v1")] == ["1", "2"]
    assert kafka.on("news.raw.v1")[1]["seed_symbol"] == "FPT"  # first list page that led to it
    assert state.seen() == {"1", "2"} and state.failures[0][1] == "missing time,body"
    again = asyncio.run(crawler.crawl_news(["FPT", "HPG"]))
    assert again["new"] == 1 and again["ok"] == 0  # only the broken article is retried


def test_old_articles_are_marked_seen_not_sent():
    crawler, kafka, state, _ = make(site(published=NOW - timedelta(days=45)))
    stats = asyncio.run(crawler.crawl_news(["FPT"]))
    assert (
        stats["too_old"] == 2 and kafka.on("news.raw.v1") == [] and state.articles == {"1": "too_old", "2": "too_old"}
    )


def test_list_page_failure_is_counted_and_alerted():
    crawler, _, _, alerts = make(site(), broken={f"{BASE}/co-phieu-HPG/tin-tuc"})
    stats = asyncio.run(crawler.crawl_news(["FPT", "HPG"]))
    assert stats["list_fail"] == 1
    assert crawler.record_run("senses.news", stats, new_content=True)  # 1/2 list pages > 20 %
    assert any("list pages did not open" in a for a in alerts)


def test_top_search_publishes_contract_record():
    crawler, kafka, _, _ = make(site())
    assert asyncio.run(crawler.crawl_top_search()) == ["FPT", "HPG", "VCB"]
    (rec,) = kafka.on("senses.top_search.v1")
    assert rec["symbols"] == ["FPT", "HPG", "VCB"] and rec["list"] == "top_search"


def test_top_search_structure_change_raises():
    crawler, kafka, _, _ = make(site(extra={BASE: FakePage(cards=[["FPT", "HOSE"]])}))
    with pytest.raises(RuntimeError, match="page structure"):
        asyncio.run(crawler.crawl_top_search())
    assert kafka.on("senses.top_search.v1") == []


def test_silent_crawler_alert_only_in_working_hours():
    crawler, _, state, alerts = make(site())
    monday_10 = datetime(2026, 11, 30, 10, 0, tzinfo=cal.VN)  # trading day, working hours
    state.status["senses.news"] = {"last_new_at": monday_10.astimezone(UTC) - timedelta(hours=7)}
    crawler.record_run("senses.news", {"ok": 0, "fail": 0}, new_content=False, now_vn=monday_10)
    assert any("no new article" in a for a in alerts)
    alerts.clear()
    sunday_10 = datetime(2026, 11, 29, 10, 0, tzinfo=cal.VN)
    state.status["senses.news"] = {"last_new_at": sunday_10.astimezone(UTC) - timedelta(hours=7)}
    crawler.record_run("senses.news", {"ok": 0, "fail": 0}, new_content=False, now_vn=sunday_10)
    assert alerts == []
