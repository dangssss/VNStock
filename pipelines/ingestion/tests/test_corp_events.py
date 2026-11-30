"""news_crawler corporate events + business results: parsers (v1 tests/test_corp_events.py, real pages) and the
crawl jobs against a fake browser. Silver-only logic (tranches, complete, adjustment factors) is tested with the
batch job that will own it."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from vnstock_common.contracts import load_registry, record_errors
from vnstock_ingestion.news_crawler.corp_parse import (
    DETAIL_JS,
    EVENTS_JS,
    RESULTS_LIST_JS,
    detail_observation,
    event_record,
    parse_detail,
    parse_list_item,
    parse_result_article,
    parse_result_title,
    parse_upcoming,
    result_record,
    vn_money,
)
from vnstock_ingestion.news_crawler.crawl import Crawler, CrawlerConfig
from vnstock_ingestion.news_crawler.state import MemoryCrawlerState

REG = load_registry()
BASE = "https://www.dnse.com.vn/senses"
HREF = f"{BASE}/tin-tuc/tra-co-tuc-ot-1-nam-2026-bang-tien-1000-ongcp-35303646?from=FPT"


def item(s: str, sym: str = "X", href: str | None = f"{BASE}/tin-tuc/abc-35286653?from=X"):
    return parse_list_item(sym, s.split(" | "), href)


# ── parse: events (real FPT/TCH/SHS samples) ─────────────────────────
def test_list_items_types_and_terms():
    b = item("21 | 09/2026 | Thưởng cổ phiếu | Thưởng cổ phiếu tỷ lệ 10:1 | Thực hiện: -")
    assert (b["type"], b["ex_date"], b["ratio_old"], b["ratio_new"], b["exec_date"]) == (
        "bonus_shares",
        "2026-09-21",
        10,
        1,
        None,
    )
    assert b["event_key"] == "X|bonus_shares|2026-09-21" and b["article_id"] == "35286653" and b["origin"] == "list"
    assert b["url"] == f"{BASE}/tin-tuc/abc-35286653"
    c = item(
        "28 | 05/2026 | Trả cổ tức bằng tiền mặt | Trả cổ tức năm 2025 bằng tiền 1000 đồng/CP | Thực hiện: 10/06/2026"
    )
    assert c["cash_per_share"] == 1000 and c["exec_date"] == "2026-06-10"
    r = item(
        "03 | 04/2026 | Phát hành thêm | Thực hiện quyền mua cổ phiếu phát hành thêm tỷ lệ 100:10 giá 12500 đồng/CP"
        " | Thực hiện: 13/04/2026"
    )
    assert (r["type"], r["ratio_old"], r["ratio_new"], r["issue_price"]) == ("rights_issue", 100, 10, 12500)
    a = item("09 | 03/2026 | Họp ĐHCĐ thường niên | Họp ĐHCĐ thường niên năm 2026 | Thực hiện: 16/04/2026")
    assert a["type"] == "agm" and a["meeting_date"] == "2026-04-16" and a["event_key"] == "X|agm|2026-03-09"
    w = item("30 | 08/2021 | Lấy ý kiến CĐ bằng văn bản | Lấy ý kiến cổ đông bằng văn bản năm 2021 | Thực hiện: -")
    assert w["type"] == "written_opinion"
    assert item("abc | x") is None


def test_money_thousands_separator():
    """v1 bug TCH/SHS 2021: 'giá 12,800 đồng/CP' read as 12.8 VND."""
    r = item(
        "10 | 09/2021 | Phát hành thêm | Thực hiện quyền mua cổ phiếu phát hành thêm, tỷ lệ 2:1, giá 12,800 đồng/CP"
    )
    assert r["issue_price"] == 12800 and vn_money("1.000") == 1000 and vn_money("2500") == 2500


def test_percent_terms():
    s = item("15 | 10/2015 | Trả cổ tức bằng cổ phiếu | Trả cổ tức năm 2014 bằng cổ phiếu tỷ lệ 12% | Thực hiện: -")
    assert (s["ratio_old"], s["ratio_new"]) == (100, 12)
    c = item("15 | 10/2015 | Trả cổ tức bằng tiền mặt | Trả cổ tức năm 2014 bằng tiền tỷ lệ 15% | Thực hiện: -")
    assert c["cash_per_share"] == 1500


UPCOMING = [
    "Sự kiện sắp diễn ra",
    "Trả cổ tức bằng tiền mặt",
    "GD không hưởng quyền:",
    "27/11/2026",
    "Đăng ký cuối cùng:",
    "30/11/2026",
    "Thực hiện:",
    "10/12/2026",
    "Giờ Việt Nam (UTC+7)",
]


def test_upcoming_block():
    u = parse_upcoming("FPT", UPCOMING)
    assert (u["ex_date"], u["record_date"], u["exec_date"]) == ("2026-11-27", "2026-11-30", "2026-12-10")
    assert u["event_key"] == "FPT|cash_dividend|2026-11-27" and u["origin"] == "upcoming"
    assert u.get("cash_per_share") is None and u.get("article_id") is None  # no amount, no link in this block
    assert parse_upcoming("FPT", None) is None


DETAIL = {  # /senses/tin-tuc/tra-co-tuc-ot-1-nam-2026-bang-tien-1000-ongcp-35303646 (read 30/11/2026)
    "time": "01:10 20/11/2026",
    "title": "Trả cổ tức đợt 1 năm 2026 bằng tiền 1000 đồng/CP",
    "text": "01:10 20/11/2026\nTrả cổ tức đợt 1 năm 2026 bằng tiền 1000 đồng/CP\n\nLoại sự kiện: Trả cổ tức bằng tiền "
    "mặt\n\nNgày Giao dịch không hưởng quyền: 27/11/2026\n\nNgày Đăng ký cuối cùng: 30/11/2026\n\n"
    "Ngày thực hiện: 10/12/2026",
}
FPT_ITEM = ["27", "11/2026", "Trả cổ tức bằng tiền mặt", "Trả cổ tức đợt 1 năm 2026 bằng tiền 1000 đồng/CP"]
FPT_ITEM += ["Thực hiện: 10/12/2026"]


def test_detail_page():
    assert parse_detail(DETAIL["text"]) == {
        "ex_date": "2026-11-27",
        "record_date": "2026-11-30",
        "exec_date": "2026-12-10",
        "type": "cash_dividend",
    }
    obs = detail_observation(parse_list_item("FPT", FPT_ITEM, HREF), DETAIL)
    assert obs["origin"] == "detail" and obs["record_date"] == "2026-11-30" and obs["cash_per_share"] == 1000
    assert obs["published_at"] == "2026-11-19T18:10:00+00:00" and obs["event_key"] == "FPT|cash_dividend|2026-11-27"
    assert detail_observation(obs, None) is None


@pytest.mark.parametrize("origin", ["list", "upcoming", "detail"])
def test_event_records_match_contract(origin):
    ev = parse_list_item("FPT", FPT_ITEM, HREF)
    ev = {"list": ev, "upcoming": parse_upcoming("FPT", UPCOMING), "detail": detail_observation(ev, DETAIL)}[origin]
    rec = event_record(ev, "events-x")
    assert record_errors(REG.dataset("bronze.corp_events"), rec) == []
    assert rec["type_label"] == "Trả cổ tức bằng tiền mặt" and rec["parser_version"] == "1"


def test_observation_id_ignores_run_and_time_but_not_content():
    ev = parse_list_item("FPT", FPT_ITEM, HREF)
    a = event_record(ev, "run-a", datetime(2026, 11, 30, tzinfo=UTC))
    b = event_record(ev, "run-b", datetime(2026, 12, 1, tzinfo=UTC))
    c = event_record(ev | {"exec_date": "2026-12-12"}, "run-a")  # payment date moved → new observation
    assert a["observation_id"] == b["observation_id"] != c["observation_id"]


# ── parse: business results (real FPT Q3/2026 article, SHB titles) ─────
RESULT_TITLE = (
    "BCTC Quý 3/2026 FPT - Lợi nhuận sau thuế công ty mẹ Q3/2026 tăng 11,84% so với cùng kỳ, đạt 2.723,12 tỷ đồng."
)
RESULT_TEXT = "\n".join(
    [
        "10:46 03/11/2026",
        RESULT_TITLE,
        "Trong quý 3, doanh thu thuần giảm 20,05% so với cùng kỳ, giá vốn giảm 11,19% so với cùng kỳ.",
        "Kết quả trong 9 tháng đầu năm, doanh thu thuần đạt 40.022,66 tỷ đồng, giảm 19,77% so với cùng kỳ, lũy kế "
        "lợi nhuận sau thuế công ty mẹ đạt 7.778,08 tỷ đồng, tăng 13,27% so với cùng kỳ.",
        *["Kết quả kinh doanh", "Quý", "5 kỳ", "Chu kỳ", "Q3/2025", "Q4/2025", "Q1/2026", "Q2/2026", "Q3/2026"],
        *["Doanh thu thuần", "8.19%", "14.87%", "-22.28%", "-17.06%", "-20.05%"],
        *["LNST công ty mẹ", "16.56%", "19.80%", "14.40%", "13.74%", "11.84%"],
        *["Tài sản ngắn hạn", "Quý", "5 kỳ", "Chu kỳ", "Q3/2025", "Q4/2025", "Q1/2026", "Q2/2026", "Q3/2026"],
        *["Tiền", "9,854", "10,522", "7,994", "8,843", "7,377"],
        *["Vốn chủ sở hữu", "Quý", "5 kỳ", "Chu kỳ", "Q3/2025", "Q4/2025", "Q1/2026", "Q2/2026", "Q3/2026"],
        *["Vốn góp", "17,035", "17,035", "17,035", "17,035", "18,857"],
        "*Thông tin trong mục Cập nhật báo cáo tài chính được xây dựng trên cơ sở báo cáo tài chính công bố lần đầu.",
    ]
)
RESULT_HREF = f"{BASE}/tin-tuc/bctc-quy-32026-fpt-35289872?from=FPT"


def test_result_article():
    r = parse_result_article(RESULT_TITLE, RESULT_TEXT)
    assert r["period"] == "2026Q3" and r["npat_parent_bn"] == 2723.12 and r["npat_yoy_pct"] == 11.84
    assert r["revenue_yoy_pct"] == -20.05 and r["ytd_revenue_bn"] == 40022.66 and r["ytd_npat_yoy_pct"] == 13.27
    assert r["growth"]["2025Q3"]["Doanh thu thuần"] == 8.19 and r["growth"]["2026Q1"]["Doanh thu thuần"] == -22.28
    assert r["balance"]["current_assets"]["Tiền"] == 7377 and r["balance"]["equity"]["Vốn góp"] == 18857


@pytest.mark.parametrize(
    "title,period,yoy,val",
    [
        (
            "BCTC 1/2026 FPT - Bứt tốc đầu năm, lợi nhuận đạt 2.487,37 tỷ đồng tăng 14,4% so với cùng kỳ.",
            "2026Q1",
            14.4,
            2487.37,
        ),
        (
            "BCTC Quý 4/2025 FPT - Lợi nhuận Q4/2025 tăng 19,48% so với cùng kỳ, lãi 2.502,7 tỷ đồng.",
            "2025Q4",
            19.48,
            2502.7,
        ),
    ],
)
def test_result_title_variants(title, period, yoy, val):
    r = parse_result_title(title)
    assert (r["period"], r["npat_yoy_pct"], r["npat_parent_bn"]) == (period, yoy, val)


def test_result_title_ytd_not_quarter():
    """v1 bug SHB 2025Q2: the 6-month YTD number was stored as the quarter's profit."""
    r = parse_result_title(
        "BCTC Quý 2/2025 SHB - Ngân hàng Ngân hàng TMCP Sài Gòn - Hà Nội tăng trưởng 29,27% trong nửa đầu năm, "
        "đạt 7.102,86 tỷ đồng."
    )
    assert r == {"period": "2025Q2", "ytd_npat_yoy_pct": 29.27, "ytd_npat_parent_bn": 7102.86}


def test_quarter_growth_from_table_when_title_is_ytd():
    text = "Kết quả kinh doanh\nQuý\n5 kỳ\nChu kỳ\nQ2/2025\nQ3/2025\nLNST công ty mẹ\n12.5%\n40.1%\n"
    r = parse_result_article("BCTC Quý 3/2025 SHB - tăng trưởng 34,77% trong 9 tháng đầu năm.", text)
    assert r["npat_yoy_pct"] == 40.1 and r["ytd_npat_yoy_pct"] == 34.77 and "npat_parent_bn" not in r


def test_result_record_matches_contract_and_keeps_no_text():
    detail = {"time": "10:46 03/11/2026", "title": RESULT_TITLE, "text": RESULT_TEXT}
    rec, err = result_record("FPT", RESULT_HREF, RESULT_TITLE, detail, "results-x")
    assert err is None and record_errors(REG.dataset("bronze.business_results"), rec) == []
    assert rec["article_id"] == "35289872" and rec["published_at"] == "2026-11-03T03:46:00+00:00"
    assert not any(isinstance(v, str) and "doanh thu thuần giảm" in v for v in rec.values())  # ADR-0009
    assert (
        result_record("FPT", RESULT_HREF, "BCTC FPT", {"text": "x", "title": "Tin FPT"}, "r")[1] == "no period in title"
    )
    assert result_record("FPT", RESULT_HREF, RESULT_TITLE, None, "r")[1] == "article not found"


# ── crawl jobs against a fake browser ────────────────────────────────
class FakePage:
    def __init__(self, data):
        self.data = data

    async def evaluate(self, js):
        return self.data[js]

    async def wait_for_selector(self, selector, timeout=None):
        pass

    async def close(self):
        pass


class FakeBrowser:
    def __init__(self, pages, broken=frozenset()):
        self.pages, self.broken, self.opened = pages, broken, []

    async def open(self, url, wait_for, retries=3):
        self.opened.append(url)
        if url in self.broken:
            raise RuntimeError("timeout")
        return self.pages[url]


class FakeKafka:
    def __init__(self):
        self.messages = []

    def send(self, topic, key=None, value=None):
        self.messages.append((topic, key, value))

    def flush(self):
        pass

    def on(self, topic):
        return [v for t, _, v in self.messages if t == topic]


def recent(days: int) -> tuple[str, str]:
    d = datetime.now(UTC) + timedelta(days=days)
    return f"{d.day:02d}", f"{d.month:02d}/{d.year}"


def event_site():
    dd, mm = recent(-3)  # recent → detail page is read
    old_href = f"{BASE}/tin-tuc/thuong-co-phieu-ty-le-101-35286653?from=FPT"
    items = [
        {"href": HREF, "lines": [dd, mm, *FPT_ITEM[2:]]},
        {"href": old_href, "lines": ["21", "09/2020", "Thưởng cổ phiếu", "Thưởng cổ phiếu tỷ lệ 10:1", "Thực hiện: -"]},
    ]
    detail = DETAIL | {"text": DETAIL["text"].replace("27/11/2026", f"{dd}/{mm}")}
    return {
        f"{BASE}/co-phieu-FPT/su-kien": FakePage({EVENTS_JS: {"items": items, "upcoming": UPCOMING}}),
        f"{BASE}/co-phieu-VNM/su-kien": FakePage({EVENTS_JS: {"items": [], "upcoming": None}}),  # no events
        HREF.split("?")[0]: FakePage({DETAIL_JS: detail}),
    }


def make(pages, broken=frozenset()):
    alerts, state, kafka = [], MemoryCrawlerState(), FakeKafka()
    crawler = Crawler(CrawlerConfig(), FakeBrowser(pages, broken), kafka, state, alert=lambda t, **k: alerts.append(t))
    return crawler, kafka, state, alerts


def test_crawl_events_sends_each_observation_once():
    crawler, kafka, state, _ = make(event_site())
    stats = asyncio.run(crawler.crawl_events(["FPT", "VNM"]))
    recs = kafka.on("corp.events.v1")
    assert sorted(r["origin"] for r in recs) == ["detail", "list", "list", "upcoming"]
    assert stats["sent"] == 4 and stats["ok"] == 1 and stats["list_fail"] == 0
    assert all(record_errors(REG.dataset("bronze.corp_events"), r) == [] for r in recs)
    assert crawler.browser.opened.count(HREF.split("?")[0]) == 1  # only the recent event's detail page
    stats = asyncio.run(crawler.crawl_events(["FPT", "VNM"]))  # same page again → nothing new, no detail re-read
    assert stats["sent"] == 0 and stats["unchanged"] == 3 and len(kafka.on("corp.events.v1")) == 4
    assert crawler.browser.opened.count(HREF.split("?")[0]) == 1


def test_crawl_events_counts_list_failures_and_unreadable_details():
    pages = event_site()
    crawler, kafka, state, _ = make(pages, broken={f"{BASE}/co-phieu-VNM/su-kien", HREF.split("?")[0]})
    stats = asyncio.run(crawler.crawl_events(["FPT", "VNM"]))
    assert stats["list_fail"] == 1 and stats["fail"] == 1 and stats["sent"] == 3
    assert state.failures and state.seen("event_details") == set()  # retried next run


def result_site(titles):
    items = [{"href": f"{BASE}/tin-tuc/bctc-{i}-3528987{i}?from=FPT", "title": t} for i, t in enumerate(titles)]
    pages = {f"{BASE}/co-phieu-FPT/ket-qua-kinh-doanh": FakePage({RESULTS_LIST_JS: items})}
    for i, t in enumerate(titles):
        text = RESULT_TEXT if "BCTC" in t and "/" in t else "Tin khác"
        pages[f"{BASE}/tin-tuc/bctc-{i}-3528987{i}"] = FakePage(
            {DETAIL_JS: {"time": "10:46 03/11/2026", "title": t, "text": text}}
        )
    return pages


def test_crawl_results_new_articles_once_oldest_first():
    crawler, kafka, state, _ = make(result_site([RESULT_TITLE, "BCTC Quý 2/2026 FPT - Lợi nhuận Q2/2026 tăng 13,74%"]))
    stats = asyncio.run(crawler.crawl_results(["FPT"]))
    recs = kafka.on("corp.results.v1")
    assert stats["sent"] == 2 and [r["period"] for r in recs] == ["2026Q2", "2026Q3"]  # oldest first
    assert all(record_errors(REG.dataset("bronze.business_results"), r) == [] for r in recs)
    assert asyncio.run(crawler.crawl_results(["FPT"]))["new_articles"] == 0


def test_result_without_period_is_a_failure_and_retried():
    crawler, kafka, state, _ = make(result_site(["BCTC FPT - cập nhật"]))
    stats = asyncio.run(crawler.crawl_results(["FPT"]))
    assert stats["fail"] == 1 and kafka.on("corp.results.v1") == [] and state.seen("results") == set()


def test_results_per_symbol_cap():
    titles = [
        f"BCTC Quý {q}/2025 FPT - Lợi nhuận Q{q}/2025 tăng 1% so với cùng kỳ, lãi 1.000 tỷ đồng." for q in (1, 2, 3, 4)
    ]
    crawler, kafka, _, _ = make(result_site(titles + ["BCTC Quý 1/2026 FPT - Lợi nhuận Q1/2026 tăng 1%"] * 3))
    crawler.cfg.results_per_symbol = 2
    assert asyncio.run(crawler.crawl_results(["FPT"]))["new_articles"] == 2


@pytest.mark.parametrize(
    "now,last,due",
    [
        ("2026-11-30 18:05", None, True),  # never ran
        ("2026-11-30 18:05", "2026-11-29 18:03", True),  # after 18:00, last run yesterday
        ("2026-11-30 18:30", "2026-11-30 18:03", False),  # already ran today
        ("2026-11-30 17:59", "2026-11-29 18:03", False),  # not yet 18:00
        ("2026-11-30 21:00", "2026-11-29 15:00", True),  # catch-up after > 26 h
    ],
)
def test_corp_schedule(now, last, due):
    from vnstock_common.market_calendar import VN

    parse = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=VN)  # noqa: E731
    assert CrawlerConfig().corp_due(parse(now), parse(last) if last else None) is due
