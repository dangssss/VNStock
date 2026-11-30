"""News enrichment: v1 tagging rules (title + summary only), processor, silver merge, universe from instruments."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pyarrow as pa
from deltalake import DeltaTable

from vnstock_batch import lake
from vnstock_batch.enrichment.processor import EnrichmentConfig, NewsProcessor, latest_raw, latest_universe
from vnstock_batch.enrichment.tagging import TAGGER_VERSION, classify, find_symbols, tag
from vnstock_common.contracts import load_registry
from vnstock_common.kafka_io import ContractRouter

REG = load_registry()
U = {"FPT", "HPG", "VNM", "VND", "HCM", "CEO", "SSI", "TPB", "VIC"}
RAW = {  # bronze.news_raw as the crawler sends it (real article 35305295, symbols from Senses)
    "article_id": "35305295",
    "url": "https://www.dnse.com.vn/senses/tin-tuc/vn-index-lui-ve-1687-diem-35305295",
    "title": "VN-Index lùi về 1.687 điểm, khối ngoại bán ròng SSI và HPG",
    "summary": "Thanh khoản giảm; cổ phiếu VND tăng trần trong khi CEO nhiều doanh nghiệp đăng ký mua.",
    "published_at": "2026-11-25T08:44:00+00:00",
    "symbols_source": ["FPT", "XYZ"],
    "seed_symbol": "FPT",
    "source": "senses.news",
    "crawled_at": "2026-11-25T09:00:00+00:00",
    "crawl_date": "2026-11-25",
}


# ── v1 rules (archive/v1-poc:tests/test_news.py) ─────────────────────
def test_symbols_plain_tickers_found():
    assert find_symbols("FPT và HPG dẫn dắt, VNM tăng 2%, TPB giảm", U) == ["FPT", "HPG", "VNM", "TPB"]


def test_ambiguous_abbreviations_need_context():
    assert find_symbols("Giá vàng 85 triệu VND/lượng tại TP.HCM, CEO công ty cho biết", U) == []
    assert find_symbols("Cổ phiếu VND tăng trần, mã HCM cũng tăng", U) == ["VND", "HCM"]
    assert find_symbols("CTCP Chứng khoán VNDirect (HoSE: VND) và (HoSE: CEO)", U) == ["VND", "CEO"]


def test_non_listed_uppercase_ignored_and_no_partial_words():
    assert find_symbols("ABC XYZ FPTS FPT.", U) == ["FPT"]


def test_classify_topics():
    assert (
        classify("FPT báo lãi quý III tăng 20%", "Lợi nhuận sau thuế và doanh thu đều tăng")[0] == "ket_qua_kinh_doanh"
    )
    assert classify("VIC chốt quyền trả cổ tức bằng cổ phiếu", "")[0] == "co_tuc"
    assert "thi_truong" in classify("VN-Index giảm 10 điểm, khối ngoại bán ròng", "thanh khoản tăng")
    assert classify("Thông báo", "nội dung chung") == ["khac"]


def test_tag_merges_source_and_mentioned_and_matches_contract():
    t = tag(RAW, U)
    assert t["symbols"] == ["FPT", "SSI", "HPG", "VND"]
    assert t["symbols_source"] == ["FPT"]  # XYZ is not listed
    assert t["symbols_mentioned"] == ["SSI", "HPG", "VND"]  # CEO without context is not a ticker
    assert t["topics"][0] == "thi_truong" and t["tagger_version"] == TAGGER_VERSION
    assert ContractRouter(Producer(), "test").errors("silver.news_tagged", t) == []


def test_empty_universe_keeps_senses_symbols():
    t = tag(RAW, set())
    assert t["symbols"] == ["FPT", "XYZ"] and t["symbols_mentioned"] == []


# ── processor ─────────────────────────────────────────────────────────
class Producer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, dict]] = []

    def send(self, topic, key=None, value=None) -> None:
        self.sent.append((topic, key, value))

    def flush(self) -> None:
        pass


def processor(tmp_path: Path, universe=U, clock=lambda: 0.0):
    silver = REG.dataset("silver.news_tagged")
    uri = f"file://{tmp_path}/silver/news_tagged"
    producer = Producer()
    loads = []

    def load():
        loads.append(1)
        return set(universe)

    proc = NewsProcessor(
        ContractRouter(producer, "test", REG),
        load,
        lambda recs: lake.merge_records(silver, uri, recs),
        EnrichmentConfig(),
        clock=clock,
    )
    return proc, producer, uri, loads


def test_process_publishes_and_upserts_silver(tmp_path: Path):
    proc, producer, uri, _ = processor(tmp_path)
    other = {**RAW, "article_id": "1", "title": "HPG chia cổ tức", "summary": None, "symbols_source": []}
    tagged = proc.process([RAW, other, "garbage", {"article_id": "x"}])
    assert [t["article_id"] for t in tagged] == ["35305295", "1"]
    topics = [t for t, _, _ in producer.sent]
    assert topics == ["news.tagged.v1", "news.tagged.v1", "ops.deadletter.v1", "ops.deadletter.v1"]
    # re-tag the same article (rules changed / redelivery): still one silver row per article
    proc.process([{**RAW, "title": "FPT báo lãi quý III"}])
    rows = {r["article_id"]: r for r in DeltaTable(uri).to_pyarrow_dataset().to_table().to_pylist()}
    assert sorted(rows) == ["1", "35305295"]
    assert rows["35305295"]["title"] == "FPT báo lãi quý III" and rows["35305295"]["crawl_date"] == date(2026, 11, 25)
    assert rows["1"]["symbols"] == ["HPG"] and rows["1"]["topics"] == ["co_tuc"]


def test_universe_is_cached_and_survives_lake_errors(tmp_path: Path):
    now = [0.0]
    proc, _, _, loads = processor(tmp_path, clock=lambda: now[0])
    proc.refresh_universe()
    proc.refresh_universe()
    assert len(loads) == 1 and proc.universe == U
    now[0] = 3601

    def broken():
        raise OSError("hdfs down")

    proc.load_universe = broken
    proc.refresh_universe()
    assert proc.universe == U  # previous universe kept


def test_latest_universe_takes_latest_stock_snapshot():
    rows = [
        {"symbol": "FPT", "marketId": "STO", "securityGroupId": "ST", "snapshot_date": date(2026, 11, 29)},
        {"symbol": "OLD", "marketId": "STO", "securityGroupId": "ST", "snapshot_date": date(2026, 11, 28)},
        {"symbol": "HPG", "marketId": "STO", "securityGroupId": "ST", "snapshot_date": date(2026, 11, 29)},
        {"symbol": "E1VFVN30", "marketId": "STO", "securityGroupId": "EF", "snapshot_date": date(2026, 11, 29)},
        {"symbol": "VN30F1M", "marketId": "DVX", "securityGroupId": "FU", "snapshot_date": date(2026, 11, 29)},
    ]
    assert latest_universe(pa.Table.from_pylist(rows), EnrichmentConfig()) == {"FPT", "HPG"}
    assert latest_universe(pa.Table.from_pylist([]), EnrichmentConfig()) == set()


def test_latest_raw_keeps_last_crawl_per_article():
    a1 = {**RAW, "crawled_at": "2026-11-25T09:00:00+00:00", "title": "old"}
    a2 = {**RAW, "crawled_at": "2026-11-26T09:00:00+00:00", "title": "new"}
    b = {**RAW, "article_id": "1", "published_at": "2026-11-20T00:00:00+00:00"}
    assert [(r["article_id"], r["title"]) for r in latest_raw([a2, b, a1])] == [
        ("1", RAW["title"]),
        ("35305295", "new"),
    ]
