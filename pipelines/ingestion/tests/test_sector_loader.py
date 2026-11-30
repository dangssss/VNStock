"""sector_loader: payload/count parsing, completeness rule, all-or-nothing publishing (fake browser)."""

from __future__ import annotations

import asyncio
import json

import pytest

from vnstock_common.contracts import load_registry, record_errors
from vnstock_ingestion.sector_loader.loader import SectorLoader, SectorLoaderConfig
from vnstock_ingestion.sector_loader.parse import check_complete, expected_counts, parse_sectors, sector_records

REG = load_registry()
SECTORS = [
    {"sectorId": "12", "slug": "ngan-hang", "name": "Ngân hàng"},
    {"sectorId": "14", "slug": "van-tai", "name": "Vận tải"},
]


def flight_html(sectors: list[dict]) -> str:
    """Page HTML with the sector list inside a Next.js flight chunk, escaped exactly like the live page."""
    inner = json.dumps(
        json.dumps({"x": 1, "sectors": sectors}, ensure_ascii=False, separators=(",", ":")), ensure_ascii=False
    )[1:-1]
    return f'<html><script>self.__next_f.push([1,"{inner}"])</script></html>'


# ── parse ────────────────────────────────────────────────────────────
def test_parse_sectors_from_flight_payload():
    assert parse_sectors(flight_html(SECTORS)) == SECTORS
    with pytest.raises(ValueError, match="page structure"):
        parse_sectors("<html></html>")


def test_expected_counts_first_card_wins():
    cards = [["Tất cả các ngành", 1513], ["Ngân hàng", 28], ["Ngân hàng", 99]]
    assert expected_counts(cards) == {"Tất cả các ngành": 1513, "Ngân hàng": 28}


def test_check_complete_flags_mismatch_missing_count_and_duplicates():
    assert check_complete({"Ngân hàng": ["ACB", "BID"]}, {"Ngân hàng": 2}) == []
    problems = check_complete({"Ngân hàng": ["ACB"], "Vận tải": ["ACB", "GMD"]}, {"Ngân hàng": 2})
    assert any("read 1 symbols, page says 2" in p for p in problems)
    assert any("Vận tải: no count" in p for p in problems)
    assert any("more than one sector" in p for p in problems)


def test_sector_records_match_contract():
    recs = sector_records(SECTORS[0], ["ACB", "BID"], "sectors-x")
    assert [r["symbol"] for r in recs] == ["ACB", "BID"] and recs[0]["sector_size"] == 2
    assert all(record_errors(REG.dataset("bronze.dnse_sectors"), r) == [] for r in recs)


# ── loader against a fake browser ────────────────────────────────────
class FakePage:
    def __init__(self, html="", cards=None, members=None):
        self.html, self.cards, self.members = html, cards, members

    async def wait_for_timeout(self, ms):
        pass

    async def content(self):
        return self.html

    async def evaluate(self, js, arg=None):
        return self.cards if arg is None else self.members

    async def close(self):
        pass


class FakeBrowser:
    def __init__(self, members: dict[str, list[str] | None], counts: dict[str, int]):
        self.members, self.counts = members, counts

    async def open(self, url, wait_for, retries=3):
        if "bieu-do-nhiet" in url:
            return FakePage(flight_html(SECTORS), cards=[[k, v] for k, v in self.counts.items()])
        slug = url.split("/danh-muc-nganh/")[1].split("?")[0]
        syms = self.members[slug]
        return FakePage(members=None if syms is None else {"symbols": syms, "steps": 3})


class FakeKafka:
    def __init__(self):
        self.messages = []

    def send(self, topic, key=None, value=None):
        self.messages.append((topic, key, value))

    def flush(self):
        pass


def run(members, counts, publish=True):
    kafka, alerts = FakeKafka(), []
    loader = SectorLoader(
        SectorLoaderConfig(), FakeBrowser(members, counts), kafka, alert=lambda t, **k: alerts.append(t)
    )
    return asyncio.run(loader.run(publish=publish)), kafka, alerts


COUNTS = {"Tất cả các ngành": 4, "Ngân hàng": 2, "Vận tải": 2}


def test_complete_snapshot_is_published():
    stats, kafka, alerts = run({"ngan-hang": ["ACB", "BID"], "van-tai": ["GMD", "VJC"]}, COUNTS)
    assert stats["problems"] == [] and stats["published"] == 4 and not alerts
    assert {v["symbol"] for t, _, v in kafka.messages if t == "dnse.sectors.v1"} == {"ACB", "BID", "GMD", "VJC"}
    assert len({v["run_id"] for _, _, v in kafka.messages}) == 1


def test_incomplete_snapshot_publishes_nothing():
    stats, kafka, alerts = run({"ngan-hang": ["ACB"], "van-tai": ["GMD", "VJC"]}, COUNTS)
    assert stats["published"] == 0 and kafka.messages == [] and alerts
    assert any("Ngân hàng: read 1" in p for p in stats["problems"])


def test_missing_table_counts_as_incomplete():
    stats, kafka, _ = run({"ngan-hang": None, "van-tai": ["GMD", "VJC"]}, COUNTS)
    assert stats["published"] == 0 and any("Ngân hàng: read 0" in p for p in stats["problems"])


def test_dry_run_checks_but_does_not_publish():
    stats, kafka, _ = run({"ngan-hang": ["ACB", "BID"], "van-tai": ["GMD", "VJC"]}, COUNTS, publish=False)
    assert stats["problems"] == [] and stats["published"] == 0 and kafka.messages == []
