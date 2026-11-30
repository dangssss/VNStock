"""DNSE price-board sectors → dnse.sectors.v1 (bronze.dnse_sectors), all-or-nothing.

1. heatmap page: sector list (Next.js payload) + "N mã" per sector card
2. each sector page: scroll the symbol table ("Mã CK" / "Mã chứng khoán") and collect symbols
3. publish only if EVERY sector count matches the page and no symbol is in two sectors; otherwise alert #stock-ops
   and publish nothing, so downstream keeps the previous complete snapshot.

v1 (archive/v1-poc:pipeline/tools/fetch_sectors_dnse.py) wrote data/sectors_dnse.csv by hand and located symbols by
pixel position; v2 reads the table structure and goes through Kafka like every other source.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vnstock_common import market_calendar as cal
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.slack import ops_alert
from vnstock_ingestion.sector_loader.parse import (
    COUNTS_JS,
    MEMBERS_JS,
    check_complete,
    expected_counts,
    parse_sectors,
    sector_records,
)

log = logging.getLogger(__name__)
DATASET = "bronze.dnse_sectors"
PRODUCER_NAME = "pipelines/ingestion/sector_loader"


@dataclass
class SectorLoaderConfig:
    base_url: str = "https://banggia.dnse.com.vn/v2/nganh"
    scroll_step: float = 0.4
    scroll_wait_ms: int = 400
    max_scroll_steps: int = 200
    render_wait_ms: int = 1500

    @classmethod
    def from_settings(cls, settings: dict) -> SectorLoaderConfig:
        return cls(**settings["sector_loader"])

    def sector_url(self, s: dict) -> str:
        return f"{self.base_url}/danh-muc-nganh/{s['slug']}?sectorId={s['sectorId']}&sectorSlug={s['slug']}"


class SectorLoader:
    def __init__(self, cfg: SectorLoaderConfig, browser: Any, producer: Any, alert: Callable = ops_alert) -> None:
        self.cfg, self.browser, self.producer, self.alert = cfg, browser, producer, alert
        self.router = ContractRouter(producer, PRODUCER_NAME)

    async def read_index(self) -> tuple[list[dict], dict[str, int]]:
        page = await self.browser.open(f"{self.cfg.base_url}/bieu-do-nhiet?type=volume", r"text=/\d+ mã \|/")
        await page.wait_for_timeout(self.cfg.render_wait_ms)
        sectors = parse_sectors(await page.content())
        expected = expected_counts(await page.evaluate(COUNTS_JS))
        await page.close()
        return sectors, expected

    async def read_members(self, sector: dict) -> list[str]:
        page = await self.browser.open(self.cfg.sector_url(sector), "table tbody tr td")
        await page.wait_for_timeout(self.cfg.render_wait_ms)
        args = {"step": self.cfg.scroll_step, "waitMs": self.cfg.scroll_wait_ms, "maxSteps": self.cfg.max_scroll_steps}
        result = await page.evaluate(MEMBERS_JS, args)
        await page.close()
        if result is None:
            raise RuntimeError(f"{sector['name']}: symbol table not found — has the page structure changed?")
        return result["symbols"]

    async def run(self, publish: bool = True) -> dict:
        t0 = time.monotonic()
        run_id = f"sectors-{cal.now_vn():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        sectors, expected = await self.read_index()
        found: dict[str, list[str]] = {}
        for s in sectors:
            try:
                found[s["name"]] = await self.read_members(s)
            except Exception as e:
                log.warning("sector %s: %s", s["name"], e)
                found[s["name"]] = []
            log.info("%-30s %4d symbols (page: %s)", s["name"], len(found[s["name"]]), expected.get(s["name"]))
        problems = check_complete(found, expected)
        total = sum(len(v) for v in found.values())
        stats = {
            "run_id": run_id,
            "sectors": len(sectors),
            "symbols": total,
            "page_total": expected.get("Tất cả các ngành"),
            "problems": problems,
            "published": 0,
            "rejected": 0,
        }
        if problems:
            self.alert("⚠️ sector_loader: incomplete snapshot — nothing published", problems=problems[:5])
        elif publish:
            by_name = {s["name"]: s for s in sectors}
            for name, symbols in found.items():
                for rec in sector_records(by_name[name], symbols, run_id):
                    stats["published" if self.router.send(DATASET, rec["symbol"], rec) else "rejected"] += 1
            self.producer.flush()
        stats["seconds"] = round(time.monotonic() - t0)
        log.info("sector_loader: %s", {k: v for k, v in stats.items() if k != "problems"} | {"problems": len(problems)})
        return stats
