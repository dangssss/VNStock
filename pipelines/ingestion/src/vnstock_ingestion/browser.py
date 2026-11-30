"""Polite headless browser shared by news_crawler and sector_loader.

One browser, sequential, ≥ min_interval between pages, backoff on errors.

Playwright is the ``crawler`` extra (``vnstock-ingestion[crawler]``) and is imported lazily, so the rest of the
package and its tests run without Chromium.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

log = logging.getLogger(__name__)
BLOCKED = re.compile(r".*\.(png|jpe?g|gif|webp|svg|woff2?|mp4)(\?.*)?$")


class Browser:
    def __init__(self, user_agent: str, min_interval: float = 2.0) -> None:
        self.user_agent, self.min_interval = user_agent, min_interval
        self.pw: Any = None
        self.browser: Any = None
        self.ctx: Any = None
        self.last = 0.0

    async def __aenter__(self) -> Browser:
        from playwright.async_api import async_playwright

        self.pw = await async_playwright().start()
        self.browser = await self.pw.chromium.launch()
        self.ctx = await self.browser.new_context(
            user_agent=self.user_agent, locale="vi-VN", viewport={"width": 1400, "height": 1200}
        )
        await self.ctx.route(BLOCKED, lambda route: route.abort())
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.browser.close()
        await self.pw.stop()

    async def open(self, url: str, wait_for: str, retries: int = 3) -> Any:
        """Open ``url`` and wait for ``wait_for``; ≥ min_interval since the previous page; backoff on errors / ≥ 429.

        Waits for domcontentloaded + the needed element — NOT "networkidle": with images/fonts blocked Senses pages
        never reach networkidle (verified 25/11/2026: 100% timeouts).
        """
        for attempt in range(retries):
            wait = self.min_interval - (time.monotonic() - self.last)
            if wait > 0:
                await asyncio.sleep(wait)
            self.last = time.monotonic()
            page = await self.ctx.new_page()
            try:
                resp = await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
                if resp and resp.status >= 429:
                    raise RuntimeError(f"HTTP {resp.status}")
                await page.wait_for_selector(wait_for, timeout=20_000)
                await page.wait_for_timeout(300)
                return page
            except Exception as e:
                await page.close()
                backoff = 5 * 2**attempt
                log.warning("open %s failed (%s) — retry in %ss", url, e, backoff)
                await asyncio.sleep(backoff)
        raise RuntimeError(f"cannot open {url}")
