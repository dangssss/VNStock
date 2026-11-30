"""DNSE Senses crawler: news → news.raw.v1, "Top tìm kiếm" → senses.top_search.v1, corporate events →
corp.events.v1, business results → corp.results.v1.

- news: list page per symbol → only articles not seen before → detail page → bronze.news_raw (no full text,
  ADR-0009). Articles older than ``backfill_days`` are marked seen and skipped. Articles are marked seen only
  after the Kafka flush, so a crash re-crawls them instead of losing them.
- top_search: the Senses home page block, read in display order, stocks only.
- monitoring → #stock-ops: extraction failure ratio, list pages that do not open, no new article for
  ``silent_alert_hours`` during working hours.
- events: event page per symbol → list items + "Sự kiện sắp diễn ra" block; detail page (record date) once per
  event article whose ex/meeting date is within ``event_detail_days`` or later. Each observation is sent only if its
  content was never sent (observation_id) — merging is silver's job.
- results: results page per symbol → up to ``results_per_symbol`` unseen "BCTC" articles, oldest first → numbers
  only (ADR-0009). Articles without a period are recorded as failures and retried next run.
- schedule: news/top every ``busy_interval_minutes`` 8–18h on trading days, ``idle_interval_minutes`` otherwise;
  events + results once a day after ``corp_run_at`` (or when the last run is older than ``corp_catchup_hours``).

Ported from archive/v1-poc:pipeline/crawler.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from vnstock_common import market_calendar as cal
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.slack import ops_alert
from vnstock_ingestion.news_crawler.corp_parse import (
    DETAIL_JS,
    EVENTS_JS,
    RESULTS_LIST_JS,
    detail_observation,
    event_record,
    parse_list_item,
    parse_upcoming,
    result_record,
)
from vnstock_ingestion.news_crawler.parse import (
    ARTICLE_JS,
    TOP_SEARCH_JS,
    article_id,
    canonical,
    news_record,
    parse_top_search,
    top_search_record,
)

log = logging.getLogger(__name__)
PRODUCER_NAME = "pipelines/ingestion/news_crawler"
NEWS, TOP = "bronze.news_raw", "bronze.senses_top_search"
EVENTS, RESULTS = "bronze.corp_events", "bronze.business_results"
LINK = 'a[href*="/senses/tin-tuc/"]'
CHIPS = 'article a[href*="/senses/co-phieu-"]'


class Page(Protocol):
    async def eval_on_selector_all(self, selector: str, js: str) -> Any: ...
    async def evaluate(self, js: str) -> Any: ...
    async def close(self) -> None: ...


class Opener(Protocol):
    async def open(self, url: str, wait_for: str, retries: int = 3) -> Any: ...


@dataclass
class CrawlerConfig:
    base_url: str = "https://www.dnse.com.vn/senses"
    user_agent: str = "Mozilla/5.0 (compatible; VNStockMonitor/1.0; internal demo)"
    min_interval_seconds: float = 2.0
    max_articles_per_run: int = 300
    backfill_days: int = 30
    summary_max_chars: int = 1000
    chips_wait_ms: int = 3000
    busy_interval_minutes: int = 15
    idle_interval_minutes: int = 60
    busy_hours: list[int] = field(default_factory=lambda: [8, 18])
    silent_alert_hours: int = 6
    parse_fail_alert_ratio: float = 0.2
    top_search_min: int = 3
    top_search_max: int = 30
    corp_run_at: str = "18:00"
    corp_catchup_hours: int = 26
    corp_list_wait_ms: int = 1500
    event_detail_days: int = 30
    results_per_symbol: int = 5

    @classmethod
    def from_settings(cls, settings: dict) -> CrawlerConfig:
        return cls(**settings["news_crawler"])

    def busy(self, now_vn: datetime) -> bool:
        start, end = self.busy_hours
        return cal.is_trading_day(now_vn.date()) and start <= now_vn.hour < end

    def interval(self, now_vn: datetime) -> timedelta:
        return timedelta(minutes=self.busy_interval_minutes if self.busy(now_vn) else self.idle_interval_minutes)

    def corp_due(self, now_vn: datetime, last_run: datetime | None) -> bool:
        """Once a day after corp_run_at (v1 PRD-05), or catch up when the last run is too old."""
        if last_run is None or now_vn - last_run > timedelta(hours=self.corp_catchup_hours):
            return True
        hh, mm = map(int, self.corp_run_at.split(":"))
        due = now_vn.replace(hour=hh, minute=mm, second=0, microsecond=0)
        return now_vn >= due and last_run < due


class Crawler:
    def __init__(self, cfg: CrawlerConfig, browser: Opener, producer: Any, state: Any, alert: Callable = ops_alert):
        self.cfg, self.browser, self.producer, self.state, self.alert = cfg, browser, producer, state, alert
        self.router = ContractRouter(producer, PRODUCER_NAME)

    # ── adapters ──────────────────────────────────────────────────────
    async def crawl_news(self, symbols: list[str]) -> dict:
        known = self.state.seen()
        queued: dict[str, tuple[str, str]] = {}
        list_fail = 0
        for sym in symbols:  # 1) list page per symbol
            try:
                page = await self.browser.open(f"{self.cfg.base_url}/co-phieu-{sym}/tin-tuc", LINK)
                hrefs = await page.eval_on_selector_all(LINK, "els => els.map(a => a.href)")
                await page.close()
            except Exception as e:
                list_fail += 1
                log.warning("list %s: %s", sym, e)
                continue
            for href in hrefs:
                aid = article_id(href)
                if aid and aid not in known and aid not in queued:
                    queued[aid] = (canonical(href), sym)

        stats = {"symbols": len(symbols), "list_fail": list_fail, "new": len(queued), "ok": 0, "fail": 0}
        stats |= {"too_old": 0, "rejected": 0}
        cutoff = datetime.now(UTC) - timedelta(days=self.cfg.backfill_days)
        sent: list[str] = []
        for aid, (url, sym) in list(queued.items())[: self.cfg.max_articles_per_run]:  # 2) new articles only
            try:
                page = await self.browser.open(url, "article time")
                # "Trong bài viết này" renders after <time> (30/11/2026: 26/29 articles came back without symbols
                # when reading 300 ms after <time>). Some articles have no symbols → a timeout is not an error.
                with contextlib.suppress(Exception):
                    await page.wait_for_selector(CHIPS, timeout=self.cfg.chips_wait_ms)
                extracted = await page.evaluate(ARTICLE_JS)
                await page.close()
            except Exception as e:
                extracted = None
                log.warning("article %s: %s", url, e)
            rec, err = news_record(url, sym, extracted, self.cfg.summary_max_chars)
            if err:
                stats["fail"] += 1
                self.state.record_failure(url, err)
                continue
            if datetime.fromisoformat(rec["published_at"]) < cutoff:
                stats["too_old"] += 1
                self.state.mark_seen(aid, "too_old")
                continue
            if self.router.send(NEWS, aid, rec):
                sent.append(aid)
                stats["ok"] += 1
            else:
                stats["rejected"] += 1
        self.producer.flush()
        for aid in sent:  # only after the flush: a crash re-crawls instead of losing articles
            self.state.mark_seen(aid, "sent")
        return stats

    async def _open_list(self, url: str) -> Any:
        """Client-rendered and possibly EMPTY (symbol without events): wait for the footer, then briefly for items
        instead of waiting for the list itself (would time out + back off on every empty symbol)."""
        page = await self.browser.open(url, "footer")
        with contextlib.suppress(Exception):
            await page.wait_for_selector(LINK, timeout=self.cfg.corp_list_wait_ms)
        return page

    async def crawl_events(self, symbols: list[str], run_id: str | None = None) -> dict:
        run_id = run_id or f"events-{cal.now_vn():%Y%m%d-%H%M%S}"
        sent_ids, detailed = self.state.seen("events"), self.state.seen("event_details")
        cutoff = (cal.now_vn().date() - timedelta(days=self.cfg.event_detail_days)).isoformat()
        stats = dict.fromkeys(("list_fail", "events", "sent", "unchanged", "rejected", "ok", "fail"), 0)
        stats["symbols"] = len(symbols)
        new_ids, new_details = [], []
        for sym in symbols:
            try:
                page = await self._open_list(f"{self.cfg.base_url}/co-phieu-{sym}/su-kien")
                got = await page.evaluate(EVENTS_JS) or {}
                await page.close()
            except Exception as e:
                stats["list_fail"] += 1
                log.warning("events %s: %s", sym, e)
                continue
            found = [ev for it in got.get("items") or [] if (ev := parse_list_item(sym, it["lines"], it["href"]))]
            if up := parse_upcoming(sym, got.get("upcoming")):
                found.append(up)
            for ev in list(found):  # detail page once per recent event article: adds record date + publish time
                aid, key_date = ev.get("article_id"), ev.get("ex_date") or ev.get("meeting_date") or ""
                if ev["origin"] != "list" or not aid or aid in detailed or key_date < cutoff:
                    continue
                try:
                    page = await self.browser.open(ev["url"], "article")
                    obs = detail_observation(ev, await page.evaluate(DETAIL_JS))
                    await page.close()
                except Exception as e:
                    obs = None
                    log.warning("event detail %s: %s", ev["url"], e)
                if obs is None:
                    stats["fail"] += 1
                    self.state.record_failure(ev["url"], "event detail not readable")
                    continue
                found.append(obs)
                detailed.add(aid)
                new_details.append(aid)
                stats["ok"] += 1
            for ev in found:
                rec = event_record(ev, run_id)
                stats["events"] += 1
                if rec["observation_id"] in sent_ids:
                    stats["unchanged"] += 1
                elif self.router.send(EVENTS, sym, rec):
                    sent_ids.add(rec["observation_id"])
                    new_ids.append(rec["observation_id"])
                    stats["sent"] += 1
                else:
                    stats["rejected"] += 1
        self.producer.flush()
        for oid in new_ids:  # only after the flush: a crash re-sends instead of losing observations
            self.state.mark_seen(oid, "sent", kind="events")
        for aid in new_details:
            self.state.mark_seen(aid, "detail", kind="event_details")
        return stats

    async def crawl_results(self, symbols: list[str], run_id: str | None = None) -> dict:
        run_id = run_id or f"results-{cal.now_vn():%Y%m%d-%H%M%S}"
        known = self.state.seen("results")
        stats = dict.fromkeys(("list_fail", "new_articles", "sent", "rejected", "ok", "fail"), 0)
        stats["symbols"] = len(symbols)
        sent: list[str] = []
        for sym in symbols:
            try:
                page = await self._open_list(f"{self.cfg.base_url}/co-phieu-{sym}/ket-qua-kinh-doanh")
                items = await page.evaluate(RESULTS_LIST_JS) or []
                await page.close()
            except Exception as e:
                stats["list_fail"] += 1
                log.warning("results %s: %s", sym, e)
                continue
            todo = [it for it in items if (aid := article_id(it["href"])) and aid not in known]
            todo = todo[: self.cfg.results_per_symbol]
            stats["new_articles"] += len(todo)
            for it in reversed(todo):  # oldest → newest
                url = canonical(it["href"])
                try:
                    page = await self.browser.open(url, "article time")
                    detail = await page.evaluate(DETAIL_JS)
                    await page.close()
                except Exception as e:
                    detail = None
                    log.warning("result article %s: %s", url, e)
                rec, err = result_record(sym, it["href"], it["title"], detail, run_id)
                if err:
                    stats["fail"] += 1
                    self.state.record_failure(url, err)
                    continue
                stats["ok"] += 1
                if self.router.send(RESULTS, sym, rec):
                    known.add(rec["article_id"])
                    sent.append(rec["article_id"])
                    stats["sent"] += 1
                else:
                    stats["rejected"] += 1
        self.producer.flush()
        for aid in sent:
            self.state.mark_seen(aid, "sent", kind="results")
        return stats

    async def run_corp(self, symbols: list[str]) -> dict[str, dict]:
        out = {}
        for source, fn in (("senses.events", self.crawl_events), ("senses.results", self.crawl_results)):
            t0 = time.monotonic()
            stats = await fn(symbols)
            stats["seconds"] = round(time.monotonic() - t0)
            log.info("%s run: %s", source, stats)
            self.record_run(source, stats, new_content=stats["sent"] > 0)
            out[source] = stats
        return out

    async def crawl_top_search(self) -> list[str]:
        page = await self.browser.open(self.cfg.base_url, 'a[href*="/senses/co-phieu-"]')
        for _ in range(6):  # the block is below the fold → scroll to load it
            await page.mouse.wheel(0, 900)
            await page.wait_for_timeout(300)
        cards = await page.evaluate(TOP_SEARCH_JS)
        await page.close()
        symbols = parse_top_search(cards)
        if not (self.cfg.top_search_min <= len(symbols) <= self.cfg.top_search_max):
            raise RuntimeError(f"top_search: read {len(symbols)} symbols — has the page structure changed?")
        if not self.router.send(TOP, "top_search", top_search_record(symbols)):
            raise RuntimeError("top_search record rejected by contract")
        self.producer.flush()
        log.info("top_search: %s", symbols)
        return symbols

    # ── monitoring ────────────────────────────────────────────────────
    def record_run(self, source: str, stats: dict, new_content: bool, now_vn: datetime | None = None) -> list[str]:
        """Persist run status and return the alerts raised (also sent to #stock-ops)."""
        doc = self.state.record_run(source, stats, new_content)
        now_vn = now_vn or cal.now_vn()
        alerts = []
        tried = stats.get("ok", 0) + stats.get("fail", 0)
        if tried >= 5 and stats.get("fail", 0) / tried > self.cfg.parse_fail_alert_ratio:
            alerts.append(f"⚠️ crawler {source}: extraction failed {stats['fail']}/{tried} articles")
        if stats.get("symbols") and stats.get("list_fail", 0) / stats["symbols"] > self.cfg.parse_fail_alert_ratio:
            alerts.append(f"⚠️ crawler {source}: {stats['list_fail']}/{stats['symbols']} list pages did not open")
        last_new = doc.get("last_new_at")
        silent = timedelta(hours=self.cfg.silent_alert_hours)
        if last_new and self.cfg.busy(now_vn) and now_vn.astimezone(UTC) - last_new > silent:
            alerts.append(f"⚠️ crawler {source}: no new article for > {self.cfg.silent_alert_hours}h in working hours")
        for a in alerts:
            self.alert(a, stats=stats)
        return alerts

    # ── service loop ──────────────────────────────────────────────────
    async def run_forever(self, stop: asyncio.Event, tracked: Callable[[], list[str]], tick: float = 30) -> None:
        nxt = {"top": datetime.min.replace(tzinfo=cal.VN), "news": datetime.min.replace(tzinfo=cal.VN)}
        log.info("news_crawler started")
        while not stop.is_set():
            now = cal.now_vn()
            try:
                if now >= nxt["top"]:
                    nxt["top"] = now + self.cfg.interval(now)
                    try:
                        await self.crawl_top_search()
                        self.record_run("senses.top_search", {"ok": 1}, new_content=True)
                    except Exception as e:
                        self.alert("⚠️ crawler top_search failed", error=str(e))
                if now >= nxt["news"]:
                    nxt["news"] = now + self.cfg.interval(now)
                    symbols = await asyncio.to_thread(tracked)
                    t0 = time.monotonic()
                    stats = await self.crawl_news(symbols)
                    stats["seconds"] = round(time.monotonic() - t0)
                    log.info("news run: %s", stats)
                    self.record_run("senses.news", stats, new_content=stats["ok"] > 0)
                if self.cfg.corp_due(now, self.state.last_run("senses.events")):
                    await self.run_corp(await asyncio.to_thread(tracked))
            except Exception as e:
                log.exception("crawler run failed")
                self.alert("⚠️ crawler failed", error=f"{type(e).__name__}: {e}")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), tick)
        log.info("news_crawler stopped")
