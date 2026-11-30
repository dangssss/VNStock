"""Entry point (needs the ``crawler`` extra: Playwright + Chromium — use the vnstock/crawler image).

    python -m vnstock_ingestion.news_crawler                 # service loop (compose: news-crawler)
    python -m vnstock_ingestion.news_crawler news FPT HPG    # one news run for these symbols
    python -m vnstock_ingestion.news_crawler top_search
    python -m vnstock_ingestion.news_crawler events FPT VNM  # corporate events → corp.events.v1
    python -m vnstock_ingestion.news_crawler results FPT     # business results → corp.results.v1
    python -m vnstock_ingestion.news_crawler corp            # events + results for the tracked symbols

Env: DNSE_API_KEY / DNSE_API_SECRET (only to resolve tracked symbols: VN30 basket via REST), MONGO_URI (ops state,
watchlists; without it an in-memory state is used), SLACK_WEBHOOK_OPS.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import time

from vnstock_common import market_calendar
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings
from vnstock_ingestion.browser import Browser
from vnstock_ingestion.dnse_client import RestClient
from vnstock_ingestion.kafka_out import kafka_producer
from vnstock_ingestion.news_crawler.crawl import Crawler, CrawlerConfig
from vnstock_ingestion.news_crawler.state import MemoryCrawlerState, MongoCrawlerState
from vnstock_ingestion.producer_dnse.symbols import SymbolSource

log = logging.getLogger("vnstock_ingestion.news_crawler")


async def run(cmd: str, symbols_arg: list[str]) -> None:
    settings = load_settings()
    setup_logging(settings, "vnstock_ingestion.news_crawler")
    cfg = CrawlerConfig.from_settings(settings)
    dbs = settings["serving"]["mongo"]["databases"]
    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    mongo = None
    if uri:
        from pymongo import MongoClient

        mongo = MongoClient(uri, serverSelectionTimeoutMS=5000)
        state = MongoCrawlerState(mongo[dbs["ops"]])
    else:
        log.warning("no MONGO_URI — in-memory crawler state (every article looks new)")
        state = MemoryCrawlerState()

    api_key, api_secret = os.getenv("DNSE_API_KEY", ""), os.getenv("DNSE_API_SECRET", "")
    rest = RestClient.from_settings(settings["dnse"], api_key, api_secret) if api_key and api_secret else None
    if rest:
        market_calendar.set_fetcher(rest.working_dates)
    market = settings["market"]

    def tracked() -> list[str]:
        if rest is None:
            return [s.upper() for s in market.get("extra_symbols", [])]
        app_db, batch_db = (mongo[dbs["app"]], mongo[dbs["batch"]]) if mongo else (None, None)
        source = SymbolSource(rest, market["baskets"], market.get("extra_symbols", []), app_db, batch_db)
        return [s for s, _ in source.tracked()]

    producer = kafka_producer(settings, "news-crawler")
    try:
        async with Browser(cfg.user_agent, cfg.min_interval_seconds) as browser:
            crawler = Crawler(cfg, browser, producer, state)
            if cmd == "top_search":
                await crawler.crawl_top_search()
                crawler.record_run("senses.top_search", {"ok": 1}, new_content=True)
            elif cmd in ("events", "results", "corp"):
                symbols = [s.upper() for s in symbols_arg] or await asyncio.to_thread(tracked)
                if cmd == "corp":
                    await crawler.run_corp(symbols)
                else:
                    t0 = time.monotonic()
                    stats = await (crawler.crawl_events if cmd == "events" else crawler.crawl_results)(symbols)
                    stats["seconds"] = round(time.monotonic() - t0)
                    log.info("%s run: %s", cmd, stats)
                    crawler.record_run(f"senses.{cmd}", stats, new_content=stats["sent"] > 0)
            elif cmd == "news":
                symbols = [s.upper() for s in symbols_arg] or await asyncio.to_thread(tracked)
                t0 = time.monotonic()
                stats = await crawler.crawl_news(symbols)
                stats["seconds"] = round(time.monotonic() - t0)
                log.info("news run: %s", stats)
                crawler.record_run("senses.news", stats, new_content=stats["ok"] > 0)
            else:
                stop = asyncio.Event()
                loop = asyncio.get_running_loop()
                for sig in (signal.SIGINT, signal.SIGTERM):
                    loop.add_signal_handler(sig, stop.set)
                await crawler.run_forever(stop, tracked)
    finally:
        producer.flush()
        producer.close(timeout=10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="news_crawler", description=__doc__.split("\n")[0])
    parser.add_argument(
        "cmd", nargs="?", default="run", choices=["run", "news", "top_search", "events", "results", "corp"]
    )
    parser.add_argument("symbols", nargs="*")
    args = parser.parse_args(argv)
    asyncio.run(run(args.cmd, args.symbols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
