"""Entry point (needs the ``crawler`` extra — image vnstock/crawler). Weekly job, not a service.

    python -m vnstock_ingestion.sector_loader            # read all sectors, publish if complete
    python -m vnstock_ingestion.sector_loader --dry-run  # read and check only, publish nothing

Exit code 1 when the snapshot is incomplete (nothing published), so Airflow/`make job` shows the failure.
"""

from __future__ import annotations

import argparse
import asyncio

from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings
from vnstock_ingestion.browser import Browser
from vnstock_ingestion.kafka_out import kafka_producer
from vnstock_ingestion.sector_loader.loader import SectorLoader, SectorLoaderConfig


async def run(dry_run: bool) -> dict:
    settings = load_settings()
    setup_logging(settings, "vnstock_ingestion.sector_loader")
    crawler_cfg = settings["news_crawler"]
    producer = kafka_producer(settings, "sector-loader")
    try:
        async with Browser(crawler_cfg["user_agent"], crawler_cfg["min_interval_seconds"]) as browser:
            loader = SectorLoader(SectorLoaderConfig.from_settings(settings), browser, producer)
            return await loader.run(publish=not dry_run)
    finally:
        producer.flush()
        producer.close(timeout=10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sector_loader", description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="read and check, publish nothing")
    args = parser.parse_args(argv)
    stats = asyncio.run(run(args.dry_run))
    return 1 if stats["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
