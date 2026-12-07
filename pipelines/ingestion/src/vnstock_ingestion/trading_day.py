"""Airflow gate: is ``day`` a trading day (DNSE /market/working-dates, fallback Mon–Fri)?

    python -m vnstock_ingestion.trading_day 2026-12-07          # exit 0 = trading day, 99 = not
    python -m vnstock_ingestion.trading_day --time              # now: exit 0 only inside trading hours

Exit code 99 is the DockerOperator ``skip_on_exit_code``: the gate task is skipped, so is everything after it.
Without DNSE credentials (or with DNSE down) the calendar falls back to Mon–Fri — never blocks the pipeline.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date

from vnstock_common import market_calendar as cal

SKIP = 99
log = logging.getLogger("vnstock_ingestion.trading_day")


def register_dnse_fetcher() -> None:
    key, secret = os.getenv("DNSE_API_KEY", ""), os.getenv("DNSE_API_SECRET", "")
    if not (key and secret):
        log.warning("no DNSE credentials — calendar falls back to Mon–Fri")
        return
    from vnstock_common.settings import load_settings
    from vnstock_ingestion.dnse_client import RestClient

    cal.set_fetcher(RestClient.from_settings(load_settings()["dnse"], key, secret).working_dates)


def decide(day: date | None, during_session: bool) -> int:
    if during_session:
        ok = cal.is_trading_time()
        what = f"now ({cal.now_vn():%Y-%m-%d %H:%M})"
    else:
        day = day or cal.now_vn().date()
        ok = cal.is_trading_day(day)
        what = day.isoformat()
    print(f"{what}: {'trading' if ok else 'not trading → skip'}", flush=True)
    return 0 if ok else SKIP


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vnstock_ingestion.trading_day", description=__doc__.split("\n")[0])
    p.add_argument("day", nargs="?", type=date.fromisoformat, help="YYYY-MM-DD (default: today, VN time)")
    p.add_argument("--time", action="store_true", help="check the current time is inside trading hours")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    register_dnse_fetcher()
    return decide(args.day, args.time)


if __name__ == "__main__":
    sys.exit(main())
