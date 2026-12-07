"""Entry point.

    python -m vnstock_ingestion.rest_ingest                   # service loop (compose: rest-ingest)
    python -m vnstock_ingestion.rest_ingest snapshot
    python -m vnstock_ingestion.rest_ingest history [SYM ...]
    python -m vnstock_ingestion.rest_ingest backfill [SYM ...]
    python -m vnstock_ingestion.rest_ingest instruments
    python -m vnstock_ingestion.rest_ingest refs [N]          # first N symbols only (throttled to the quota)

Env: DNSE_API_KEY, DNSE_API_SECRET, MONGO_URI (ops state; without it a throw-away in-memory state is used,
so the OHLC quota guard and "already has history" checks do not persist), SLACK_WEBHOOK_OPS.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import threading

from vnstock_common import market_calendar
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings
from vnstock_ingestion.dnse_client import RestClient
from vnstock_ingestion.kafka_out import kafka_producer
from vnstock_ingestion.producer_dnse.symbols import SymbolSource
from vnstock_ingestion.rest_ingest.jobs import RestIngest, RestIngestConfig
from vnstock_ingestion.rest_ingest.state import MemoryState, MongoState, State

log = logging.getLogger("vnstock_ingestion.rest_ingest")


def build_state(settings: dict) -> tuple[State, object]:
    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    if not uri:
        log.warning("no MONGO_URI — using in-memory ops state (quota/history not persisted)")
        return MemoryState(), None
    from pymongo import MongoClient

    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    dbs = settings["serving"]["mongo"]["databases"]
    return MongoState(client[dbs["ops"]]), client


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rest_ingest", description=__doc__.split("\n")[0])
    parser.add_argument(
        "cmd", nargs="?", default="run", choices=["run", "snapshot", "history", "backfill", "instruments", "refs"]
    )
    parser.add_argument("symbols", nargs="*", help="history/backfill: these symbols · refs: a count limit")
    args = parser.parse_args(argv)

    settings = load_settings()
    setup_logging(settings, "vnstock_ingestion.rest_ingest")
    api_key, api_secret = os.getenv("DNSE_API_KEY", ""), os.getenv("DNSE_API_SECRET", "")
    if not (api_key and api_secret):
        raise SystemExit("DNSE_API_KEY / DNSE_API_SECRET missing (set them in .env)")

    rest = RestClient.from_settings(settings["dnse"], api_key, api_secret)
    market_calendar.set_fetcher(rest.working_dates)
    state, mongo = build_state(settings)
    dbs = settings["serving"]["mongo"]["databases"]
    market = settings["market"]
    symbols = SymbolSource(
        rest,
        market["baskets"],
        market.get("extra_symbols", []),
        mongo[dbs["app"]] if mongo else None,
        mongo[dbs["batch"]] if mongo else None,
    )
    producer = kafka_producer(settings, "rest-ingest", max_request_size=4 * 1024 * 1024)
    ingest = RestIngest(
        RestIngestConfig.from_settings(settings),
        rest,
        producer,
        state,
        tracked=lambda: [s for s, _ in symbols.tracked()],
    )
    only = [x.upper() for s in args.symbols for x in s.split()] or None  # Airflow passes "FPT VNM" or ""
    try:
        if args.cmd == "run":
            stop = threading.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: stop.set())
            ingest.run_forever(stop)
        elif args.cmd == "snapshot":
            ingest.snapshot()
        elif args.cmd == "history":
            ingest.history(only)
        elif args.cmd == "instruments":
            ingest.instruments()
        elif args.cmd == "refs":
            ingest.refs(limit=int(only[0]) if only else None)
        else:
            ingest.backfill(only)
    finally:
        producer.flush()
        producer.close(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
