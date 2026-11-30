"""Entry point: ``python -m vnstock_ingestion.producer_dnse``.

Env: DNSE_API_KEY, DNSE_API_SECRET (required), MONGO_URI (optional: watchlists/top lists), SLACK_WEBHOOK_OPS.
Settings: configs/env/*.yaml (dnse.*, market.*, kafka.*, serving.mongo.*); override with VNSTOCK__A__B=…
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from typing import Any

from kafka import KafkaProducer
from kafka.serializer import Serializer

from vnstock_common import market_calendar
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings
from vnstock_ingestion.dnse_client import RestClient
from vnstock_ingestion.producer_dnse.producer import DnseConfig, Hub
from vnstock_ingestion.producer_dnse.symbols import SymbolSource

log = logging.getLogger("vnstock_ingestion.producer_dnse")
NAME = "pipelines/ingestion/producer_dnse"


def mongo_dbs(settings: dict) -> tuple[Any, Any]:
    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    if not uri:
        log.warning("no MONGO_URI — tracking baskets + extra symbols only")
        return None, None
    try:
        from pymongo import MongoClient

        client = MongoClient(uri, serverSelectionTimeoutMS=3000)
        dbs = settings["serving"]["mongo"]["databases"]
        return client[dbs["app"]], client[dbs["batch"]]
    except Exception as e:  # producer must run without Mongo
        log.warning("Mongo unavailable for watchlists/top lists: %s", e)
        return None, None


class KeySerializer(Serializer):
    def serialize(self, topic: str, headers: Any, data: str | None) -> bytes | None:
        return data.encode() if data is not None else None


class JsonSerializer(Serializer):
    def serialize(self, topic: str, headers: Any, data: Any) -> bytes:
        return json.dumps(data, ensure_ascii=False, default=str).encode()


def kafka_producer(settings: dict) -> KafkaProducer:
    k = settings["kafka"]
    return KafkaProducer(
        bootstrap_servers=k["bootstrap"],
        client_id=f"{k['client_id_prefix']}-producer-dnse",
        key_serializer=KeySerializer(),
        value_serializer=JsonSerializer(),
        acks=k["producer"]["acks"],
        linger_ms=k["producer"]["linger_ms"],
    )


async def run() -> None:
    settings = load_settings()
    setup_logging(settings, "vnstock_ingestion.producer_dnse")
    api_key, api_secret = os.getenv("DNSE_API_KEY", ""), os.getenv("DNSE_API_SECRET", "")
    if not (api_key and api_secret):
        raise SystemExit("DNSE_API_KEY / DNSE_API_SECRET missing (set them in .env)")

    cfg = DnseConfig.from_settings(settings, api_key, api_secret)
    rest = RestClient.from_settings(settings["dnse"], api_key, api_secret)
    market_calendar.set_fetcher(rest.working_dates)
    app_db, batch_db = mongo_dbs(settings)
    market = settings["market"]
    symbols = SymbolSource(rest, market["baskets"], market.get("extra_symbols", []), app_db, batch_db)

    producer = kafka_producer(settings)
    hub = Hub(cfg, ContractRouter(producer, NAME), symbols, rest)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, hub.stop.set)
    try:
        await hub.run()
    finally:
        producer.flush()
        producer.close()
        log.info("producer stopped")


def main() -> int:
    asyncio.run(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
