"""Entry point.

    python -m vnstock_batch.enrichment                      # service: news.raw.v1 → news.tagged.v1 + silver (compose)
    python -m vnstock_batch.enrichment retag [--since D]    # re-tag bronze.news_raw from the lake (rules changed)

Lake location from settings ``lake.uri``; ``VNSTOCK__LAKE__URI=file:///tmp/lake`` uses local disk.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
from datetime import date

from vnstock_common.contracts import load_registry
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings

log = logging.getLogger("vnstock_batch.enrichment")


def _json_ready(row: dict) -> dict:
    """Arrow row (datetime/date objects) → the JSON shape of a Kafka record."""
    return json.loads(json.dumps(row, default=lambda v: v.isoformat()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vnstock_batch.enrichment", description=__doc__.split("\n")[0])
    parser.add_argument("cmd", nargs="?", default="run", choices=["run", "retag"])
    parser.add_argument("--since", type=date.fromisoformat, help="retag: only crawl_date >= this day")
    args = parser.parse_args(argv)

    from kafka import KafkaConsumer

    from vnstock_batch import lake
    from vnstock_batch.enrichment.processor import (
        PRODUCER,
        EnrichmentConfig,
        NewsProcessor,
        latest_raw,
        latest_universe,
    )
    from vnstock_batch.kafka_util import json_producer

    settings = load_settings()
    setup_logging(settings, "vnstock_batch.enrichment")
    cfg = EnrichmentConfig.from_settings(settings)
    reg = load_registry()
    opts = lake.storage_options(settings)
    instruments_uri = lake.dataset_uri(settings, reg.dataset("bronze.dnse_instruments"))
    silver = reg.dataset("silver.news_tagged")
    silver_uri = lake.dataset_uri(settings, silver)

    def load_universe() -> set[str]:
        if not lake.exists(instruments_uri, opts):
            return set()
        cols = ["symbol", "marketId", "securityGroupId", "snapshot_date"]
        return latest_universe(lake.read_table(instruments_uri, opts, columns=cols), cfg)

    k = settings["kafka"]
    producer = json_producer(settings, cfg.group_id)
    stop = {"v": False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.update(v=True))
    proc = NewsProcessor(
        ContractRouter(producer, PRODUCER, reg),
        load_universe,
        lambda recs: lake.merge_records(silver, silver_uri, recs, opts),
        cfg,
        should_stop=lambda: stop["v"],
    )

    if args.cmd == "retag":
        raw_uri = lake.dataset_uri(settings, reg.dataset("bronze.news_raw"))
        filters = [("crawl_date", ">=", args.since)] if args.since else None
        rows = latest_raw(_json_ready(r) for r in lake.read_table(raw_uri, opts, filters).to_pylist())
        done = 0
        for i in range(0, len(rows), 500):
            done += len(proc.process(rows[i : i + 500]))
        log.info("retagged %d/%d articles from %s", done, len(rows), raw_uri)
        producer.close()
        return 0

    consumer = KafkaConsumer(
        bootstrap_servers=k["bootstrap"],
        client_id=f"{k['client_id_prefix']}-{cfg.group_id}-in",
        group_id=cfg.group_id,
        auto_offset_reset=k["consumer"]["auto_offset_reset"],
        enable_auto_commit=False,
    )
    proc.run(consumer)
    producer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
