"""news.raw.v1 → tag symbols + topics → news.tagged.v1 and silver.news_tagged (Delta, merge on article_id).

Replaces archive/v1-poc:pipeline/news_processor.py. Kept separate from the crawler so tagging can be re-run when the
rules change: ``retag`` re-reads bronze.news_raw from the lake (Kafka only keeps 7 days).

Universe of listed symbols = latest snapshot of bronze.dnse_instruments in the lake (stocks on HOSE/HNX/UPCoM),
refreshed every ``universe_ttl_seconds`` (v1 read Mongo batch_snapshot + sectors).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from vnstock_batch.enrichment.tagging import tag
from vnstock_common.kafka_io import DEADLETTER_TOPIC, ContractRouter
from vnstock_common.retry import until_ok

log = logging.getLogger(__name__)
PRODUCER = "pipelines/batch/enrichment/news_processor"
IN_TOPIC = "news.raw.v1"
OUT_DATASET = "silver.news_tagged"


@dataclass
class EnrichmentConfig:
    group_id: str = "news-processor"
    universe_ttl_seconds: float = 3600
    universe_markets: list[str] = field(default_factory=lambda: ["STO", "STX", "UPX"])
    universe_groups: list[str] = field(default_factory=lambda: ["ST"])
    poll_timeout_ms: int = 1_000
    max_poll_records: int = 200

    @classmethod
    def from_settings(cls, settings: dict) -> EnrichmentConfig:
        cfg = settings.get("enrichment") or {}
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def latest_universe(table: Any, cfg: EnrichmentConfig) -> set[str]:
    """pyarrow table of bronze.dnse_instruments → symbols of the latest snapshot in the configured markets/groups."""
    rows = table.to_pylist()
    if not rows:
        return set()
    last = max(r["snapshot_date"] for r in rows)
    return {
        r["symbol"]
        for r in rows
        if r["snapshot_date"] == last
        and r["marketId"] in cfg.universe_markets
        and r["securityGroupId"] in cfg.universe_groups
    }


class NewsProcessor:
    def __init__(
        self,
        router: ContractRouter,
        load_universe: Callable[[], set[str]],
        write_silver: Callable[[list[dict]], None],
        cfg: EnrichmentConfig,
        clock: Callable[[], float] = time.monotonic,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        self.router = router
        self.load_universe = load_universe
        self.write_silver = write_silver
        self.cfg = cfg
        self.clock = clock
        self.should_stop = should_stop
        self.universe: set[str] = set()
        self.loaded_at: float | None = None

    def refresh_universe(self) -> None:
        if self.loaded_at is not None and self.clock() - self.loaded_at < self.cfg.universe_ttl_seconds:
            return
        try:
            universe = self.load_universe()
        except Exception as e:  # lake down: keep the previous universe (or none) rather than stop tagging
            log.warning(
                "cannot load symbol universe (%s: %s); keeping %d symbols", type(e).__name__, e, len(self.universe)
            )
            self.loaded_at = self.clock()
            return
        if not universe:
            log.warning("bronze.dnse_instruments is empty — Senses symbols kept as-is, no extra symbols searched")
        self.universe, self.loaded_at = universe, self.clock()
        log.info("symbol universe: %d listed symbols", len(universe))

    def _dead(self, errors: list[str], payload: Any) -> None:
        self.router.producer.send(
            DEADLETTER_TOPIC,
            key=IN_TOPIC,
            value={
                "source_topic": IN_TOPIC,
                "dataset": "bronze.news_raw",
                "producer": PRODUCER,
                "errors": errors,
                "payload": payload,
                "at": datetime.now(UTC).isoformat(),
            },
        )

    def process(self, raws: Iterable[Any]) -> list[dict]:
        """Tag bronze records, publish them, upsert silver. Returns the tagged records that passed the contract."""
        self.refresh_universe()
        tagged = []
        for raw in raws:
            if not isinstance(raw, dict):
                self._dead(["value is not a JSON object"], raw)
                continue
            try:
                rec = tag(raw, self.universe)
            except KeyError as e:
                self._dead([f"missing field {e}"], raw)
                continue
            if self.router.send(OUT_DATASET, rec["article_id"], rec):
                tagged.append(rec)
        if tagged:
            until_ok(
                lambda: self.write_silver(tagged), f"merge {len(tagged)} rows into {OUT_DATASET}", self.should_stop
            )
        self.router.producer.flush()
        return tagged

    def run(self, consumer: Any) -> None:
        consumer.subscribe([IN_TOPIC])
        log.info("news processor: %s → %s", IN_TOPIC, OUT_DATASET)
        while not self.should_stop():
            batch = consumer.poll(timeout_ms=self.cfg.poll_timeout_ms, max_records=self.cfg.max_poll_records)
            values = [_decode(m.value) for ms in batch.values() for m in ms]
            if not values:
                continue
            tagged = self.process(values)
            consumer.commit()
            log.info("tagged %d/%d articles", len(tagged), len(values))
        consumer.close()


def _decode(raw: bytes | None) -> Any:
    try:
        return json.loads(raw) if raw is not None else None
    except ValueError:
        return raw.decode("utf-8", "replace")


def latest_raw(rows: Iterable[dict]) -> list[dict]:
    """bronze.news_raw rows (several crawls of one article) → the latest crawl of each article, oldest first."""
    best: dict[str, dict] = {}
    for r in rows:
        if (prev := best.get(r["article_id"])) is None or (r.get("crawled_at") or "") >= (prev.get("crawled_at") or ""):
            best[r["article_id"]] = r
    return sorted(best.values(), key=lambda r: (r.get("published_at") or "", r["article_id"]))
