"""Kafka → Elasticsearch (replaces archive/v1-poc:pipeline/consumer_es.py).

Which topics and where, all from contracts: a topic whose ``consumers`` list ``pipelines/batch/sinks/es_sink`` goes to
its dataset's ``serving`` entry with ``system: elasticsearch``:

- ``target`` is the index; ``vnstock-tick-{trade_date}`` ⇒ one index per day (``vnstock-tick-2026.11.30``) deleted by
  ILM after ``sinks.es.daily_retention_days``.
- The mapping comes from the contract schema, never from ES guessing (v1 needed regex dynamic templates because the
  first value decided the type: price 25 → long). ``dynamic: false``: fields outside the contract stay in ``_source``
  but are not indexed. ``search: text`` fields get the Vietnamese folding analyzer ("hoa phat" finds "Hòa Phát").
- ``_id`` = the dataset's primary key, so redelivery overwrites instead of duplicating.
- Documents ES rejects go to ``ops.deadletter.v1`` (as the producers do) — the stream never stops on bad data;
  connection errors retry the whole batch. Kafka offsets are committed after ES accepted or dead-lettered the batch.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from vnstock_common.contracts import Contract, ContractRegistry
from vnstock_common.kafka_io import DEADLETTER_TOPIC
from vnstock_common.retry import until_ok

log = logging.getLogger(__name__)

CONSUMER = "pipelines/batch/sinks/es_sink"
VN = ZoneInfo("Asia/Ho_Chi_Minh")
PLACEHOLDER = re.compile(r"\{(\w+)\}")
ANALYSIS = {
    "analyzer": {"vi_fold": {"type": "custom", "tokenizer": "standard", "filter": ["lowercase", "vi_ascii"]}},
    "filter": {"vi_ascii": {"type": "asciifolding", "preserve_original": True}},  # asciifolding also maps đ → d
}
ES_TYPES: dict[str, dict[str, Any]] = {
    "string": {"type": "keyword", "ignore_above": 1024},
    "int": {"type": "integer"},
    "long": {"type": "long"},
    "double": {"type": "double"},  # ES would pick float (~7 digits) — too short for amounts in VND
    "decimal": {"type": "double"},
    "boolean": {"type": "boolean"},
    "timestamp": {"type": "date"},
    "date": {"type": "date", "format": "strict_date"},
    "array<string>": {"type": "keyword", "ignore_above": 1024},
    "array<double>": {"type": "double"},
    "json": {"type": "object", "enabled": False},  # kept in _source, not indexed
    "array<json>": {"type": "object", "enabled": False},
}
TEXT = {
    "type": "text",
    "analyzer": "vi_fold",
    "fields": {"raw": {"type": "keyword", "ignore_above": 512}},
}


def es_mapping(dataset: Contract) -> dict[str, Any]:
    props = {
        f["name"]: dict(TEXT if f.get("search") == "text" else ES_TYPES[f["type"]]) for f in dataset.spec["schema"]
    }
    return {"dynamic": False, "properties": props}


def _day(value: Any) -> str | None:
    """'2026-11-30' or an ISO timestamp → '2026.11.30' (VN trading day)."""
    if not isinstance(value, str):
        return None
    try:
        if len(value) == 10:
            d = date.fromisoformat(value)
        else:
            d = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(VN).date()
    except ValueError:
        return None
    return f"{d:%Y.%m.%d}"


@dataclass
class EsTarget:
    dataset: Contract
    topic: str
    target: str  # index name, maybe with '{date column}'

    @property
    def daily(self) -> bool:
        return bool(PLACEHOLDER.search(self.target))

    @property
    def template_name(self) -> str:
        return PLACEHOLDER.sub("", self.target).rstrip("-_.")

    @property
    def index_patterns(self) -> list[str]:
        return [PLACEHOLDER.sub("*", self.target)]

    def index(self, record: dict) -> str | None:
        def day(m: re.Match) -> str:
            if (d := _day(record.get(m.group(1)))) is None:
                raise ValueError(m.group(1))
            return d

        try:
            return PLACEHOLDER.sub(day, self.target)
        except ValueError:
            return None

    def doc_id(self, record: dict) -> str | None:
        keys = self.dataset.spec.get("primary_key") or []
        values = [record.get(k) for k in keys]
        if not keys or any(v is None for v in values):
            return None
        return "|".join(str(v) for v in values)

    def template(self, ilm_policy: str | None) -> dict[str, Any]:
        settings: dict[str, Any] = {"analysis": ANALYSIS}
        if self.daily and ilm_policy:
            settings |= {"index.lifecycle.name": ilm_policy, "index.lifecycle.parse_origination_date": True}
        return {
            "index_patterns": self.index_patterns,
            "priority": 200,
            "template": {"settings": settings, "mappings": es_mapping(self.dataset)},
            "_meta": {"dataset": self.dataset.name, "version": self.dataset.metadata.get("version")},
        }


def es_targets(registry: ContractRegistry) -> dict[str, EsTarget]:
    out = {}
    for name, topic in registry.topics().items():
        if CONSUMER not in topic.get("consumers", []):
            continue
        ds = registry.dataset(topic["dataset"])
        targets = [s["target"] for s in ds.spec.get("serving", []) if s["system"] == "elasticsearch"]
        if len(targets) != 1:
            raise ValueError(f"{name}: {ds.name} needs exactly one elasticsearch serving target, has {targets}")
        out[name] = EsTarget(ds, name, targets[0])
    return out


@dataclass
class EsSinkConfig:
    group_id: str = "es-sink"
    daily_retention_days: int = 30
    poll_timeout_ms: int = 1_000
    max_poll_records: int = 1_000

    @property
    def ilm_policy(self) -> str:
        return f"vnstock-daily-{self.daily_retention_days}d"

    @classmethod
    def from_settings(cls, settings: dict) -> EsSinkConfig:
        cfg = (settings.get("sinks") or {}).get("es") or {}
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def setup(es: Any, targets: Iterable[EsTarget], cfg: EsSinkConfig) -> None:
    """ILM policy for daily indices + one index template per target (idempotent: put = create or replace)."""
    es.ilm.put_lifecycle(
        name=cfg.ilm_policy,
        policy={
            "phases": {
                "hot": {"actions": {}},
                "delete": {"min_age": f"{cfg.daily_retention_days}d", "actions": {"delete": {}}},
            }
        },
    )
    for t in targets:
        es.indices.put_index_template(name=t.template_name, **t.template(cfg.ilm_policy))


class EsSink:
    def __init__(
        self,
        consumer: Any,
        targets: dict[str, EsTarget],
        bulk: Callable[[list[dict]], tuple[int, list[dict]]],
        deadletter: Any,
        cfg: EsSinkConfig,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        self.consumer = consumer
        self.targets = targets
        self.bulk = bulk  # helpers.bulk(es, actions, raise_on_error=False) → (ok, errors)
        self.deadletter = deadletter
        self.cfg = cfg
        self.should_stop = should_stop
        self.indexed: Counter[str] = Counter()

    def _dead(self, topic: str, errors: list[str], payload: Any) -> None:
        t = self.targets[topic]
        self.deadletter.send(
            DEADLETTER_TOPIC,
            key=topic,
            value={
                "source_topic": topic,
                "dataset": t.dataset.name,
                "producer": CONSUMER,
                "errors": errors[:20],
                "payload": payload,
                "at": datetime.now(UTC).isoformat(),
            },
        )

    def actions(self, msgs: Iterable[Any]) -> tuple[list[dict], dict[str, Any]]:
        """Kafka messages → bulk actions; unusable messages are dead-lettered. Also returns action _id → source."""
        actions, sources = [], {}
        for m in msgs:
            t = self.targets[m.topic]
            try:
                rec = json.loads(m.value)
            except (TypeError, ValueError):
                rec = None
            if not isinstance(rec, dict):
                self._dead(
                    m.topic, ["value is not a JSON object"], m.value.decode("utf-8", "replace") if m.value else None
                )
                continue
            index, doc_id = t.index(rec), t.doc_id(rec)
            if index is None or doc_id is None:
                self._dead(
                    m.topic, [f"no index day or primary key for {t.target} {t.dataset.spec.get('primary_key')}"], rec
                )
                continue
            actions.append({"_index": index, "_id": doc_id, "_source": rec})
            sources[f"{index}/{doc_id}"] = (m.topic, rec)
        return actions, sources

    def write(self, msgs: list[Any]) -> int:
        actions, sources = self.actions(msgs)
        if actions:
            ok, errors = until_ok(lambda: self.bulk(actions), f"ES bulk {len(actions)} docs", self.should_stop)
            for e in errors:  # [{'index': {'_index', '_id', 'status', 'error'}}]
                op = next(iter(e.values()))
                topic, rec = sources.get(f"{op.get('_index')}/{op.get('_id')}", (None, None))
                if topic:
                    self._dead(topic, [json.dumps(op.get("error"), ensure_ascii=False)[:1000]], rec)
            if errors:
                log.error("ES rejected %d docs → %s; first: %s", len(errors), DEADLETTER_TOPIC, errors[0])
            for a in actions:
                self.indexed[a["_index"]] += 1
        self.deadletter.flush()
        self.consumer.commit()
        return len(actions)

    def run(self) -> None:
        self.consumer.subscribe(sorted(self.targets))
        log.info("es_sink: %s", {t: s.target for t, s in self.targets.items()})
        last_log = datetime.now(UTC)
        while not self.should_stop():
            batch = self.consumer.poll(timeout_ms=self.cfg.poll_timeout_ms, max_records=self.cfg.max_poll_records)
            msgs = [m for ms in batch.values() for m in ms]
            if msgs:
                self.write(msgs)
            if self.indexed and (datetime.now(UTC) - last_log).total_seconds() >= 60:
                log.info("indexed %s", dict(self.indexed))
                self.indexed.clear()
                last_log = datetime.now(UTC)
        self.consumer.close()
        log.info("es_sink stopped")
