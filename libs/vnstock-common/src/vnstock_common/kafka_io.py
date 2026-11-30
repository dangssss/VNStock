"""Contract-aware Kafka producing: every record is validated against its dataset contract before it is sent.

    router = ContractRouter(kafka_producer, producer_name="pipelines/ingestion/producer_dnse")
    router.send("bronze.dnse_tick", key="FPT", record={...})   # → dnse.tick.v1, or ops.deadletter.v1 if invalid

- The topic comes from the dataset contract (``spec.topic``) and must be registered in contracts/topics.yaml,
  so code cannot invent topics.
- Invalid records go to the dead-letter topic with the validation errors; the stream never stops on bad data.
- ``producer`` is anything with ``send(topic, key=..., value=...)`` (kafka-python KafkaProducer, a test fake…),
  so this module does not depend on a Kafka client library.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import UTC, datetime
from typing import Any, Protocol

from jsonschema import Draft202012Validator

from vnstock_common.contracts import ContractRegistry, dataset_json_schema, load_registry

log = logging.getLogger(__name__)
DEADLETTER_TOPIC = "ops.deadletter.v1"


class Producer(Protocol):
    def send(self, topic: str, key: Any = None, value: Any = None) -> Any: ...


class ContractRouter:
    def __init__(
        self,
        producer: Producer,
        producer_name: str,
        registry: ContractRegistry | None = None,
        deadletter_topic: str = DEADLETTER_TOPIC,
    ) -> None:
        self.producer = producer
        self.producer_name = producer_name
        self.registry = registry or load_registry()
        self.deadletter_topic = deadletter_topic
        topics = self.registry.topics()
        if deadletter_topic not in topics:
            raise ValueError(f"dead-letter topic '{deadletter_topic}' is not declared in contracts/topics.yaml")
        self._routes: dict[str, tuple[str, Draft202012Validator]] = {}
        self.sent: Counter[str] = Counter()
        self.rejected: Counter[str] = Counter()

    def route(self, dataset: str) -> tuple[str, Draft202012Validator]:
        if dataset not in self._routes:
            contract = self.registry.dataset(dataset)
            topic = contract.spec.get("topic")
            if not topic or topic not in self.registry.topics():
                raise ValueError(f"dataset '{dataset}' has no registered Kafka topic")
            self._routes[dataset] = (topic, Draft202012Validator(dataset_json_schema(contract)))
        return self._routes[dataset]

    def errors(self, dataset: str, record: dict[str, Any]) -> list[str]:
        _, validator = self.route(dataset)
        return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in validator.iter_errors(record)]

    def send(self, dataset: str, key: str | None, record: dict[str, Any]) -> bool:
        """Send ``record`` to the dataset's topic. Returns False when it was dead-lettered instead."""
        topic, _ = self.route(dataset)
        if errors := self.errors(dataset, record):
            self.rejected[topic] += 1
            if self.rejected[topic] in (1, 10, 100) or self.rejected[topic] % 1000 == 0:
                log.warning("contract violation #%d on %s: %s", self.rejected[topic], topic, errors[:3])
            self.producer.send(
                self.deadletter_topic,
                key=topic,
                value={
                    "source_topic": topic,
                    "dataset": dataset,
                    "producer": self.producer_name,
                    "errors": errors[:20],
                    "payload": record,
                    "at": datetime.now(UTC).isoformat(),
                },
            )
            return False
        self.producer.send(topic, key=key, value=record)
        self.sent[topic] += 1
        return True

    def take_counts(self) -> dict[str, dict[str, int]]:
        """Counts since the last call (for periodic throughput logs)."""
        out = {"sent": dict(self.sent), "rejected": dict(self.rejected)}
        self.sent.clear()
        self.rejected.clear()
        return out
