"""Kafka producer factory shared by every ingestion collector (settings: kafka.*)."""

from __future__ import annotations

import json
from typing import Any

from kafka import KafkaProducer
from kafka.serializer import Serializer


class KeySerializer(Serializer):
    def serialize(self, topic: str, headers: Any, data: str | None) -> bytes | None:
        return data.encode() if data is not None else None


class JsonSerializer(Serializer):
    def serialize(self, topic: str, headers: Any, data: Any) -> bytes:
        return json.dumps(data, ensure_ascii=False, default=str).encode()


def kafka_producer(settings: dict, client: str, **overrides: Any) -> KafkaProducer:
    k = settings["kafka"]
    options: dict[str, Any] = {
        "bootstrap_servers": k["bootstrap"],
        "client_id": f"{k['client_id_prefix']}-{client}",
        "key_serializer": KeySerializer(),
        "value_serializer": JsonSerializer(),
        "acks": k["producer"]["acks"],
        "linger_ms": k["producer"]["linger_ms"],
        "compression_type": k["producer"].get("compression"),
    }
    return KafkaProducer(**(options | overrides))
