"""Kafka: tên topic, đóng gói message và kết nối (kafka-python, Kafka 4.x KRaft)."""

from __future__ import annotations

import datetime as dt
import json

WS_TOPICS = (
    "dnse.tick",
    "dnse.quote",
    "dnse.index",
    "dnse.secdef",
    "dnse.foreign",
    "dnse.ohlc",
    "dnse.expected",
    "dnse.session",
)
REST_TOPICS = ("dnse.bars", "dnse.refs", "dnse.instruments", "dnse.sectors")
NEWS_TOPICS = ("news.raw", "news.tagged")
ML_TOPICS = ("predictions",)
ALERT_TOPICS = ("alerts",)
ALL_TOPICS = WS_TOPICS + REST_TOPICS + NEWS_TOPICS + ML_TOPICS + ALERT_TOPICS
TOPIC_BY_TYPE = {
    "t": "dnse.tick",
    "te": "dnse.tick",
    "q": "dnse.quote",
    "mi": "dnse.index",
    "sd": "dnse.secdef",
    "f": "dnse.foreign",
    "b": "dnse.ohlc",
    "bc": "dnse.ohlc",
    "e": "dnse.expected",
    "s": "dnse.session",
}


def envelope(data: dict, source: str, received_at: str | None = None, **extra) -> dict:
    return {"source": source, "received_at": received_at or dt.datetime.now(dt.UTC).isoformat(), "data": data, **extra}


def message_key(data: dict) -> str:
    return str(data.get("symbol") or data.get("indexName") or data.get("tscProdGrpId") or "_")


def encode(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, default=str).encode("utf-8")


def decode(raw: bytes) -> dict:
    return json.loads(raw.decode("utf-8"))


def ops_alert(producer, source: str, text: str) -> None:
    """Cảnh báo vận hành (lỗi feed, dead-letter, hạn mức) -> topic alerts, kênh #data-ops."""
    at = dt.datetime.now(dt.UTC)
    producer.send(
        "alerts",
        key=source,
        value={
            "_id": f"ops:{source}:{at.isoformat()}",
            "type": f"ops.{source}",
            "title": text,
            "channel": "data-ops",
            "at": at.isoformat(),
        },
    )


def producer(cfg):
    from kafka import KafkaProducer

    return KafkaProducer(
        bootstrap_servers=cfg.kafka_bootstrap,
        acks="all",
        linger_ms=20,
        retries=10,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=encode,
    )


def consumer(cfg, group: str, topics):
    from kafka import KafkaConsumer

    return KafkaConsumer(
        *topics,
        bootstrap_servers=cfg.kafka_bootstrap,
        group_id=group,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        max_poll_records=1000,
    )
