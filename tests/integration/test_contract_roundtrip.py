"""Integration: a message produced to a registered topic passes its dataset contract.

Needs Kafka up (`make up-core && make topics`). Skipped in CI (`-m "not integration"`).
"""

import json
import os

import pytest

from vnstock_common.contracts import load_registry, record_errors

pytestmark = pytest.mark.integration


def test_tick_roundtrip_through_kafka():
    kafka = pytest.importorskip("kafka")
    bootstrap = os.getenv("VNSTOCK__KAFKA__BOOTSTRAP", "127.0.0.1:9094")
    reg = load_registry()
    ds = reg.dataset("bronze.dnse_tick")
    msg = {
        "event_id": "it-test-1",
        "msg_type": "t",
        "symbol": "TST",
        "matchPrice": 10.5,
        "time": "2026-12-01T02:00:00Z",
        "ingest_time": "2026-12-01T02:00:00.100Z",
        "trade_date": "2026-12-01",
    }
    assert record_errors(ds, msg) == []

    producer = kafka.KafkaProducer(bootstrap_servers=bootstrap, value_serializer=lambda v: json.dumps(v).encode())
    producer.send(ds.spec["topic"], key=b"TST", value=msg).get(timeout=10)
    producer.close()
