"""hdfs-sink (consumer group hdfs-sink): MỌI topic Kafka -> Parquet bất biến trong master dataset.

    <LAKE_URI>/master/<topic>/dt=<ngày nạp, giờ VN>/part-<partition>-<offset đầu>-<offset cuối>.parquet

Chia theo NGÀY NẠP (không theo ngày của dữ liệu): nạp 14 năm nến lịch sử vẫn chỉ ra vài file mỗi lô, thay vì hàng
trăm nghìn file nhỏ mà HDFS và Spark xử lý rất kém. Thời điểm của dữ liệu nằm trong cột event_time.

Lô 50.000 bản ghi hoặc 120 giây · ghi file tạm rồi đổi tên · chỉ commit offset sau khi ghi xong (at-least-once).
Kafka giao lại sau sự cố thì một bản ghi có thể nằm ở hai file: mỗi dòng mang (topic, partition, offset) để khử trùng
khi đọc, và Spark batch còn khử trùng nến theo khóa nghiệp vụ (mã + thời điểm, bản nạp mới nhất thắng).
"""

from __future__ import annotations

import io
import json
import logging
import time
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

from . import bus
from .timeutil import now, parse_time, session_date

log = logging.getLogger("vnstock.hdfs_sink")
SCHEMA = pa.schema(
    [
        ("topic", pa.string()),
        ("partition", pa.int32()),
        ("offset", pa.int64()),
        ("key", pa.string()),
        ("symbol", pa.string()),
        ("event_time", pa.timestamp("us", tz="UTC")),
        ("received_at", pa.string()),
        ("source", pa.string()),
        ("ingest_time", pa.timestamp("us", tz="UTC")),
        ("payload", pa.string()),
        ("extra", pa.string()),
    ]
)


def to_row(msg) -> dict:
    try:
        env = bus.decode(msg.value)
    except Exception:
        env = {"data": {"_unparsed": (msg.value or b"").decode("utf-8", "replace")}}
    data = env.get("data") if isinstance(env.get("data"), dict) else {}
    t = parse_time(data.get("time") or data.get("transactTime") or data.get("date"), parse_time(env.get("received_at")))
    extra = {k: v for k, v in env.items() if k not in ("data", "source", "received_at")}
    return {
        "topic": msg.topic,
        "partition": msg.partition,
        "offset": msg.offset,
        "key": msg.key.decode("utf-8", "replace") if isinstance(msg.key, bytes) else msg.key,
        "symbol": data.get("symbol") or data.get("indexName"),
        "event_time": t,
        "received_at": env.get("received_at"),
        "source": env.get("source"),
        "ingest_time": now(),
        "payload": json.dumps(data, ensure_ascii=False, default=str),
        "extra": json.dumps(extra, ensure_ascii=False, default=str) if extra else None,
    }


class HdfsSink:
    def __init__(
        self, lake, consumer, max_records: int = 50_000, max_seconds: float = 120, clock=time.monotonic, ops=None
    ):
        self.lake, self.consumer, self.max_records, self.max_seconds, self.clock = (
            lake,
            consumer,
            max_records,
            max_seconds,
            clock,
        )
        self.ops = ops  # hàm gửi cảnh báo vận hành (#data-ops)
        self.buffer: list = []
        self.started = clock()
        self.files_written = 0

    def add(self, records) -> None:
        if not self.buffer:
            self.started = self.clock()
        self.buffer.extend(records)

    def due(self) -> bool:
        return bool(self.buffer) and (
            len(self.buffer) >= self.max_records or self.clock() - self.started >= self.max_seconds
        )

    def flush(self) -> list[str]:
        groups = defaultdict(list)
        day = session_date(now())
        for msg in self.buffer:
            row = to_row(msg)
            groups[(row["topic"], day, row["partition"])].append(row)
        written = []
        for (topic, day, part), rows in sorted(groups.items()):
            rows.sort(key=lambda r: r["offset"])
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), buf, compression="snappy")
            rel = f"master/{topic}/dt={day}/part-{part}-{rows[0]['offset']:012d}-{rows[-1]['offset']:012d}.parquet"
            written.append(self.lake.write(rel, buf.getvalue()))
        self.consumer.commit()  # chỉ commit khi mọi file đã ghi xong
        log.info("Ghi %d bản ghi vào %d file", len(self.buffer), len(written))
        self.files_written += len(written)
        self.buffer = []
        return written

    def run(self, stop=lambda: False) -> None:
        while not stop():
            batches = self.consumer.poll(timeout_ms=1000, max_records=5000)
            self.add([m for msgs in batches.values() for m in msgs])
            if self.due():
                try:
                    self.flush()
                except Exception as exc:  # chưa commit: lô này sẽ được ghi lại
                    log.error("Ghi master dataset lỗi: %s", exc)
                    if self.ops:
                        self.ops("hdfs-sink", f"Ghi master dataset lỗi, sẽ thử lại: {exc}")
                    time.sleep(10)


def main() -> None:
    from . import config
    from .lake import open_lake

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config.load()
    producer = bus.producer(cfg)
    HdfsSink(
        open_lake(cfg),
        bus.consumer(cfg, "hdfs-sink", bus.ALL_TOPICS),
        ops=lambda source, text: bus.ops_alert(producer, source, text),
    ).run()


if __name__ == "__main__":
    main()
