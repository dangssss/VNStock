"""producer-dnse: đưa dữ liệu WebSocket DNSE vào Kafka dnse.* theo một trong ba cách.

    python -m vnstock.producer follow --dir /crawl        (mặc định) đọc tiếp file mà `dnse_crawl.ws --treo` đang ghi
    python -m vnstock.producer live                       tự kết nối DNSE (cần DNSE_API_KEY/SECRET
                                                         trong .env của hệ thống)
    python -m vnstock.producer replay --dir /crawl        phát lại data/raw/ws/** đã crawl (--speed 10 = nhanh 10 lần)

Chỉ dùng MỘT nơi kết nối WebSocket tới DNSE (crawler treo HOẶC live), vì DNSE giới hạn 10 kết nối mỗi khóa.

Live: tối đa DNSE_STREAM_BUDGET stream (kênh x mã) mỗi kết nối, DNSE_MAX_CONNECTIONS kết nối.
REALTIME_SCOPE=market (mặc định): kênh tick cho mọi cổ phiếu (1 stream/mã, khoảng 1.519 mã) + các kênh chi tiết cho
tập mã theo dõi (watchlist ∪ VN30 ∪ Top KLGD, tính lại mỗi 60 s). REALTIME_SCOPE=tracked: chỉ tập mã theo dõi.
Gắn giá tham chiếu và % thay đổi vào tick, mất kết nối thì thử lại 1 -> 60 s.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import heapq
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from dnse_crawl.ws import build_plan, run_plan_connection  # noqa: F401  (dùng chung với dnse-crawler)

from . import bus
from .fields import num
from .timeutil import now, session_date

log = logging.getLogger("vnstock.producer")
DEFAULT_CHANNELS = "tick,top_price,foreign,secdef,expected,ohlc_closed"


def enrich(env: dict, refs: dict) -> dict:
    d = env["data"]
    ref, price = refs.get(d.get("symbol")), num(d.get("matchPrice"))
    if ref and price is not None:
        env["ref_price"] = ref
        env["pct_change"] = round((price / ref - 1) * 100, 3)
    return env


class KafkaWriter:
    """Thay RawWriter của dnse_crawl.ws: mỗi message WebSocket -> topic theo loại (T), key = mã."""

    def __init__(self, publisher, refs=lambda: {}, source: str = "ws"):
        self.publisher, self.refs, self.source = publisher, refs, source
        self.counts: Counter = Counter()

    def write(self, conn, data: dict, received_at: str | None = None) -> None:
        topic = bus.TOPIC_BY_TYPE.get(str(data.get("T")))
        if not topic:
            return
        env = bus.envelope(data, self.source, received_at)
        if topic == "dnse.tick":
            enrich(env, self.refs())
        self.publisher.send(topic, key=bus.message_key(data), value=env)
        self.counts[topic] += 1

    def flush(self) -> None:
        self.publisher.flush()

    def close(self) -> None:
        self.publisher.flush()


class RefCache:
    def __init__(self, db, ttl: float = 60):
        self.db, self.ttl, self.value, self.at = db, ttl, {}, 0.0

    def __call__(self) -> dict:
        if self.db is not None and time.monotonic() - self.at > self.ttl:
            self.value, self.at = load_refs(self.db), time.monotonic()
        return self.value


def load_refs(db) -> dict:
    """Giá tham chiếu hôm nay: secdef chính thức (rt_refs) > batch_refs > giá đóng cửa phiên trước."""
    refs = {d["_id"]: d["close"] for d in db.batch_snapshot.find({}, {"close": 1}) if d.get("close")}
    refs.update({d["_id"]: d["ref"] for d in db.batch_refs.find({}, {"ref": 1}) if d.get("ref")})
    today = session_date(now())
    refs.update({d["_id"]: d["ref"] for d in db.rt_refs.find({"date": today}, {"ref": 1}) if d.get("ref")})
    return refs


def ws_files(root: Path) -> list[Path]:
    for pattern in ("raw/ws/*/dt=*/*.jsonl", "ws/*/dt=*/*.jsonl"):
        files = sorted(root.glob(pattern))
        if files:
            return files
    return []


def _lines(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row.get("data"), dict):
                yield row.get("received_at") or "", row["data"]


def replay(root: str | Path, writer: KafkaWriter, speed: float = 0.0, sleep=time.sleep) -> Counter:
    """Phát lại theo đúng thứ tự received_at (gộp nhiều file đã sắp sẵn); speed > 0 giữ nhịp thời gian thật / speed."""
    files = ws_files(Path(root))
    if not files:
        log.warning(
            "Không có dữ liệu WebSocket đã crawl trong %s (chạy dnse_crawl.ws trong giờ giao dịch trước).", root
        )
        return writer.counts
    prev = None
    for received_at, data in heapq.merge(*(_lines(f) for f in files), key=lambda x: x[0]):
        if speed > 0 and prev and received_at:
            gap = (dt.datetime.fromisoformat(received_at) - dt.datetime.fromisoformat(prev)).total_seconds() / speed
            if gap > 0:
                sleep(min(gap, 5))
        prev = received_at or prev
        writer.write(0, data, received_at)
    writer.close()
    log.info("Đã phát lại %s message: %s", sum(writer.counts.values()), dict(writer.counts))
    return writer.counts


def market_symbols(db) -> list[str]:
    """Mọi cổ phiếu (mã 3 ký tự), thanh khoản cao trước: thiếu ngân sách stream thì bỏ mã kém thanh khoản nhất."""
    value = {d["_id"]: d.get("value_1d") or 0 for d in db.batch_snapshot.find({}, {"value_1d": 1})}
    syms = [d["_id"] for d in db.instruments.find({}, {"_id": 1}) if len(d["_id"]) == 3] or list(value)
    return sorted(syms, key=lambda s: (-value.get(s, 0), s))


def follow(
    root: str | Path, writer: KafkaWriter, db=None, poll: float = 1.0, stop=lambda: False, sleep=time.sleep, day=None
) -> Counter:
    """Đọc tiếp (giống tail -f) các file JSONL mà dnse-crawler --treo đang ghi cho phiên hôm nay,
    đẩy dòng mới vào Kafka.
    Vị trí đã đọc lưu ở ingest_state nên khởi động lại không gửi trùng; dòng chưa ghi xong thì chờ vòng sau."""
    root = Path(root)
    state = db.ingest_state if db is not None else None
    offsets: dict[str, int] = {}
    if state is not None:
        offsets = {d["_id"][len("follow:") :]: d.get("pos", 0) for d in state.find({"_id": {"$regex": "^follow:"}})}
    announced = None
    while not stop():
        today = day() if day else session_date(now())
        if today != announced:
            log.info("Đang đọc tiếp %s/raw/ws/*/dt=%s/*.jsonl", root, today)
            announced = today
        sent = 0
        for f in sorted(root.glob(f"raw/ws/*/dt={today}/*.jsonl")):
            key, size = str(f), f.stat().st_size
            pos = offsets.get(key, 0)
            if size < pos:  # file bị tạo lại: đọc từ đầu
                pos = 0
            if size == pos:
                continue
            with f.open("rb") as fh:
                fh.seek(pos)
                chunk = fh.read(size - pos)
            end = chunk.rfind(b"\n")
            if end < 0:
                continue  # dòng đầu tiên còn đang ghi dở
            for line in chunk[:end].splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row.get("data"), dict):
                    writer.write(0, row["data"], row.get("received_at"))
                    sent += 1
            offsets[key] = pos + end + 1
            if state is not None:
                state.replace_one(
                    {"_id": f"follow:{key}"}, {"_id": f"follow:{key}", "pos": offsets[key], "at": now()}, upsert=True
                )
        if sent:
            writer.flush()
        sleep(poll)
    return writer.counts


async def live(cfg, db, writer: KafkaWriter, channels: list[str], refresh: int = 60) -> None:
    from .tracked import tracked_symbols

    ws_cfg = SimpleNamespace(api_key=cfg.dnse_api_key, api_secret=cfg.dnse_api_secret, ws_url=cfg.dnse_ws_url)
    scope = cfg.realtime_scope

    def current():
        return tracked_symbols(db, cfg), (market_symbols(db) if scope == "market" else [])

    while True:
        tracked, market = current()
        if not tracked and not market:
            log.warning("Chưa có danh mục mã (cần ds-jobs nạp dữ liệu crawl trước), thử lại sau %d s", refresh)
            await asyncio.sleep(refresh)
            continue
        plans, dropped = build_plan(market, tracked, channels, cfg.indexes, cfg.stream_budget, cfg.max_connections)
        log.info(
            "Realtime (%s): tick %d mã, kênh chi tiết %d mã theo dõi, %d kết nối%s",
            scope,
            len(set(market) | set(tracked)),
            len(tracked),
            len(plans),
            f", thiếu ngân sách nên bỏ {len(dropped)} stream" if dropped else "",
        )
        stop = asyncio.Event()
        tasks = [
            asyncio.create_task(run_plan_connection(i, ws_cfg, writer, plan, cfg.indexes if i == 0 else [], stop))
            for i, plan in enumerate(plans)
        ]
        while True:  # tập mã đổi thì kết nối lại với phân bổ mới
            await asyncio.sleep(refresh)
            if current() != (tracked, market):
                log.info("Tập mã thay đổi, kết nối lại")
                stop.set()
                await asyncio.gather(*tasks, return_exceptions=True)
                break


def main(argv=None) -> int:
    from . import config
    from . import db as dbm

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("live")
    p = sub.add_parser("replay")
    p.add_argument("--dir")
    p.add_argument("--speed", type=float, default=0.0)
    p = sub.add_parser("follow")
    p.add_argument("--dir")
    p.add_argument("--poll", type=float, default=1.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config.load()
    db = dbm.connect(cfg)
    writer = KafkaWriter(
        bus.producer(cfg), RefCache(db), source={"live": "ws", "follow": "crawl"}.get(args.cmd, "replay")
    )
    if args.cmd == "replay":
        replay(args.dir or cfg.crawl_dir, writer, args.speed)
        return 0
    if args.cmd == "follow":
        follow(args.dir or cfg.crawl_dir, writer, db=db, poll=args.poll)
        return 0
    if not (cfg.dnse_api_key and cfg.dnse_api_secret):
        log.error("Thiếu DNSE_API_KEY/DNSE_API_SECRET: producer-dnse chờ (không khởi động lại liên tục).")
        while True:
            time.sleep(3600)
    channels = [c.strip() for c in os.environ.get("DNSE_CHANNELS", DEFAULT_CHANNELS).split(",") if c.strip()]
    asyncio.run(live(cfg, db, writer, channels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
