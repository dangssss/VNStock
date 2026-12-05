"""rest-ingest + sector-loader: dữ liệu REST (nến, danh mục, giá tham chiếu) và phân ngành -> Kafka.

    python -m vnstock.rest_ingest bootstrap [--dir /crawl]   đẩy dữ liệu dnse-crawler đã lưu vào Kafka (chỉ phần mới)
    python -m vnstock.rest_ingest run                         chạy nền: quét thư mục crawl 10 phút/lần; có khóa DNSE
                                                              thì chốt nến ngày lúc 15:05 và lấy secdef lúc 8:01

Topic: dnse.bars (nến cổ phiếu và chỉ số) · dnse.instruments · dnse.refs (secdef) · dnse.sectors (sector-loader).
Với file nến, chỉ đẩy các nến mới hơn lần trước; trạng thái lưu ở STATE_DIR/rest_ingest.json.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import re
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from . import bus
from .fields import num
from .timeutil import TZ, local, now

log = logging.getLogger("vnstock.rest_ingest")
BAR_FIELDS = ("open", "high", "low", "close", "volume")


class JsonState:
    """Trạng thái nhỏ trong một file JSON (ghi tạm rồi đổi tên); cũng là bộ đếm hạn mức cho DnseRest."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}

    def today(self) -> str:
        return local(now()).date().isoformat()

    def save_state(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def raw(self, *args, **kwargs) -> None:  # DnseRest gọi store.raw(): dữ liệu đã đi thẳng vào Kafka
        pass


class Publisher:
    def __init__(self, producer, source: str):
        self.producer, self.source = producer, source
        self.counts: Counter = Counter()

    def send(self, topic: str, data: dict) -> None:
        self.producer.send(topic, key=bus.message_key(data), value=bus.envelope(data, self.source))
        self.counts[topic] += 1

    def flush(self) -> None:
        self.producer.flush()


def _rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        yield from csv.DictReader(fh)


def _sig(path: Path) -> list:
    st = path.stat()
    return [st.st_size, int(st.st_mtime)]


def publish_crawl(root: str | Path, pub: Publisher, state: JsonState) -> Counter:
    """Đẩy dữ liệu dnse-crawler (data/) vào Kafka. Nến: chỉ phần mới hơn lần trước; file khác: đẩy lại khi file đổi."""
    root, before = Path(root), Counter(pub.counts)
    seen = state.state.setdefault("files", {})
    marks = state.state.setdefault("bars", {})

    def changed(path: Path) -> bool:
        sig = _sig(path)
        if seen.get(str(path)) == sig:
            return False
        seen[str(path)] = sig
        return True

    inst = root / "instruments.csv"
    if inst.is_file() and changed(inst):
        for r in _rows(inst):
            if r.get("symbol"):
                pub.send("dnse.instruments", {**r, "symbol": r["symbol"].strip().upper()})
    for f in sorted(root.glob("instruments_*.csv")):
        if changed(f):
            basket = f.stem.split("_", 1)[1].upper()
            for r in _rows(f):
                if r.get("symbol"):
                    pub.send("dnse.instruments", {**r, "symbol": r["symbol"].strip().upper(), "basket": basket})
    for folder, bar_type in (("ohlc", "STOCK"), ("ohlc_index", "INDEX")):
        base = root / folder
        if not base.is_dir():
            continue
        for res_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for f in sorted(res_dir.glob("*.csv")):
                if not changed(f):
                    continue
                last = marks.get(str(f), -1)
                newest = last
                for r in _rows(f):
                    t = int(float(r.get("time") or -1))
                    if t <= last:
                        continue
                    newest = max(newest, t)
                    pub.send(
                        "dnse.bars",
                        {
                            "symbol": (r.get("symbol") or f.stem).strip().upper(),
                            "bar_type": bar_type,
                            "resolution": r.get("resolution") or res_dir.name,
                            "time": t,
                            **{k: num(r.get(k)) for k in BAR_FIELDS},
                        },
                    )
                marks[str(f)] = newest
    sec = root / "secdef"
    for f in sorted(sec.glob("secdef_*.csv")) if sec.is_dir() else []:
        m = re.match(r"secdef_(\d{4}-\d{2}-\d{2})", f.stem)
        if m and changed(f):
            for r in _rows(f):
                if r.get("symbol"):
                    pub.send("dnse.refs", {**r, "symbol": r["symbol"].strip().upper(), "date": m.group(1)})
    sectors = root / "sectors_dnse.csv"  # sector-loader
    if sectors.is_file() and changed(sectors):
        for r in _rows(sectors):
            pub.send("dnse.sectors", {k: v for k, v in r.items() if k})
    pub.flush()
    state.save_state()
    return pub.counts - before


def rest_client(cfg, state: JsonState):
    from dnse_crawl.api import DnseRest

    settings = SimpleNamespace(
        api_key=cfg.dnse_api_key,
        api_secret=cfg.dnse_api_secret,
        rest_url=cfg.dnse_rest_url,
        ohlc_per_hour=cfg.ohlc_per_hour,
        ohlc_daily_guard=cfg.ohlc_daily_guard,
        secdef_per_minute=cfg.secdef_per_minute,
        other_per_second=5,
    )
    return DnseRest(settings, state)


def stock_symbols(root: str | Path) -> list[str]:
    inst = Path(root) / "instruments.csv"
    return (
        sorted({r["symbol"].strip().upper() for r in _rows(inst) if len((r.get("symbol") or "").strip()) == 3})
        if inst.is_file()
        else []
    )


def close_snapshot(api, pub: Publisher, symbols: list[str]) -> int:
    """Sau phiên: 1 lượt OHLC 1D/mã cho hôm nay (khoảng 1.519 lượt) -> dnse.bars."""
    from dnse_crawl.api import ApiError
    from dnse_crawl.parse import ohlc_rows

    start = int(dt.datetime.combine(local(now()).date(), dt.time.min, TZ).timestamp())
    n = 0
    for sym in symbols:
        try:
            body = api.call(
                "ohlc",
                "get_ohlc",
                "STOCK",
                query={"symbol": sym, "resolution": "1D", "from": start, "to": int(now().timestamp())},
            )
        except ApiError as exc:
            if exc.status in (400, 404, 422):
                continue
            raise
        for r in ohlc_rows(body, sym, "1D"):
            pub.send(
                "dnse.bars",
                {
                    "symbol": sym,
                    "bar_type": "STOCK",
                    "resolution": "1D",
                    "time": r["time"],
                    **{k: num(r.get(k)) for k in BAR_FIELDS},
                },
            )
            n += 1
    pub.flush()
    api.store.save_state()
    return n


def refs_all(api, pub: Publisher, symbols: list[str]) -> int:
    """Giá tham chiếu/trần/sàn chính thức trong ngày (secdef, 15 lượt/phút, khoảng 100 phút) -> dnse.refs."""
    from dnse_crawl.api import ApiError
    from dnse_crawl.parse import records

    day, n = local(now()).date().isoformat(), 0
    for sym in symbols:
        try:
            body = api.call("secdef", "get_security_definition", sym)
        except ApiError as exc:
            if exc.status in (400, 404, 422):
                continue
            raise
        for r in records(body)[-1:]:
            pub.send("dnse.refs", {**r, "symbol": sym, "date": day})
            n += 1
    pub.flush()
    return n


class Scheduler:
    def __init__(self, cfg, pub: Publisher, state: JsonState, clock=now):
        self.cfg, self.pub, self.state, self.clock = cfg, pub, state, clock
        self.last: dict[str, object] = {}
        self.threads: dict[str, threading.Thread] = {}

    def due(self) -> list[str]:
        t = local(self.clock())
        today, jobs = t.date().isoformat(), []
        last_scan = self.last.get("crawl")
        if Path(self.cfg.crawl_dir).is_dir() and (
            last_scan is None or (self.clock() - last_scan).total_seconds() >= 600
        ):
            jobs.append("crawl")
        if self.cfg.dnse_api_key and self.cfg.dnse_api_secret and t.weekday() < 5:
            if t.time() >= dt.time(8, 1) and self.last.get("refs") != today:
                jobs.append("refs")
            if t.time() >= dt.time(15, 5) and self.last.get("close") != today:
                jobs.append("close")
        return jobs

    def run_due(self) -> list[str]:
        today = local(self.clock()).date().isoformat()
        for job in (jobs := self.due()):
            if job == "crawl":
                counts = publish_crawl(self.cfg.crawl_dir, self.pub, self.state)
                if counts:
                    log.info("Đã đẩy dữ liệu crawl vào Kafka: %s", dict(counts))
                self.last["crawl"] = self.clock()
                continue
            running = self.threads.get(job)
            if running and running.is_alive():
                continue
            fn = close_snapshot if job == "close" else refs_all
            api = rest_client(self.cfg, self.state)

            def work(fn=fn, api=api, job=job):
                try:
                    log.info("%s: %d bản ghi", job, fn(api, self.pub, stock_symbols(self.cfg.crawl_dir)))
                except Exception as exc:
                    log.warning("Job %s lỗi: %s", job, exc)

            self.threads[job] = threading.Thread(target=work, daemon=True)
            self.threads[job].start()
            self.last[job] = today
        return jobs


def main(argv=None) -> int:
    from . import config

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bootstrap")
    p.add_argument("--dir")
    sub.add_parser("run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = config.load()
    state = JsonState(Path(cfg.state_dir) / "rest_ingest.json")
    pub = Publisher(bus.producer(cfg), "crawl")
    if args.cmd == "bootstrap":
        print(dict(publish_crawl(args.dir or cfg.crawl_dir, pub, state)))
        return 0
    sched = Scheduler(cfg, pub, state)
    while True:
        sched.run_due()
        time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
