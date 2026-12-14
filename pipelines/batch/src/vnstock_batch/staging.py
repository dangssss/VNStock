"""Môi trường staging (docs/runbook/staging-demo.md): chụp snapshot lake → Parquet, nạp lại, phát lại tick.

    python -m vnstock_batch.staging snapshot --out data/staging [--years 4] [--tick-date 2026-11-26]   # trên lake thật
    python -m vnstock_batch.staging restore --src data/staging                                         # vào lake demo
    python -m vnstock_batch.staging replay --src data/staging [--speed 5] [--from-time 09:15] [--loop]

``replay`` gửi tick/index của một phiên cũ vào Kafka như đang diễn ra *bây giờ* (dời ``time``/``trade_date`` về
hôm nay, ``event_id`` thêm hậu tố lượt phát). Chỉ chạy khi ``VNSTOCK_ENV=staging`` (``make stg-*``): tick giả
không bao giờ vào lake dev/prod.
"""

from __future__ import annotations

import heapq
import json
import logging
import os
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

log = logging.getLogger("vnstock_batch.staging")
VN = ZoneInfo("Asia/Ho_Chi_Minh")
PRODUCER = "pipelines/batch/staging"
EXTRA = "_extra"

# file Parquet ↔ dataset; ``restore`` ghi lại các bảng lake mà staging cần (streaming: sector_map; ML: bars_1d)
LAKE_TABLES = {"bars_1d": "gold.bars_1d", "sector_map": "silver.sector_map"}
STREAMS = {"ticks": ("bronze.dnse_tick", "time"), "index": ("bronze.dnse_index", "transactTime")}


# ── snapshot / restore ────────────────────────────────────────────────────────────────────────────────────────
def _uri(settings: dict, registry: Any, name: str) -> str:
    from vnstock_batch import lake

    return lake.dataset_uri(settings, registry.dataset(name))


def busiest_tick_date(settings: dict, registry: Any) -> date:
    """Ngày có nhiều tick nhất trong bronze (một phiên đầy đủ để phát lại)."""
    from deltalake import DeltaTable
    from deltalake.exceptions import TableNotFoundError

    from vnstock_batch import lake

    no_ticks = (
        "Chưa có tick trong bronze.dnse_tick — cần một phiên giao dịch thật (09:00–15:00): "
        "chạy `make up-de-ingest` qua trọn phiên rồi `make stg-snapshot` lại"
    )
    try:
        dt = DeltaTable(_uri(settings, registry, "bronze.dnse_tick"), storage_options=lake.storage_options(settings))
    except TableNotFoundError:
        raise SystemExit(no_ticks) from None
    days = dt.to_pyarrow_dataset().to_table(columns=["trade_date"])
    counts = days.group_by("trade_date").aggregate([([], "count_all")])
    if counts.num_rows == 0:
        raise SystemExit(no_ticks)
    best = max(counts.to_pylist(), key=lambda r: r["count_all"])
    return best["trade_date"]


def snapshot(settings: dict, registry: Any, out: Path, years: float, tick_date: date | None) -> dict[str, int]:
    from vnstock_batch import lake

    opts = lake.storage_options(settings)
    out.mkdir(parents=True, exist_ok=True)
    since = date.today() - timedelta(days=int(years * 365.25))
    tick_date = tick_date or busiest_tick_date(settings, registry)
    reads = {
        "bars_1d": ("gold.bars_1d", [("year", ">=", since.year), ("trade_date", ">=", since)]),
        "sector_map": ("silver.sector_map", None),
        "ticks": ("bronze.dnse_tick", [("trade_date", "=", tick_date)]),
        "index": ("bronze.dnse_index", [("trade_date", "=", tick_date)]),
    }
    done = {}
    for fname, (name, filters) in reads.items():
        table = lake.read_table(_uri(settings, registry, name), opts, filters)
        if fname in STREAMS:  # bỏ bản trùng (bronze nạp lại/backfill) + sắp theo giờ: replay đọc file theo lô
            table = _distinct(table, "event_id").sort_by(STREAMS[fname][1])
        pq.write_table(table, out / f"{fname}.parquet", compression="zstd")
        done[fname] = table.num_rows
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "tick_date": tick_date.isoformat(),
                "since": since.isoformat(),
                "rows": done,
                "at": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
    )
    return done


def _distinct(table: pa.Table, key: str) -> pa.Table:
    """Dòng đầu tiên của mỗi ``key`` (giữ thứ tự gốc)."""
    idx = pa.array(range(table.num_rows), pa.int64())
    mins = table.select([key]).append_column("_i", idx).group_by(key, use_threads=False).aggregate([("_i", "min")])
    keep = mins["_i_min"]
    return table.take(pc.take(keep, pc.sort_indices(keep)))


def restore(settings: dict, registry: Any, src: Path) -> dict[str, int]:
    """Ghi đè bars_1d + sector_map vào lake hiện tại (lake staging) theo partition của contract."""
    from deltalake import write_deltalake

    from vnstock_batch import lake

    done = {}
    for fname, name in LAKE_TABLES.items():
        table = pq.read_table(src / f"{fname}.parquet")
        parts = registry.dataset(name).spec["storage"].get("partition_by") or None
        write_deltalake(
            _uri(settings, registry, name),
            table,
            mode="overwrite",
            partition_by=parts,
            schema_mode="overwrite",
            name=name,
            storage_options=lake.storage_options(settings),
        )
        done[name] = table.num_rows
    return done


# ── replay ────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Event:
    at: datetime  # thời điểm gốc (UTC) — để sắp xếp và giãn nhịp
    dataset: str
    record: dict


def load_events(src: Path, from_time: str | None) -> Iterator[Event]:
    """Tick + index của snapshot theo thời gian gốc, đọc dần (một phiên ~600k tick: không giữ hết dạng dict).

    Bỏ phần trước ``from_time`` (giờ VN, vd 09:15) và bản trùng ``event_id`` (bronze nạp lại/backfill).
    """
    seen: set[str] = set()
    streams = [_stream(src, fname, dataset, ts_col, from_time) for fname, (dataset, ts_col) in STREAMS.items()]
    for e in heapq.merge(*streams, key=lambda e: e.at):
        if e.record["event_id"] not in seen:
            seen.add(e.record["event_id"])
            yield e


def _stream(src: Path, fname: str, dataset: str, ts_col: str, from_time: str | None) -> Iterator[Event]:
    """File đã sắp theo ``ts_col`` (snapshot) → đọc từng lô 5000 dòng, RAM không phụ thuộc độ dài phiên."""
    cut = None
    for batch in pq.ParquetFile(src / f"{fname}.parquet").iter_batches(batch_size=5000):
        for row in batch.to_pylist():
            at = _utc(row[ts_col])
            if cut is None:
                hh, mm = map(int, (from_time or "00:00").split(":"))
                cut = at.astimezone(VN).replace(hour=hh, minute=mm, second=0, microsecond=0)
            if at < cut:
                continue
            extra = json.loads(row.pop(EXTRA) or "{}") if EXTRA in row else {}
            yield Event(at, dataset, {**{k: v for k, v in extra.items() if k != "_raw"}, **row})


def _utc(v: datetime) -> datetime:
    return v.replace(tzinfo=UTC) if v.tzinfo is None else v.astimezone(UTC)


def shift(e: Event, origin: datetime, start: datetime, speed: float, lap: int) -> dict:
    """Bản ghi như xảy ra lúc ``start + (gốc - origin)/speed``: dời mọi timestamp, trade_date = hôm nay (VN)."""
    now_like = start + (e.at - origin) / speed
    delta = now_like - e.at
    out = {}
    for k, v in e.record.items():
        if isinstance(v, datetime):
            v = _utc(v) + delta
        if isinstance(v, datetime | date):
            v = v.isoformat()
        out[k] = v
    out["trade_date"] = now_like.astimezone(VN).date().isoformat()
    out["ingest_time"] = now_like.isoformat()
    out["event_id"] = f"{e.record['event_id']}~replay{lap}"
    return out


def paced(events: Iterable[Event], speed: float, lap: int, clock=time.monotonic, sleep=time.sleep) -> Iterator[tuple]:
    """(dataset, key, record) đúng nhịp gốc chia ``speed``."""
    origin = start = t0 = None
    for e in events:
        if origin is None:
            origin, start, t0 = e.at, datetime.now(UTC), clock()
        wait = (e.at - origin).total_seconds() / speed - (clock() - t0)
        if wait > 0:
            sleep(wait)
        rec = shift(e, origin, start, speed, lap)
        yield e.dataset, rec.get("symbol") or rec.get("index_name"), rec


def replay(settings: dict, registry: Any, src: Path, speed: float, from_time: str | None, loop: bool) -> int:
    if settings.get("env") != "staging":
        raise SystemExit("replay chỉ chạy với VNSTOCK_ENV=staging — tick giả không được vào lake dev/prod")
    from vnstock_batch.kafka_util import json_producer
    from vnstock_common.kafka_io import ContractRouter

    producer = json_producer(settings, "staging-replay")
    router = ContractRouter(producer, PRODUCER, registry)
    log.info("replay %s, x%s, từ %s", src, speed, from_time or "đầu phiên")
    lap, sent = 0, 0
    while True:
        for i, (dataset, key, rec) in enumerate(paced(load_events(src, from_time), speed, lap), 1):
            sent += router.send(dataset, key, rec)
            if i % 5000 == 0:
                producer.flush()
                log.info("lượt %d: %d sự kiện", lap, i)
        producer.flush()
        lap += 1
        if not loop:
            return sent


def main(argv: list[str] | None = None) -> int:
    import argparse

    from vnstock_common.contracts import load_registry
    from vnstock_common.logs import setup_logging
    from vnstock_common.settings import load_settings

    p = argparse.ArgumentParser(prog="vnstock_batch.staging", description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["snapshot", "restore", "replay"])
    p.add_argument("--out", "--src", dest="dir", type=Path, default=Path("/snapshot"))
    p.add_argument("--years", type=float, default=4)
    p.add_argument("--tick-date", type=date.fromisoformat)
    p.add_argument("--speed", type=float, default=float(os.getenv("REPLAY_SPEED", "5")))
    p.add_argument("--from-time", default=os.getenv("REPLAY_FROM", "09:15"))
    p.add_argument("--loop", action="store_true")
    args = p.parse_args(argv)
    settings, registry = load_settings(), load_registry()
    setup_logging(settings, "vnstock_batch.staging")
    if args.cmd == "snapshot":
        result: Any = snapshot(settings, registry, args.dir, args.years, args.tick_date)
    elif args.cmd == "restore":
        result = restore(settings, registry, args.dir)
    else:
        result = {"sent": replay(settings, registry, args.dir, args.speed, args.from_time, args.loop)}
    log.info("%s: %s", args.cmd, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
