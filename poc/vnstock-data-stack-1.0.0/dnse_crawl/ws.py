"""Ghi lại dữ liệu WebSocket DNSE OpenAPI nguyên văn ra JSONL (master dataset cho tầng batch) · phiên bản 0.4.0

    python -m dnse_crawl.ws --treo --all                    TREO: chạy mãi, tự kết nối 8:45-15:05 mỗi ngày giao dịch,
                                                            tick toàn bộ cổ phiếu + kênh chi tiết cho VN30
    python -m dnse_crawl.ws --minutes 30                    VN30 + 5 chỉ số, kênh tick, top_price, foreign
    python -m dnse_crawl.ws --symbols HPG,FPT,VNM --channels tick,top_price,ohlc_closed --minutes 0   (tới khi Ctrl+C)

Dữ liệu được ghi xuống đĩa mỗi giây (hệ thống VNStock đọc tiếp được ngay) và cứ --snapshot-every giây (mặc định 30)
xuất bảng giá mới nhất ra data/realtime/latest.csv (mở bằng Excel để xem).

Kênh: tick, top_price, foreign, ohlc_closed, ohlc, expected, secdef (theo mã) và index (theo tên chỉ số).
Ngân sách: tối đa DNSE_STREAM_BUDGET stream (kênh x mã) mỗi kết nối, tối đa DNSE_MAX_CONNECTIONS kết nối.
Kết quả: data/raw/ws/<kênh>/dt=<ngày>/part-*.jsonl, mỗi dòng {"received_at", "data": message gốc}.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import json
import logging
import os
import signal
import sys
import time
from collections import Counter
from zoneinfo import ZoneInfo

import msgpack

from .config import settings as load_settings
from .store import Store

log = logging.getLogger("dnse_crawl.ws")
CHANNELS = {
    "tick": ("subscribe_trades", {}),
    "top_price": ("subscribe_quotes", {}),
    "foreign": ("subscribe_foreign_trading", {}),
    "ohlc_closed": ("subscribe_ohlc_closed", {"resolution": "1"}),
    "ohlc": ("subscribe_ohlc", {"resolution": "1"}),
    "expected": ("subscribe_expected_price", {}),
    "secdef": ("subscribe_sec_def", {}),
}
KIND = {
    "t": "tick",
    "te": "tick_extra",
    "e": "expected",
    "sd": "secdef",
    "q": "top_price",
    "b": "ohlc",
    "bc": "ohlc_closed",
    "mi": "index",
    "emi": "estimated_index",
    "ii": "index_influence",
    "f": "foreign",
}


class TolerantDecoder:
    """Server có lúc gửi msgpack dù client xin json (ghi chú trong sơ đồ VNStock): đọc được cả hai."""

    def decode(self, raw):
        if isinstance(raw, (bytes, bytearray, memoryview)):
            data = bytes(raw)
            try:
                return msgpack.unpackb(data, raw=False, strict_map_key=False)
            except Exception:
                return json.loads(data.decode("utf-8"))
        return json.loads(raw)


class RawWriter:
    def __init__(self, store: Store):
        self.store, self.counts, self.files = store, Counter(), {}
        self.last_flush = time.monotonic()
        self.latest: dict[str, dict] = {}  # bảng giá mới nhất theo mã / chỉ số

    def write(self, conn: int, data: dict) -> None:
        kind = KIND.get(str(data.get("T")), str(data.get("T")))
        day = self.store.today()
        key = (kind, day, conn)
        fh = self.files.get(key)
        if fh is None:
            folder = self.store.root / "raw" / "ws" / kind / f"dt={day}"
            folder.mkdir(parents=True, exist_ok=True)
            fh = self.files[key] = (folder / f"part-c{conn}-{os.getpid()}.jsonl").open("a", encoding="utf-8")
        fh.write(
            json.dumps(
                {"received_at": dt.datetime.now(dt.UTC).isoformat(), "data": data}, ensure_ascii=False, default=str
            )
            + "\n"
        )
        self.counts[kind] += 1
        self._track(kind, data)
        if time.monotonic() - self.last_flush >= 1.0:  # ghi xuống đĩa mỗi giây để bên đọc tiếp thấy ngay
            self.flush()

    def flush(self) -> None:
        for f in self.files.values():
            f.flush()
        self.last_flush = time.monotonic()

    def _track(self, kind: str, data: dict) -> None:
        if kind == "tick" and data.get("symbol"):
            row = self.latest.setdefault(data["symbol"], {"loai": "co_phieu", "ma": data["symbol"]})
            row.update(
                gia=data.get("matchPrice"),
                kl_khop=data.get("matchQtty"),
                tong_kl=data.get("totalVolumeTraded"),
                tong_gt=data.get("grossTradeAmount"),
                cao=data.get("highestPrice"),
                thap=data.get("lowestPrice"),
                mo_cua=data.get("openPrice"),
                thoi_gian=data.get("time"),
            )
        elif kind == "index" and data.get("indexName"):
            value, prior = data.get("valueIndexes"), data.get("priorValueIndexes")
            self.latest[data["indexName"]] = {
                "loai": "chi_so",
                "ma": data["indexName"],
                "gia": value,
                "tham_chieu": prior,
                "thay_doi_pct": round((value / prior - 1) * 100, 2) if value and prior else None,
                "tong_kl": data.get("totalVolumeTraded"),
                "tong_gt": data.get("grossTradeAmount"),
                "thoi_gian": data.get("transactTime"),
            }
        elif kind == "secdef" and data.get("symbol"):
            row = self.latest.setdefault(data["symbol"], {"loai": "co_phieu", "ma": data["symbol"]})
            row.update(tham_chieu=data.get("basicPrice"), tran=data.get("ceilingPrice"), san=data.get("floorPrice"))

    def dump_latest(self) -> int:
        rows = []
        for r in self.latest.values():
            ref, price = r.get("tham_chieu"), r.get("gia")
            if r["loai"] == "co_phieu" and ref and price:
                r["thay_doi_pct"] = round((price / ref - 1) * 100, 2)
            rows.append(r)
        if rows:
            rows.sort(key=lambda r: (r["loai"] != "chi_so", r["ma"]))
            self.store.write_csv("realtime/latest.csv", rows)
        return len(rows)

    def close(self) -> None:
        self.dump_latest()
        for fh in self.files.values():
            fh.close()
        self.files.clear()


def capture_client_class():
    import dnse.websocket.client as wsmod

    class CaptureClient(wsmod.TradingClient):
        def __init__(self, *args, writer: RawWriter, conn: int, **kwargs):
            super().__init__(*args, **kwargs)
            self._decoder = TolerantDecoder()
            self._writer, self._conn = writer, conn

        async def _dispatch_message(self, data):
            if isinstance(data, dict) and data.get("T"):
                self._writer.write(self._conn, data)
            try:
                await super()._dispatch_message(data)
            except Exception as exc:  # model của SDK thiếu trường: bản gốc đã được ghi, bỏ qua
                log.debug("SDK không đọc được message %s: %s", data.get("T") if isinstance(data, dict) else "?", exc)

    return CaptureClient


def allocate(
    symbols: list[str], channels: list[str], indexes: list[str], budget: int, max_conn: int
) -> list[list[str]]:
    """Chia mã vào các kết nối sao cho (số kênh x số mã) + số chỉ số <= budget mỗi kết nối."""
    per = max(len(channels), 1)
    groups, rest = [], list(symbols)
    while rest or not groups:
        cap = ((budget - len(indexes)) if not groups else budget) // per
        if cap <= 0:
            raise ValueError("Ngân sách stream quá nhỏ cho số kênh đã chọn")
        groups.append(rest[:cap])
        rest = rest[cap:]
        if rest and len(groups) >= max_conn:
            log.warning("Vượt ngân sách %d kết nối: bỏ %d mã (%s...)", max_conn, len(rest), ",".join(rest[:5]))
            break
    return groups


def build_plan(
    market: list[str], tracked: list[str], channels: list[str], indexes: list[str], budget: int, max_conn: int
) -> tuple[list[dict], list[str]]:
    """Chia stream (kênh x mã) vào các kết nối, mỗi kết nối tối đa `budget` stream; chỉ số đặt ở kết nối đầu.

    Ưu tiên: tick của mã theo dõi -> kênh chi tiết của mã theo dõi -> tick của các mã còn lại
    (theo thứ tự truyền vào).
    """
    rich = [c for c in channels if c != "tick"]
    seen = set(tracked)
    items = (
        [("tick", s) for s in tracked]
        + [(c, s) for s in tracked for c in rich]
        + [("tick", s) for s in market if s not in seen]
    )
    plans, used, dropped = [{}], len(indexes), []
    for ch, sym in items:
        if used >= budget:
            if len(plans) >= max_conn:
                dropped.append(f"{ch}:{sym}")
                continue
            plans.append({})
            used = 0
        plans[-1].setdefault(ch, []).append(sym)
        used += 1
    return plans, dropped


async def run_plan_connection(conn: int, cfg, writer, plan: dict, indexes: list[str], stop: asyncio.Event) -> None:
    """Một kết nối với danh sách mã riêng cho từng kênh. Mỗi kênh đăng ký đúng một lần, vì SDK lưu đăng ký theo tên
    kênh để tự đăng ký lại khi kết nối lại."""
    client_cls = capture_client_class()
    backoff = 1
    while not stop.is_set():
        client = client_cls(
            api_key=cfg.api_key,
            api_secret=cfg.api_secret,
            base_url=cfg.ws_url,
            encoding="json",
            writer=writer,
            conn=conn,
        )
        try:
            await client.connect()
            for ch, syms in plan.items():
                method, extra = CHANNELS[ch]
                await getattr(client, method)(syms, **extra)
            for name in indexes:
                await client.subscribe_market_index(name)
            log.info(
                "Kết nối %d: %s + %d chỉ số",
                conn,
                ", ".join(f"{ch} {len(s)} mã" for ch, s in plan.items()),
                len(indexes),
            )
            backoff = 1
            await stop.wait()
        except Exception as exc:
            log.warning("Kết nối %d lỗi (%s), thử lại sau %d s", conn, exc, backoff)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            backoff = min(backoff * 2, 60)
        finally:
            with contextlib.suppress(Exception):
                await client.disconnect()


async def run_connection(conn, cfg, writer, symbols, channels, indexes, stop: asyncio.Event) -> None:
    client_cls = capture_client_class()
    backoff = 1
    while not stop.is_set():
        client = client_cls(
            api_key=cfg.api_key,
            api_secret=cfg.api_secret,
            base_url=cfg.ws_url,
            encoding="json",
            writer=writer,
            conn=conn,
        )
        try:
            await client.connect()
            for ch in channels:
                method, extra = CHANNELS[ch]
                if symbols:
                    await getattr(client, method)(symbols, **extra)
            for name in indexes:
                await client.subscribe_market_index(name)
            log.info("Kết nối %d: %d mã x %d kênh + %d chỉ số", conn, len(symbols), len(channels), len(indexes))
            backoff = 1
            await stop.wait()
        except Exception as exc:
            log.warning("Kết nối %d lỗi (%s), thử lại sau %d s", conn, exc, backoff)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            backoff = min(backoff * 2, 60)
        finally:
            with contextlib.suppress(Exception):
                await client.disconnect()


async def run(
    cfg, store, symbols, channels, indexes, minutes: float, market: list[str] | None = None, snapshot_every: float = 30
) -> Counter:
    """symbols: mã theo dõi (đủ các kênh); market: thêm tick cho các mã này (chế độ --all)."""
    plans, dropped = build_plan(market or [], symbols, channels, indexes, cfg.stream_budget, cfg.max_connections)
    if dropped:
        log.warning(
            "Vượt ngân sách %d kết nối x %d stream: bỏ %d stream", cfg.max_connections, cfg.stream_budget, len(dropped)
        )
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop.set)
    if minutes:
        loop.call_later(minutes * 60, stop.set)
    writer = RawWriter(store)

    async def snapshots():
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=snapshot_every)
            except TimeoutError:
                writer.flush()
                writer.dump_latest()

    try:
        await asyncio.gather(
            snapshots(),
            *(
                run_plan_connection(i, cfg, writer, plan, indexes if i == 0 else [], stop)
                for i, plan in enumerate(plans)
            ),
        )
    finally:
        writer.close()
    log.info("Đã ghi: %s", dict(writer.counts) or "chưa có message nào (ngoài giờ giao dịch?)")
    return writer.counts


TZ = ZoneInfo("Asia/Ho_Chi_Minh")
OPEN_AT, CLOSE_AT = dt.time(8, 45), dt.time(15, 5)


def next_window(now: dt.datetime) -> tuple[dt.datetime, dt.datetime]:
    """Khung chạy hiện tại hoặc kế tiếp: ngày thường 8:45-15:05 giờ VN (trước ATO, sau ATC)."""
    local = now.astimezone(TZ)
    day = local.date()
    while True:
        if day.weekday() < 5:
            start, end = dt.datetime.combine(day, OPEN_AT, TZ), dt.datetime.combine(day, CLOSE_AT, TZ)
            if local < end:
                return start, end
        day += dt.timedelta(days=1)


def treo(cfg, store, pick_symbols, channels, indexes, snapshot_every: float, clock=lambda: dt.datetime.now(TZ)) -> None:
    """Chạy mãi: chờ tới giờ, chạy hết phiên, nghỉ, lặp lại. Mỗi phiên lấy lại danh sách mã mới nhất."""
    while True:
        start, end = next_window(clock())
        wait = (start - clock()).total_seconds()
        if wait > 0:
            log.info("Ngoài giờ giao dịch: chờ tới %s", start.strftime("%H:%M %d/%m/%Y"))
            time.sleep(min(wait, 3600))
            continue
        symbols, market = pick_symbols()
        minutes = max((end - clock()).total_seconds() / 60, 0.1)
        log.info("Bắt đầu phiên tới %s: %d mã theo dõi, %d mã tick", end.strftime("%H:%M"), len(symbols), len(market))
        asyncio.run(run(cfg, store, symbols, channels, indexes, minutes, market=market, snapshot_every=snapshot_every))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default=".env")
    parser.add_argument("--symbols", help="HPG,FPT,... (mặc định: thành phần các rổ DNSE_BASKETS, lấy từ API)")
    parser.add_argument("--channels", default="tick,top_price,foreign")
    parser.add_argument("--indexes", help="mặc định DNSE_INDEXES; đặt rỗng để bỏ")
    parser.add_argument("--minutes", type=float, default=30, help="0 = chạy tới khi Ctrl+C")
    parser.add_argument("--all", action="store_true", help="thêm tick cho toàn bộ cổ phiếu (1 stream/mã)")
    parser.add_argument("--treo", action="store_true", help="chạy mãi, tự kết nối 8:45-15:05 mỗi ngày giao dịch")
    parser.add_argument(
        "--snapshot-every", type=float, default=30, help="giây giữa 2 lần xuất data/realtime/latest.csv"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_settings(args.env)
    store = Store(cfg.data_dir, cfg.timezone)
    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    unknown = [c for c in channels if c not in CHANNELS]
    if unknown:
        parser.error(f"Kênh không hỗ trợ: {unknown}. Chọn trong {sorted(CHANNELS)}")
    indexes = cfg.indexes if args.indexes is None else [x.strip().upper() for x in args.indexes.split(",") if x.strip()]

    def pick_symbols() -> tuple[list[str], list[str]]:
        from .api import DnseRest
        from .rest import fetch_instruments

        api = DnseRest(cfg, store)
        if args.symbols:
            symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        else:
            symbols = sorted(
                {
                    r["symbol"]
                    for b in cfg.baskets
                    for r in fetch_instruments(api, store, index_name=b)
                    if r.get("symbol")
                }
            )
        market = (
            sorted(r["symbol"] for r in fetch_instruments(api, store) if len(r.get("symbol") or "") == 3)
            if args.all
            else []
        )
        return symbols, market

    try:
        if args.treo:
            treo(cfg, store, pick_symbols, channels, indexes, args.snapshot_every)
        else:
            symbols, market = pick_symbols()
            asyncio.run(
                run(
                    cfg,
                    store,
                    symbols,
                    channels,
                    indexes,
                    args.minutes,
                    market=market,
                    snapshot_every=args.snapshot_every,
                )
            )
    except KeyboardInterrupt:
        log.info("Đã dừng.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
