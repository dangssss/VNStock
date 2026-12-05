"""Crawl dữ liệu REST DNSE OpenAPI · phiên bản 0.4.0

    python -m dnse_crawl.rest instruments                         danh mục mã (toàn thị trường)
    python -m dnse_crawl.rest working-dates                       ngày giao dịch
    python -m dnse_crawl.rest ohlc --all --resolution 1D --from 2012-03-01
    python -m dnse_crawl.rest ohlc --basket VN30 --resolution 1H --from 2024-01-01
    python -m dnse_crawl.rest index-history --from 2000-07-28     nến ngày VNINDEX, VN30, HNX, HNX30, UPCOM
    python -m dnse_crawl.rest index --from 2026-11-24             diễn biến trong ngày của các chỉ số (1 ngày/lượt gọi)
    python -m dnse_crawl.rest secdef --all                        giá tham chiếu/trần/sàn (15 lượt/phút, ~100 phút)
    python -m dnse_crawl.rest all                                 tất cả: danh mục, ngày GD, nến 1D cổ phiếu và chỉ
                                                                 số, secdef

Chạy lại lệnh nến thì chỉ tải phần còn thiếu (tiến độ trong data/_state.json, không phụ thuộc ngày kết thúc).
Mã bị API từ chối (HTTP 400, ví dụ "invalid symbol") được bỏ qua và ghi vào data/skipped_*.csv.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from zoneinfo import ZoneInfo

from .api import ApiError, DnseRest, QuotaExceededError
from .config import settings as load_settings
from .parse import next_token, ohlc_rows, records
from .store import Store

log = logging.getLogger("dnse_crawl")
CHUNK_DAYS = {"1D": 1095, "1W": 3650, "1H": 60, "60": 60, "15": 20, "5": 7, "1": 5}
MIN_SPAN = dt.timedelta(hours=1)
SKIP_STATUSES = (400, 404, 422)  # lỗi riêng của một mã: bỏ qua mã đó, chạy tiếp


def _day(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


def _is_range_error(exc: ApiError) -> bool:
    return exc.status == 400 and "range" in (exc.text or "").lower()


def _only_weekend_between(last: dt.date, end: dt.date) -> bool:
    """True nếu mọi ngày trong (last, end] đều là thứ Bảy/Chủ nhật: không có phiên mới để tải."""
    day = last + dt.timedelta(days=1)
    while day <= end:
        if day.weekday() < 5:
            return False
        day += dt.timedelta(days=1)
    return True


def fetch_instruments(api: DnseRest, store: Store, index_name: str | None = None, limit: int = 100) -> list[dict]:
    rows, page = [], 1
    while True:
        body = api.call("other", "get_instruments", index_name=index_name, limit=limit, page=page)
        store.raw(
            "instruments" if not index_name else f"instruments_{index_name.lower()}",
            body,
            {"index_name": index_name, "page": page},
        )
        batch = records(body)
        rows += batch
        if len(batch) < limit:
            break
        page += 1
    seen, unique = set(), []
    for r in rows:
        key = r.get("symbol") or r.get("Symbol") or str(r)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    name = "instruments.csv" if not index_name else f"instruments_{index_name.lower()}.csv"
    store.write_csv(name, unique)
    log.info("%s: %d mã -> %s", index_name or "Toàn thị trường", len(unique), store.root / name)
    return unique


def symbols_from(api, store, args) -> list[str]:
    if getattr(args, "symbols", None):
        return [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if getattr(args, "basket", None):
        return [r.get("symbol") for r in fetch_instruments(api, store, index_name=args.basket) if r.get("symbol")]
    rows = fetch_instruments(api, store)
    stock_like = [r.get("symbol") for r in rows if r.get("symbol") and len(r["symbol"]) == 3]
    return stock_like or [r.get("symbol") for r in rows if r.get("symbol")]


def _ohlc_progress(store: Store, bar_type: str, resolution: str) -> dict:
    """Tiến độ theo mã: {symbol: {"from": ngày đầu, "to": ngày cuối đã tải}}. Nhận cả định dạng của bản cũ."""
    progress = store.state.setdefault("ohlc", {}).setdefault(f"{bar_type}:{resolution}", {})
    prefix = f"ohlc:{bar_type}:{resolution}:"
    for key, symbols in list(store.state.get("done", {}).items()):
        if key.startswith(prefix):
            start, end = key[len(prefix) :].split(":")
            for s in symbols:
                progress.setdefault(s, {"from": start, "to": end})
            del store.state["done"][key]
    return progress


def _skip(store: Store, group: str, symbol: str, exc: ApiError) -> None:
    store.state.setdefault("skipped", {}).setdefault(group, {})[symbol] = (exc.text or str(exc))[:200]
    log.warning("Bỏ qua %s: HTTP %s %s", symbol, exc.status, (exc.text or "")[:120])


def _write_skipped(store: Store, group: str) -> None:
    skipped = store.state.get("skipped", {}).get(group, {})
    if skipped:
        name = group.replace(":", "_").lower()
        store.write_csv(f"skipped_{name}.csv", [{"symbol": s, "reason": r} for s, r in sorted(skipped.items())])
        log.info("%d mã bị API từ chối -> %s", len(skipped), store.root / f"skipped_{name}.csv")


def crawl_ohlc(api, store, symbols, resolution, start, end, bar_type="STOCK", chunk_days=None, tz="Asia/Ho_Chi_Minh"):
    zone = ZoneInfo(tz)
    base_span = dt.timedelta(days=chunk_days or CHUNK_DAYS.get(resolution, 30))
    group = f"ohlc:{bar_type}:{resolution}"
    progress = _ohlc_progress(store, bar_type, resolution)
    skipped = store.state.setdefault("skipped", {}).setdefault(group, {})
    folder = f"ohlc/{resolution}" if bar_type == "STOCK" else f"ohlc_{bar_type.lower()}/{resolution}"
    raw_name = f"ohlc_{resolution}" if bar_type == "STOCK" else f"ohlc_{bar_type.lower()}_{resolution}"
    total = 0
    for i, symbol in enumerate(symbols, 1):
        if symbol in skipped:
            continue
        have = progress.get(symbol)
        fetch_from = start
        if have and _day(have["from"]) <= start:
            last = _day(have["to"])
            if last >= end or _only_weekend_between(last, end):
                continue
            fetch_from = last + dt.timedelta(days=1)  # chỉ tải phần còn thiếu
        rows = {}
        if fetch_from != start:
            for r in store.read_csv(f"{folder}/{symbol}.csv"):
                rows[int(r["time"])] = r
        cursor = dt.datetime.combine(fetch_from, dt.time.min, zone)
        stop = dt.datetime.combine(end, dt.time.max, zone)
        span, new = base_span, 0
        try:
            while cursor <= stop:
                upper = min(cursor + span, stop)
                query = {
                    "symbol": symbol,
                    "resolution": resolution,
                    "from": int(cursor.timestamp()),
                    "to": int(upper.timestamp()),
                }
                try:
                    body = api.call("ohlc", "get_ohlc", bar_type, query=query)
                except ApiError as exc:
                    if _is_range_error(exc) and span > MIN_SPAN:
                        span = max(span / 2, MIN_SPAN)
                        log.info("%s: khoảng thời gian quá dài, chia nhỏ còn %s", symbol, span)
                        continue
                    raise
                store.raw(raw_name, body, {"type": bar_type, **query})
                for r in ohlc_rows(body, symbol, resolution, tz):
                    new += r["time"] not in rows
                    rows[r["time"]] = r
                cursor = upper + dt.timedelta(seconds=1)
        except ApiError as exc:
            if exc.status not in SKIP_STATUSES:
                raise
            _skip(store, group, symbol, exc)
            store.save_state()
            continue
        store.write_csv(f"{folder}/{symbol}.csv", [rows[k] for k in sorted(rows)])
        progress[symbol] = {
            "from": (have or {}).get("from", start.isoformat()) if fetch_from != start else start.isoformat(),
            "to": end.isoformat(),
        }
        total += new
        store.save_state()
        log.info(
            "[%d/%d] %s %s: %s%d nến", i, len(symbols), symbol, resolution, "thêm " if fetch_from != start else "", new
        )
    _write_skipped(store, group)
    return total


def crawl_secdef(api, store, symbols) -> int:
    key, group = f"secdef:{store.today()}", "secdef"
    done = set(store.state.setdefault("done", {}).setdefault(key, []))
    skipped = store.state.setdefault("skipped", {}).setdefault(group, {})
    rows = []
    for i, symbol in enumerate(symbols, 1):
        if symbol in done or symbol in skipped:
            continue
        try:
            body = api.call("secdef", "get_security_definition", symbol)
        except ApiError as exc:
            if exc.status not in SKIP_STATUSES:
                raise
            _skip(store, group, symbol, exc)
            continue
        store.raw("secdef", body, {"symbol": symbol})
        rows += [{"symbol": symbol, **r} if "symbol" not in r else r for r in records(body)]
        done.add(symbol)
        store.state["done"][key] = sorted(done)
        if i % 20 == 0 or i == len(symbols):
            store.save_state()
            log.info("[%d/%d] secdef", i, len(symbols))
    if rows:
        store.write_csv(f"secdef/secdef_{store.today()}_{len(done)}.csv", rows)
    _write_skipped(store, group)
    store.save_state()
    return len(rows)


def crawl_index(api, store, names, start, end, tz="Asia/Ho_Chi_Minh", limit=100) -> int:
    """Diễn biến trong ngày của chỉ số: API giới hạn mỗi lượt gọi tối đa 1 ngày, nên gọi theo từng ngày
    (bỏ thứ Bảy, Chủ nhật) và tự chia nhỏ nữa nếu API vẫn báo khoảng thời gian quá dài."""
    zone, total = ZoneInfo(tz), 0
    for name in names:
        rows, day = [], start
        while day <= end:
            if day.weekday() >= 5:
                day += dt.timedelta(days=1)
                continue
            cursor = dt.datetime.combine(day, dt.time.min, zone)
            day_end = dt.datetime.combine(day, dt.time.max, zone)
            span = day_end - cursor
            while cursor <= day_end:
                upper, token, got = min(cursor + span, day_end), None, []
                try:
                    while True:
                        body = api.call(
                            "other",
                            "get_market_index",
                            name,
                            from_date=int(cursor.timestamp()),
                            to_date=int(upper.timestamp()),
                            limit=limit,
                            order="ASC",
                            next_page_token=token,
                        )
                        store.raw(
                            "market_index", body, {"index": name, "from": int(cursor.timestamp()), "token": token}
                        )
                        got += records(body)
                        token = next_token(body)
                        if not token:
                            break
                except ApiError as exc:
                    if _is_range_error(exc) and span > MIN_SPAN:
                        span = max(span / 2, MIN_SPAN)
                        continue
                    raise
                rows += got
                cursor = upper + dt.timedelta(seconds=1)
            day += dt.timedelta(days=1)
        store.write_csv(f"index/{name}_intraday.csv", rows)
        total += len(rows)
        log.info("%s: %d dòng trong ngày (%s đến %s)", name, len(rows), start, end)
    return total


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default=".env")
    sub = parser.add_subparsers(dest="cmd", required=True)
    today = dt.date.today()
    p = sub.add_parser("instruments")
    p.add_argument("--index")
    sub.add_parser("working-dates")
    for name in ("ohlc", "secdef"):
        p = sub.add_parser(name)
        g = p.add_mutually_exclusive_group()
        g.add_argument("--symbols", help="HPG,FPT,...")
        g.add_argument("--basket", help="VN30, VN100, ... (thành phần lấy từ API)")
        g.add_argument("--all", action="store_true", help="toàn bộ mã cổ phiếu")
        if name == "ohlc":
            p.add_argument("--resolution", default="1D", help="1D, 1H, 1 (phút), ...")
            p.add_argument("--from", dest="start", default="2012-03-01")
            p.add_argument("--to", dest="end", default=today.isoformat())
            p.add_argument("--type", default="STOCK")
            p.add_argument("--chunk-days", type=int)
    p = sub.add_parser("index-history")
    p.add_argument("--names")
    p.add_argument("--from", dest="start", default="2000-07-28")
    p.add_argument("--to", dest="end", default=today.isoformat())
    p.add_argument("--type", default="INDEX")
    p = sub.add_parser("index")
    p.add_argument("--names")
    p.add_argument("--from", dest="start", default=(today - dt.timedelta(days=3)).isoformat())
    p.add_argument("--to", dest="end", default=today.isoformat())
    sub.add_parser("all")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_settings(args.env)
    store = Store(cfg.data_dir, cfg.timezone)
    api = DnseRest(cfg, store)
    names = (
        [n.strip().upper() for n in args.names.split(",") if n.strip()] if getattr(args, "names", None) else cfg.indexes
    )
    try:
        if args.cmd == "instruments":
            fetch_instruments(api, store, index_name=args.index)
        elif args.cmd == "working-dates":
            body = api.call("other", "get_working_dates")
            store.raw("working_dates", body)
            store.write_csv("working_dates.csv", records(body) or [{"value": body}])
        elif args.cmd == "ohlc":
            syms = symbols_from(api, store, args)
            crawl_ohlc(
                api,
                store,
                syms,
                args.resolution,
                _day(args.start),
                _day(args.end),
                args.type,
                args.chunk_days,
                cfg.timezone,
            )
        elif args.cmd == "index-history":
            crawl_ohlc(api, store, names, "1D", _day(args.start), _day(args.end), args.type, tz=cfg.timezone)
        elif args.cmd == "secdef":
            crawl_secdef(api, store, symbols_from(api, store, args))
        elif args.cmd == "index":
            crawl_index(api, store, names, _day(args.start), _day(args.end), cfg.timezone)
        elif args.cmd == "all":
            syms = [r.get("symbol") for r in fetch_instruments(api, store) if r.get("symbol") and len(r["symbol"]) == 3]
            body = api.call("other", "get_working_dates")
            store.raw("working_dates", body)
            crawl_ohlc(api, store, syms, "1D", dt.date(2012, 3, 1), today, tz=cfg.timezone)
            crawl_ohlc(api, store, cfg.indexes, "1D", dt.date(2000, 7, 28), today, "INDEX", tz=cfg.timezone)
            crawl_secdef(api, store, syms)
    except QuotaExceededError as exc:
        log.warning("%s Tiến độ đã được lưu, chạy lại lệnh để làm tiếp.", exc)
        return 2
    finally:
        store.save_state()
    return 0


if __name__ == "__main__":
    sys.exit(main())
