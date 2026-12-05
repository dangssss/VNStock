"""Chuẩn hóa phản hồi REST. Viết "dễ tính" vì định dạng có thể khác nhau giữa các endpoint/phiên bản API:
bản gốc luôn được lưu riêng, nên chuẩn hóa sai cũng không mất dữ liệu."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

LIST_KEYS = ("data", "items", "content", "result", "results", "records", "rows", "instruments", "bars", "list")


def records(body) -> list[dict]:
    """Lấy danh sách bản ghi từ phản hồi: list trực tiếp, hoặc list nằm trong một khóa của dict."""
    if body is None:
        return []
    if isinstance(body, list):
        return [x for x in body if isinstance(x, dict)]
    if isinstance(body, dict):
        for key in LIST_KEYS:
            value = body.get(key)
            if isinstance(value, list):
                return [x for x in value if isinstance(x, dict)]
            if isinstance(value, dict):
                inner = records(value)
                if inner:
                    return inner
        for value in body.values():
            if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
                return value
        return [body]
    return []


def next_token(body) -> str | None:
    if isinstance(body, dict):
        for key in ("nextPageToken", "next_page_token", "nextToken", "next"):
            if body.get(key):
                return str(body[key])
        if isinstance(body.get("data"), dict):
            return next_token(body["data"])
    return None


def _epoch(value) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return int(v / 1000) if v > 1e11 else int(v)  # mili giây -> giây
    try:
        return int(dt.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def _pick(row: dict, *names):
    lower = {k.lower(): v for k, v in row.items()}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def ohlc_rows(body, symbol: str, resolution: str, tz: str = "Asia/Ho_Chi_Minh") -> list[dict]:
    """Hỗ trợ cả dạng cột (t, o, h, l, c, v) lẫn danh sách bản ghi."""
    zone = ZoneInfo(tz)
    rows: list[dict] = []
    src = body.get("data") if isinstance(body, dict) and isinstance(body.get("data"), dict) else body
    if isinstance(src, dict) and isinstance(src.get("t"), list):
        cols = {k: src.get(k) or [] for k in ("t", "o", "h", "l", "c", "v")}
        for i, t in enumerate(cols["t"]):
            rows.append({"t": t, **{k: (cols[k][i] if i < len(cols[k]) else None) for k in ("o", "h", "l", "c", "v")}})
    else:
        for r in records(body):
            rows.append(
                {
                    "t": _pick(r, "t", "time", "timestamp", "tradingDate", "date"),
                    "o": _pick(r, "o", "open", "openPrice"),
                    "h": _pick(r, "h", "high", "highPrice"),
                    "l": _pick(r, "l", "low", "lowPrice"),
                    "c": _pick(r, "c", "close", "closePrice"),
                    "v": _pick(r, "v", "volume", "totalVolume"),
                }
            )
    out = []
    for r in rows:
        epoch = _epoch(r["t"])
        if epoch is None:
            continue
        out.append(
            {
                "symbol": symbol,
                "resolution": resolution,
                "time": epoch,
                "time_local": dt.datetime.fromtimestamp(epoch, zone).isoformat(),
                "open": r["o"],
                "high": r["h"],
                "low": r["l"],
                "close": r["c"],
                "volume": r["v"],
            }
        )
    return out
