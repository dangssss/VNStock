"""Thời gian theo phiên giao dịch Việt Nam: sáng 9:00-11:30, chiều 13:00-14:45 (gồm ATC)."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
UTC = dt.UTC


def now() -> dt.datetime:
    return dt.datetime.now(UTC)


def local(ts: dt.datetime) -> dt.datetime:
    return ts.astimezone(TZ)


def trading_minute(ts: dt.datetime) -> int | None:
    """Số thứ tự phút giao dịch trong ngày, bỏ nghỉ trưa: 9:00 -> 0, 11:29 -> 149, 13:00 -> 150, 14:45 -> 255."""
    t = local(ts)
    m = t.hour * 60 + t.minute
    if 540 <= m < 690:
        return m - 540
    if 780 <= m <= 885:
        return 150 + m - 780
    return None


def is_trading_time(ts: dt.datetime | None = None) -> bool:
    ts = ts or now()
    return local(ts).weekday() < 5 and trading_minute(ts) is not None


def session_date(ts: dt.datetime) -> str:
    return local(ts).date().isoformat()


def session_close(day: str) -> dt.datetime:
    """Thời điểm kết thúc phiên (15:00 giờ VN) của một ngày, dùng làm batch_as_of."""
    d = dt.date.fromisoformat(day)
    return dt.datetime(d.year, d.month, d.day, 15, 0, tzinfo=TZ).astimezone(UTC)


def parse_time(value, fallback: dt.datetime | None = None) -> dt.datetime | None:
    """Đọc thời gian DNSE: epoch (giây/mili/micro/nano giây) hoặc chuỗi ISO; chuỗi không múi giờ hiểu là giờ VN."""
    if value is None or value == "":
        return fallback
    if isinstance(value, dt.datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    text = str(value).strip()
    try:
        x = float(text)
    except ValueError:
        x = None
    if x is not None:
        div = 1e9 if x > 1e17 else 1e6 if x > 1e14 else 1e3 if x > 1e11 else 1
        return dt.datetime.fromtimestamp(x / div, UTC)
    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return fallback
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=TZ).astimezone(UTC)
