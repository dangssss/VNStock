"""Vietnam trading calendar: working days (from an injectable fetcher, e.g. DNSE /market/working-dates) + sessions.

HOSE/HNX: ATO 9:00–9:15, continuous 9:15–11:30, lunch 11:30–13:00, continuous 13:00–14:30, ATC 14:30–14:45,
put-through until 15:00. "Trading time" here = 9:00–11:30 and 13:00–15:00 on working days.

Ported from archive/v1-poc:pipeline/market_calendar.py. The DNSE call is no longer hard-wired: packages that can
reach DNSE register it with :func:`set_fetcher`; without a fetcher the calendar falls back to Mon–Fri.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from datetime import date, datetime, time, timedelta, timezone

VN = timezone(timedelta(hours=7))
MORNING = (time(9, 0), time(11, 30))
AFTERNOON = (time(13, 0), time(15, 0))
log = logging.getLogger(__name__)

_cache: dict = {"fetched": None, "dates": set()}
_fetcher: Callable[[], Iterable[str]] | None = None


def set_fetcher(fn: Callable[[], Iterable[str]] | None) -> None:
    """Register a function returning working dates as 'YYYY-MM-DD' strings (called at most once per day)."""
    global _fetcher
    _fetcher = fn
    _cache.update(fetched=None, dates=set())


def now_vn() -> datetime:
    return datetime.now(VN)


def working_dates(fetch: Callable[[], Iterable[str]] | None = None) -> set[date]:
    fetch = fetch or _fetcher
    if fetch is None:
        return set()
    today = now_vn().date()
    if _cache["fetched"] != today:
        try:
            _cache["dates"] = {date.fromisoformat(d) for d in fetch()}
            _cache["fetched"] = today
        except Exception as e:  # API down → fall back to Mon–Fri, never block the pipeline
            log.warning("working-dates unavailable (%s) — fallback Mon–Fri", e)
            return set()
    return _cache["dates"]


def is_trading_day(d: date, dates: set[date] | None = None) -> bool:
    dates = working_dates() if dates is None else dates
    if dates and min(dates) <= d <= max(dates):
        return d in dates
    return d.weekday() < 5


def is_trading_time(dt: datetime | None = None, dates: set[date] | None = None) -> bool:
    dt = (dt or now_vn()).astimezone(VN)
    if not is_trading_day(dt.date(), dates):
        return False
    t = dt.time()
    return MORNING[0] <= t < MORNING[1] or AFTERNOON[0] <= t < AFTERNOON[1]


def trade_date(ts_iso: str | None) -> str:
    """Trading date (VN) of an ISO timestamp; today (VN) when missing/unparseable."""
    if ts_iso:
        try:
            return datetime.fromisoformat(ts_iso).astimezone(VN).date().isoformat()
        except ValueError:
            pass
    return now_vn().date().isoformat()


SESSION = ((time(9, 0), time(11, 30)), (time(13, 0), time(14, 45)))  # continuous matching + ATC (HOSE)
SESSION_MINUTES = sum((e.hour * 60 + e.minute) - (s.hour * 60 + s.minute) for s, e in SESSION)
MIN_SESSION_FRACTION = 0.05  # first minutes: do not divide by ~0


def session_fraction(day: date, now: datetime | None = None) -> float:
    """Share of the trading session elapsed on ``day`` at ``now`` (1.0 once it is over, or for a past day).

    Used to compare an intraday volume with a full-day average (gold.market_snapshot.volume_ratio, alert AL-04).
    """
    now = (now or now_vn()).astimezone(VN)
    if now.date() != day:
        return 1.0
    minutes = now.hour * 60 + now.minute
    done = sum(max(0, min(minutes, e.hour * 60 + e.minute) - (s.hour * 60 + s.minute)) for s, e in SESSION)
    return max(MIN_SESSION_FRACTION, min(1.0, done / SESSION_MINUTES))
