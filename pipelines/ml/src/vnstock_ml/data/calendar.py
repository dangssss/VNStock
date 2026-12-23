"""Lịch phiên giao dịch cho khối ML (task T034; ADR-0013 mục 2–3).

Hai việc cần lịch:

1. **Lưới phiên** cho lợi suất, nhãn và khoảng trống walk-forward: ``t + k`` là phiên thứ ``k`` trên lịch, không phải
   dòng thứ ``k`` của một mã (từ 2022 DNSE không trả dòng cho ngày mã không khớp).
2. **Độ tươi**: so phiên cuối của dữ liệu với phiên *đáng lẽ phải có* theo lịch, không so với ngày lớn nhất trong dữ
   liệu (code cũ so với ngày lớn nhất, nên khi job batch 15:30 lỗi thì vẫn chấm trên dữ liệu cũ mà ghi là hôm nay).

Nguồn lịch, theo thứ tự ưu tiên:

- :meth:`TradingCalendar.from_market_calendar` — ngày làm việc của DNSE (``/market/working-dates``) qua
  :mod:`vnstock_common.market_calendar`, dùng khi chạy trong stack;
- :meth:`TradingCalendar.from_bars` — suy từ chính dữ liệu (máy DS, không gọi DNSE): một ngày là phiên nếu số mã có nến
  ≥ ``min_coverage`` × trung vị 21 ngày quanh nó. EDA notebook 01 dùng đúng luật này với ngưỡng 0,5: loại ngày đầu của
  bộ dữ liệu (chỉ vài mã) mà không loại ngày thật nào.

Ngoài khoảng ngày của lịch, phiên được đoán là thứ Hai–thứ Sáu — giống
:func:`vnstock_common.market_calendar.is_trading_day`.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta

import numpy as np
import pandas as pd

from vnstock_common import market_calendar


class StaleDataError(RuntimeError):
    """Phiên cuối của dữ liệu trễ hơn số phiên cho phép so với lịch giao dịch."""


class TradingCalendar:
    """Danh sách phiên đã sắp xếp; ``sess`` của một ngày là vị trí của nó trong danh sách."""

    def __init__(self, sessions: Iterable, source: str) -> None:
        idx = pd.DatetimeIndex(pd.to_datetime(list(sessions))).normalize().unique().sort_values()
        if len(idx) == 0:
            raise ValueError("lịch giao dịch rỗng")
        self.sessions: pd.DatetimeIndex = idx
        self.source = source
        self._set = {d.date() for d in idx}

    def __len__(self) -> int:
        return len(self.sessions)

    def __repr__(self) -> str:
        return f"TradingCalendar({len(self)} phiên, {self.first:%d/%m/%Y} → {self.last:%d/%m/%Y}, nguồn={self.source})"

    @property
    def first(self) -> pd.Timestamp:
        return self.sessions[0]

    @property
    def last(self) -> pd.Timestamp:
        return self.sessions[-1]

    def sess_of(self, dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        """Chỉ số phiên của từng ngày; ``-1`` nếu ngày đó không phải phiên."""
        d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
        pos = self.sessions.get_indexer(d)
        return pos.astype("int64")

    def is_session(self, d: date) -> bool:
        return market_calendar.is_trading_day(d, self._set)

    def latest_session(self, asof: date) -> date:
        """Phiên gần nhất ``≤ asof`` (ngoài khoảng lịch thì đoán theo thứ Hai–Sáu)."""
        d = pd.Timestamp(asof).date()
        while not self.is_session(d):
            d -= timedelta(days=1)
        return d

    def sessions_between(self, after: date, until: date) -> int:
        """Số phiên ``s`` với ``after < s ≤ until``."""
        a, b = pd.Timestamp(after).date(), pd.Timestamp(until).date()
        n, d = 0, a + timedelta(days=1)
        while d <= b:
            n += self.is_session(d)
            d += timedelta(days=1)
        return n

    @classmethod
    def from_market_calendar(cls) -> TradingCalendar:
        """Ngày làm việc của DNSE (cần đã ``set_fetcher``).

        Không lấy được thì báo lỗi, không lặng lẽ dùng thứ Hai–Sáu.
        """
        dates = market_calendar.working_dates()
        if not dates:
            raise RuntimeError("không lấy được ngày làm việc DNSE (chưa set_fetcher hoặc API lỗi)")
        return cls(sorted(dates), source="dnse_working_dates")

    @classmethod
    def from_bars(cls, bars: pd.DataFrame, min_coverage: float) -> tuple[TradingCalendar, pd.Series]:
        """Lịch suy từ dữ liệu.

        Trả thêm các ngày bị loại (tỉ lệ số mã so với trung vị 21 ngày) để đưa vào báo cáo DQ.
        """
        per_day = bars.groupby(pd.to_datetime(bars["trade_date"]).dt.normalize())["symbol"].nunique().sort_index()
        ratio = per_day / per_day.rolling(21, center=True, min_periods=5).median()
        keep = ratio >= min_coverage
        return cls(per_day.index[keep], source="bars"), ratio[~keep]


def check_freshness(last_date: date, calendar: TradingCalendar, asof: date, max_stale_sessions: int = 0) -> int:
    """Số phiên dữ liệu đang trễ so với lịch tại ``asof``; trễ quá ``max_stale_sessions`` → :class:`StaleDataError`.

    ``asof`` là ngày *đáng lẽ đã có dữ liệu* — với DAG hằng ngày là ngày logic của lần chạy (DAG chỉ chạy sau khi
    ``gold.bars_1d`` của ngày đó được ghi), nên mặc định không cho trễ phiên nào.
    """
    expected = calendar.latest_session(asof)
    lag = calendar.sessions_between(last_date, expected)
    if lag > max_stale_sessions:
        raise StaleDataError(
            f"dữ liệu cũ: phiên cuối {pd.Timestamp(last_date):%d/%m/%Y}, theo lịch phải có tới "
            f"{pd.Timestamp(expected):%d/%m/%Y} — trễ {lag} phiên (cho phép {max_stale_sessions})"
        )
    return lag
