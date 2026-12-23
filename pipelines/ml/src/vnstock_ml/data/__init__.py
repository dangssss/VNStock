"""Dữ liệu cho khối ML: nguồn → schema chuẩn → DQ gate → snapshot (M1, ADR-0013 mục 2).

Điểm vào duy nhất cho train và predict là :func:`load_checked_bars`: đọc nguồn theo cấu hình, chấm DQ gate, ghi
snapshot tốt gần nhất. Gate fail thì raise :class:`~vnstock_ml.data.quality.DQGateError` kèm snapshot tốt gần nhất,
để pipeline dừng thay vì tính feature trên dữ liệu lỗi.
"""

from vnstock_ml.data.calendar import StaleDataError, TradingCalendar, check_freshness
from vnstock_ml.data.gate import CheckedBars, load_checked_bars, load_exchange_history
from vnstock_ml.data.quality import DQGateError, GateReport
from vnstock_ml.data.snapshot import Snapshot

__all__ = [
    "CheckedBars",
    "DQGateError",
    "GateReport",
    "Snapshot",
    "StaleDataError",
    "TradingCalendar",
    "check_freshness",
    "load_checked_bars",
    "load_exchange_history",
]
