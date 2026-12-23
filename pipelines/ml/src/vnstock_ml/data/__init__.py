"""Dữ liệu cho khối ML: nguồn → schema chuẩn → DQ gate → snapshot (M1, ADR-0013 mục 2).

Điểm vào duy nhất cho train và predict là :func:`load_checked_bars`: đọc nguồn theo cấu hình, chấm DQ gate, ghi
snapshot tốt gần nhất. Gate fail thì raise :class:`~vnstock_ml.data.quality.DQGateError` kèm snapshot tốt gần nhất,
để pipeline dừng thay vì tính feature trên dữ liệu lỗi.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.data.calendar import StaleDataError, TradingCalendar, check_freshness
from vnstock_ml.data.quality import DQGateError, GateReport, clean_bars
from vnstock_ml.data.snapshot import Snapshot, load_last_good, save_last_good
from vnstock_ml.data.sources import BarSource, source_from_config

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
log = logging.getLogger(__name__)


@dataclass
class CheckedBars:
    bars: pd.DataFrame
    calendar: TradingCalendar
    report: GateReport
    snapshot: Snapshot


def load_exchange_history(cfg: MLConfig) -> pd.DataFrame | None:
    """Bảng sàn tại từng ngày (gần đúng, EDA 06). Không có file thì trả ``None`` — gate sẽ báo dùng sàn hiện tại."""
    path = cfg.data.exchange_history
    if not path.exists():
        log.warning("không có %s — so biên độ theo sàn hiện tại", path)
        return None
    h = pd.read_parquet(path, columns=["symbol", "exchange", "valid_from", "valid_to"])
    for c in ("valid_from", "valid_to"):
        h[c] = pd.to_datetime(h[c]).astype("datetime64[ns]")
    return h


def load_checked_bars(
    cfg: MLConfig,
    *,
    source: BarSource | None = None,
    asof: date | None = None,
    start: date | None = None,
    end: date | None = None,
    calendar: TradingCalendar | None = None,
) -> CheckedBars:
    """Đọc nến, chấm DQ gate; qua gate thì ghi ``last_good`` và trả kết quả, không qua thì raise."""
    source = source or source_from_config(cfg)
    version = source.data_version()
    raw = source.read(start, end)
    res = clean_bars(
        raw,
        price_tol=cfg.dq.price_tol,
        tick_vnd=cfg.dq.tick_vnd,
        min_coverage=cfg.dq.min_coverage,
        max_stale_sessions=cfg.dq.max_stale_sessions,
        calendar=calendar,
        exchange_history=load_exchange_history(cfg),
        asof=asof,
    )
    if not res.report.passed:
        last_good = load_last_good(cfg.data.last_good)
        hint = f"; snapshot tốt gần nhất: {last_good.data_version} ({last_good.last_date})" if last_good else ""
        log.error("DQ gate fail trên %s%s", version, hint)
        raise DQGateError(res.report)
    b = res.bars
    snap = Snapshot.now(
        version,
        source.name,
        len(b),
        int(b["symbol"].nunique()),
        f"{b['trade_date'].min():%Y-%m-%d}",
        f"{b['trade_date'].max():%Y-%m-%d}",
    )
    save_last_good(cfg.data.last_good, snap)
    return CheckedBars(b, res.calendar, res.report, snap)
