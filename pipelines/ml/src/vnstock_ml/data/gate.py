"""Nạp nến đã qua DQ gate: nguồn theo cấu hình → :func:`~vnstock_ml.data.quality.clean_bars` → snapshot tốt gần nhất."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.data.calendar import TradingCalendar
from vnstock_ml.data.quality import CleanResult, DQGateError, GateReport, clean_bars
from vnstock_ml.data.snapshot import Snapshot, load_last_good, save_last_good
from vnstock_ml.data.sources import BarSource, source_from_config

log = logging.getLogger(__name__)


@dataclass
class CheckedBars:
    bars: pd.DataFrame
    calendar: TradingCalendar
    report: GateReport
    snapshot: Snapshot

    @classmethod
    def of(cls, res: CleanResult, data_version: str, source: str) -> CheckedBars:
        """Nến vừa qua gate, kèm snapshot của nó; gate trượt thì raise :class:`DQGateError`."""
        if not res.report.passed:
            raise DQGateError(res.report)
        return cls(res.bars, res.calendar, res.report, Snapshot.of(res.bars, data_version, source))


def load_exchange_history(cfg: MLConfig) -> pd.DataFrame | None:
    """Bảng sàn tại từng ngày (gần đúng, EDA 06; gồm lần cả sàn HNX chuyển sang HOSE ngày 28/12/2026).

    Không có file thì trả ``None`` — gate sẽ báo dùng sàn hiện tại.
    """
    path = cfg.data.exchange_history
    if not path.exists():
        log.warning("không có %s — so biên độ theo sàn hiện tại", path)
        return None
    return pd.read_csv(path, keep_default_na=False, parse_dates=["valid_from", "valid_to"])


def load_checked_bars(
    cfg: MLConfig,
    *,
    source: BarSource | None = None,
    asof: date | None = None,
    start: date | None = None,
    end: date | None = None,
) -> CheckedBars:
    """Đọc nến, chấm DQ gate; qua gate thì ghi ``last_good`` và trả kết quả, không qua thì raise."""
    source = source or source_from_config(cfg)
    version = source.data_version()
    res = clean_bars(
        source.read(start, end),
        price_tol=cfg.dq.price_tol,
        tick_vnd=cfg.dq.tick_vnd,
        min_coverage=cfg.dq.min_coverage,
        max_stale_sessions=cfg.dq.max_stale_sessions,
        exchange_history=load_exchange_history(cfg),
        asof=asof,
    )
    if not res.report.passed:
        last_good = load_last_good(cfg.data.last_good)
        hint = f"; snapshot tốt gần nhất: {last_good.data_version} ({last_good.last_date})" if last_good else ""
        log.error("DQ gate fail trên %s%s", version, hint)
    for c in res.report.failed("warn"):
        log.warning("DQ gate: %s — %s", c.name, c.detail)
    checked = CheckedBars.of(res, version, source.name)
    save_last_good(cfg.data.last_good, checked.snapshot)
    return checked
