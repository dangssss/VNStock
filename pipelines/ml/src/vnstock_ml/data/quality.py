"""DQ gate cho nến ngày trước khi tính feature (task T032, T034; ADR-0013 mục 2).

Gate làm hai việc:

1. **Sửa / gắn cờ** theo luật đã chốt ở EDA (bảng luật ở ADR-0013 mục 2; số liệu ở ``docs/log/2026-12-11-ml-eda.md``):

   ==================================  ====================================================================
   Lỗi nguồn                           Luật
   ==================================  ====================================================================
   Trùng (mã, ngày)                    giữ nến khối lượng lớn nhất, hoà thì nến 09:00 (EDA: 1.098 cặp)
   Giá ≤ 0                             loại dòng (EDA: 2 mã UPCoM)
   ``close`` ngoài ``[low, high]``     ``high = max(OHLC)``, ``low = min(OHLC)``, cờ ``is_repaired``
   Volume 0                            cờ ``is_traded = False``; không sinh lợi suất 0 giả
   Lợi suất vượt biên độ sàn           biên độ theo **sàn tại ngày đó** và **biên độ của ngày đó**; ngày chỉ
                                       nhích một bước giá luôn hợp lệ; nến bị đảo lại → ``is_bad_bar`` /
                                       ``bad_return``; còn lại → ``is_jump`` (chưa giải thích)
                                       (:mod:`vnstock_ml.data.returns`)
   ==================================  ====================================================================

2. **Chấm 6 chiều chất lượng** và chặn pipeline khi có lỗi mức ``error`` (:class:`DQGateError`):

   - *đủ* (completeness): phiên cuối không thiếu cả thị trường, thiếu hẳn một sàn thì cảnh báo;
   - *đúng miền* (validity): đủ cột, không thiếu giá, không giá ≤ 0;
   - *duy nhất* (uniqueness): một nến mỗi (mã, ngày) sau khử trùng;
   - *nhất quán* (consistency): tỉ lệ nến phải sửa OHLC;
   - *đúng hạn* (timeliness): phiên cuối so với lịch giao dịch (:func:`~vnstock_ml.data.calendar.check_freshness`);
   - *chính xác* (accuracy): đơn vị giá (đồng, không phải nghìn đồng) và tỉ lệ bước nhảy chưa giải thích.

Cờ ``is_bad_bar``, ``bad_return``, ``is_jump`` không xoá dòng: feature và nhãn (M2) quyết định bỏ quan sát nào, nhờ vậy
lưới phiên vẫn liền và có thể đối chiếu lại từng ca.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from vnstock_ml.data.calendar import StaleDataError, TradingCalendar, check_freshness
from vnstock_ml.data.returns import flag_returns
from vnstock_ml.data.schema import PRICE_COLUMNS, REQUIRED, conform

# Ngưỡng của gate, đo trên bản kéo DNSE 10/12/2026 (3,52 triệu nến).
MIN_MEDIAN_CLOSE_VND = 1000  # trung vị giá đóng cửa của bản kéo = 8.110 đồng; < 1.000 đồng gần như chắc là nghìn đồng
MAX_REPAIRED_SHARE = 0.02  # bản kéo 10/12/2026: 29.227 nến (0,83 %) lệch OHLC tính cả open (4.280 nếu chỉ xét close);
# contract gold_bars_1d_source ghi ~0,8 % (30/11/2026)
MAX_JUMP_SHARE = 0.001  # EDA: lỗi thật chạm 0,08 % nhãn
KEY = ["symbol", "trade_date"]


class DQGateError(RuntimeError):
    """Dữ liệu không qua DQ gate; ``report`` giữ chi tiết từng kiểm tra."""

    def __init__(self, report: GateReport) -> None:
        self.report = report
        failed = "; ".join(f"{c.name}: {c.detail}" for c in report.failed())
        super().__init__(f"DQ gate fail — {failed}")


@dataclass(frozen=True)
class Check:
    name: str
    dimension: str  # completeness | validity | uniqueness | consistency | timeliness | accuracy
    severity: str  # error (chặn) | warn (báo, không chặn)
    passed: bool
    value: float
    threshold: float | None
    detail: str


@dataclass
class GateReport:
    checks: list[Check] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def add(
        self, name: str, dimension: str, severity: str, passed: bool, value: float, threshold: float | None, detail: str
    ) -> None:
        self.checks.append(Check(name, dimension, severity, bool(passed), float(value), threshold, detail))

    def failed(self, severity: str = "error") -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == severity]

    @property
    def passed(self) -> bool:
        return not self.failed("error")


@dataclass
class CleanResult:
    bars: pd.DataFrame
    calendar: TradingCalendar
    report: GateReport


# --- từng bước: nhận nến, ghi kiểm tra và số đếm vào báo cáo, trả nến đã xử lý ----------------------------------------


def _drop_null(bars: pd.DataFrame, rep: GateReport) -> pd.DataFrame:
    null = bars[list(REQUIRED)].isna().any(axis=1)
    n = rep.counts["null_required"] = int(null.sum())
    detail = f"{n:,} nến thiếu giá/khối lượng — đã loại"
    rep.add("required_not_null", "validity", "warn", n == 0, n, 0, detail)
    return bars[~null].astype(dict.fromkeys((*PRICE_COLUMNS, "volume_shares"), "int64"))


def _drop_nonpositive(bars: pd.DataFrame, rep: GateReport) -> pd.DataFrame:
    bad = (bars[list(PRICE_COLUMNS)] <= 0).any(axis=1)
    n = rep.counts["nonpositive_price"] = int(bad.sum())
    detail = f"{n:,} nến giá ≤ 0 ({bars.loc[bad, 'symbol'].nunique()} mã) — đã loại"
    rep.add("price_positive", "validity", "warn", n == 0, n, 0, detail)
    return bars[~bad]


def _merge_duplicates(bars: pd.DataFrame, rep: GateReport) -> pd.DataFrame:
    """Một nến mỗi (mã, ngày): giữ nến khối lượng lớn nhất; hoà thì nến đóng dấu muộn hơn (09:00).

    Không dùng luật "luôn giữ 09:00": ngày 07/04/2023 nến 07:00 mới là nến đúng (EDA notebook 01, ví dụ HPG, PGC).
    """
    n = rep.counts["duplicates_merged"] = int(bars.duplicated(KEY).sum())
    out = bars.sort_values([*KEY, "volume_shares", "bar_time"], na_position="first", kind="mergesort")
    out = out.drop_duplicates(KEY, keep="last")
    detail = f"{n:,} cặp (mã, ngày) trùng đã gộp theo luật khối lượng lớn nhất"
    rep.add("duplicates_merged", "uniqueness", "warn", True, n, None, detail)
    unique = not out.duplicated(KEY).any()
    rep.add("pk_unique", "uniqueness", "error", unique, 0 if unique else 1, 0, "một nến mỗi (mã, ngày)")
    return out


def _check_price_unit(bars: pd.DataFrame, rep: GateReport) -> None:
    median = float(bars["close_vnd"].median())
    detail = f"trung vị giá đóng cửa {median:,.0f} đồng (nhỏ hơn 1.000 = nghi còn nghìn đồng)"
    ok = median >= MIN_MEDIAN_CLOSE_VND
    rep.add("price_unit_vnd", "accuracy", "error", ok, median, MIN_MEDIAN_CLOSE_VND, detail)


def _repair_ohlc(bars: pd.DataFrame, rep: GateReport) -> pd.DataFrame:
    """Kéo ``high``/``low`` ra cho bao được ``open``/``close`` (không bịa giá), gắn cờ ``is_repaired``."""
    o, h, low, c = (bars[k].to_numpy() for k in PRICE_COLUMNS)
    bad = (c > h) | (c < low) | (o > h) | (o < low) | (h < low)
    out = bars.assign(
        is_repaired=bad, high_vnd=np.maximum.reduce([o, h, low, c]), low_vnd=np.minimum.reduce([o, h, low, c])
    )
    n, share = int(bad.sum()), float(out["is_repaired"].mean())
    rep.counts["repaired"] = n
    detail = f"{n:,} nến ({share:.2%}) phải kéo high/low ra cho bao open/close"
    rep.add("ohlc_consistent", "consistency", "warn", share <= MAX_REPAIRED_SHARE, share, MAX_REPAIRED_SHARE, detail)
    return out


def _infer_calendar(bars: pd.DataFrame, min_coverage: float, rep: GateReport) -> TradingCalendar:
    calendar, excluded = TradingCalendar.from_bars(bars, min_coverage)
    n = rep.counts["days_excluded"] = len(excluded)
    days = ", ".join(f"{d:%d/%m/%Y} ({v:.0%})" for d, v in excluded.items()) or "không có"
    detail = f"ngày bị loại khỏi lịch vì thiếu cả thị trường: {days}"
    rep.add("calendar_days", "completeness", "warn", True, n, None, detail)
    return calendar


def _drop_off_calendar(bars: pd.DataFrame, calendar: TradingCalendar, rep: GateReport) -> pd.DataFrame:
    off = calendar.sess_of(bars["trade_date"]) < 0
    n = rep.counts["off_calendar"] = int(off.sum())
    if n:
        detail = f"{n:,} nến rơi vào ngày không phải phiên — đã loại"
        rep.add("off_calendar", "completeness", "warn", True, n, None, detail)
    return bars[~off]


def _check_last_session(bars: pd.DataFrame, min_coverage: float, rep: GateReport) -> None:
    per_day = bars.groupby("trade_date")["symbol"].nunique().sort_index()
    last, before = per_day.iloc[-1], per_day.iloc[-21:-1]
    share = float(last / before.median()) if len(before) else 1.0
    detail = f"phiên cuối {per_day.index[-1]:%d/%m/%Y}: {last:,} mã = {share:.0%} trung vị 20 phiên trước"
    rep.add("last_session_coverage", "completeness", "error", share >= min_coverage, share, min_coverage, detail)

    # vắng hẳn một sàn thì tổng số mã vẫn trên ngưỡng (24/12/2026 HNX nghỉ: còn 76 %), nên xét riêng từng sàn
    recent = bars[bars["trade_date"] >= per_day.index[-21:][0]]
    per_exchange = recent.groupby(["trade_date", "exchange"])["symbol"].nunique().unstack(fill_value=0)
    left = per_exchange.iloc[-1] / per_exchange.iloc[:-1].median()
    left = left[left < min_coverage]
    gone = ", ".join(f"{ex} còn {v:.0%} số mã" for ex, v in left.items()) or "không có"
    detail = f"sàn thiếu nến ở phiên cuối {per_day.index[-1]:%d/%m/%Y}: {gone}"
    rep.add("last_session_exchanges", "completeness", "warn", left.empty, len(left), 0, detail)


def _check_freshness(
    bars: pd.DataFrame, calendar: TradingCalendar, asof: date | None, max_stale: int, rep: GateReport
) -> None:
    name = ("freshness", "timeliness")
    if asof is None:
        rep.add(*name, "warn", True, 0, max_stale, "bỏ qua (không có asof)")
        return
    last = bars["trade_date"].max()
    try:
        lag = check_freshness(last.date(), calendar, asof, max_stale)
    except StaleDataError as e:
        rep.add(*name, "error", False, calendar.sessions_between(last.date(), asof), max_stale, str(e))
        return
    detail = f"phiên cuối {last:%d/%m/%Y}, trễ {lag} phiên so với lịch tại {pd.Timestamp(asof):%d/%m/%Y}"
    rep.add(*name, "error", True, lag, max_stale, detail)


def _flag_returns(
    bars: pd.DataFrame,
    calendar: TradingCalendar,
    history: pd.DataFrame | None,
    price_tol: float,
    tick_vnd: int,
    rep: GateReport,
) -> pd.DataFrame:
    bars, st = flag_returns(bars, calendar, history, price_tol, tick_vnd)
    rep.counts.update(st)
    if n := st["no_exchange_history"]:
        detail = f"{n:,} nến có khớp không có sàn tại ngày — tạm dùng sàn hiện tại (rò rỉ tương lai)"
        rep.add("exchange_history", "accuracy", "warn", False, n, 0, detail)
    share = st["jump"] / max(st["returns_1_session"], 1)
    detail = (
        f"{st['breaches']:,} lợi suất vượt biên độ: {st['spike']} nến sai quay về, {st['plateau']} đoạn sai hệ số, "
        f"{st['bad_day']} ngày lệch, {st['first_session']} phiên đầu, "
        f"{st['jump']} chưa giải thích ({share:.3%} lợi suất 1 phiên)"
    )
    rep.add("unexplained_jumps", "accuracy", "warn", share <= MAX_JUMP_SHARE, share, MAX_JUMP_SHARE, detail)
    return bars


# --- gate -----------------------------------------------------------------------------------------------------------


def clean_bars(
    raw: pd.DataFrame,
    *,
    price_tol: float,
    tick_vnd: int,
    min_coverage: float,
    max_stale_sessions: int = 0,
    calendar: TradingCalendar | None = None,
    exchange_history: pd.DataFrame | None = None,
    asof: date | None = None,
) -> CleanResult:
    """Áp luật DQ lên nến thô (schema chuẩn) và chấm gate; không raise, người gọi xem ``report.passed``.

    ``calendar=None``: suy lịch từ dữ liệu (máy DS). ``asof=None``: bỏ kiểm độ tươi (vd. train trên một bản kéo cũ).
    """
    rep = GateReport()
    bars = conform(raw)
    n = rep.counts["rows_in"] = len(bars)
    rep.add("not_empty", "completeness", "error", n > 0, n, 1, f"{n:,} nến")
    if n == 0:
        return CleanResult(bars, calendar or TradingCalendar([pd.Timestamp("1970-01-01")], "empty"), rep)
    bars = _drop_null(bars, rep)
    bars = _drop_nonpositive(bars, rep)
    bars = _merge_duplicates(bars, rep)
    _check_price_unit(bars, rep)
    bars = _repair_ohlc(bars, rep)
    bars["is_traded"] = bars["volume_shares"] > 0
    if calendar is None:
        calendar = _infer_calendar(bars, min_coverage, rep)
    bars = _drop_off_calendar(bars, calendar, rep)
    _check_last_session(bars, min_coverage, rep)
    _check_freshness(bars, calendar, asof, max_stale_sessions, rep)
    bars = _flag_returns(bars, calendar, exchange_history, price_tol, tick_vnd, rep)
    rep.counts["rows_out"] = len(bars)
    return CleanResult(bars.reset_index(drop=True), calendar, rep)
