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
   ==================================  ====================================================================

2. **Chấm 6 chiều chất lượng** và chặn pipeline khi có lỗi mức ``error`` (:class:`DQGateError`):

   - *đủ* (completeness): phiên cuối không thiếu cả thị trường;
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
from vnstock_ml.data.schema import EXCHANGES, PRICE_COLUMNS, REQUIRED, conform

# Biên độ dao động theo sàn và theo ngày (quyết định của UBCKNN): HOSE 5 → 7 %, HNX 7 → 10 % từ 15/01/2013;
# UPCoM 10 → 15 % từ 01/07/2015 (EDA notebook 06, mục 1).
HOSE_HNX_CHANGE = pd.Timestamp("2013-01-15")
UPCOM_CHANGE = pd.Timestamp("2015-07-01")

# Phân loại bước nhảy (EDA notebook 05): "spike" = một nến sai, phiên sau quay về; "plateau" = một đoạn nến sai hệ số.
SPIKE_MIN_REVERSAL = 0.05  # phiên sau đi ngược ít nhất 5 %
SPIKE_MAX_RESIDUAL = 0.25  # tổng hai bước còn ≤ 25 % bước đầu
PLATEAU_MIN_STEP = 0.12  # hai bước ≥ 12 %, ngược dấu
PLATEAU_MAX_SUM = 0.07  # tổng hai bước ≤ 7 % (giá thật vẫn đi trong đoạn)
PLATEAU_MAX_SESSIONS = 250  # cách nhau ≤ 250 phiên
ISOLATED_MAX_NEAR = 2  # "lẻ loi": ≤ 2 ca vượt của cùng mã trong ±250 phiên
BAD_DAY_MIN_CASES = 3  # ngày có ≥ 3 ca vượt lẻ loi, mỗi ca vượt < 2 điểm % → nến lệch theo ngày
BAD_DAY_MAX_EXCESS = 0.02

# Ngưỡng của gate. Giá trị đo trên bản kéo DNSE 10/12/2026 (3,52 triệu nến) ghi ở docstring của từng kiểm tra.
MIN_MEDIAN_CLOSE_VND = 1000  # trung vị giá đóng cửa của bản kéo = 8.110 đồng; < 1.000 đồng gần như chắc là nghìn đồng
MAX_REPAIRED_SHARE = 0.02  # bản kéo 10/12/2026: 29.227 nến (0,83 %) lệch OHLC tính cả open (4.280 nếu chỉ xét close);
# contract gold_bars_1d_source ghi ~0,8 % (30/11/2026)
MAX_JUMP_SHARE = 0.001  # EDA: lỗi thật chạm 0,08 % nhãn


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

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise DQGateError(self)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([c.__dict__ for c in self.checks])


@dataclass
class CleanResult:
    bars: pd.DataFrame
    calendar: TradingCalendar
    report: GateReport


# ── luật từng bước ────────────────────────────────────────────────────────────────────────────────────────────────


def dedupe(bars: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Một nến mỗi (mã, ngày): giữ nến khối lượng lớn nhất; hoà thì nến đóng dấu muộn hơn (09:00).

    Không dùng luật "luôn giữ 09:00": ngày 07/04/2023 nến 07:00 mới là nến đúng (EDA notebook 01, ví dụ HPG, PGC).
    Trả về số cặp trùng đã gộp.
    """
    n_dup = int(bars.duplicated(["symbol", "trade_date"]).sum())
    out = bars.sort_values(
        ["symbol", "trade_date", "volume_shares", "bar_time"], na_position="first", kind="mergesort"
    ).drop_duplicates(["symbol", "trade_date"], keep="last")
    return out, n_dup


def repair_ohlc(bars: pd.DataFrame) -> pd.DataFrame:
    """Kéo ``high``/``low`` ra cho bao được ``open``/``close`` (không bịa giá), gắn cờ ``is_repaired``."""
    o, h, low, c = (bars[k].to_numpy() for k in PRICE_COLUMNS)
    bad = (c > h) | (c < low) | (o > h) | (o < low) | (h < low)
    bars = bars.copy()
    bars["is_repaired"] = bad
    bars["high_vnd"] = np.maximum.reduce([o, h, low, c])
    bars["low_vnd"] = np.minimum.reduce([o, h, low, c])
    return bars


def band_limits(trade_date: pd.Series) -> dict[str, np.ndarray]:
    """Biên độ của **ngày đó** cho từng sàn (tỉ lệ, vd. 0,07)."""
    t = pd.to_datetime(trade_date).to_numpy()
    return {
        "HOSE": np.where(t < HOSE_HNX_CHANGE.to_datetime64(), 0.05, 0.07),
        "HNX": np.where(t < HOSE_HNX_CHANGE.to_datetime64(), 0.07, 0.10),
        "UPCoM": np.where(t < UPCOM_CHANGE.to_datetime64(), 0.10, 0.15),
    }


def exchange_at(bars: pd.DataFrame, history: pd.DataFrame | None) -> tuple[pd.Series, pd.Series]:
    """Sàn tại ngày giao dịch, từ bảng lịch sử sàn (``symbol, exchange, valid_from, valid_to``).

    Nhãn nhiều sàn (vd. ``HNX|UPCoM``, khoảng chuyển sàn chưa rõ) giữ nguyên. Ngày không thuộc đoạn nào thì dùng sàn
    hiện tại và trả mặt nạ các dòng đó — sàn hiện tại cho dữ liệu cũ là rò rỉ tương lai (EDA 06: 3,89 % quan sát
    universe 12/2022–11/2026 có sàn khác sàn hiện tại).
    """
    current = bars["exchange"].astype("string")
    if history is None or history.empty:
        return current, pd.Series(True, index=bars.index)
    h = (
        history.dropna(subset=["valid_from"])
        .assign(
            valid_from=lambda d: pd.to_datetime(d["valid_from"]).astype("datetime64[ns]"),
            valid_to=lambda d: pd.to_datetime(d["valid_to"]).astype("datetime64[ns]"),
        )
        .sort_values("valid_from")
    )
    left = bars[["symbol", "trade_date"]].reset_index().sort_values("trade_date")
    m = pd.merge_asof(
        left,
        h[["symbol", "exchange", "valid_from", "valid_to"]].astype({"symbol": "string"}),
        left_on="trade_date",
        right_on="valid_from",
        by="symbol",
        direction="backward",
    )
    m.loc[m["trade_date"] > m["valid_to"], "exchange"] = pd.NA
    ex = m.set_index("index")["exchange"].reindex(bars.index).astype("string")
    missing = ex.isna()
    return ex.fillna(current), missing


def flag_returns(
    bars: pd.DataFrame,
    calendar: TradingCalendar,
    history: pd.DataFrame | None,
    price_tol: float,
    tick_vnd: int,
    explained: set[tuple[str, pd.Timestamp]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Lợi suất giữa hai nến có khớp liên tiếp của một mã + cờ vượt biên độ.

    Thêm cột ``sess``, ``ex_at``, ``r`` (log-lợi suất so với nến khớp trước), ``gap`` (số phiên giữa hai nến),
    ``breach``, ``is_bad_bar``, ``bad_return``, ``is_jump``. Chỉ lợi suất 1 phiên (``gap == 1``) mới so với biên độ.
    ``explained``: các (mã, ngày) có sự kiện giải thích được bước nhảy (GDKHQ, ``silver.corp_events``) — không gắn
    ``is_jump``.
    """
    b = bars.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)
    b["sess"] = calendar.sess_of(b["trade_date"])
    b["ex_at"], no_hist = exchange_at(b, history)
    # chỉ nến có khớp mới so biên độ; trên bản kéo 10/12/2026 có 51.210 nến thiếu sàn (gồm 9 mã không có trong bảng),
    # nhưng tất cả đều là nến volume 0 — nến có khớp thiếu sàn: 0
    n_no_hist = int((no_hist & b["is_traded"]).sum())
    for col in ("r", "gap"):
        b[col] = np.nan
    for col in ("breach", "is_bad_bar", "bad_return", "is_jump"):
        b[col] = False

    t = b[b["is_traded"]]
    g = t.groupby("symbol", sort=False)
    p_close, p_high, p_low, p_sess = (g[c].shift(1) for c in ("close_vnd", "high_vnd", "low_vnd", "sess"))
    first_sess = g["sess"].transform("min")
    r = np.log(t["close_vnd"] / p_close)
    gap = t["sess"] - p_sess
    b.loc[t.index, "r"] = r
    b.loc[t.index, "gap"] = gap

    one = gap.eq(1) & r.notna()
    x = t[one]
    lim = band_limits(x["trade_date"])
    pct = np.expm1(r[one]).abs().to_numpy()
    one_tick = ((x["close_vnd"] - p_close[one]).abs() <= tick_vnd).to_numpy()
    ok_by_ex = {
        "HOSE": pct <= lim["HOSE"] + price_tol,
        "HNX": pct <= lim["HNX"] + price_tol,
        # UPCoM: tham chiếu = giá bình quân phiên trước, nằm trong [low, high] của phiên trước
        "UPCoM": (
            (x["close_vnd"] <= (1 + lim["UPCoM"]) * p_high[one] * (1 + price_tol))
            & (x["close_vnd"] >= (1 - lim["UPCoM"]) * p_low[one] * (1 - price_tol))
        ).to_numpy(),
    }
    labels = x["ex_at"].fillna("").astype(str)
    ok = one_tick.copy()
    for ex in EXCHANGES:
        ok |= labels.str.contains(ex, regex=False).to_numpy() & ok_by_ex[ex]
    breach_idx = x.index[~ok]
    b.loc[breach_idx, "breach"] = True

    stats = {"returns_1_session": int(one.sum()), "breaches": len(breach_idx), "no_exchange_history": n_no_hist}
    if len(breach_idx) == 0:
        stats.update(spike=0, plateau=0, bad_day=0, first_session=0, explained=0, jump=0)
        return b, stats

    o = b.loc[breach_idx, ["symbol", "trade_date", "sess", "ex_at", "r"]].copy()
    o["first"] = (o["sess"] - first_sess.loc[breach_idx]) <= 1
    o["lim_ex"] = o["ex_at"].isin(["HOSE", "HNX"])
    band = np.where(o["ex_at"] == "HOSE", band_limits(o["trade_date"])["HOSE"], band_limits(o["trade_date"])["HNX"])
    o["excess"] = np.expm1(o["r"]).abs() - band
    o = o.sort_values(["symbol", "sess"])
    o["n_near"] = 0
    for _, idx in o.groupby("symbol", sort=False).indices.items():
        s = o["sess"].to_numpy()[idx]
        o.iloc[idx, o.columns.get_loc("n_near")] = np.searchsorted(
            s, s + PLATEAU_MAX_SESSIONS, "right"
        ) - np.searchsorted(s, s - PLATEAU_MAX_SESSIONS, "left")
    go = o.groupby("symbol", sort=False)
    o["nx_r"], o["nx_sess"] = go["r"].shift(-1), go["sess"].shift(-1)
    o["pv_r"], o["pv_sess"] = go["r"].shift(1), go["sess"].shift(1)
    nxt, prv = o["nx_sess"] - o["sess"], o["sess"] - o["pv_sess"]

    def spike(a: pd.Series, c: pd.Series) -> pd.Series:
        return (
            (np.sign(a) == -np.sign(c))
            & (c.abs() > SPIKE_MIN_REVERSAL)
            & ((a + c).abs() <= SPIKE_MAX_RESIDUAL * a.abs())
        )

    def plateau(a: pd.Series, c: pd.Series) -> pd.Series:
        return (
            (np.sign(a) == -np.sign(c))
            & (a.abs() >= PLATEAU_MIN_STEP)
            & (c.abs() >= PLATEAU_MIN_STEP)
            & ((a + c).abs() <= PLATEAU_MAX_SUM)
        )

    iso = o["lim_ex"] & (o["n_near"] <= ISOLATED_MAX_NEAR)
    spike_start = (nxt == 1) & spike(o["r"], o["nx_r"])  # nến tại ca này sai, phiên sau quay về
    spike_end = (prv == 1) & spike(o["pv_r"], o["r"])
    plat_start = iso & (nxt <= PLATEAU_MAX_SESSIONS) & plateau(o["r"], o["nx_r"])
    plat_end = iso & (prv <= PLATEAU_MAX_SESSIONS) & plateau(o["pv_r"], o["r"])
    day_cnt = o[iso].groupby("trade_date").size()
    bad_days = set(day_cnt[day_cnt >= BAD_DAY_MIN_CASES].index)
    bad_day = iso & o["trade_date"].isin(bad_days) & (o["excess"] < BAD_DAY_MAX_EXCESS)

    bad_ret = spike_start | spike_end | plat_start | plat_end | bad_day
    b.loc[o.index[bad_ret], "bad_return"] = True
    b.loc[o.index[spike_start], "is_bad_bar"] = True
    # đoạn nến sai hệ số: từ ca mở đoạn tới trước ca đóng đoạn
    for i in o.index[plat_start]:
        sym, s0, s1 = o.at[i, "symbol"], o.at[i, "sess"], o.at[i, "nx_sess"]
        seg = (b["symbol"] == sym) & (b["sess"] >= s0) & (b["sess"] < s1)
        b.loc[seg, "is_bad_bar"] = True

    ev = pd.Series(False, index=o.index)
    if explained:
        ev = pd.Series([(s, d) in explained for s, d in zip(o["symbol"], o["trade_date"], strict=True)], index=o.index)
    jump = ~bad_ret & ~o["first"] & ~ev
    b.loc[o.index[jump], "is_jump"] = True
    stats.update(
        spike=int((spike_start | spike_end).sum()),
        plateau=int((plat_start | plat_end).sum()),
        bad_day=int(bad_day.sum()),
        first_session=int((o["first"] & ~bad_ret).sum()),
        explained=int((ev & ~bad_ret & ~o["first"]).sum()),
        jump=int(jump.sum()),
    )
    return b, stats


# ── gate ──────────────────────────────────────────────────────────────────────────────────────────────────────────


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
    explained: set[tuple[str, pd.Timestamp]] | None = None,
) -> CleanResult:
    """Áp luật DQ lên nến thô (schema chuẩn) và chấm gate. Không raise — gọi ``result.report.raise_if_failed()``.

    ``calendar=None``: suy lịch từ dữ liệu (máy DS). ``asof=None``: bỏ kiểm độ tươi (vd. train trên một bản kéo cũ).
    """
    rep = GateReport()
    bars = conform(raw)
    n0 = len(bars)
    rep.counts["rows_in"] = n0
    rep.add("not_empty", "completeness", "error", n0 > 0, n0, 1, f"{n0:,} nến")
    if n0 == 0:
        return CleanResult(bars, calendar or TradingCalendar([pd.Timestamp("1970-01-01")], "empty"), rep)

    null = bars[list(REQUIRED)].isna().any(axis=1)
    rep.counts["null_required"] = int(null.sum())
    rep.add(
        "required_not_null",
        "validity",
        "warn",
        not null.any(),
        null.sum(),
        0,
        f"{int(null.sum()):,} nến thiếu giá/khối lượng — đã loại",
    )
    bars = bars[~null].copy()
    for col in (*PRICE_COLUMNS, "volume_shares"):
        bars[col] = bars[col].astype("int64")

    nonpos = (bars[list(PRICE_COLUMNS)] <= 0).any(axis=1)
    rep.counts["nonpositive_price"] = int(nonpos.sum())
    rep.add(
        "price_positive",
        "validity",
        "warn",
        not nonpos.any(),
        nonpos.sum(),
        0,
        f"{int(nonpos.sum()):,} nến giá ≤ 0 ({bars.loc[nonpos, 'symbol'].nunique()} mã) — đã loại",
    )
    bars = bars[~nonpos]

    bars, n_dup = dedupe(bars)
    rep.counts["duplicates_merged"] = n_dup
    rep.add(
        "duplicates_merged",
        "uniqueness",
        "warn",
        True,
        n_dup,
        None,
        f"{n_dup:,} cặp (mã, ngày) trùng đã gộp theo luật khối lượng lớn nhất",
    )
    unique = not bars.duplicated(["symbol", "trade_date"]).any()
    rep.add("pk_unique", "uniqueness", "error", unique, 0 if unique else 1, 0, "một nến mỗi (mã, ngày)")

    median_close = float(bars["close_vnd"].median())
    rep.add(
        "price_unit_vnd",
        "accuracy",
        "error",
        median_close >= MIN_MEDIAN_CLOSE_VND,
        median_close,
        MIN_MEDIAN_CLOSE_VND,
        f"trung vị giá đóng cửa {median_close:,.0f} đồng (nhỏ hơn 1.000 = nghi còn nghìn đồng)",
    )

    bars = repair_ohlc(bars)
    rep_share = float(bars["is_repaired"].mean())
    rep.counts["repaired"] = int(bars["is_repaired"].sum())
    rep.add(
        "ohlc_consistent",
        "consistency",
        "warn",
        rep_share <= MAX_REPAIRED_SHARE,
        rep_share,
        MAX_REPAIRED_SHARE,
        f"{rep.counts['repaired']:,} nến ({rep_share:.2%}) phải kéo high/low ra cho bao open/close",
    )
    bars["is_traded"] = bars["volume_shares"] > 0

    if calendar is None:
        calendar, excluded = TradingCalendar.from_bars(bars, min_coverage)
        rep.counts["days_excluded"] = len(excluded)
        rep.add(
            "calendar_days",
            "completeness",
            "warn",
            True,
            len(excluded),
            None,
            "ngày bị loại khỏi lịch vì thiếu cả thị trường: "
            + (", ".join(f"{d:%d/%m/%Y} ({v:.0%})" for d, v in excluded.items()) or "không có"),
        )
    off = calendar.sess_of(bars["trade_date"]) < 0
    rep.counts["off_calendar"] = int(off.sum())
    if off.any():
        rep.add(
            "off_calendar",
            "completeness",
            "warn",
            True,
            off.sum(),
            None,
            f"{int(off.sum()):,} nến rơi vào ngày không phải phiên — đã loại",
        )
    bars = bars[~off]

    last = bars["trade_date"].max()
    per_day = bars.groupby("trade_date")["symbol"].nunique().sort_index()
    prev = per_day.iloc[-21:-1]
    cov = float(per_day.iloc[-1] / prev.median()) if len(prev) else 1.0
    rep.add(
        "last_session_coverage",
        "completeness",
        "error",
        cov >= min_coverage,
        cov,
        min_coverage,
        f"phiên cuối {last:%d/%m/%Y}: {per_day.iloc[-1]:,} mã = {cov:.0%} trung vị 20 phiên trước",
    )

    if asof is None:
        rep.add("freshness", "timeliness", "warn", True, 0, max_stale_sessions, "bỏ qua (không có asof)")
    else:
        try:
            lag = check_freshness(last.date(), calendar, asof, max_stale_sessions)
            rep.add(
                "freshness",
                "timeliness",
                "error",
                True,
                lag,
                max_stale_sessions,
                f"phiên cuối {last:%d/%m/%Y}, trễ {lag} phiên so với lịch tại {pd.Timestamp(asof):%d/%m/%Y}",
            )
        except StaleDataError as e:
            rep.add(
                "freshness",
                "timeliness",
                "error",
                False,
                calendar.sessions_between(last.date(), asof),
                max_stale_sessions,
                str(e),
            )

    bars, st = flag_returns(bars, calendar, exchange_history, price_tol, tick_vnd, explained)
    rep.counts.update(st)
    if st["no_exchange_history"]:
        rep.add(
            "exchange_history",
            "accuracy",
            "warn",
            False,
            st["no_exchange_history"],
            0,
            f"{st['no_exchange_history']:,} nến có khớp không có sàn tại ngày — "
            "tạm dùng sàn hiện tại (rò rỉ tương lai)",
        )
    share = st["jump"] / max(st["returns_1_session"], 1)
    rep.add(
        "unexplained_jumps",
        "accuracy",
        "warn",
        share <= MAX_JUMP_SHARE,
        share,
        MAX_JUMP_SHARE,
        f"{st['breaches']:,} lợi suất vượt biên độ: {st['spike']} nến sai quay về, {st['plateau']} đoạn sai hệ số, "
        f"{st['bad_day']} ngày lệch, {st['first_session']} phiên đầu, {st['explained']} có sự kiện, "
        f"{st['jump']} chưa giải thích ({share:.3%} lợi suất 1 phiên)",
    )
    rep.counts["rows_out"] = len(bars)
    return CleanResult(bars.reset_index(drop=True), calendar, rep)
