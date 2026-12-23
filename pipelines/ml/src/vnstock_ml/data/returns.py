"""Lợi suất giữa hai nến có khớp và cờ vượt biên độ: bước cuối của DQ gate (T032; EDA notebook 05, 06).

Một lợi suất 1 phiên vượt biên độ sàn ("ca vượt") là một trong năm loại, xét theo ca vượt liền trước, liền sau của
cùng mã:

- **nến sai quay về** (spike): một nến sai, phiên sau quay về; nến đó là ``is_bad_bar``, hai lợi suất quanh nó là
  ``bad_return``;
- **đoạn sai hệ số** (plateau): một đoạn nến sai hệ số, mở và đóng bằng hai bước ngược dấu gần bằng nhau;
- **ngày lệch** (bad day): nhiều mã cùng vượt một chút trong một ngày;
- **phiên đầu** của mã: không có biên độ thường, không gắn cờ;
- **chưa giải thích**: phần còn lại → ``is_jump``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vnstock_ml.data.calendar import TradingCalendar
from vnstock_ml.data.price_limits import band_limits, exchange_at
from vnstock_ml.data.schema import EXCHANGES

SPIKE_MIN_REVERSAL = 0.05  # phiên sau đi ngược ít nhất 5 %
SPIKE_MAX_RESIDUAL = 0.25  # tổng hai bước còn ≤ 25 % bước đầu
PLATEAU_MIN_STEP = 0.12  # hai bước ≥ 12 %, ngược dấu
PLATEAU_MAX_SUM = 0.07  # tổng hai bước ≤ 7 % (giá thật vẫn đi trong đoạn)
PLATEAU_MAX_SESSIONS = 250  # cách nhau ≤ 250 phiên
ISOLATED_MAX_NEAR = 2  # "lẻ loi": ≤ 2 ca vượt của cùng mã trong ±250 phiên
BAD_DAY_MIN_CASES = 3  # ngày có ≥ 3 ca vượt lẻ loi, mỗi ca vượt < 2 điểm % → nến lệch theo ngày
BAD_DAY_MAX_EXCESS = 0.02

_USED = ["symbol", "trade_date", "sess", "ex_at", "close_vnd", "high_vnd", "low_vnd"]


def _against_previous(traded: pd.DataFrame) -> pd.DataFrame:
    """Nến có khớp + giá và phiên của lần khớp trước, log-lợi suất ``r``, số phiên cách nhau ``gap``."""
    g = traded.groupby("symbol", sort=False)
    prev = {f"prev_{c}": g[c].shift(1) for c in ("close_vnd", "high_vnd", "low_vnd")}
    t = traded.assign(first_sess=g["sess"].transform("min"), gap=traded["sess"] - g["sess"].shift(1), **prev)
    return t.assign(r=np.log(t["close_vnd"] / t["prev_close_vnd"]))


def _within_band(x: pd.DataFrame, price_tol: float, tick_vnd: int) -> np.ndarray:
    """Lợi suất 1 phiên có nằm trong biên độ của sàn tại ngày đó; chỉ nhích một bước giá thì luôn hợp lệ.

    UPCoM: giá tham chiếu là bình quân phiên trước, nằm trong [low, high] của phiên trước. Nhãn nhiều sàn: đạt ở một
    sàn là đủ.
    """
    lim = band_limits(x["trade_date"])
    pct = np.expm1(x["r"]).abs().to_numpy()
    upcom = (x["close_vnd"] <= (1 + lim["UPCoM"]) * x["prev_high_vnd"] * (1 + price_tol)) & (
        x["close_vnd"] >= (1 - lim["UPCoM"]) * x["prev_low_vnd"] * (1 - price_tol)
    )
    ok_by_exchange = {
        "HOSE": pct <= lim["HOSE"] + price_tol,
        "HNX": pct <= lim["HNX"] + price_tol,
        "UPCoM": upcom.to_numpy(),
    }
    labels = x["ex_at"].fillna("").astype(str)
    ok = ((x["close_vnd"] - x["prev_close_vnd"]).abs() <= tick_vnd).to_numpy()
    for ex in EXCHANGES:
        ok = ok | (labels.str.contains(ex, regex=False).to_numpy() & ok_by_exchange[ex])
    return ok


def _with_neighbours(cases: pd.DataFrame) -> pd.DataFrame:
    """Ca vượt + ca liền trước, liền sau của cùng mã (lợi suất, cách mấy phiên) và số ca trong ±250 phiên."""
    o = cases[["symbol", "trade_date", "sess", "ex_at", "r", "first_sess"]].sort_values(["symbol", "sess"])
    near = np.zeros(len(o), dtype="int64")
    for idx in o.groupby("symbol", sort=False).indices.values():
        s = o["sess"].to_numpy()[idx]
        up_to = np.searchsorted(s, s + PLATEAU_MAX_SESSIONS, "right")
        near[idx] = up_to - np.searchsorted(s, s - PLATEAU_MAX_SESSIONS, "left")
    g = o.groupby("symbol", sort=False)
    return o.assign(
        n_near=near,
        next_r=g["r"].shift(-1),
        next_sess=g["sess"].shift(-1),
        prev_r=g["r"].shift(1),
        prev_sess=g["sess"].shift(1),
    )


def _reverses(a: pd.Series, b: pd.Series) -> pd.Series:
    """Bước ``b`` ngược dấu bước ``a``."""
    return np.sign(a) == -np.sign(b)


def _is_spike(a: pd.Series, b: pd.Series) -> pd.Series:
    return _reverses(a, b) & (b.abs() > SPIKE_MIN_REVERSAL) & ((a + b).abs() <= SPIKE_MAX_RESIDUAL * a.abs())


def _is_plateau(a: pd.Series, b: pd.Series) -> pd.Series:
    big = (a.abs() >= PLATEAU_MIN_STEP) & (b.abs() >= PLATEAU_MIN_STEP)
    return _reverses(a, b) & big & ((a + b).abs() <= PLATEAU_MAX_SUM)


def _classify(o: pd.DataFrame) -> pd.DataFrame:
    """Loại của từng ca vượt (cột bool, cùng index với ``o``)."""
    to_next, from_prev = o["next_sess"] - o["sess"], o["sess"] - o["prev_sess"]
    isolated = o["ex_at"].isin(["HOSE", "HNX"]) & (o["n_near"] <= ISOLATED_MAX_NEAR)
    lim = band_limits(o["trade_date"])
    excess = np.expm1(o["r"]).abs() - np.where(o["ex_at"] == "HOSE", lim["HOSE"], lim["HNX"])
    per_day = o[isolated].groupby("trade_date").size()
    bad_days = per_day.index[per_day >= BAD_DAY_MIN_CASES]
    kind = pd.DataFrame(
        {
            "spike_start": (to_next == 1) & _is_spike(o["r"], o["next_r"]),  # nến tại ca này sai, phiên sau quay về
            "spike_end": (from_prev == 1) & _is_spike(o["prev_r"], o["r"]),
            "plateau_start": isolated & (to_next <= PLATEAU_MAX_SESSIONS) & _is_plateau(o["r"], o["next_r"]),
            "plateau_end": isolated & (from_prev <= PLATEAU_MAX_SESSIONS) & _is_plateau(o["prev_r"], o["r"]),
            "bad_day": isolated & o["trade_date"].isin(bad_days) & (excess < BAD_DAY_MAX_EXCESS),
        }
    )
    bad = kind.any(axis=1)
    first = (o["sess"] - o["first_sess"]) <= 1
    return kind.assign(bad_return=bad, first_session=first & ~bad, jump=~bad & ~first)


def flag_returns(
    bars: pd.DataFrame, calendar: TradingCalendar, history: pd.DataFrame | None, price_tol: float, tick_vnd: int
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Thêm ``sess``, ``ex_at``, ``r`` (log-lợi suất so với nến khớp trước), ``gap`` (số phiên giữa hai nến),
    ``breach``, ``is_bad_bar``, ``bad_return``, ``is_jump``; trả thêm số ca từng loại.

    Chỉ nến có khớp mới có lợi suất, và chỉ lợi suất 1 phiên (``gap == 1``) mới so với biên độ.
    """
    b = bars.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)
    b["sess"] = calendar.sess_of(b["trade_date"])
    b["ex_at"], no_history = exchange_at(b, history)
    traded = _against_previous(b.loc[b["is_traded"], _USED])
    b["r"], b["gap"] = traded["r"], traded["gap"]
    one_session = traded[traded["gap"].eq(1) & traded["r"].notna()]
    cases = _with_neighbours(one_session[~_within_band(one_session, price_tol, tick_vnd)])
    kind = _classify(cases)

    b["breach"] = b.index.isin(cases.index)
    b["is_bad_bar"] = b.index.isin(kind.index[kind["spike_start"]])
    for i in kind.index[kind["plateau_start"]]:  # đoạn nến sai hệ số: từ ca mở đoạn tới trước ca đóng đoạn
        c = cases.loc[i]
        b.loc[(b["symbol"] == c["symbol"]) & b["sess"].between(c["sess"], c["next_sess"] - 1), "is_bad_bar"] = True
    b["bad_return"] = b.index.isin(kind.index[kind["bad_return"]])
    b["is_jump"] = b.index.isin(kind.index[kind["jump"]])
    stats = {
        "returns_1_session": len(one_session),
        "breaches": len(cases),
        # bản kéo 10/12/2026: 51.210 nến thiếu sàn (gồm 9 mã không có trong bảng) đều là nến volume 0; nến có khớp: 0
        "no_exchange_history": int((no_history & b["is_traded"]).sum()),
        "spike": int((kind["spike_start"] | kind["spike_end"]).sum()),
        "plateau": int((kind["plateau_start"] | kind["plateau_end"]).sum()),
        "bad_day": int(kind["bad_day"].sum()),
        "first_session": int(kind["first_session"].sum()),
        "jump": int(kind["jump"].sum()),
    }
    return b, stats
