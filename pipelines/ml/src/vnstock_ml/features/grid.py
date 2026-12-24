"""Lưới phiên (mã × phiên) và universe point-in-time (ADR-0013 mục 3; task T012, T040).

**Lưới phiên.** Mỗi mã có một dòng cho mọi phiên trên lịch, từ nến đầu tới nến cuối của mã. Không ``reindex`` về lịch
ngày liên tục rồi forward-fill: cách đó chèn 31,8 % ngày có lợi suất 0 giả và kéo cc20 xuống ~15 % (EDA notebook 04).
Phiên mã không khớp (hoặc DNSE không trả dòng, từ 2022) có ``is_traded = False`` và ``r2 = 0``: thay đổi giá
dồn vào lần khớp lại, vì ``r`` của phiên khớp kế tiếp được tính so với lần khớp trước (DQ gate).

**Lợi suất dùng cho feature và nhãn** (``r_use``): lợi suất của gate, trừ các lợi suất ``bad_return`` (nến sai quay về,
hai bước của đoạn sai hệ số, ngày lệch) được đặt về 0 — hai bước của một nến sai triệt tiêu nhau, nên đặt 0 giữ đúng
đường giá thật.

**Universe tại t** — chỉ dùng dữ liệu ≤ t (EDA notebook 01 mục 7; ~300 mã/ngày trong 4 năm gần nhất):

- GTGD trung vị 20 phiên ≥ ``min_value_vnd`` (phiên không khớp tính GTGD = 0);
- khớp lệnh ≥ ``min_traded_ratio`` số phiên trong 20 phiên;
- đã khớp ≥ ``min_history`` phiên.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vnstock_ml.data.calendar import TradingCalendar
from vnstock_ml.data.schema import PRICE_COLUMNS

UNIVERSE_WINDOW = 20

#: Cột lấy từ kết quả DQ gate sang lưới, dùng chung với bản Spark (:mod:`vnstock_ml.features.spark`).
BAR_COLS = [
    "symbol",
    "sess",
    "exchange",
    "ex_at",
    *PRICE_COLUMNS,
    "value_vnd",
    "is_traded",
    "is_repaired",
    "r",
    "gap",
    "is_bad_bar",
    "bad_return",
    "is_jump",
]
#: Cờ của gate: phiên mã không có nến thì là ``False``.
FLAGS = ("is_traded", "is_repaired", "is_bad_bar", "bad_return", "is_jump")


def positions(symbol: pd.Series) -> np.ndarray:
    """Vị trí của mỗi dòng trong khối của mã (0 = dòng đầu). Lưới phải sắp theo (symbol, sess): mỗi mã một khối liền."""
    codes = symbol.to_numpy()
    start = np.r_[True, codes[1:] != codes[:-1]] if len(codes) else np.zeros(0, bool)
    if int(start.sum()) != len(pd.unique(codes)):
        raise ValueError("lưới phải sắp theo (symbol, sess): mỗi mã một khối liền")
    idx = np.arange(len(codes))
    return idx - np.maximum.accumulate(np.where(start, idx, 0))


def window_sum(x: np.ndarray, pos: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Tổng (bỏ NaN) và số giá trị khác NaN của n dòng ≤ t trong cùng mã, cộng theo thứ tự cũ → mới.

    Đúng thứ tự Spark dùng cho khung ``rowsBetween(-(n-1), 0)`` (tính lại cả khung mỗi dòng, bắt đầu từ 0,0), nên bảng
    ``gold.ml_features`` và bản pandas trùng tới từng bit (T080). ``rolling().sum()`` cộng vào rồi trừ ra, sai số dồn
    theo độ dài chuỗi: 5 lợi suất có tổng đúng 0 ra ±1e-17 (log T082 mục 2.4).
    """
    total, count = np.zeros(len(x)), np.zeros(len(x), dtype=np.int64)
    for k in range(n - 1, -1, -1):
        v = np.full(len(x), np.nan)
        v[k:] = x[: len(x) - k]
        v[pos < k] = np.nan
        ok = ~np.isnan(v)
        total = total + np.where(ok, v, 0.0)
        count += ok
    return total, count


def window_std(x: np.ndarray, pos: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Độ lệch chuẩn mẫu của cửa sổ: √((c·Σx² − (Σx)²) / (c·(c − 1))), từ hai tổng của :func:`window_sum` (T080).

    Thay ``rolling().std()``: cách cộng rồi trừ trượt của pandas để lại độ lệch chuẩn khác 0 ở 24.459/274.652 cửa sổ giá
    đứng yên và trôi tới 2e-7 tương đối ở cửa sổ khác (log 2026-12-22-ml-features-spark-t080 mục 2). Giá là số nguyên
    đồng ≤ 1,36 triệu nên c·Σx² ≤ 5,6e14 < 2^53: tử số đúng tuyệt đối, cửa sổ đứng giá ra đúng 0. Spark tính đúng công
    thức này (``features.spark``), nên hai bản trùng từng bit. Trả (độ lệch chuẩn, số giá trị); c < 2 → trống.
    """
    s1, count = window_sum(x, pos, n)
    s2, _ = window_sum(x * x, pos, n)
    var = (count * s2 - s1 * s1) / np.maximum(count * (count - 1), 1)
    return np.where(count >= 2, np.sqrt(np.maximum(var, 0.0)), np.nan), count


def roll(df: pd.DataFrame, col: str | pd.Series, n: int, fn: str = "mean", min_periods: int | None = None) -> pd.Series:
    """Cửa sổ trượt theo từng mã trên lưới đã sắp (symbol, sess); cửa sổ chỉ gồm các dòng ≤ t.

    ``sum``, ``mean``: :func:`window_sum`. ``std``: :func:`window_std`. ``median``: ``rolling`` của pandas.
    """
    s = df[col] if isinstance(col, str) else col
    mp = min_periods or n
    if fn in ("sum", "mean"):
        total, count = window_sum(s.to_numpy("float64"), positions(df["symbol"]), n)
        out = total if fn == "sum" else total / np.maximum(count, 1)
        return pd.Series(np.where(count >= mp, out, np.nan), index=s.index)
    if fn == "std":
        sd, count = window_std(s.to_numpy("float64"), positions(df["symbol"]), n)
        return pd.Series(np.where(count >= mp, sd, np.nan), index=s.index)
    r = s.groupby(df["symbol"], sort=False).rolling(n, min_periods=mp)
    return getattr(r, fn)().reset_index(level=0, drop=True).sort_index()


def build_grid(
    bars: pd.DataFrame, calendar: TradingCalendar, extend_to: int | None = None, extend_within: int = UNIVERSE_WINDOW
) -> pd.DataFrame:
    """Lưới (mã × phiên) từ nến đã qua DQ gate (cần cột ``sess``, ``r``, cờ của gate).

    ``extend_to`` (chỉ predict, T081): mã có nến cuối trong ``extend_within`` phiên trước ``extend_to`` được kéo dòng
    tới ``extend_to``. Lúc train, phiên mã không khớp nằm giữa hai nến nên có dòng (``is_traded = False``). Ở phiên cuối
    của dữ liệu thì chưa có nến sau, nên không kéo thì mã nghỉ đúng phiên đó bị bỏ khỏi lần chấm dù vẫn thuộc universe.
    """
    b = bars[bars["sess"] >= 0][BAR_COLS]
    span = b.groupby("symbol")["sess"].agg(["min", "max"])
    if extend_to is not None:
        near = span["max"].between(extend_to - extend_within, extend_to - 1)
        span.loc[near, "max"] = extend_to
    lens = (span["max"] - span["min"] + 1).to_numpy()
    grid = pd.DataFrame(
        {
            "symbol": np.repeat(span.index.to_numpy(), lens),
            "sess": np.concatenate([np.arange(a, z + 1) for a, z in zip(span["min"], span["max"], strict=True)]),
        }
    )
    grid = grid.merge(b, on=["symbol", "sess"], how="left").sort_values(["symbol", "sess"], kind="mergesort")
    grid = grid.reset_index(drop=True)
    grid["trade_date"] = calendar.sessions[grid["sess"].to_numpy()]
    for col in FLAGS:
        grid[col] = grid[col].fillna(False).astype(bool)
    g = grid.groupby("symbol", sort=False)
    # sàn hiện tại / sàn tại ngày: dòng trống (phiên mã không có nến) lấy theo nến gần nhất trước đó của cùng mã —
    # chỉ là nhãn phân loại của chính mã đó, không phải giá
    grid["exchange"] = g["exchange"].ffill()
    grid["ex_at"] = g["ex_at"].ffill()
    traded = grid["is_traded"]
    # giá: dòng không có nến để trống (không ffill); nến volume 0 giữ giá tham chiếu DNSE trả về (EDA cũng vậy);
    # nến bị gate đánh dấu sai (is_bad_bar) để trống để không kéo lệch MA/Bollinger/biên độ
    for col in PRICE_COLUMNS:
        grid[col] = grid[col].where(~grid["is_bad_bar"]).astype("float64")
    grid["value_vnd"] = grid["value_vnd"].where(traded, 0).astype("float64")
    grid["r_use"] = grid["r"].where(~grid["bad_return"], 0.0).where(traded)
    grid["r2"] = grid["r_use"].fillna(0.0) ** 2
    return grid


def add_universe(grid: pd.DataFrame, min_value_vnd: float, min_traded_ratio: float, min_history: int) -> pd.DataFrame:
    """Thêm ``adv20`` (VND), ``traded20``, ``age`` và ``in_universe`` — đều chỉ dùng dữ liệu ≤ t."""
    grid["adv20"] = roll(grid, "value_vnd", UNIVERSE_WINDOW, "median")
    grid["traded20"] = roll(grid, grid["is_traded"].astype("float64"), UNIVERSE_WINDOW)
    grid["age"] = grid.groupby("symbol", sort=False)["is_traded"].cumsum()
    grid["in_universe"] = (
        (grid["adv20"] >= min_value_vnd) & (grid["traded20"] >= min_traded_ratio) & (grid["age"] >= min_history)
    )
    return grid
