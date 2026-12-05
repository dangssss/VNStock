"""Đặc trưng cho mô hình biến động (dùng chung ml-trainer và ml-prediction).

Nguồn: nến 1D trong thư mục dnse-crawler (data/ohlc/1D/*.csv) và phân ngành (data/sectors_dnse.csv nếu có).
Mục tiêu: biến động thực tế 5 phiên tới = độ lệch chuẩn lợi suất log ngày của 5 phiên kế tiếp.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["vol5", "vol20", "vol60", "ret1", "ret5", "ret20", "range_pct", "vratio", "sector_vol20"]
HORIZON = 5


def load_bars(data_dir: str | Path) -> pd.DataFrame:
    files = sorted((Path(data_dir) / "ohlc" / "1D").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Không thấy nến 1D trong {Path(data_dir) / 'ohlc' / '1D'}")
    df = pd.concat(
        [pd.read_csv(f, usecols=["symbol", "time", "open", "high", "low", "close", "volume"]) for f in files],
        ignore_index=True,
    )
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Ho_Chi_Minh").dt.date
    return df.dropna(subset=["close"]).sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last")


def load_sectors(data_dir: str | Path) -> dict[str, str]:
    path = Path(data_dir) / "sectors_dnse.csv"
    if not path.is_file():
        return {}
    s = pd.read_csv(path)
    sym = next((c for c in s.columns if c.lower() in ("symbol", "ma", "mã", "ticker")), None)
    sec = next((c for c in s.columns if c.lower() in ("sector", "industry", "nganh", "ngành")), None)
    return dict(zip(s[sym].str.upper(), s[sec], strict=False)) if sym and sec else {}


def build(bars: pd.DataFrame, sectors: dict[str, str] | None = None) -> pd.DataFrame:
    df = bars.copy()
    g = df.groupby("symbol", group_keys=False)
    df["r1"] = g["close"].transform(lambda s: np.log(s / s.shift(1)))
    g = df.groupby("symbol", group_keys=False)
    for n in (5, 20, 60):
        df[f"vol{n}"] = g["r1"].transform(lambda s, n=n: s.rolling(n).std(ddof=0))
    df["ret1"] = df["r1"]
    for n in (5, 20):
        df[f"ret{n}"] = g["close"].transform(lambda s, n=n: s / s.shift(n) - 1)
    df["range_pct"] = (df["high"] - df["low"]) / df["close"]
    df["vratio"] = df["volume"] / g["volume"].transform(lambda s: s.rolling(20).mean())
    future = pd.concat([g["r1"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    df["target"] = future.std(axis=1, ddof=0).where(future.notna().all(axis=1))
    df["sector"] = df["symbol"].map(sectors or {}).fillna("Khác")
    df["sector_vol20"] = df.groupby(["date", "sector"])["vol20"].transform("mean")
    return df.replace([np.inf, -np.inf], np.nan)
