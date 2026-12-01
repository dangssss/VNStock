"""Feature từ gold.bars_1d: biến động lịch sử + đà giá + thanh khoản, nhãn = biến động thực hiện H phiên tới.

Outputs : bảng feature (pandas) cho train/predict; ``--out`` ghi Parquet để ``dvc add``.
Port from: archive/v1-poc → (mới)

Mọi phép tính theo từng mã, sắp theo ``trade_date``; không dùng dữ liệu tương lai trừ cột nhãn ``target``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["vol_5", "vol_20", "vol_60", "ret_5", "ret_20", "range_10", "volume_ratio", "log_value_20"]
BASELINE = "vol_20"  # dự báo naive: biến động H phiên tới = biến động 20 phiên vừa qua
BARS_COLUMNS = ["symbol", "trade_date", "high_vnd", "low_vnd", "close_vnd", "volume_shares", "value_vnd"]


def _roll(g: pd.core.groupby.SeriesGroupBy, window: int, how: str) -> pd.Series:
    r = g.rolling(window, min_periods=window)
    return getattr(r, how)().reset_index(level=0, drop=True)


def build(bars: pd.DataFrame, horizon: int, min_value_vnd: float = 1e9) -> pd.DataFrame:
    """Bars (cột gold.bars_1d) → mỗi (symbol, trade_date) một dòng: FEATURES + ``target`` (NaN ở H phiên cuối).

    ``target`` = độ lệch chuẩn log-return ngày của H phiên *sau* trade_date. Chỉ giữ dòng có thanh khoản trung bình
    20 phiên ≥ ``min_value_vnd`` (mã gần như không giao dịch có biến động 0 giả tạo).
    """
    b = bars[BARS_COLUMNS].copy()
    b = b[b["close_vnd"] > 0].sort_values(["symbol", "trade_date"], kind="stable").reset_index(drop=True)
    b["trade_date"] = pd.to_datetime(b["trade_date"]).dt.date
    close = b["close_vnd"].astype("float64")
    value = b["value_vnd"].astype("float64").fillna(close * b["volume_shares"])
    by = b.groupby("symbol", sort=False)

    # log-return; cắt ±50% để một phiên dữ liệu lỗi (giá 0 → giá thật) không thống trị
    b["_r"] = np.log(close / by["close_vnd"].shift(1)).clip(-0.5, 0.5)
    r = b.groupby("symbol", sort=False)["_r"]
    for w in (5, 20, 60):
        b[f"vol_{w}"] = _roll(r, w, "std")
    for w in (5, 20):
        b[f"ret_{w}"] = np.log(close / by["close_vnd"].shift(w))
    b["_range"] = (b["high_vnd"] - b["low_vnd"]) / close
    b["range_10"] = _roll(b.groupby("symbol", sort=False)["_range"], 10, "mean")
    vol_avg = _roll(by["volume_shares"], 20, "mean")
    b["volume_ratio"] = (b["volume_shares"] / vol_avg).replace([np.inf, -np.inf], np.nan)
    b["_value"] = value
    value_20 = _roll(b.groupby("symbol", sort=False)["_value"], 20, "mean")
    b["log_value_20"] = np.log1p(value_20)

    # nhãn: std của r[t+1..t+H] = rolling(H) tại t+H, lùi về t
    fwd = _roll(r, horizon, "std")
    b["target"] = fwd.groupby(b["symbol"], sort=False).shift(-horizon)

    keep = (value_20 >= min_value_vnd) & b[BASELINE].notna()
    return b.loc[keep, ["symbol", "trade_date", *FEATURES, "target"]].reset_index(drop=True)


def latest(features: pd.DataFrame, max_age_days: int = 7) -> pd.DataFrame:
    """Dòng feature mới nhất của mỗi mã, bỏ mã không có phiên nào trong ``max_age_days`` ngày cuối.

    Không lấy đúng một ngày: ngày cuối của lake có thể mới nạp một phần (vd. hdfs-sink đang flush).
    """
    if features.empty:
        return features
    cutoff = features["trade_date"].max() - pd.Timedelta(days=max_age_days)
    last = features.groupby("symbol", sort=False).tail(1)
    return last[last["trade_date"] >= cutoff].reset_index(drop=True)
