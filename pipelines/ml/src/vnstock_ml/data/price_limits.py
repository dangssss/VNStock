"""Biên độ giá theo sàn và theo ngày, sàn của một mã tại từng ngày (T032; EDA notebook 06)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vnstock_ml.data.schema import UNKNOWN_EXCHANGE

# Quyết định của UBCKNN (EDA notebook 06, mục 1): HOSE 5 → 7 %, HNX 7 → 10 % từ 15/01/2013; UPCoM 10 → 15 % từ
# 01/07/2015.
HOSE_HNX_CHANGE = pd.Timestamp("2013-01-15")
UPCOM_CHANGE = pd.Timestamp("2015-07-01")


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
    universe 12/2022–11/2026 có sàn khác sàn hiện tại). Ngày sau đoạn cuối mà sàn hiện tại vẫn như đoạn đó thì mã chưa
    đổi sàn, không phải đoán. Nguồn cũng chưa có sàn thì là :data:`UNKNOWN_EXCHANGE`.
    """
    current = bars["exchange"].astype("string").fillna(UNKNOWN_EXCHANGE)
    if history is None or history.empty:
        return current, pd.Series(True, index=bars.index)
    h = (
        history.dropna(subset=["valid_from"])
        .assign(
            valid_from=lambda d: pd.to_datetime(d["valid_from"]).astype("datetime64[ns]"),
            valid_to=lambda d: pd.to_datetime(d["valid_to"]).astype("datetime64[ns]"),
            is_last=lambda d: d["valid_from"] == d.groupby("symbol")["valid_from"].transform("max"),
        )
        .sort_values("valid_from")
    )
    left = bars[["symbol", "trade_date"]].assign(current=current).reset_index().sort_values("trade_date")
    m = pd.merge_asof(
        left,
        h[["symbol", "exchange", "valid_from", "valid_to", "is_last"]].astype({"symbol": "string"}),
        left_on="trade_date",
        right_on="valid_from",
        by="symbol",
        direction="backward",
    )
    unchanged = m["is_last"].eq(True) & m["exchange"].eq(m["current"])
    m.loc[(m["trade_date"] > m["valid_to"]) & ~unchanged, "exchange"] = pd.NA
    ex = m.set_index("index")["exchange"].reindex(bars.index).astype("string")
    missing = ex.isna()
    return ex.fillna(current), missing
