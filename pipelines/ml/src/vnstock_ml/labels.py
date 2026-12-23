"""Nhãn: biến động thực hiện H phiên tới (task T041; ADR-0013 mục 3).

    y_t = max( sqrt( (1/H) · Σ_{k=1..H} r²_{t+k} ), floor )

- ``r`` là log-lợi suất trên **lưới phiên** (``r_use`` của :mod:`vnstock_ml.features.grid`): phiên mã không khớp có
  ``r = 0``, và ``t+k`` là phiên thứ k trên lịch, không phải dòng thứ k của mã. Notebook 04: nhãn theo 5 *dòng* lệch
  horizon ở 31 % quan sát của nhóm khớp 70–90 %, và HAR train trên nhãn đó kém hơn ở mọi nhóm.
- Trung bình 0 (không trừ trung bình mẫu): độ lệch chuẩn mẫu "xoá" biến động của chuỗi trần/sàn liên tiếp
  (EDA: 155 tuần).
- ``floor`` = 0,001/ngày: tránh log(0) và chia 0 trong QLIKE; chỉ 0,21 % nhãn bằng 0 (EDA notebook 02).

Nhãn để trống (không dùng để train / chấm) khi:

- chưa đủ H phiên tương lai của mã (cuối dữ liệu, mã huỷ niêm yết);
- cửa sổ t+1..t+H có lợi suất ``bad_return`` (nến lỗi) hoặc ``is_jump`` (bước nhảy chưa giải thích) — ADR-0013 mục 2.

Nhãn **không** nằm trong bảng feature: tính riêng, nối theo (mã, phiên) khi train và khi giám sát.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_sum(grid: pd.DataFrame, col: str | pd.Series, h: int) -> pd.Series:
    """Tổng của h phiên TỚI (t+1 … t+h) theo từng mã; NaN nếu mã không còn đủ h phiên trên lưới.

    Cộng thẳng h giá trị dịch (không dùng tổng trượt cộng/trừ dần), nên kết quả tại t chỉ phụ thuộc đúng
    t+1..t+h tới từng bit — test C18 so bằng tuyệt đối.
    """
    s = grid[col] if isinstance(col, str) else col
    g = s.groupby(grid["symbol"], sort=False)
    total = g.shift(-1)
    for k in range(2, h + 1):
        total = total + g.shift(-k)
    return total


def make_labels(grid: pd.DataFrame, horizon: int, floor: float) -> pd.DataFrame:
    """Bảng nhãn (``symbol, sess, trade_date, y, n_traded_fwd``) từ lưới phiên đã sắp theo (symbol, sess)."""
    excluded = (grid["bad_return"] | grid["is_jump"]).astype("float64")
    ss = forward_sum(grid, "r2", horizon)
    bad = forward_sum(grid, excluded, horizon)
    n_tr = forward_sum(grid, grid["is_traded"].astype("float64"), horizon)
    y = np.sqrt(ss / horizon).clip(lower=floor)
    y = y.where(bad == 0)
    return pd.DataFrame(
        {
            "symbol": grid["symbol"],
            "sess": grid["sess"],
            "trade_date": grid["trade_date"],
            "y": y,
            "n_traded_fwd": n_tr,
        }
    )
