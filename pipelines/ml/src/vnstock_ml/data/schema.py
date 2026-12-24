"""Schema chuẩn của nến ngày khi vào khối ML (task T032).

Mọi nguồn (lake, file export, bản kéo DNSE) đều được adapter đưa về **cùng một khung** theo contract ``gold.bars_1d``
(VND, cổ phiếu), nên DQ gate và feature chỉ phải biết một schema.

``bar_time`` là giờ đóng dấu của nến (``"07:00"`` / ``"09:00"``) — chỉ bản kéo DNSE có, dùng để phân xử khi
một (mã, ngày) có hai nến (DNSE đổi giờ nến 07:00 → 09:00, EDA: 1.098 cặp trùng). Nguồn gold đã khử trùng nên để trống.
"""

from __future__ import annotations

import pandas as pd

#: Cột bắt buộc và kiểu (pandas) sau adapter.
BARS_COLUMNS: dict[str, str] = {
    "symbol": "string",
    "trade_date": "datetime64[ns]",
    "exchange": "string",  # sàn HIỆN TẠI theo nguồn — không dùng làm sàn tại ngày t (rò rỉ tương lai)
    "open_vnd": "int64",
    "high_vnd": "int64",
    "low_vnd": "int64",
    "close_vnd": "int64",
    "volume_shares": "int64",
    "value_vnd": "int64",
    "bar_time": "string",
}
REQUIRED = ("symbol", "trade_date", "open_vnd", "high_vnd", "low_vnd", "close_vnd", "volume_shares")
PRICE_COLUMNS = ("open_vnd", "high_vnd", "low_vnd", "close_vnd")
EXCHANGES = ("HOSE", "HNX", "UPCoM")
#: Lake ghi ``UPCOM``; biên độ, lịch sử sàn và ``ex_code`` của khối ML đều so theo nhãn trong :data:`EXCHANGES`.
EXCHANGE_ALIASES = {"UPCOM": "UPCoM"}
#: Chưa biết sàn (mã vừa lên sàn, bảng ngành chưa có): cùng nhãn "nhiều sàn" mà bảng lịch sử sàn dùng.
UNKNOWN_EXCHANGE = "|".join(EXCHANGES)


class SchemaError(ValueError):
    """Khung dữ liệu không theo schema chuẩn — lỗi adapter hoặc nguồn đổi định dạng."""


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Ép kiểu về :data:`BARS_COLUMNS` (cột tuỳ chọn thiếu thì thêm rỗng), tên sàn về :data:`EXCHANGES`.

    Thiếu cột bắt buộc hoặc gặp tên sàn lạ → :class:`SchemaError`.
    """
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SchemaError(f"thiếu cột bắt buộc: {missing}")
    out = pd.DataFrame(index=df.index)
    for col, dtype in BARS_COLUMNS.items():
        if col not in df.columns:
            out[col] = pd.Series(pd.NA, index=df.index, dtype="string" if dtype == "string" else "Int64")
            continue
        s = df[col]
        if dtype == "datetime64[ns]":
            out[col] = pd.to_datetime(s).astype("datetime64[ns]")
        elif dtype == "int64":
            if s.isna().any():
                out[col] = pd.to_numeric(s).round().astype("Int64")
            else:
                out[col] = pd.to_numeric(s).round().astype("int64")
        else:
            out[col] = s.astype("string")
    out["exchange"] = out["exchange"].replace(EXCHANGE_ALIASES)
    if unknown := set(out["exchange"].dropna().unique()) - set(EXCHANGES):
        raise SchemaError(f"tên sàn lạ: {sorted(unknown)}")
    if "value_vnd" not in df.columns or out["value_vnd"].isna().all():
        out["value_vnd"] = out["close_vnd"].astype("int64") * out["volume_shares"].astype("int64")
    return out.reset_index(drop=True)
