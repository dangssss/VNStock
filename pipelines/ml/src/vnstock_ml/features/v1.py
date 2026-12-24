"""Bộ feature v1 — 19 feature chốt ở T024 (sheet Feature; log EDA 11/12/2026).

Mọi feature tại phiên t chỉ dùng dữ liệu của các phiên ≤ t trên lưới phiên (cửa sổ trượt lùi, EWMA lùi); test C02 kiểm
điều đó bằng cách đổi dữ liệu sau t. Công thức bám notebook EDA 02–03 để số đo M2 so được với EDA, trừ ba chỗ sửa rò rỉ
hoặc làm sạch (ghi ở từng feature):

1. sàn tại ngày t (``ex_at``) thay cho sàn hiện tại — cho ``hit_up/hit_dn``, ``rel_tick``, ``ex_code``;
2. biên độ theo ngày (HOSE 5 % trước 15/01/2013 …) thay cho biên độ hiện hành;
3. lợi suất ``bad_return`` = 0, nến ``is_bad_bar`` và nến bị sửa OHLC không vào ước lượng biên độ (Parkinson).

Chạy thử một lần chia ở EDA (2016–11/2022 → 12/2022–11/2026): LightGBM trên bộ này có QLIKE 0,627, skill 21,1 % so với
naive cc20, 7,4 % so với HAR-log fit một lần.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from vnstock_ml.data.price_limits import band_limits
from vnstock_ml.features.grid import roll

#: Tên feature theo thứ tự cột đưa vào mô hình.
FEATURES_V1: tuple[str, ...] = (
    "cc5",
    "cc20",
    "cc60",
    "ewma",
    "pk5",
    "pk20",
    "range1",
    "vol_ratio",  # biến động quá khứ (H1, H3, H6)
    "r1",
    "ret5",
    "ret20",
    "dist_ma20",
    "abs_pctb",  # chiều giá (H4, H11, H12)
    "hit_up",
    "hit_dn",  # trần/sàn (H5)
    "vol_surp",
    "log_adv",
    "rel_tick",
    "ex_code",  # thanh khoản, sàn (H8)
)
CATEGORICAL: tuple[str, ...] = ("ex_code",)

#: Tham số của bộ feature — vào ``feature_set_version`` nên đổi một số là ra phiên bản mới.
PARAMS: dict[str, float | int] = {
    "ewma_lambda": 0.94,  # RiskMetrics (1996)
    "pk_short": 5,
    "pk_short_min": 3,
    "pk_long": 20,
    "pk_long_min": 15,
    "ma_window": 20,
    "ma_min": 15,
    "hit_tol": 0.003,  # dung sai làm tròn bước giá khi so lợi suất với trần/sàn (EDA notebook 02)
    "value_eps_bn": 1e-3,  # cộng vào GTGD (tỷ đồng) trước khi lấy log
    # T080: tổng và trung bình cửa sổ cộng theo thứ tự cũ → mới như Spark (grid.window_sum), thay cho rolling().sum()
    "window_sum": "ordered",
    # T080: |tổng log-lợi suất| < ngưỡng là sai số làm tròn của một tổng đúng bằng 0 (giá quay về mức cũ), đưa về 0.
    # Giá là bội số nguyên của đồng nên tổng thật khác 0 nhỏ nhất cỡ 1e-6; bản cũ có 227.267 ô ret5 cỡ 1e-17.
    "ret_zero_tol": 1e-12,
    # T080: độ lệch chuẩn Bollinger từ Σx, Σx² có thứ tự (grid.window_std), thay rolling().std() bị trôi số
    "rolling_std": "sums",
}
EX_CODE = {"HOSE": 0, "HNX": 1, "UPCoM": 2}


def feature_set_version(names: tuple[str, ...] = FEATURES_V1, params: dict | None = None) -> str:
    """``v1-<8 ký tự sha256>`` của danh sách feature và tham số — tag ``feature_set_version`` của run MLflow.

    8 ký tự theo quy ước T006 (``tracking.conventions``: ``v<số>-<8 hex>``); test trong ``test_pit.py`` kiểm
    ``validate_tags`` nhận giá trị này.
    """
    blob = json.dumps({"features": list(names), "params": params or PARAMS}, sort_keys=True)
    return "v1-" + hashlib.sha256(blob.encode()).hexdigest()[:8]


def _lf(s: pd.Series, floor: float) -> pd.Series:
    return np.log(s.clip(lower=floor))


def tick_vnd(close: pd.Series, exchange: pd.Series) -> pd.Series:
    """Bước giá (đồng): HOSE 10/50/100 theo vùng giá < 10.000 / < 50.000 / còn lại; HNX, UPCoM 100 (EDA notebook 01)."""
    hose = np.select([close < 10_000, close < 50_000], [10.0, 50.0], 100.0)
    return pd.Series(np.where(exchange == "HOSE", hose, 100.0), index=close.index).where(close.notna())


def build_features(grid: pd.DataFrame, floor: float = 1e-3) -> pd.DataFrame:
    """Bảng feature (``symbol, sess, trade_date, in_universe`` + :data:`FEATURES_V1`) từ lưới đã có universe."""
    p = PARAMS
    out = grid[["symbol", "sess", "trade_date", "in_universe"]].copy()
    traded, r0 = grid["is_traded"], grid["r_use"].fillna(0.0)
    sym = grid["symbol"]

    # — biến động quá khứ: close-to-close trung bình 0, phiên trống r = 0 (giống nhãn)
    for n in (5, 20, 60):
        out[f"cc{n}"] = np.sqrt(roll(grid, "r2", n))
    lam = float(p["ewma_lambda"])
    out["ewma"] = np.sqrt(
        grid["r2"].groupby(sym, sort=False).transform(lambda s: s.ewm(alpha=1 - lam, adjust=False).mean())
    )
    hl = np.log(grid["high_vnd"] / grid["low_vnd"]).where(traded)
    out["range1"] = hl
    pk_d = (hl.where(~grid["is_repaired"]) ** 2) / (4 * np.log(2))  # Parkinson (1980), bỏ nến bị kéo high/low
    out["pk5"] = np.sqrt(roll(grid, pk_d, int(p["pk_short"]), min_periods=int(p["pk_short_min"])))
    out["pk20"] = np.sqrt(roll(grid, pk_d, int(p["pk_long"]), min_periods=int(p["pk_long_min"])))
    out["vol_ratio"] = _lf(out["cc5"], floor) - _lf(out["cc60"], floor)

    # — chiều giá
    out["r1"] = r0
    zt = float(p["ret_zero_tol"])
    for n in (5, 20):
        s = roll(grid, r0, n, "sum")
        out[f"ret{n}"] = s.mask(s.abs() < zt, 0.0)
    w, mp = int(p["ma_window"]), int(p["ma_min"])
    ma = roll(grid, "close_vnd", w, min_periods=mp)
    sd = roll(grid, "close_vnd", w, "std", min_periods=mp)
    out["dist_ma20"] = grid["close_vnd"] / ma - 1
    pctb = (grid["close_vnd"] - (ma - 2 * sd)) / (4 * sd)
    out["abs_pctb"] = (pctb - 0.5).abs().replace([np.inf, -np.inf], np.nan)

    # — trần/sàn theo sàn và biên độ TẠI NGÀY t; UPCoM để trống (biên độ tính trên bình quân gia quyền, không so được)
    ex = grid["ex_at"].fillna(grid["exchange"])
    lims = band_limits(grid["trade_date"])
    lim = pd.Series(np.select([ex == "HOSE", ex == "HNX"], [lims["HOSE"], lims["HNX"]], np.nan), index=grid.index)
    one = grid["gap"] == 1
    tol = float(p["hit_tol"])
    has_band = lim.notna()
    out["hit_up"] = ((grid["r_use"] >= np.log1p(lim) - tol) & one).astype("float64").where(has_band)
    out["hit_dn"] = ((grid["r_use"] <= np.log1p(-lim) + tol) & one).astype("float64").where(has_band)

    # — thanh khoản (GTGD theo tỷ đồng như EDA)
    eps = float(p["value_eps_bn"])
    v_bn = grid["value_vnd"] / 1e9
    med = roll(grid, v_bn, 20, "median", min_periods=15)
    out["vol_surp"] = np.log((v_bn + eps) / (med + eps))
    out["log_adv"] = np.log((grid["adv20"] / 1e9).clip(lower=eps))
    close_tr = grid["close_vnd"].where(traded)
    out["rel_tick"] = tick_vnd(close_tr, ex) / close_tr
    out["ex_code"] = ex.map(EX_CODE).astype("float64")
    return out[["symbol", "sess", "trade_date", "in_universe", *FEATURES_V1]]
