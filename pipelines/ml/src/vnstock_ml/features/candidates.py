"""Feature ứng viên ngoài bộ v1, chỉ dùng cho ablation T062 (ADR-0013 mục 4; log T062 mục 1).

Công thức bám notebook EDA 02, 03, 05, với cùng các chỗ sửa như v1: bỏ nến bị sửa OHLC khỏi ước lượng biên độ, nến
``is_bad_bar`` đã để trống giá ở lưới. Mọi feature tại phiên t chỉ dùng dữ liệu của các phiên ≤ t (test C02 trong
``test_candidates.py``):

- nhóm thị trường là trung bình đều trên các mã thuộc universe **tại t**, rồi cuộn theo phiên;
- nhóm sự kiện chỉ dùng ngày dương lịch của t: tháng mùa BCTC, và ngày đáo hạn VN30F theo luật "thứ Năm thứ ba của
  tháng". Không dùng lịch phiên tương lai, vì lịch phiên trong dữ liệu chỉ biết sau khi phiên diễn ra.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vnstock_ml.features.grid import roll

#: Nhóm ứng viên thêm vào v1 nguyên nhóm.
MARKET: tuple[str, ...] = ("mkt_cc5", "mkt_cc20", "mkt_ret5", "floor_share", "ceil_share")
EVENTS: tuple[str, ...] = ("earn", "exp7")
#: Ứng viên thêm từng feature một.
SINGLES: tuple[str, ...] = ("gk20", "ovn", "log_price", "traded20", "zero20", "bb_width")
CANDIDATES: tuple[str, ...] = (*MARKET, *EVENTS, *SINGLES)

#: Tham số của feature ứng viên — vào ``feature_set_version`` của bộ nào dùng chúng.
CAND_PARAMS: dict[str, object] = {
    "gk_window": 20,
    "gk_min": 15,
    "bb_window": 20,
    "bb_min": 15,
    "zero_window": 20,
    "mkt_short": 5,
    "mkt_long": 20,
    "earn_months": [1, 4, 7, 10],
    "expiry_days": 7,
    "expiry_first": "2017-08-17",  # kỳ đáo hạn đầu tiên của VN30F (hợp đồng VN30F1708)
}


def third_thursday(year: int, month: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(3 - first.day_of_week) % 7 + 14)


def days_to_expiry(dates: pd.Series) -> pd.Series:
    """Số ngày lịch từ t tới ngày đáo hạn VN30F kế tiếp **sau** t (luật thứ Năm thứ ba); NaN trước kỳ đầu tiên."""
    first = pd.Timestamp(str(CAND_PARAMS["expiry_first"]))
    uniq = pd.DatetimeIndex(dates.dropna().unique())
    out = {}
    for d in uniq:
        e = third_thursday(d.year, d.month)
        if e <= d:
            nxt = d + pd.offsets.MonthBegin(1)
            e = third_thursday(nxt.year, nxt.month)
        out[d] = float((e - d).days) if e >= first else np.nan
    return dates.map(out)


def build_candidates(grid: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Cột ứng viên (:data:`CANDIDATES`), cùng thứ tự dòng với ``grid`` và ``feats`` (bảng của ``build_features``).

    Cần ở ``grid``: ``symbol, sess, trade_date, in_universe, is_traded, is_repaired, gap, r, r_use, open_vnd,
    high_vnd, low_vnd, close_vnd, traded20``; ở ``feats``: ``hit_up, hit_dn``.
    """
    p = CAND_PARAMS
    out = pd.DataFrame(index=grid.index)
    traded, sym = grid["is_traded"], grid["symbol"]
    ok = traded & ~grid["is_repaired"]

    # — biến động trong ngày: Garman–Klass (1980), bỏ nến bị sửa OHLC như Parkinson của v1
    hl = np.log(grid["high_vnd"] / grid["low_vnd"])
    co = np.log(grid["close_vnd"] / grid["open_vnd"])
    gk_d = (0.5 * hl**2 - (2 * np.log(2) - 1) * co**2).where(ok)
    out["gk20"] = np.sqrt(roll(grid, gk_d, int(p["gk_window"]), min_periods=int(p["gk_min"])).clip(lower=0))

    # — khoảng trống qua đêm: chỉ khi phiên trước liền kề có khớp (gap = 1), giá đóng cửa trước lấy từ dòng trước
    prev_close = grid.groupby(sym, sort=False)["close_vnd"].shift(1)
    out["ovn"] = np.log(grid["open_vnd"] / prev_close).abs().where(traded & grid["gap"].eq(1))

    # — mức giá, mức thanh khoản
    out["log_price"] = np.log(grid["close_vnd"])
    out["traded20"] = grid["traded20"]
    zero = (grid["r"].eq(0) & traded).astype("float64")
    out["zero20"] = roll(grid, zero, int(p["zero_window"]))

    # — Bollinger bandwidth (H11), cùng cửa sổ với dist_ma20 / abs_pctb của v1
    w, mp = int(p["bb_window"]), int(p["bb_min"])
    ma = roll(grid, "close_vnd", w, min_periods=mp)
    sd = roll(grid, "close_vnd", w, "std", min_periods=mp)
    out["bb_width"] = (4 * sd / ma).replace([np.inf, -np.inf], np.nan)

    # — thị trường: trung bình đều trên universe tại t, cuộn theo phiên (không điền phiên thiếu)
    u = grid["in_universe"].to_numpy(bool)
    per = pd.DataFrame(
        {
            "sess": grid["sess"].to_numpy()[u],
            "r": grid["r_use"].to_numpy()[u],
            "dn": feats["hit_dn"].to_numpy()[u],
            "up": feats["hit_up"].to_numpy()[u],
        }
    )
    mk = per.groupby("sess").agg(mkt_r=("r", "mean"), floor_share=("dn", "mean"), ceil_share=("up", "mean"))
    mk = mk.reindex(pd.RangeIndex(int(grid["sess"].min()), int(grid["sess"].max()) + 1, name="sess"))
    s, lg = int(p["mkt_short"]), int(p["mkt_long"])
    mk["mkt_cc5"] = np.sqrt((mk["mkt_r"] ** 2).rolling(s).mean())
    mk["mkt_cc20"] = np.sqrt((mk["mkt_r"] ** 2).rolling(lg).mean())
    mk["mkt_ret5"] = mk["mkt_r"].rolling(s).sum()
    joined = mk.reindex(grid["sess"].to_numpy())
    for c in MARKET:
        out[c] = joined[c].to_numpy()

    # — sự kiện có lịch: chỉ từ ngày dương lịch của t
    d = grid["trade_date"]
    out["earn"] = d.dt.month.isin(list(p["earn_months"])).astype("float64")
    dte = days_to_expiry(d)
    out["exp7"] = (dte <= int(p["expiry_days"])).astype("float64").where(dte.notna())
    return out[list(CANDIDATES)]
