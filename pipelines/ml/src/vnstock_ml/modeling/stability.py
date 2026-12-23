"""Độ ổn định của mức cải thiện (task T064, giả thuyết H8; log 17/12/2026).

Skill QLIKE của một mô hình so với một mốc, tính riêng trong từng nhóm ô:

- fold (21 phiên);
- sàn tại ngày t (``ex_code`` của bộ feature v1);
- tercile thanh khoản ADV20 cắt **trong từng phiên**, để nhóm không lẫn với xu hướng thanh khoản theo thời gian;
- chế độ biến động thị trường biết tại t (``mkt_cc20``): 1/3 số phiên cao nhất trong khung là ``cao``. Không chia theo
  nhãn, vì chia theo kết quả thiên vị mô hình dự báo cao.

Mỗi nhóm có khoảng tin cậy stationary bootstrap trên phiên (:func:`~vnstock_ml.modeling.inference.skill_ci`) dùng tổng
QLIKE theo phiên của riêng nhóm. :func:`stress_window` chọn cửa sổ biến động cao trong quá khứ chỉ từ ``mkt_cc20``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from vnstock_ml.modeling.inference import daily_sums, skill_ci
from vnstock_ml.modeling.metrics import qlike

EX_NAMES = {0.0: "HOSE", 1.0: "HNX", 2.0: "UPCoM"}
#: sàn tại t không suy được từ bảng lịch sử sàn gần đúng (EDA 06, cột basis "chưa rõ"); giữ ô, không bỏ
EX_UNKNOWN = "chưa rõ"
LIQ_NAMES = ("thấp", "vừa", "cao")
REGIME_NAMES = ("cao", "thường")


def liquidity_tercile(frame: pd.DataFrame) -> pd.Series:
    """Tercile thanh khoản (``log_adv``) cắt trong từng phiên: hạng trong phiên, hoà thì theo mã → ``thấp`` / ``vừa`` /
    ``cao``.

    Nhóm k gồm các hạng ``r`` (1…n) có ``(r − 1)·3 // n = k``: số học nguyên, không phụ thuộc làm tròn số thực.
    """
    if frame["log_adv"].isna().any():
        raise ValueError(f"log_adv thiếu ở {int(frame['log_adv'].isna().sum())} ô: không xếp được nhóm thanh khoản")
    order = frame.sort_values(["sess", "log_adv", "symbol"], kind="stable")
    rank = order.groupby("sess").cumcount().to_numpy()
    n = order.groupby("sess")["log_adv"].transform("size").to_numpy()
    k = pd.Series(rank * 3 // n, index=order.index).reindex(frame.index)
    return k.map(dict(enumerate(LIQ_NAMES)))


def vol_regime(frame: pd.DataFrame, top: float = 1 / 3) -> pd.Series:
    """``cao`` cho ``top`` số phiên có biến động thị trường tại t (``mkt_cc20``) cao nhất trong khung; còn lại
    ``thường``.

    Bằng nhau thì phiên sớm hơn được xếp cao hơn (sắp xếp ổn định trên phiên tăng dần).
    """
    per = frame.groupby("sess")["mkt_cc20"].first().sort_index()
    high = per.sort_values(ascending=False, kind="stable").index[: int(round(len(per) * top))]
    return pd.Series(np.where(frame["sess"].isin(high), "cao", "thường"), index=frame.index)


def group_table(
    frame: pd.DataFrame,
    model: str,
    ref: str,
    by: str,
    order: Sequence,
    *,
    block: int,
    reps: int,
    seed: int,
    size: float = 0.95,
) -> pd.DataFrame:
    """Skill QLIKE (+ khoảng tin cậy) và skill MAE của ``model`` so với ``ref`` trong từng nhóm ``by``, cộng dòng
    ``all``.

    Nhóm có trong ``order`` mà không có ô nào thì bỏ qua; ô có nhóm ngoài ``order`` thì báo lỗi (tránh mất ô).
    """
    extra = set(frame[by].dropna().unique()) - set(order)
    if extra or frame[by].isna().any():
        raise ValueError(f"cột {by} có nhóm ngoài danh sách {list(order)}: {sorted(map(str, extra))} hoặc ô thiếu nhóm")
    rows = []
    parts = [(g, frame[frame[by] == g]) for g in order] + [("all", frame)]
    for name, g in parts:
        if g.empty:
            continue
        ci = skill_ci(daily_sums(g, [model, ref]), model, ref, block, reps, seed, size)
        q, qr = float(qlike(g["y"], g[model]).mean()), float(qlike(g["y"], g[ref]).mean())
        mae, mae_r = float((g["y"] - g[model]).abs().mean()), float((g["y"] - g[ref]).abs().mean())
        rows.append(
            {
                "by": by,
                "group": str(name),
                "model": model,
                "ref": ref,
                "n_cells": int(len(g)),
                "n_sessions": int(g["sess"].nunique()),
                "n_symbols": int(g["symbol"].nunique()),
                "qlike": q,
                "qlike_ref": qr,
                "skill": ci["skill"],
                "ci_lo": ci["ci_lo"],
                "ci_hi": ci["ci_hi"],
                "skill_mae": 1 - mae / mae_r,
            }
        )
    return pd.DataFrame(rows)


def stress_window(mkt: pd.Series, length: int, first_ok: int, last_ok: int) -> tuple[int, int]:
    """Khối ``length`` phiên liên tiếp có ``mkt`` trung bình lớn nhất, phiên đầu ≥ ``first_ok``, phiên cuối
    ≤ ``last_ok``.

    ``mkt``: biến động thị trường tại t, index là số thứ tự phiên liên tục. Bằng nhau thì lấy khối sớm hơn.
    """
    s = mkt.sort_index()
    if len(s) and not np.array_equal(s.index.to_numpy(), np.arange(s.index[0], s.index[0] + len(s))):
        raise ValueError("index của mkt phải là các phiên liên tục")
    roll = s.rolling(length).mean()
    ends = roll.index.to_numpy()
    cand = roll[(ends - length + 1 >= first_ok) & (ends <= last_ok)].dropna()
    if cand.empty:
        raise ValueError(f"không có khối {length} phiên nào trong [{first_ok}, {last_ok}]")
    end = int(cand.idxmax())
    return end - length + 1, end
