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


def liquidity_tercile(frame: pd.DataFrame, col: str = "log_adv", sess: str = "sess") -> pd.Series:
    """Tercile thanh khoản cắt trong từng phiên: hạng trong phiên (hoà thì theo mã) → ``thấp`` / ``vừa`` / ``cao``.

    Nhóm k gồm các hạng ``r`` (1…n) có ``(r − 1)·3 // n = k``: số học nguyên, không phụ thuộc làm tròn số thực.
    """
    if frame[col].isna().any():
        raise ValueError(f"{col} thiếu ở {int(frame[col].isna().sum())} ô: không xếp được nhóm thanh khoản")
    order = frame.sort_values([sess, col, "symbol"], kind="stable")
    rank = order.groupby(sess).cumcount().to_numpy()
    n = order.groupby(sess)[col].transform("size").to_numpy()
    k = pd.Series(rank * 3 // n, index=order.index).reindex(frame.index)
    return k.map(dict(enumerate(LIQ_NAMES)))


def vol_regime(frame: pd.DataFrame, col: str = "mkt_cc20", sess: str = "sess", top: float = 1 / 3) -> pd.Series:
    """``cao`` cho ``top`` số phiên có biến động thị trường tại t cao nhất trong khung; còn lại ``thường``.

    Bằng nhau thì phiên sớm hơn được xếp cao hơn (sắp xếp ổn định trên phiên tăng dần).
    """
    per = frame.groupby(sess)[col].first().sort_index()
    high = per.sort_values(ascending=False, kind="stable").index[: int(round(len(per) * top))]
    return pd.Series(np.where(frame[sess].isin(high), "cao", "thường"), index=frame.index)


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


#: Màu theo vai trò của hàng (palette tham chiếu dataviz, khe 1 và 2); chữ dùng mực chữ, không dùng màu series.
_COLORS = {"test": "#257de0", "stress": "#f47230"}
_INK, _INK2, _GRID = "#191919", "#666666", "#d9d9d9"


def plot_forest(rows: pd.DataFrame, path, *, titles: dict[str, str], legend: dict[str, str]) -> None:
    """Hình F5: skill (điểm) + khoảng tin cậy 95 % (vạch) theo nhóm, mỗi mốc một ô; đường 0 là không hơn mốc.

    ``rows``: cột ``ref, label, section, kind (test | stress), skill, ci_lo, ci_hi``, theo thứ tự từ trên xuống.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refs = list(titles)
    first = rows[rows["ref"] == refs[0]].reset_index(drop=True)
    n = len(first)
    fig, axes = plt.subplots(1, len(refs), figsize=(5.2 * len(refs), 0.3 * n + 1.4), sharey=True)
    ypos = np.arange(n)[::-1]
    for ax, ref in zip(np.atleast_1d(axes), refs, strict=True):
        r = rows[rows["ref"] == ref].reset_index(drop=True)
        if not r["label"].equals(first["label"]):
            raise ValueError("các mốc phải có cùng danh sách hàng")
        ax.axvline(0, color=_INK2, lw=1, ls="--", zorder=1)
        for kind, color in _COLORS.items():
            m = (r["kind"] == kind).to_numpy()
            if not m.any():
                continue
            x, lo, hi = r["skill"].to_numpy()[m] * 100, r["ci_lo"].to_numpy()[m] * 100, r["ci_hi"].to_numpy()[m] * 100
            ax.hlines(ypos[m], lo, hi, color=color, lw=2, zorder=2)
            ax.plot(x, ypos[m], "o", ms=6, color=color, mec="white", mew=1.5, zorder=3, label=legend[kind])
        ax.set_title(titles[ref], fontsize=10, color=_INK, loc="left")
        ax.set_xlabel("skill QLIKE (%)", fontsize=9, color=_INK2)
        ax.grid(axis="x", color=_GRID, lw=0.6)
        ax.tick_params(colors=_INK2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_GRID)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(ypos, first["label"], fontsize=8, color=_INK)
    # đường kẻ mảnh giữa các phần (fold / sàn / thanh khoản …)
    sec = first["section"].to_numpy()
    for i in range(1, n):
        if sec[i] != sec[i - 1]:
            for ax in np.atleast_1d(axes):
                ax.axhline(ypos[i] + 0.5, color=_GRID, lw=0.8)
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
