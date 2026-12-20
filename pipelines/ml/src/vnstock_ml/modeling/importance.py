"""T067 — permutation importance theo từng fold chấm, độ ổn định thứ hạng giữa các fold, hình F6.

Thiết kế ghi trước khi chạy (log T067 mục 1):

- importance của feature (hoặc nhóm) j = (QLIKE sau khi xáo j − QLIKE gốc) / QLIKE gốc, trên các ô chấm của một fold,
  với Booster đã fit của fold đó (Breiman 2001). Nhóm: mọi cột trong nhóm dùng cùng một hoán vị dòng, giữ quan hệ bên
  trong nhóm (Hooker, Mentch & Zhou 2021: xáo từng feature khi feature tương quan sẽ thổi phồng importance);
- lặp ``repeats`` lần, hoán vị sinh từ ``SeedSequence(seed, fold, j)`` nên tái lập được;
- độ ổn định: Kendall W của các bảng xếp hạng theo fold (Kendall & Babington Smith 1939), có hiệu chỉnh hạng bằng nhau,
  kiểm định m(n − 1)W ~ χ²(n − 1); Spearman giữa từng cặp fold; số fold mỗi feature nằm trong top.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from vnstock_ml.modeling.metrics import qlike


def permutation_importance(
    predict,
    x: pd.DataFrame,
    y: np.ndarray,
    columns: Mapping[str, Sequence[str]],
    *,
    repeats: int,
    seed: Sequence[int],
) -> tuple[float, pd.DataFrame]:
    """(QLIKE gốc, bảng ``name, r, qlike, delta``) cho mỗi mục của ``columns`` (tên → các cột xáo cùng nhau).

    ``predict``: hàm nhận DataFrame cùng cột với ``x``, trả σ̂. ``delta`` = QLIKE sau khi xáo / QLIKE gốc − 1. Hoán vị
    của mục thứ j sinh từ ``SeedSequence([*seed, j])``, nên kết quả không phụ thuộc thứ tự chạy các mục khác.
    """
    yv = np.asarray(y, dtype="float64")
    base = float(qlike(yv, predict(x)).mean())
    n = len(x)
    rows = []
    for j, (name, cols) in enumerate(columns.items()):
        missing = [c for c in cols if c not in x.columns]
        if missing:
            raise KeyError(f"{name}: thiếu cột {missing}")
        rng = np.random.default_rng(np.random.SeedSequence([*seed, j]))
        vals = x[list(cols)].to_numpy()
        for r in range(repeats):
            xp = x.copy()
            xp[list(cols)] = vals[rng.permutation(n)]
            q = float(qlike(yv, predict(xp)).mean())
            rows.append({"name": name, "r": r, "qlike": q, "delta": q / base - 1.0})
    return base, pd.DataFrame(rows)


def rank_desc(values: pd.DataFrame) -> pd.DataFrame:
    """Hạng trong từng dòng (fold), 1 = importance lớn nhất; bằng nhau thì lấy hạng trung bình."""
    return values.rank(axis=1, ascending=False, method="average")


def kendall_w(ranks: pd.DataFrame) -> dict[str, float]:
    """Hệ số đồng thuận Kendall W của m bảng xếp hạng (dòng) trên n mục (cột), có hiệu chỉnh hạng bằng nhau.

    W = 12·S / (m²(n³ − n) − m·ΣT), S = Σ_j (R_j − R̄)², T = Σ (t³ − t) theo từng nhóm bằng nhau của mỗi dòng. Kiểm định
    m(n − 1)W ~ χ²(n − 1).
    """
    r = ranks.to_numpy("float64")
    m, n = r.shape
    if m < 2 or n < 2:
        raise ValueError("cần ít nhất 2 bảng xếp hạng và 2 mục")
    col = r.sum(axis=0)
    s = float(((col - col.mean()) ** 2).sum())
    ties = 0.0
    for row in r:
        _, cnt = np.unique(row, return_counts=True)
        ties += float((cnt**3 - cnt).sum())
    w = 12 * s / (m**2 * (n**3 - n) - m * ties)
    chi2 = m * (n - 1) * w
    return {"w": w, "chi2": chi2, "df": n - 1, "p": float(stats.chi2.sf(chi2, n - 1)), "m": m, "n": n}


def rank_stability(by_fold: pd.DataFrame, top: int, lead: int) -> tuple[dict, pd.DataFrame]:
    """Độ ổn định thứ hạng: ``by_fold`` có dòng = fold, cột = feature, giá trị = importance trung bình qua các lần xáo.

    Trả (tóm tắt, bảng theo feature). Tiêu chí "ổn định" (log T067 mục 1.6): W có p < 0,05 và ``lead`` feature có
    importance trung bình cao nhất đều nằm trong top ``top`` ở mọi fold.
    """
    ranks = rank_desc(by_fold)
    kw = kendall_w(ranks)
    pairs = [
        stats.spearmanr(ranks.iloc[a], ranks.iloc[b]).statistic
        for a in range(len(ranks))
        for b in range(a + 1, len(ranks))
    ]
    mean = by_fold.mean(axis=0)
    order = mean.sort_values(ascending=False, kind="mergesort").index
    feats = pd.DataFrame(
        {
            "mean": mean[order],
            "min_fold": by_fold.min(axis=0)[order],
            "max_fold": by_fold.max(axis=0)[order],
            "mean_rank": ranks.mean(axis=0)[order],
            "worst_rank": ranks.max(axis=0)[order],
            "n_folds_top": (ranks <= top).sum(axis=0)[order],
        }
    ).rename_axis("feature")
    leaders = list(order[:lead])
    lead_ok = bool((feats.loc[leaders, "n_folds_top"] == len(ranks)).all())
    summary = {
        **{f"kendall_{k}": v for k, v in kw.items()},
        "spearman_pairs_mean": float(np.mean(pairs)),
        "spearman_pairs_min": float(np.min(pairs)),
        "top": top,
        "lead": lead,
        "leaders": ",".join(leaders),
        "leaders_in_top_all_folds": lead_ok,
        "stable": bool(kw["p"] < 0.05 and lead_ok),
    }
    return summary, feats.reset_index()


#: Màu (palette tham chiếu dataviz): một đại lượng nên một hue; cột trung bình đậm, điểm từng fold là bậc đậm hơn.
_BAR, _DOT = "#84b9f3", "#1757ac"
_INK, _INK2, _GRID = "#191919", "#666666", "#d9d9d9"


def plot_importance(panels: Mapping[str, pd.DataFrame], path, *, titles: Mapping[str, str], xlabel: str) -> None:
    """Hình F6: mỗi ô một bảng (``name, fold, delta`` theo %, đã lấy trung bình qua các lần xáo); thanh = trung bình
    các fold, điểm = từng fold; sắp từ lớn xuống nhỏ. Đường 0: xáo không đổi QLIKE. Mỗi ô một trục x riêng: xáo cả
    nhóm làm QLIKE tăng gấp khoảng 10 lần xáo một feature, chung trục thì ô feature bị ép mất."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    sizes = [p["name"].nunique() for p in panels.values()]
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(7.2, 0.28 * sum(sizes) + 1.9 * len(panels)), height_ratios=sizes, sharex=False
    )
    for ax, (key, d) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        mean = d.groupby("name")["delta"].mean().sort_values(ascending=True, kind="mergesort")
        pos = {nm: i for i, nm in enumerate(mean.index)}
        ax.barh(np.arange(len(mean)), mean.to_numpy(), height=0.55, color=_BAR, zorder=2)
        ax.plot(d["delta"], d["name"].map(pos), "o", ms=3.5, color=_DOT, alpha=0.85, zorder=3, mew=0)
        ax.axvline(0, color=_INK2, lw=1, zorder=1)
        ax.set_yticks(np.arange(len(mean)), mean.index, fontsize=8, color=_INK)
        ax.set_title(titles[key], fontsize=10, color=_INK, loc="left")
        ax.grid(axis="x", color=_GRID, lw=0.6, zorder=0)
        ax.tick_params(colors=_INK2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_GRID)
        ax.set_xlabel(xlabel, fontsize=9, color=_INK2)
    handles = [
        Patch(color=_BAR, label="trung bình 6 fold"),
        Line2D([], [], ls="", marker="o", ms=4, color=_DOT, label="từng fold"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
