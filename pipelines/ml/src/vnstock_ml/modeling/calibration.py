"""T065 — hiệu chuẩn dự báo phương sai: hồi quy Mincer–Zarnowitz, sai số chuẩn Driscoll–Kraay, bảng decile.

Thiết kế ghi trước khi chạy (log T065 mục 1):

- **MZ-OLS** trên phương sai (Mincer & Zarnowitz 1969; làm trên phương sai, không trên log, theo Patton 2011):
  ``y² = a + b·σ̂² + u``, gộp mọi ô (mã, phiên) của một khung. Dự báo hiệu chuẩn đúng ⇔ ``a = 0, b = 1``;
  ``b < 1``: dự báo phản ứng quá mức; ``b > 1``: dự báo bị nén về giữa.
- **MZ-GLS** (Patton & Sheppard 2009): chia hai vế cho σ̂², ``y²/σ̂² = a·(1/σ̂²) + b + v``. Nếu dự báo đúng thì
  ``Var(y² | t)`` tỉ lệ với σ̂⁴, nên dạng này không bị vài ô biến động rất cao chi phối như MZ-OLS.
- **Sai số chuẩn Driscoll–Kraay**: cộng điểm số ``x·u`` của mọi ô trong cùng phiên, rồi Newey–West (Bartlett) trên
  chuỗi tổng theo phiên (``statsmodels`` ``cov_type="hac-groupsum"``, hiệu chỉnh ``cluster``). Bắt được tương quan
  giữa các mã trong cùng phiên, tự tương quan do nhãn H phiên chồng nhau, và phương sai thay đổi.
- Khoảng tin cậy dùng t(T − 1), Wald ``a = 0, b = 1`` dùng F(2, T − 1), với T là số phiên: cỡ mẫu hiệu dụng của
  Driscoll–Kraay là số phiên, không phải số ô.
- **Bảng decile** (calibration curve của notebook MLOps §19): chia ô theo σ̂² của chính mô hình thành 10 nhóm, so
  mean(σ̂²) với mean(y²).

``y`` và dự báo vào ở dạng độ lệch chuẩn ngày (σ) như :mod:`vnstock_ml.modeling.metrics`; nhân ``SCALE`` = 100 nên
phương sai tính theo %²/ngày (hệ số b không đổi theo đơn vị).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

SCALE = 100.0
BAND = (0.8, 1.2)  # ngưỡng b của H9 (kế hoạch T065)


def session_codes(sess: pd.Series | np.ndarray) -> np.ndarray:
    """Mã phiên 0..T−1 cho Driscoll–Kraay; dừng nếu các phiên không liên tục (Newey–West cần chuỗi cách đều)."""
    s = np.asarray(sess, dtype="int64")
    u = np.unique(s)
    if len(u) == 0 or not np.array_equal(u, np.arange(u[0], u[0] + len(u))):
        raise ValueError("các phiên của khung phải liên tục và có ít nhất một ô mỗi phiên")
    return s - u[0]


def _variances(frame: pd.DataFrame, pred: str, y: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    yv = (frame[y].to_numpy("float64") * scale) ** 2
    hv = (frame[pred].to_numpy("float64") * scale) ** 2
    if not (np.isfinite(yv).all() and np.isfinite(hv).all() and (hv > 0).all()):
        raise ValueError(f"{pred}: nhãn hoặc dự báo thiếu, vô hạn hay không dương")
    return yv, hv


def mz(
    frame: pd.DataFrame,
    pred: str,
    *,
    maxlags: int = 5,
    gls: bool = False,
    y: str = "y",
    sess: str = "sess",
    scale: float = SCALE,
    size: float = 0.95,
) -> dict[str, float | int | str]:
    """Hồi quy Mincer–Zarnowitz của một cột dự báo trên một khung; trả hệ số, sai số Driscoll–Kraay, Wald, R².

    ``gls=False``: MZ-OLS ``y² = a + b·σ̂²``. ``gls=True``: MZ-GLS ``y²/σ̂² = a·(1/σ̂²) + b``. Cả hai trả ``a`` theo
    %²/ngày và ``b`` không đơn vị. ``r2`` chỉ có ở MZ-OLS (R² của dạng GLS không so được với tài liệu).
    """
    import statsmodels.api as sm

    yv, hv = _variances(frame, pred, y, scale)
    t = session_codes(frame[sess])
    n_sess = int(t.max()) + 1
    if gls:
        lhs, x = yv / hv, np.column_stack([1.0 / hv, np.ones_like(hv)])
    else:
        lhs, x = yv, np.column_stack([np.ones_like(hv), hv])
    res = sm.OLS(lhs, x).fit(
        cov_type="hac-groupsum", cov_kwds={"time": t, "maxlags": int(maxlags), "use_correction": "cluster"}
    )
    coef = np.asarray(res.params, dtype="float64")  # (a, b) ở cả hai dạng
    cov = np.asarray(res.cov_params(), dtype="float64")
    se = np.sqrt(np.diag(cov))
    q = float(stats.t.ppf(0.5 + size / 2, n_sess - 1))
    d = coef - np.array([0.0, 1.0])
    wald_f = float(d @ np.linalg.solve(cov, d)) / 2
    mean_y2, mean_h2 = float(yv.mean()), float(hv.mean())
    return {
        "model": pred,
        "method": "gls" if gls else "ols",
        "maxlags": int(maxlags),
        "n_cells": int(len(yv)),
        "n_sessions": n_sess,
        "a": float(coef[0]),
        "se_a": float(se[0]),
        "a_ci_lo": float(coef[0] - q * se[0]),
        "a_ci_hi": float(coef[0] + q * se[0]),
        "a_rel": float(coef[0]) / mean_y2,
        "b": float(coef[1]),
        "se_b": float(se[1]),
        "b_ci_lo": float(coef[1] - q * se[1]),
        "b_ci_hi": float(coef[1] + q * se[1]),
        "wald_f": wald_f,
        "wald_p": float(stats.f.sf(wald_f, 2, n_sess - 1)),
        "r2": np.nan if gls else float(res.rsquared),
        "mean_y2": mean_y2,
        "mean_h2": mean_h2,
        "ratio": mean_y2 / mean_h2,
    }


def decile_table(
    frame: pd.DataFrame,
    pred: str,
    *,
    bins: int = 10,
    y: str = "y",
    sess: str = "sess",
    symbol: str = "symbol",
    scale: float = SCALE,
) -> pd.DataFrame:
    """Calibration curve: ``bins`` nhóm bằng nhau theo σ̂² của ``pred``; mỗi nhóm mean(σ̂²), mean(y²), tỉ số.

    Xếp hạng ổn định: σ̂², rồi phiên, rồi mã, nên kết quả không phụ thuộc thứ tự dòng.
    """
    yv, hv = _variances(frame, pred, y, scale)
    d = pd.DataFrame({"h2": hv, "y2": yv, "sess": frame[sess].to_numpy(), "sym": frame[symbol].to_numpy()})
    d = d.sort_values(["h2", "sess", "sym"], kind="mergesort").reset_index(drop=True)
    d["bin"] = np.arange(len(d)) * bins // len(d)
    g = d.groupby("bin", sort=True)
    out = pd.DataFrame({"n_cells": g.size(), "mean_h2": g["h2"].mean(), "mean_y2": g["y2"].mean()}).reset_index()
    out["ratio"] = out["mean_y2"] / out["mean_h2"]
    return out.assign(model=pred)[["model", "bin", "n_cells", "mean_h2", "mean_y2", "ratio"]]


#: Màu theo mô hình (palette tham chiếu dataviz, khe 1–3 theo thứ tự cố định) + ký hiệu riêng để không chỉ dựa vào màu.
_SERIES = {"lgbm": ("#257de0", "o"), "har": ("#f47230", "s"), "naive_cal": ("#00b894", "^")}
_INK, _INK2, _GRID = "#191919", "#666666", "#d9d9d9"


def plot_reliability(
    deciles: pd.DataFrame, path, *, panels: dict[str, str], labels: dict[str, str], per_year: int = 250
) -> None:
    """Hình hiệu chuẩn theo decile: mỗi khung một ô. Trục hoành: biến động dự báo của decile (căn mean σ̂², năm hoá,
    %). Trục tung: mean(y²)/mean(σ̂²) của decile; đường 1 là hiệu chuẩn đúng, > 1 là dự báo thấp hơn thực tế.

    Vẽ tỉ số thay vì biến động thực hiện vì trên thang log các lệch 10–20 % gần như trùng đường chéo.
    ``deciles``: cột ``frame, model, bin, mean_h2, mean_y2`` (%²/ngày). ``panels``: khung → tiêu đề, theo thứ tự.
    ``labels``: mô hình → tên trong chú giải; chỉ vẽ mô hình có trong ``labels``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), sharex=True, sharey=True)
    ann = np.sqrt(per_year)
    d = deciles[deciles["model"].isin(list(labels))]
    ratio = d["mean_y2"] / d["mean_h2"]
    y_lo, y_hi = min(0.4, float(ratio.min()) * 0.9), max(2.5, float(ratio.max()) * 1.1)
    yt = [v for v in (0.4, 0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5) if y_lo <= v <= y_hi]
    xs = np.sqrt(d["mean_h2"]) * ann
    xt = [v for v in (10, 15, 20, 30, 40, 60, 80, 100, 150) if xs.min() * 0.85 <= v <= xs.max() * 1.15]
    for ax, (frame, title) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        ax.axhline(1.0, color=_INK2, lw=1, ls="--", zorder=1)
        for model, name in labels.items():
            r = d[(d["frame"] == frame) & (d["model"] == model)].sort_values("bin")
            if r.empty:
                continue
            color, marker = _SERIES.get(model, (_INK2, "D"))
            x, rr = np.sqrt(r["mean_h2"]) * ann, r["mean_y2"] / r["mean_h2"]
            ax.plot(x, rr, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.5, zorder=2, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xs.min() * 0.85, xs.max() * 1.15)
        ax.set_ylim(y_lo, y_hi)
        for axis, ticks in ((ax.xaxis, xt), (ax.yaxis, yt)):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
            axis.set_minor_locator(NullLocator())
            axis.set_minor_formatter(NullFormatter())
        ax.set_title(title, fontsize=10, color=_INK, loc="left")
        ax.set_xlabel("biến động dự báo của decile (%/năm)", fontsize=9, color=_INK2)
        ax.grid(color=_GRID, lw=0.6)
        ax.tick_params(colors=_INK2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_GRID)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_ylabel("thực hiện / dự báo (mean y² / mean σ̂²)", fontsize=9, color=_INK2)
    ax0.text(0.02, 0.97, "> 1: dự báo thấp hơn thực tế", transform=ax0.transAxes, fontsize=8, color=_INK2, va="top")
    ax0.text(0.02, 0.03, "< 1: dự báo cao hơn thực tế", transform=ax0.transAxes, fontsize=8, color=_INK2)
    handles, names = ax0.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
