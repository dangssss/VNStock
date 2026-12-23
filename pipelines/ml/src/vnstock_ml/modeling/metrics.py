"""Thước đo dự báo biến động (task T051; ADR-0013 mục 1).

Mọi hàm nhận ``y`` (nhãn) và ``h`` (dự báo) ở dạng **độ lệch chuẩn ngày** (σ), giống cột ``y`` của
:mod:`vnstock_ml.labels`; QLIKE và MSE tự bình phương sang phương sai.

- **QLIKE (chính)** trên phương sai, Patton (2011): ``L = y²/h² − ln(y²/h²) − 1`` ≥ 0, bằng 0 khi ``h = y``. Là thước
  đo "bền" với nhãn nhiễu (xếp hạng mô hình giống như khi dùng biến động thật) và bằng **½ Gamma deviance** trên
  phương sai — nên LightGBM ``objective="gamma"`` trên ``y²`` tối ưu đúng QLIKE (test C04 so với
  ``sklearn.metrics.mean_gamma_deviance``).
- **MAE (phụ, luôn báo cáo kèm)** trên σ; thêm MSE trên phương sai, RMSE trên σ.
- **Skill** so với mốc: ``1 − loss_model / loss_base`` (KPI: skill QLIKE so với naive ≥ 10 %).
- **Spearman theo ngày**: trung bình hệ số tương quan hạng giữa dự báo và nhãn trong từng phiên (xếp hạng mã).
- **precision@top 10 %**: trong từng phiên, tỉ lệ mã mô hình xếp vào 10 % biến động cao nhất mà thật sự nằm trong
  10 % đó; lấy trung bình các phiên.
- **Diebold–Mariano** trên chuỗi chênh lệch loss trung bình theo ngày, sai số chuẩn HAC (tự hiệp phương sai tới trễ
  H − 1 vì nhãn 5 phiên chồng lấn), hiệu chỉnh mẫu nhỏ của Harvey, Leybourne & Newbold (1997), phân phối t(T − 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def qlike(y: np.ndarray | pd.Series, h: np.ndarray | pd.Series) -> np.ndarray:
    """QLIKE từng quan sát trên phương sai (``y``, ``h`` là σ, > 0)."""
    ratio = (np.asarray(y, dtype="float64") / np.asarray(h, dtype="float64")) ** 2
    return ratio - np.log(ratio) - 1.0


def losses(y: pd.Series, h: pd.Series) -> pd.DataFrame:
    """Loss từng quan sát: ``qlike``, ``ae`` (|σ − σ̂|), ``se_var`` ((σ² − σ̂²)²), ``se`` ((σ − σ̂)²)."""
    yv, hv = y.to_numpy("float64"), h.to_numpy("float64")
    return pd.DataFrame(
        {"qlike": qlike(yv, hv), "ae": np.abs(yv - hv), "se_var": (yv**2 - hv**2) ** 2, "se": (yv - hv) ** 2},
        index=y.index,
    )


def _daily_rank_stats(sess: pd.Series, y: pd.Series, h: pd.Series, top: float) -> tuple[float, float]:
    """(Spearman trung bình theo ngày, precision@top trung bình theo ngày)."""
    d = pd.DataFrame({"sess": sess.to_numpy(), "y": y.to_numpy(), "h": h.to_numpy()})
    g = d.groupby("sess", sort=False)
    d["ry"] = g["y"].rank(method="average")
    d["rh"] = g["h"].rank(method="average")
    sp = d.groupby("sess", sort=False)[["ry", "rh"]].corr().unstack().iloc[:, 1]
    n = g["y"].transform("size")
    k = np.maximum(1, np.ceil(top * n))
    # top theo nhãn và theo dự báo: hạng giảm dần, hoà thì lấy theo thứ tự xuất hiện (ổn định)
    in_y = g["y"].rank(method="first", ascending=False) <= k
    in_h = g["h"].rank(method="first", ascending=False) <= k
    hit = (in_y & in_h).groupby(d["sess"], sort=False).sum() / k.groupby(d["sess"], sort=False).first()
    return float(sp.mean()), float(hit.mean())


def score(frame: pd.DataFrame, pred: str, y: str = "y", sess: str = "sess", top: float = 0.10) -> dict[str, float]:
    """Mọi thước đo của một cột dự báo trên một tập dòng (vd. một fold)."""
    lo = losses(frame[y], frame[pred])
    spearman, prec = _daily_rank_stats(frame[sess], frame[y], frame[pred], top)
    return {
        "qlike": float(lo["qlike"].mean()),
        "mae": float(lo["ae"].mean()),
        "mse_var": float(lo["se_var"].mean()),
        "rmse": float(np.sqrt(lo["se"].mean())),
        "spearman_daily": spearman,
        "precision_top10": prec,
        "n_obs": float(len(frame)),
        "n_sessions": float(frame[sess].nunique()),
    }


def skill(model_loss: float, base_loss: float) -> float:
    """``1 − model / base``: > 0 là tốt hơn mốc."""
    return 1.0 - model_loss / base_loss


def daily_loss(frame: pd.DataFrame, pred: str, y: str = "y", sess: str = "sess", kind: str = "qlike") -> pd.Series:
    """Loss trung bình theo phiên (chuỗi cho Diebold–Mariano)."""
    lo = losses(frame[y], frame[pred])[{"qlike": "qlike", "mae": "ae"}[kind]]
    return lo.groupby(frame[sess].to_numpy()).mean().sort_index()


@dataclass(frozen=True)
class DMResult:
    stat: float  # thống kê đã hiệu chỉnh HLN; < 0 nghĩa là mô hình a có loss nhỏ hơn b
    p_value: float  # hai phía
    p_less: float  # một phía, H1: loss(a) < loss(b)
    mean_diff: float
    n: int


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, horizon: int = 1) -> DMResult:
    """Kiểm định Diebold–Mariano (1995) + hiệu chỉnh Harvey–Leybourne–Newbold (1997).

    ``d_t = loss_a,t − loss_b,t`` (hai chuỗi theo cùng phiên). Phương sai dài hạn = γ0 + 2·Σ_{k=1}^{H−1} γk (trọng số
    đều như bản gốc); nếu ra ≤ 0 thì dùng trọng số Bartlett (Newey–West) cùng số trễ để luôn dương.
    """
    d = (loss_a - loss_b).dropna()
    n = len(d)
    if n < 3:
        raise ValueError("Diebold–Mariano cần ít nhất 3 phiên")
    x = d.to_numpy("float64")
    if not x.any():
        # hai dự báo trùng tuyệt đối (vd. feature thêm vào mà cây không dùng tới, T062): không có chênh lệch nào,
        # t = 0 theo giới hạn thay vì 0/0
        return DMResult(stat=0.0, p_value=1.0, p_less=0.5, mean_diff=0.0, n=n)
    m = x.mean()
    e = x - m
    gam = [float(e @ e) / n] + [float(e[k:] @ e[:-k]) / n for k in range(1, horizon)]
    lrv = gam[0] + 2 * sum(gam[1:])
    if lrv <= 0:
        lrv = gam[0] + 2 * sum((1 - k / horizon) * g for k, g in enumerate(gam[1:], start=1))
    dm = m / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    t = dm * hln
    return DMResult(
        stat=float(t),
        p_value=float(2 * stats.t.sf(abs(t), df=n - 1)),
        p_less=float(stats.t.cdf(t, df=n - 1)),
        mean_diff=float(m),
        n=n,
    )


def compare(s: pd.DataFrame, a: str, b: str, horizon: int) -> dict:
    """``a`` so với ``b`` trên cùng ô: QLIKE gộp, skill (1 − a/b), DM trên QLIKE theo phiên, p một phía a tốt hơn."""
    qa, qb = float(qlike(s["y"], s[a]).mean()), float(qlike(s["y"], s[b]).mean())
    dm = diebold_mariano(daily_loss(s, a), daily_loss(s, b), horizon)
    out = {"qlike": qa, "qlike_ref": qb, "skill": 1 - qa / qb, "dm_stat": dm.stat}
    return out | {"p_less": dm.p_less, "p_two": dm.p_value, "n_sessions": dm.n}


def by_fold(frame: pd.DataFrame, preds: list[str], fold: str = "fold") -> pd.DataFrame:
    """Bảng thước đo theo (fold, mô hình); thêm dòng ``all`` gộp mọi dòng của bảng."""
    rows = []
    for name, part in [*frame.groupby(fold, sort=False), ("all", frame)]:
        for p in preds:
            rows.append({"fold": name, "model": p, **score(part, p)})
    return pd.DataFrame(rows)
