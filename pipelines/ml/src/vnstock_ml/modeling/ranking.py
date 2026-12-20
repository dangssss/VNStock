"""T066 — năng lực xếp hạng cắt ngang (câu Q3): Spearman và precision@top theo phiên, khoảng tin cậy, so sánh cặp.

Thiết kế ghi trước khi chạy (log T066 mục 1):

- trong mỗi phiên (hoặc mỗi phiên × sàn), Spearman giữa dự báo và nhãn (hạng trung bình khi bằng nhau), và
  precision@top: ``k = ⌈top·n⌉``, tỉ lệ trong k mã mô hình xếp cao nhất có nằm trong k mã có nhãn cao nhất; bằng nhau
  thì xếp theo mã chứng khoán để kết quả không phụ thuộc thứ tự dòng. Mức ngẫu nhiên của precision là ``k/n``;
- trung bình theo phiên, khoảng tin cậy bằng stationary bootstrap trên phiên (nhãn H phiên chồng nhau nên chuỗi theo
  phiên tự tương quan);
- so sánh cặp: hiệu trung bình theo phiên + kiểm định một phía bằng
  :func:`~vnstock_ml.modeling.metrics.diebold_mariano` với "loss" = −thước đo.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from vnstock_ml.modeling.metrics import diebold_mariano

METRICS = ("spearman", "precision")


def _group_corr(a: pd.Series, b: pd.Series, gid: np.ndarray) -> pd.Series:
    """Hệ số tương quan Pearson của ``a`` và ``b`` trong từng nhóm ``gid``; NaN nếu một bên không đổi trong nhóm."""
    da = a - a.groupby(gid).transform("mean")
    db = b - b.groupby(gid).transform("mean")
    num = (da * db).groupby(gid).sum()
    den = np.sqrt((da * da).groupby(gid).sum() * (db * db).groupby(gid).sum())
    return num / den.where(den > 0)


def daily_ranks(
    frame: pd.DataFrame,
    preds: Sequence[str],
    *,
    y: str = "y",
    sess: str = "sess",
    symbol: str = "symbol",
    by: str | None = None,
    top: float = 0.10,
    min_n: int = 10,
) -> pd.DataFrame:
    """Một dòng mỗi (phiên[, nhóm ``by``]) × mô hình: ``n``, ``k``, ``spearman``, ``precision``, ``random`` (= k/n).

    Nhóm có dưới ``min_n`` ô bị bỏ.
    """
    keys = [sess] if by is None else [sess, by]
    d = frame[[*keys, symbol, y, *preds]].sort_values([*keys, symbol], kind="mergesort").reset_index(drop=True)
    n = d.groupby(keys, sort=False)[y].transform("size")
    d = d[n >= min_n].reset_index(drop=True)
    gid = d.groupby(keys, sort=True).ngroup().to_numpy()
    g = d.groupby(gid, sort=True)
    size = g[y].size()
    k = np.ceil(top * size).clip(lower=1)
    kk = pd.Series(k.to_numpy()[gid], index=d.index)
    ry = g[y].rank(method="average")
    in_y = g[y].rank(method="first", ascending=False) <= kk
    head = d.groupby(gid, sort=True)[keys].first().reset_index(drop=True)
    out = []
    for m in preds:
        rh = g[m].rank(method="average")
        in_h = g[m].rank(method="first", ascending=False) <= kk
        hits = (in_y & in_h).groupby(gid).sum()
        out.append(
            head.assign(
                model=m,
                n=size.to_numpy(),
                k=k.to_numpy().astype(int),
                spearman=_group_corr(ry, rh, gid).to_numpy(),
                precision=(hits / k).to_numpy(),
                random=(k / size).to_numpy(),
            )
        )
    return pd.concat(out, ignore_index=True)


def mean_ci(x: pd.Series | np.ndarray, block: int, reps: int, seed: int, size: float = 0.95) -> dict[str, float]:
    """Trung bình của chuỗi theo phiên + khoảng tin cậy phân vị (stationary bootstrap, khối trung bình ``block``)."""
    from arch.bootstrap import StationaryBootstrap

    v = np.asarray(x, dtype="float64")
    if np.isnan(v).any():
        raise ValueError("chuỗi theo phiên có NaN")
    bs = StationaryBootstrap(block, v, seed=seed)
    ci = bs.conf_int(lambda a: np.array([a.mean()]), reps=reps, method="percentile", size=size)
    return {"mean": float(v.mean()), "ci_lo": float(ci[0, 0]), "ci_hi": float(ci[1, 0]), "n_sessions": int(len(v))}


def paired(
    a: pd.Series, b: pd.Series, *, horizon: int, block: int, reps: int, seed: int, size: float = 0.95
) -> dict[str, float]:
    """``a`` so với ``b`` (chuỗi theo phiên, cùng index): hiệu trung bình + khoảng tin cậy bootstrap, và kiểm định một
    phía "a cao hơn b" (Diebold–Mariano trên −thước đo: HAC tới trễ H − 1, HLN, t(T − 1))."""
    if not a.index.equals(b.index):
        raise ValueError("hai chuỗi phải cùng các phiên")
    diff = mean_ci(a - b, block, reps, seed, size)
    dm = diebold_mariano(-a, -b, horizon)
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": diff["mean"],
        "ci_lo": diff["ci_lo"],
        "ci_hi": diff["ci_hi"],
        "share_sessions_a_better": float((a > b).mean()),
        "dm_stat": dm.stat,
        "p_greater": dm.p_less,  # loss = −thước đo: loss(a) < loss(b) ⇔ a cao hơn b
        "n_sessions": int(len(a)),
    }
