"""T063 — kiểm định thống kê trên dự báo đã chấm: DM gộp, DM từng mã, bootstrap khối cho skill, Model Confidence Set.

Thiết kế và luật đọc được ghi trước khi chạy (log T063 mục 1):

- loss là QLIKE trên phương sai (Patton 2011), mọi phép kiểm dùng cùng tập ô;
- DM (Diebold & Mariano 1995; hiệu chỉnh Harvey, Leybourne & Newbold 1997) trên chuỗi QLIKE trung bình theo phiên, tự
  hiệp phương sai tới trễ H − 1 vì nhãn H phiên chồng nhau (:func:`~vnstock_ml.modeling.metrics.diebold_mariano`);
- DM từng mã theo cách trình bày bảng 10 của Kılıç (2025): tỉ lệ mã thắng / thua có ý nghĩa;
- khoảng tin cậy của skill bằng stationary bootstrap trên phiên (Politis & Romano 1994), độ dài khối trung bình
  chọn theo Politis & White (2004);
- Model Confidence Set (Hansen, Lunde & Nason 2011) qua ``arch.bootstrap.MCS``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from vnstock_ml.modeling.metrics import diebold_mariano, qlike

ALPHA = 0.05


def daily_sums(frame: pd.DataFrame, models: Sequence[str], sess: str = "sess") -> pd.DataFrame:
    """Tổng QLIKE theo phiên của từng mô hình + số ô (cột ``n``); index = phiên, tăng dần.

    Dùng tổng (không dùng trung bình) để skill tính lại từ các phiên bốc ngẫu nhiên vẫn đúng là skill gộp trên ô.
    """
    lo = pd.DataFrame({m: qlike(frame["y"], frame[m]) for m in models}, index=frame.index)
    lo["n"] = 1.0
    return lo.groupby(frame[sess].to_numpy()).sum().sort_index()


def block_length(diff: pd.Series | np.ndarray, minimum: int) -> int:
    """Độ dài khối trung bình cho stationary bootstrap: Politis & White (2004), làm tròn lên, không dưới ``minimum``."""
    from arch.bootstrap import optimal_block_length

    b = float(optimal_block_length(np.asarray(diff, dtype="float64"))["stationary"].iloc[0])
    return max(int(minimum), math.ceil(b))


def _skill(x: np.ndarray) -> np.ndarray:
    return np.array([1.0 - x[:, 0].sum() / x[:, 1].sum()])


def skill_ci(
    sums: pd.DataFrame, model: str, ref: str, block: int, reps: int, seed: int, size: float = 0.95
) -> dict[str, float | int | str]:
    """Skill QLIKE gộp ``1 − Σ loss(model) / Σ loss(ref)`` và khoảng tin cậy phân vị (stationary bootstrap trên phiên).

    Hai mô hình được bốc cùng các phiên, nên khoảng tin cậy tính cả tương quan giữa hai chuỗi loss.
    """
    from arch.bootstrap import StationaryBootstrap

    x = sums[[model, ref]].to_numpy("float64")
    bs = StationaryBootstrap(block, x, seed=seed)
    ci = bs.conf_int(_skill, reps=reps, method="percentile", size=size)
    return {
        "model": model,
        "ref": ref,
        "skill": float(_skill(x)[0]),
        "ci_lo": float(ci[0, 0]),
        "ci_hi": float(ci[1, 0]),
        "size": size,
        "block": int(block),
        "reps": int(reps),
        "n_sessions": int(len(x)),
    }


def per_stock_dm(
    frame: pd.DataFrame, model: str, ref: str, horizon: int, min_obs: int, alpha: float = ALPHA
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """DM riêng từng mã (chuỗi QLIKE theo phiên của mã đó); trả (bảng từng mã, tóm tắt tỉ lệ thắng / thua có ý nghĩa).

    Chỉ giữ mã có ít nhất ``min_obs`` phiên. ``p_less``: một phía, ``model`` tốt hơn; ``p_greater`` = 1 − ``p_less``.
    """
    lo = pd.DataFrame(
        {
            "symbol": frame["symbol"].to_numpy(),
            "sess": frame["sess"].to_numpy(),
            "a": qlike(frame["y"], frame[model]),
            "b": qlike(frame["y"], frame[ref]),
        }
    ).sort_values(["symbol", "sess"], kind="mergesort")
    rows = []
    for sym, g in lo.groupby("symbol", sort=True):
        if len(g) < min_obs:
            continue
        dm = diebold_mariano(g["a"].reset_index(drop=True), g["b"].reset_index(drop=True), horizon)
        qa, qb = float(g["a"].mean()), float(g["b"].mean())
        rows.append(
            {
                "symbol": sym,
                "n": len(g),
                "qlike": qa,
                "qlike_ref": qb,
                "skill": 1 - qa / qb,
                "dm_stat": dm.stat,
                "p_less": dm.p_less,
                "p_greater": 1.0 - dm.p_less,
            }
        )
    t = pd.DataFrame(rows)
    n_all = int(lo["symbol"].nunique())
    summary = {
        "model": model,
        "ref": ref,
        "n_stocks": int(len(t)),
        "n_stocks_all": n_all,
        "min_obs": int(min_obs),
        "share_win_sig": float((t["p_less"] < alpha).mean()),
        "share_loss_sig": float((t["p_greater"] < alpha).mean()),
        "share_better": float((t["skill"] > 0).mean()),
        "median_skill": float(t["skill"].median()),
        "alpha": alpha,
    }
    return t.assign(model=model, ref=ref), summary


def model_confidence_set(
    sums: pd.DataFrame, models: Sequence[str], size: float, block: int, reps: int, seed: int
) -> pd.DataFrame:
    """MCS (Hansen, Lunde & Nason 2011) trên QLIKE trung bình theo phiên; thống kê T_R, stationary bootstrap.

    Trả một dòng mỗi mô hình: QLIKE gộp, p-value của MCS, có trong tập hay không (p ≥ ``size``), thứ tự bị loại.
    """
    from arch.bootstrap import MCS

    losses = sums[list(models)].div(sums["n"], axis=0)
    m = MCS(losses, size=size, reps=reps, block_size=block, method="r", bootstrap="stationary", seed=seed)
    m.compute()
    pv = m.pvalues.iloc[:, 0]
    pooled = sums[list(models)].sum() / sums["n"].sum()
    out = pd.DataFrame({"model": list(models)})
    out["qlike"] = out["model"].map(pooled)
    out["mcs_pvalue"] = out["model"].map(pv)
    out["in_mcs"] = out["model"].isin(m.included)
    out["elim_order"] = out["model"].map({k: i for i, k in enumerate(pv.index)})
    return out.assign(size=size, block=int(block), reps=int(reps)).sort_values("elim_order").reset_index(drop=True)
