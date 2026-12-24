"""Bảng điểm walk-forward: ô chấm chung, thước đo gộp theo mô hình và theo fold.

Mọi mô hình được chấm trên **cùng một tập ô** (mã thuộc universe tại t, có nhãn, mọi dự báo đều có), để so sánh công
bằng.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from vnstock_ml.modeling.baselines import KPI_BASE
from vnstock_ml.modeling.metrics import by_fold, daily_loss, diebold_mariano, skill

ROLES = ("val", "test")


def scored_rows(frame: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Ô dùng để chấm: thuộc fold, universe, có nhãn, mọi mô hình đều có dự báo."""
    s = frame[frame["fold"].notna() & frame["in_universe"] & frame["y"].notna()]
    return s.dropna(subset=list(models))


def role_rows(frame: pd.DataFrame, role: str, models: Sequence[str]) -> pd.DataFrame:
    """:func:`scored_rows` của một vai trong :data:`ROLES`."""
    return scored_rows(frame[frame["fold"].str.startswith(role, na=False)], models)


def summarize(s: pd.DataFrame, models: Sequence[str], *, horizon: int, refs: Sequence[str] = ()) -> pd.DataFrame:
    """Bảng gộp theo mô hình: thước đo, skill so với mốc KPI và naive thô, DM so với mốc KPI, fold tệ nhất.

    ``refs``: mốc so sánh thêm (vd. ``("har",)`` cho H7) — thêm cột skill QLIKE/MAE, thống kê và p một phía của DM.
    """
    models = list(models)
    t = by_fold(s, models)
    out = t[t["fold"] == "all"].set_index("model")
    q = t[t["fold"] != "all"].pivot(index="fold", columns="model", values="qlike")[models]
    daily = {m: daily_loss(s, m) for m in models}

    def add_skill(ref: str) -> None:
        for loss in ("qlike", "mae"):
            out[f"skill_{loss}_vs_{ref}"] = skill(out[loss], out.loc[ref, loss])

    def worst_fold(ref: str) -> pd.Series:
        return (1 - q.div(q[ref], axis=0)).min()

    def dm(ref: str) -> pd.DataFrame:
        rows = {m: diebold_mariano(daily[m], daily[ref], horizon) for m in models if m != ref}
        return pd.DataFrame({"stat": {m: r.stat for m, r in rows.items()}, "p": {m: r.p_less for m, r in rows.items()}})

    add_skill(KPI_BASE)
    add_skill("naive")
    out["worst_fold_skill_vs_base"] = worst_fold(KPI_BASE)
    out["dm_p_vs_base"] = dm(KPI_BASE)["p"]
    for ref in refs:
        add_skill(ref)
        out[f"worst_fold_skill_vs_{ref}"] = worst_fold(ref)
        d = dm(ref)
        out[f"dm_stat_vs_{ref}"], out[f"dm_p_vs_{ref}"] = d["stat"], d["p"]
    return out.reset_index()


def role_tables(
    frame: pd.DataFrame, role: str, models: Sequence[str], *, horizon: int, refs: Sequence[str] = ()
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Bảng gộp, bảng theo fold) của một vai."""
    s = role_rows(frame, role, models)
    return summarize(s, models, horizon=horizon, refs=refs), by_fold(s, list(models))


def run_metrics(
    tables: tuple[pd.DataFrame, pd.DataFrame], model: str, role: str, extra: pd.DataFrame | None = None
) -> dict:
    """``summary`` và ``fold_metrics`` của một mô hình cho :func:`~vnstock_ml.tracking.mlflow_io.log_walk_forward`.

    ``extra``: cột ghép thêm vào từng fold (index = tên fold), vd. số cây.
    """
    summary, folds = tables
    f = folds[(folds["model"] == model) & (folds["fold"] != "all")].copy()
    f["k"] = f["fold"].str.removeprefix(role).astype(int)
    if extra is not None:
        f = f.join(extra, on="fold")
    return {
        "summary": summary.set_index("model").loc[model].drop(labels=["fold"]).to_dict(),
        "fold_metrics": f.sort_values("k").drop(columns=["fold", "model"]),
    }


def trial_folds(folds: pd.DataFrame, names: Sequence[str], role: str, key: str) -> pd.DataFrame:
    """QLIKE từng fold của các phương án ``names`` (cột ``key``, ``k``, ``qlike``) cho ``mlflow_io.log_tuning``."""
    f = folds[(folds["fold"] != "all") & folds["model"].isin(names)].rename(columns={"model": key})
    return f.assign(k=f["fold"].str.removeprefix(role).astype(int))[[key, "k", "qlike"]]
