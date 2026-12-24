"""``train importance`` (T067): permutation importance theo từng fold chấm và độ ổn định thứ hạng (log T067 mục 1).

Fit lại LightGBM cho 6 fold chấm với cấu hình đã chốt, và dừng nếu dự báo không trùng tuyệt đối với
``predictions_lgbm.parquet``: chỉ giải thích đúng mô hình đã báo cáo. Ô đo = ô chấm của T063.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage, add_inputs, add_outputs, show
from vnstock_ml.config import MLConfig
from vnstock_ml.evaluation.report import log_stage
from vnstock_ml.features.v1 import FEATURES_V1
from vnstock_ml.modeling.ablation import GROUPS_V1
from vnstock_ml.modeling.importance import permutation_importance, rank_stability
from vnstock_ml.modeling.lgbm import LgbmResult, lgbm_forecast, params_text, to_sigma
from vnstock_ml.training.panel import CELL_COLUMNS, build_panel
from vnstock_ml.training.predictions import MODELS, Source, load_scored
from vnstock_ml.training.scorecard import role_rows

log = logging.getLogger(__name__)

REPEATS = 10
TOP = 5
LEAD = 3
#: Mục đem xáo: từng feature, và nhóm (5 nhóm của T062 + 8 feature biến động quá khứ, tương quan mạnh với nhau).
ITEMS: dict[str, dict[str, tuple[str, ...]]] = {
    "feature": {c: (c,) for c in FEATURES_V1},
    "group": {
        **GROUPS_V1,
        "bien_dong_qua_khu": ("cc5", "cc20", "cc60", "ewma", "pk5", "pk20", "range1", "vol_ratio"),
    },
}
#: Phép bỏ rồi fit lại của T062 để đối chiếu: tên mục ở đây → bộ feature trong ``ablation_test.csv``.
REFIT = {name: f"v1-{name}" for name in (*GROUPS_V1, "pk5", "ex_code")}


def _refit(cfg: MLConfig, base_dir: Path, lgbm_dir: Path) -> tuple[pd.DataFrame, LgbmResult, Source]:
    """(Ô chấm kèm feature và dự báo fit lại, 6 Booster, nguồn dự báo); dừng nếu không tái lập được dự báo đã ghi."""
    p = build_panel(cfg)
    f, source = load_scored(base_dir, lgbm_dir, p.data_version)
    if tuple(source.lgbm["features"]) != FEATURES_V1 or source.lgbm["lgbm"] != params_text(cfg.lgbm, cfg.seed):
        raise ValueError("cấu hình hoặc bộ feature khác lần chạy `train lgbm`: không giải thích được mô hình đó")
    test = [fo for fo in p.folds if fo.role == "test"]
    keep = tuple(fo.name for fo in test)
    fit = lgbm_forecast(
        p.frame, test, FEATURES_V1, cfg.lgbm, cfg.seed, cfg.horizon_days, cfg.label_floor, keep_boosters=keep
    )
    # tên mô hình nền trùng tên feature (``ewma``): đổi tên cột dự báo trước khi ghép
    pred = {m: f"pred_{m}" for m in MODELS}
    cells = p.frame[[*CELL_COLUMNS, *FEATURES_V1]].assign(refit=fit.pred)
    cells = cells.merge(
        f[["symbol", "sess", *MODELS]].rename(columns=pred), on=["symbol", "sess"], validate="one_to_one"
    )
    cells = role_rows(cells, "test", list(pred.values()))
    _require_same(cells["refit"], cells["pred_lgbm"], "dự báo fit lại")
    return cells, fit, source


def _require_same(a: pd.Series | np.ndarray, b: pd.Series, what: str) -> None:
    diff = float(np.abs(np.asarray(a) - b.to_numpy()).max())
    if diff != 0.0:
        raise ValueError(f"{what} khác predictions_lgbm.parquet (chênh lớn nhất {diff:.3g}): dừng")


def _permute(
    cells: pd.DataFrame, fit: LgbmResult, floor: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trên từng fold chấm: (mọi lần xáo, QLIKE gốc và số cây, tỉ trọng gain của từng feature)."""
    repeats, base, gains = [], [], []
    for k, info in enumerate(fit.folds):
        part = cells[cells["fold"] == info.fold]
        x, y = part[list(FEATURES_V1)], part["y"].to_numpy("float64")
        booster = fit.boosters[info.fold]

        def predict(z: pd.DataFrame, booster=booster, trees=info.best_iter) -> np.ndarray:
            return to_sigma(booster.predict(z, num_iteration=trees), floor)

        _require_same(predict(x), part["pred_lgbm"], f"{info.fold}: hàm dự báo dùng để xáo")
        for j, (kind, columns) in enumerate(ITEMS.items()):
            q0, tab = permutation_importance(predict, x, y, columns, repeats=REPEATS, seed=[seed, k, j])
            repeats.append(tab.assign(fold=info.fold, kind=kind))
        base.append({"fold": info.fold, "n_cells": len(part), "qlike": q0, "best_iter": info.best_iter})
        gain = pd.Series(booster.feature_importance(importance_type="gain"), index=booster.feature_name())
        gains.append((gain / gain.sum()).rename(info.fold))
        log.info("%s: %d ô", info.fold, len(part))
    return pd.concat(repeats, ignore_index=True), pd.DataFrame(base), pd.concat(gains, axis=1)


def _refit_drop(ablation_csv: Path) -> pd.Series:
    """QLIKE tăng bao nhiêu khi bỏ mục đó rồi fit lại (T062); chưa có bảng ablation thì rỗng."""
    if not ablation_csv.exists():
        return pd.Series(dtype="float64")
    q = pd.read_csv(ablation_csv).set_index("feature_set")["qlike"]
    return pd.Series({name: q[fs] / q["v1"] - 1.0 for name, fs in REFIT.items() if fs in q.index})


def _tables(
    repeats: pd.DataFrame, base: pd.DataFrame, gains: pd.DataFrame, refit_drop: pd.Series
) -> dict[str, pd.DataFrame]:
    """Importance theo fold, xếp hạng và độ ổn định của từng loại mục."""
    keys = ["kind", "name", "fold"]
    by = repeats.groupby(keys, sort=False)["delta"].agg(["mean", "std"]).reset_index()
    n, q = base.set_index("fold")["n_cells"], base.set_index("fold")["qlike"]
    q_perm = repeats.groupby(keys)["qlike"].mean().unstack("fold")[n.index]
    pooled = q_perm.mul(n, axis=1).sum(axis=1) / float((q * n).sum()) - 1.0  # QLIKE gộp mọi ô chấm, như T062
    tables = {"base": base, "by_fold": by, "gain": gains.rename_axis("feature").reset_index()}
    stability = []
    for kind in ITEMS:
        wide = by[by["kind"] == kind].pivot(index="fold", columns="name", values="mean").loc[n.index]
        summary, tab = rank_stability(wide, TOP, LEAD)
        tab["pooled"] = tab["feature"].map(pooled.loc[kind])
        tab["refit_drop"] = tab["feature"].map(refit_drop)
        if kind == "feature":
            tab["gain_share"] = tab["feature"].map(gains.mean(axis=1))
        tables[kind] = tab.rename(columns={"feature": "name"})
        stability.append({"kind": kind, **summary})
    return {**tables, "stability": pd.DataFrame(stability)}


def run_importance(
    cfg: MLConfig, out_dir: Path, base_dir: Path, lgbm_dir: Path, ablation_dir: Path, *, log_mlflow: bool = True
) -> dict:
    """Importance của feature và nhóm feature trên 6 fold chấm, đối chiếu với phép bỏ rồi fit lại của T062."""
    t0 = time.time()
    cells, fit, source = _refit(cfg, base_dir, lgbm_dir)
    log.info("panel + fit lại 6 fold chấm: %.0fs", time.time() - t0)
    repeats, base, gains = _permute(cells, fit, cfg.label_floor, cfg.seed)
    ablation_csv = ablation_dir / "ablation_test.csv"
    tables = _tables(repeats, base, gains, _refit_drop(ablation_csv))
    artifacts.write_tables(out_dir, "importance", tables)
    repeats.to_parquet(out_dir / "importance_repeats.parquet", index=False)
    info = {
        "max_abs_diff_vs_predictions_lgbm": float((cells["refit"] - cells["pred_lgbm"]).abs().max()),
        "n_cells": int(len(cells)),
        "repeats": REPEATS,
        "groups": {k: list(v) for k, v in ITEMS["group"].items()},
        "refit_source": str(ablation_csv) if ablation_csv.exists() else None,
        "folds": fit.fold_table().to_dict("records"),
    }
    artifacts.write_json(out_dir / "importance_info.json", info)
    result: dict = {"tables": tables, "info": info}
    if log_mlflow:
        result["run_id"] = _log_run(cfg, source, result)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_run(cfg: MLConfig, source: Source, result: dict) -> str:
    """Một run vai ``test``: importance trung bình, Kendall W, cờ "ổn định"; mọi bảng là artifact."""
    t = result["tables"]
    st = t["stability"].set_index("kind")
    params = {
        "importance.repeats": str(REPEATS),
        "importance.top": str(TOP),
        "importance.lead": str(LEAD),
        "importance.groups": json.dumps(result["info"]["groups"]),
    }
    metrics = {f"imp_{r['name']}": float(r["mean"]) for _, r in t["feature"].iterrows()}
    metrics |= {f"imp_group_{r['name']}": float(r["mean"]) for _, r in t["group"].iterrows()}
    metrics |= {f"{kind}_kendall_{k}": float(st.loc[kind, f"kendall_{k}"]) for kind in ITEMS for k in ("w", "p")}
    metrics["feature_stable"] = float(st.loc["feature", "stable"])
    tags = {"leaders": str(st.loc["feature", "leaders"])}
    return log_stage(cfg, source, "test", "importance", params=params, metrics=metrics, tables=t, tags=tags)


def _add_arguments(p: argparse.ArgumentParser) -> None:
    add_inputs(p, "base", "lgbm", "ablation")
    add_outputs(p, artifacts.IMPORTANCE)


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_importance(cfg, a.out, a.base, a.lgbm, a.ablation, log_mlflow=not a.no_mlflow)
    for name in ("base", "feature", "group", "stability"):
        show(name, res["tables"][name], digits=5)
    print(json.dumps({k: v for k, v in res["info"].items() if k != "folds"}, indent=1, ensure_ascii=False))


STAGE = Stage("T067: permutation importance theo fold chấm, Kendall W", _add_arguments, _execute)
