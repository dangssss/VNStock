"""``train lgbm-tune`` (T061): tìm tham số cây của LightGBM trên 6 fold validation, chấm cùng ô với các mốc.

Không chạy fold chấm, không sửa cấu hình: cấu hình được chọn ghi ở ``selected.json``; đưa vào ``ml.lgbm`` bằng tay (kèm
log), rồi ``train lgbm`` chấm nó trên cả 12 fold.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage, add_inputs, add_outputs, show
from vnstock_ml.config import TUNED_PARAMS, MLConfig
from vnstock_ml.features import feature_set_version
from vnstock_ml.features.v1 import FEATURES_V1
from vnstock_ml.modeling.baselines import KPI_BASE
from vnstock_ml.modeling.metrics import by_fold
from vnstock_ml.modeling.tuning import lhs_configs, select_config, tune_lgbm
from vnstock_ml.training.lgbm import lgbm_run_params
from vnstock_ml.training.panel import CELL_COLUMNS, Panel, build_panel
from vnstock_ml.training.predictions import attach_bases, load_baseline_predictions
from vnstock_ml.training.scorecard import scored_rows, summarize, trial_folds

log = logging.getLogger(__name__)

#: Mốc chấm kèm (``naive`` cần cho cột skill so với naive thô của ``summarize``).
REFS = ["naive", KPI_BASE, "har"]
RULE = "QLIKE gộp trên ô validation nhỏ nhất; bằng nhau thì lấy số thứ tự nhỏ hơn (cfg00 = ml.lgbm đang dùng)"


def _trials(table: pd.DataFrame, names: list[str], configs: list[dict], run) -> pd.DataFrame:
    """Mỗi cấu hình một dòng: thước đo, tham số, số cây, thời gian, thứ hạng."""
    keep = ["qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "worst_fold_skill_vs_base", "skill_qlike_vs_har"]
    keep += ["dm_stat_vs_har", "dm_p_vs_har", "worst_fold_skill_vs_har", "skill_qlike_vs_incumbent"]
    keep += ["dm_stat_vs_incumbent", "dm_p_vs_incumbent", "worst_fold_skill_vs_incumbent"]
    folds = run.folds.groupby("config")
    trees = folds["best_iter"].agg(trees_min="min", trees_median="median", trees_max="max")
    out = table.set_index("model").loc[names, keep]
    out = out.join(pd.DataFrame(configs, index=names).add_prefix("param.lgbm.")).join(trees)
    out = out.assign(es_qlike_mean=folds["es_qlike"].mean(), seconds=pd.Series(run.seconds))
    out = out.rename_axis("config").reset_index()
    out.insert(1, "rank", out["qlike"].rank(method="first").astype(int))
    return out


def run_lgbm_tune(cfg: MLConfig, out_dir: Path, base_dir: Path, *, log_mlflow: bool = True) -> dict:
    """``ml.lgbm_tuning.n_configs`` cấu hình trên 6 fold validation; cấu hình 0 là cấu hình đang dùng."""
    t0 = time.time()
    p = build_panel(cfg)
    base, meta = load_baseline_predictions(base_dir, p.data_version)
    space = cfg.lgbm_tuning.space()
    incumbent = {k: getattr(cfg.lgbm, k) for k in TUNED_PARAMS}
    configs = lhs_configs(space, cfg.lgbm_tuning.n_configs, cfg.seed, incumbent)
    run = tune_lgbm(p.frame, p.folds, FEATURES_V1, cfg.lgbm, configs, cfg.seed, cfg.horizon_days, cfg.label_floor)
    log.info("%d cấu hình: %.0fs", len(configs), time.time() - t0)
    names = list(run.preds.columns)
    models = [*REFS, *names]
    sc = scored_rows(attach_bases(p.frame.loc[run.preds.index, CELL_COLUMNS].join(run.preds), base, REFS), models)
    if not sc["fold"].str.startswith("val").all():
        raise AssertionError("tinh chỉnh chấm phải ô ngoài fold validation")
    table = summarize(sc, models, horizon=cfg.horizon_days, refs=("har", names[0]))
    table.columns = [c.replace(f"_vs_{names[0]}", "_vs_incumbent") for c in table.columns]
    trials = _trials(table, names, configs, run)
    chosen = select_config(table, names)
    row, is_incumbent = trials.set_index("config").loc[chosen], chosen == names[0]
    selected = {
        "selected": chosen,
        "params": configs[names.index(chosen)],
        "incumbent": names[0],
        "incumbent_params": incumbent,
        "rule": RULE,
        "val_qlike": float(row["qlike"]),
        "val_qlike_incumbent": float(trials.loc[0, "qlike"]),
        "skill_vs_incumbent": float(row["skill_qlike_vs_incumbent"]),
        "dm_stat_vs_incumbent": None if is_incumbent else float(row["dm_stat_vs_incumbent"]),
        "dm_p_vs_incumbent": None if is_incumbent else float(row["dm_p_vs_incumbent"]),
        "skill_vs_har": float(row["skill_qlike_vs_har"]),
        "n_configs": len(configs),
        "space": {k: list(v) for k, v in space.items()},
        "seed": cfg.seed,
        "features": list(FEATURES_V1),
        "folds": sorted(sc["fold"].unique()),
        "n_cells": int(len(sc)),
        "data_version": p.data_version,
        "feature_set_version": feature_set_version(),
        "har_spec": meta["har_spec"],
    }
    folds = by_fold(sc, ["har", *names])
    out_dir.mkdir(parents=True, exist_ok=True)
    trials.sort_values("rank").to_csv(out_dir / "tuning_val.csv", index=False)
    folds.to_csv(out_dir / "tuning_val_by_fold.csv", index=False)
    run.folds.to_csv(out_dir / "tuning_folds.csv", index=False)
    artifacts.write_json(out_dir / "selected.json", selected)
    result = {"trials": trials, "by_fold": folds, "selected": selected, "fits": run.folds}
    if log_mlflow:
        result["run_id"] = _log_run(cfg, p, result, time.time() - t0)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_run(cfg: MLConfig, p: Panel, result: dict, seconds: float) -> str:
    """Run cha (cấu hình chung + luật chọn + kết quả chọn) + một run con mỗi cấu hình."""
    import mlflow

    from vnstock_ml.tracking.mlflow_io import log_tuning

    mlflow.set_tracking_uri(cfg.tracking_uri)
    sel, trials = result["selected"], result["trials"]
    params = {**lgbm_run_params(cfg, skip=TUNED_PARAMS), "features": ",".join(sel["features"])}
    params |= {"har_ref": sel["har_spec"], "tuning.rule": RULE, "tuning.selected": sel["selected"]}
    params |= {f"tuning.selected.{k}": str(v) for k, v in sel["params"].items()}
    best = trials.set_index("config").loc[sel["selected"]]
    summary = {
        "best_qlike": sel["val_qlike"],
        "incumbent_qlike": sel["val_qlike_incumbent"],
        "best_skill_vs_incumbent": sel["skill_vs_incumbent"],
        "best_skill_vs_har": sel["skill_vs_har"],
        "best_worst_fold_skill_vs_har": float(best["worst_fold_skill_vs_har"]),
        "n_configs": float(sel["n_configs"]),
        "n_cells": float(sel["n_cells"]),
        "seconds": seconds,
    }
    return log_tuning(
        experiment=cfg.experiment,
        model="lgbm",
        lineage=p.lineage(),
        params=params,
        trials=trials,
        fold_qlike=trial_folds(result["by_fold"], list(trials["config"]), "val", "config"),
        summary=summary,
        n_folds=cfg.training.val_folds,
        tables={"tuning_val": trials, "tuning_folds": result["fits"]},
        extra_tags={"scope": "universe", "har_ref": sel["har_spec"], "selected_config": sel["selected"]},
    )


def _add_arguments(p: argparse.ArgumentParser) -> None:
    add_inputs(p, "base")
    add_outputs(p, artifacts.TUNING)


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_lgbm_tune(cfg, a.out, a.base, log_mlflow=not a.no_mlflow)
    trials = res["trials"]
    cols = ["config", "rank", *[c for c in trials.columns if c.startswith("param.")], "qlike"]
    cols += ["skill_qlike_vs_incumbent", "dm_p_vs_incumbent", "skill_qlike_vs_har", "worst_fold_skill_vs_har"]
    cols += ["trees_min", "trees_max", "seconds"]
    show("tinh chỉnh · val", trials.sort_values("rank")[cols])
    print("\n== chọn ==\n" + json.dumps(res["selected"], ensure_ascii=False, indent=2))


STAGE = Stage("T061: tìm tham số cây trên 6 fold validation → selected.json + MLflow", _add_arguments, _execute)
