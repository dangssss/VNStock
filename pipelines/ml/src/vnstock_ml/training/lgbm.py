"""``train lgbm`` (T060): LightGBM walk-forward trên 12 fold, chấm cùng ô với các mốc của ``train baselines``.

DM so với HAR-log đã chọn (H7). Ghi dự báo từng ô (``predictions_lgbm.parquet`` kèm ``predictions_lgbm.meta.json``) cho
các bước kiểm định và báo cáo; run vai ``test`` mang model pyfunc của fold chấm cuối, để đăng ký vào Model Registry.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage, add_inputs, add_outputs, show
from vnstock_ml.config import MLConfig
from vnstock_ml.features import feature_set_version
from vnstock_ml.features.v1 import FEATURES_V1
from vnstock_ml.modeling.baselines import BASES, KPI_BASE
from vnstock_ml.modeling.lgbm import LgbmResult, lgbm_forecast, params_text
from vnstock_ml.training.panel import CELL_COLUMNS, Panel, build_panel
from vnstock_ml.training.predictions import MODELS, attach_bases, load_baseline_predictions
from vnstock_ml.training.scorecard import ROLES, role_tables, run_metrics

log = logging.getLogger(__name__)


def lgbm_run_params(cfg: MLConfig, *, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """Params nền của mọi run fit LightGBM: cả cấu hình ``ml:`` + ``lgbm.*`` thật sự đưa vào (bỏ các khoá ``skip``)."""
    fixed = params_text(cfg.lgbm, cfg.seed)
    return {**cfg.as_params(), **{f"lgbm.{k}": v for k, v in fixed.items() if k not in skip}, "kpi_base": KPI_BASE}


def run_lgbm(cfg: MLConfig, out_dir: Path, base_dir: Path, *, log_mlflow: bool = True, sanity: bool = False) -> dict:
    """LightGBM trên 12 fold, chấm cùng tập ô với các mốc.

    ``sanity``: thêm C09 và phép bỏ gap trên fold validation (H16, :func:`~vnstock_ml.modeling.sanity.run_lgbm_sanity`).
    """
    t0 = time.time()
    p = build_panel(cfg)
    base, meta = load_baseline_predictions(base_dir, p.data_version)
    log.info("panel + dự báo mốc (HAR = %s): %.0fs", meta["har_spec"], time.time() - t0)
    h, floor = cfg.horizon_days, cfg.label_floor
    last_test = [fo.name for fo in p.folds if fo.role == "test"][-1]
    fit = lgbm_forecast(p.frame, p.folds, FEATURES_V1, cfg.lgbm, cfg.seed, h, floor, keep_boosters=(last_test,))
    log.info("LightGBM 12 fold: %.0fs", time.time() - t0)
    f = attach_bases(p.frame[CELL_COLUMNS].assign(lgbm=fit.pred), base, BASES)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"har_spec": meta["har_spec"], "data_version": p.data_version, "tables": {}, "lgbm": fit}
    for role in ROLES:
        tab, folds_tab = role_tables(f, role, MODELS, horizon=h, refs=("har",))
        result["tables"][role] = (tab, folds_tab)
        tab.to_csv(out_dir / f"lgbm_{role}.csv", index=False)
        folds_tab.to_csv(out_dir / f"lgbm_{role}_by_fold.csv", index=False)
    fit.fold_table().to_csv(out_dir / "lgbm_folds.csv", index=False)
    keep = ["symbol", "sess", "trade_date", "fold", "y", "lgbm"]
    f[keep].to_parquet(out_dir / "predictions_lgbm.parquet", index=False)
    lgbm_meta = {
        "data_version": p.data_version,
        "feature_set_version": feature_set_version(),
        "har_spec": meta["har_spec"],
        "features": list(fit.features),
        "lgbm": params_text(cfg.lgbm, cfg.seed),
    }
    artifacts.write_json(out_dir / "predictions_lgbm.meta.json", lgbm_meta)
    if sanity:
        from vnstock_ml.modeling.sanity import run_lgbm_sanity

        val = [fo for fo in p.folds if fo.role == "val"]
        result["sanity"] = run_lgbm_sanity(p.frame, val, FEATURES_V1, cfg.lgbm, cfg.seed, h, floor, fit.pred)
        result["sanity"].to_csv(out_dir / "lgbm_sanity_val.csv", index=False)
        log.info("sanity: %.0fs", time.time() - t0)
    if log_mlflow:
        result["run_ids"] = _log_runs(cfg, p, fit, result, last_test)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _pyfunc(cfg: MLConfig, p: Panel, fit: LgbmResult, fold: str) -> dict:
    """Booster của ``fold`` dạng pyfunc + ví dụ đầu vào để suy signature."""
    from vnstock_ml.modeling.lgbm_model import LgbmModel

    train_end = next(fo.train_end for fo in p.folds if fo.name == fold)
    session = f"{p.calendar.iloc[train_end]:%Y-%m-%d}"
    model = LgbmModel(fit.boosters[fold], fit.features, cfg.label_floor, fold, session)
    example = p.frame.loc[p.frame["in_universe"], list(fit.features)].dropna().head(20)
    return {"python_model": model, "input_example": example}


def _log_runs(cfg: MLConfig, p: Panel, fit: LgbmResult, result: dict, last_test: str) -> dict:
    """Run cha + 6 run con cho mỗi vai; run vai ``test`` mang model pyfunc (Booster của fold chấm cuối)."""
    import mlflow

    from vnstock_ml.tracking.mlflow_io import log_walk_forward

    mlflow.set_tracking_uri(cfg.tracking_uri)
    params = {**lgbm_run_params(cfg), "features": ",".join(fit.features), "har_ref": result["har_spec"]}
    trees = fit.fold_table()
    run_ids = {}
    for role, tables in result["tables"].items():
        extra_tables = {"sanity_val": result["sanity"]} if role == "val" and "sanity" in result else {}
        run_ids[role] = log_walk_forward(
            experiment=cfg.experiment,
            model="lgbm",
            role=role,
            lineage=p.lineage(),
            params=params,
            run_kind="candidate",
            tables={"summary": tables[0], "lgbm_folds": trees, **extra_tables},
            extra_tags={"scope": "universe", "har_ref": result["har_spec"]},
            **run_metrics(tables, "lgbm", role, trees.set_index("fold")[["best_iter", "es_qlike", "n_train"]]),
            **(_pyfunc(cfg, p, fit, last_test) if role == "test" else {}),
        )
    return run_ids


def _add_arguments(p: argparse.ArgumentParser) -> None:
    add_inputs(p, "base")
    add_outputs(p, artifacts.LGBM)
    p.add_argument("--sanity", action="store_true", help="C09 + bỏ gap với LightGBM trên fold val (H16)")


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_lgbm(cfg, a.out, a.base, log_mlflow=not a.no_mlflow, sanity=a.sanity)
    cols = ["model", "qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "skill_qlike_vs_har", "dm_p_vs_har"]
    cols += ["worst_fold_skill_vs_base", "worst_fold_skill_vs_har"]
    for role, (tab, _) in res["tables"].items():
        show(f"lgbm · {role} (HAR = {res['har_spec']})", tab[cols])
    show("fold", res["lgbm"].fold_table())
    if "sanity" in res:
        show("sanity (val)", res["sanity"])


STAGE = Stage("T060: LightGBM walk-forward, chấm cùng ô với các mốc của `baselines` → MLflow", _add_arguments, _execute)
