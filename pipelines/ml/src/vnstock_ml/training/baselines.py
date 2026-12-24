"""``train baselines`` (T050–T055): mốc naive, EWMA, HAR, tuỳ chọn GARCH/GJR trên walk-forward 12 fold.

- Naive và EWMA: bản thô và bản hiệu chỉnh trên cửa sổ train.
- HAR fit lại mỗi phiên. Biến thể HAR-log được **chọn trên fold validation** (ADR-0013 mục 5) rồi chấm trên cả hai vai.
- GARCH(1,1) và GJR: ``garch_top`` mã thanh khoản nhất, chấm trên tập ô riêng (scope ``top<n>``).

Ghi dự báo từng ô (``predictions.parquet`` kèm ``predictions.meta.json``) để các bước sau chấm LightGBM trên đúng các ô
đó, kiểm định và làm báo cáo.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage, add_outputs, show
from vnstock_ml.config import MLConfig
from vnstock_ml.features import feature_set_version
from vnstock_ml.modeling import baselines as bl
from vnstock_ml.modeling.baselines import BASES, KPI_BASE
from vnstock_ml.modeling.split import eval_sessions
from vnstock_ml.training.panel import Panel, build_panel
from vnstock_ml.training.scorecard import ROLES, role_rows, role_tables, run_metrics, summarize

log = logging.getLogger(__name__)

GARCH = ("garch", "gjr")


def har_specs(cfg: MLConfig) -> list[bl.HarSpec]:
    """Lưới HAR-log của ADR-0013 mục 5: {gộp, từng mã} × {OLS, WLS} × cửa sổ ``ml.training.har_windows``."""
    return [
        bl.HarSpec("log", pooled, wls, w)
        for pooled in (True, False)
        for wls in (False, True)
        for w in cfg.training.har_windows
    ]


def add_simple_bases(f: pd.DataFrame, eval_sess: np.ndarray, cfg: MLConfig) -> None:
    """Thêm tại chỗ ``naive``, ``ewma`` và bản hiệu chỉnh (hằng số ước lượng trên cửa sổ train của mỗi phiên)."""
    h, floor, window = cfg.horizon_days, cfg.label_floor, cfg.training.train_sessions
    f["naive"], f["ewma"] = bl.naive(f, floor), bl.ewma(f, floor)
    for name in ("naive", "ewma"):
        f[f"{name}_cal"] = bl.calibrated(f, f[name], eval_sess, window, h, floor)


def add_har_bases(f: pd.DataFrame, spec: bl.HarSpec, eval_sess: np.ndarray, cfg: MLConfig) -> bl.HarResult:
    """Thêm tại chỗ ``har`` (biến thể ``spec``) và ``har_lvl``; trả kết quả fit của ``har``.

    ``har_lvl`` là HAR mức cùng cửa sổ: không thuộc lưới chọn, chỉ báo cáo vì có thể là mốc mạnh hơn.
    """
    h, floor = cfg.horizon_days, cfg.label_floor
    har = bl.har_forecast(f, spec, eval_sess, h, floor)
    f["har"] = har.pred
    f["har_lvl"] = bl.har_forecast(f, bl.HarSpec("level", True, False, spec.window), eval_sess, h, floor).pred
    return har


def _select_har(f: pd.DataFrame, eval_sess: np.ndarray, cfg: MLConfig) -> tuple[bl.HarSpec, pd.DataFrame]:
    """Biến thể HAR-log có QLIKE nhỏ nhất trên fold validation + bảng điểm của cả lưới."""
    specs = {s.name: s for s in har_specs(cfg)}
    fallback = {}
    for name, spec in specs.items():
        r = bl.har_forecast(f, spec, eval_sess, cfg.horizon_days, cfg.label_floor)
        f[name], fallback[name] = r.pred, r.fallback_share
        log.info("%s: xong", name)
    rows = role_rows(f, "val", ["naive", "ewma", KPI_BASE, *specs])
    grid = summarize(rows, ["naive", "ewma", "ewma_cal", KPI_BASE, *specs], horizon=cfg.horizon_days)
    f.drop(columns=list(specs), inplace=True)  # 16 cột × 4,2 triệu dòng chỉ dùng cho bảng chọn ở trên
    grid["fallback_share"] = grid["model"].map(fallback)
    best = grid[grid["model"].isin(specs)].sort_values("qlike").iloc[0]["model"]
    log.info("HAR chọn trên validation: %s", best)
    return specs[best], grid


def _add_garch(f: pd.DataFrame, p: Panel, top: int, cfg: MLConfig) -> pd.DataFrame:
    """Thêm tại chỗ dự báo GARCH(1,1) và GJR của ``top`` mã thanh khoản nhất; trả bảng các lần fit."""
    from vnstock_ml.modeling.garch import garch_predictions

    h = cfg.horizon_days
    pred, fits = garch_predictions(f, p.folds, h, top, cfg.training.train_sessions + h + 1)
    for name in GARCH:
        f[name] = pred[name]
    return fits


def run_baselines(
    cfg: MLConfig, out_dir: Path, *, log_mlflow: bool = True, garch_top: int = 0, sanity: bool = False
) -> dict:
    """Mọi mốc trên 12 fold, chấm cùng ô; ``sanity``: thêm phép thử chống rò rỉ của T055 trên fold validation."""
    t0 = time.time()
    p = build_panel(cfg)
    f = p.frame
    ev_val, ev_all = eval_sessions(p.folds, "val"), eval_sessions(p.folds)
    add_simple_bases(f, ev_all, cfg)
    log.info("panel + mốc đơn giản: %.0fs", time.time() - t0)
    spec, grid = _select_har(f, ev_val, cfg)
    har = add_har_bases(f, spec, ev_all, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"har_spec": spec.name, "data_version": p.data_version, "val_grid": grid, "tables": {}}
    scopes = {"universe": list(BASES)}
    if garch_top:
        result["garch_fits"] = _add_garch(f, p, garch_top, cfg)
        result["garch_fits"].to_csv(out_dir / "garch_fits.csv", index=False)
        scopes[f"top{garch_top}"] = [*BASES, *GARCH]
        log.info("GARCH/GJR top %d: %.0fs", garch_top, time.time() - t0)
    for scope, models in scopes.items():
        for role in ROLES:
            tab, folds_tab = role_tables(f, role, models, horizon=cfg.horizon_days)
            result["tables"][(scope, role)] = (tab, folds_tab)
            tab.to_csv(out_dir / f"baselines_{scope}_{role}.csv", index=False)
            folds_tab.to_csv(out_dir / f"baselines_{scope}_{role}_by_fold.csv", index=False)
    grid.to_csv(out_dir / "har_grid_val.csv", index=False)
    keep = ["symbol", "sess", "trade_date", "fold", "y", *BASES, *(GARCH if garch_top else ())]
    f.loc[f["fold"].notna() & f["in_universe"], keep].to_parquet(out_dir / "predictions.parquet", index=False)
    meta = {"data_version": p.data_version, "feature_set_version": feature_set_version(), "har_spec": spec.name}
    artifacts.write_json(out_dir / "predictions.meta.json", meta)
    if sanity:
        from vnstock_ml.modeling.sanity import run_sanity

        result["sanity"] = run_sanity(f, spec, ev_val, cfg.horizon_days, cfg.label_floor, cfg.seed)
        result["sanity"].to_csv(out_dir / "sanity_val.csv", index=False)
        log.info("sanity: %.0fs", time.time() - t0)
    if log_mlflow:
        result["run_ids"] = _log_runs(cfg, p, spec, har, result)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _pyfunc(cfg: MLConfig, p: Panel, spec: bl.HarSpec, har: bl.HarResult) -> dict:
    """HAR của lần fit cuối dạng pyfunc + ví dụ đầu vào để suy signature."""
    from vnstock_ml.modeling.har_model import HarModel

    last = har.coef.iloc[-1]
    session = f"{p.calendar.iloc[int(last['sess'])]:%Y-%m-%d}"
    model = HarModel.from_fit(spec, last, cfg.label_floor, session)
    example = p.frame.loc[p.frame["in_universe"], list(bl.HAR_REGRESSORS)].dropna().head(20)
    return {"python_model": model, "input_example": example}


def _log_runs(cfg: MLConfig, p: Panel, spec: bl.HarSpec, har: bl.HarResult, result: dict) -> dict:
    """Một run cha + 6 run con cho mỗi (mô hình, vai). GARCH/GJR lấy số trên tập top mã (tag ``scope``)."""
    import mlflow

    from vnstock_ml.tracking.mlflow_io import log_walk_forward

    mlflow.set_tracking_uri(cfg.tracking_uri)
    lineage = p.lineage()
    run_ids = {}
    for (scope, role), tables in result["tables"].items():
        for m in BASES if scope == "universe" else GARCH:
            name, params, extra_tables, model = m, {"kpi_base": KPI_BASE}, {}, {}
            if m == "har":
                name, params = spec.name, {**params, **spec.params()}
                extra_tables = {"har_grid_val": result["val_grid"]}
                if role == "test" and spec.pooled:
                    model = _pyfunc(cfg, p, spec, har)
            elif m in GARCH:
                extra_tables = {"garch_fits": result["garch_fits"]}
            run_ids[(name, role)] = log_walk_forward(
                experiment=cfg.experiment,
                model=name,
                role=role,
                lineage=lineage,
                params={**cfg.as_params(), **params},
                tables={"summary": tables[0], **extra_tables},
                extra_tags={"scope": scope},
                **run_metrics(tables, m, role),
                **model,
            )
    return run_ids


def _add_arguments(p: argparse.ArgumentParser) -> None:
    add_outputs(p, artifacts.BASELINES)
    p.add_argument("--garch-top", type=int, default=0, help="số mã cho GARCH/GJR (0 = bỏ qua; kế hoạch: 50)")
    p.add_argument("--sanity", action="store_true", help="chạy sanity T055 (C09, xáo theo ngày, bỏ gap) trên fold val")


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_baselines(cfg, a.out, log_mlflow=not a.no_mlflow, garch_top=a.garch_top, sanity=a.sanity)
    cols = ["model", "qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "dm_p_vs_base", "worst_fold_skill_vs_base"]
    for (scope, role), (tab, _) in res["tables"].items():
        show(f"{scope} · {role} (HAR = {res['har_spec']})", tab[cols])
    if "sanity" in res:
        show("sanity (val)", res["sanity"])


STAGE = Stage("walk-forward + mốc naive/EWMA/HAR (+ GARCH) → MLflow", _add_arguments, _execute)
