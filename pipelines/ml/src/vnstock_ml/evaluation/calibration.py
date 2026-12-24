"""``train calibration`` (T065): hồi quy Mincer–Zarnowitz trên phương sai, bảng decile, luật H9.

OLS và GLS, sai số chuẩn Driscoll–Kraay. Không fit mô hình dự báo nào: đọc dự báo đã chấm như T063 (cùng ô) và dự báo
cửa sổ stress của ``train stability`` (chỉ báo cáo).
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
from vnstock_ml.config import MLConfig
from vnstock_ml.evaluation.report import BLOCK, log_stage, stress_tags
from vnstock_ml.modeling.baselines import KPI_BASE
from vnstock_ml.modeling.calibration import BAND, decile_table, mz
from vnstock_ml.training.predictions import MODELS, Source, load_scored, load_stress
from vnstock_ml.training.scorecard import ROLES, role_rows, scored_rows

log = logging.getLogger(__name__)

SENS_LAGS = (10, 21)


def _tables(sc: pd.DataFrame, frame_name: str) -> dict[str, pd.DataFrame]:
    """MZ-OLS + MZ-GLS cho mọi mô hình trên cả khung, theo fold, độ nhạy trễ; bảng decile."""

    def rows(part: pd.DataFrame, lags: int) -> list[dict]:
        return [mz(part, m, maxlags=lags, gls=g) for m in MODELS for g in (False, True)]

    tables = {
        "mz": pd.DataFrame(rows(sc, BLOCK)),
        "folds": pd.DataFrame(
            [r | {"fold": k} for k, part in sc.groupby("fold", sort=True) for r in rows(part, BLOCK)]
        ),
        "lags": pd.DataFrame([r for k in (BLOCK, *SENS_LAGS) for r in rows(sc, k)]),
        "deciles": pd.concat([decile_table(sc, m) for m in MODELS], ignore_index=True),
    }
    return {name: t.assign(frame=frame_name) for name, t in tables.items()}


def _h9(mz_tab: pd.DataFrame) -> pd.DataFrame:
    """Luật H9 (log T065 mục 1.6), đọc trên phần chấm, LightGBM."""
    r = mz_tab[(mz_tab["frame"] == "test") & (mz_tab["model"] == "lgbm")].set_index("method")
    ols, gls = r.loc["ols"], r.loc["gls"]
    lo, hi = BAND
    accepted = bool(lo <= ols["b"] <= hi)
    row = {
        "hypothesis": "H9",
        "criterion": f"b của MZ-OLS (LightGBM, phần chấm) ∈ [{lo}; {hi}]",
        **{k: float(ols[k]) for k in ("b", "b_ci_lo", "b_ci_hi", "a", "a_rel", "wald_p", "r2", "ratio")},
        **{f"gls_{k}": float(gls[k]) for k in ("b", "b_ci_lo", "b_ci_hi", "a", "wald_p")},
        "accepted": accepted,
        "solid": accepted and bool(lo <= ols["b_ci_lo"] and ols["b_ci_hi"] <= hi and lo <= gls["b"] <= hi),
    }
    return pd.DataFrame([row])


def run_calibration(
    cfg: MLConfig, out_dir: Path, base_dir: Path, lgbm_dir: Path, stress_path: Path | None, *, log_mlflow: bool = True
) -> dict:
    """Bảng MZ và decile của validation, phần chấm và cửa sổ stress (nếu có); luật H9."""
    t0 = time.time()
    f, source = load_scored(base_dir, lgbm_dir)
    frames = {role: role_rows(f, role, MODELS) for role in ROLES}
    info: dict = {"stress": None}
    if stress := load_stress(stress_path, source.har_spec):
        frames["stress"], info["stress"] = scored_rows(stress[0], MODELS), stress[1]
    info["fold_dates"] = {
        k: f"{g['trade_date'].min():%d/%m/%y}–{g['trade_date'].max():%d/%m/%y}"
        for sc in frames.values()
        for k, g in sc.groupby("fold", sort=True)
    }
    info["n_cells"] = {k: int(len(sc)) for k, sc in frames.items()}
    parts = [_tables(sc, k) for k, sc in frames.items()]
    tables = {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in parts[0]}
    tables["hypotheses"] = _h9(tables["mz"])
    artifacts.write_tables(out_dir, "calibration", tables)
    artifacts.write_json(out_dir / "calibration_info.json", info)
    log.info("MZ trên %s: %.0fs", info["n_cells"], time.time() - t0)
    result: dict = {"tables": tables, "info": info}
    if log_mlflow:
        result["run_ids"] = {role: _log_run(cfg, source, role, result) for role in ROLES}
    return result


def _log_run(cfg: MLConfig, source: Source, role: str, result: dict) -> str:
    """Một run mỗi vai; run của phần chấm mang thêm bảng stress và luật H9."""
    frames = [role, "stress"] if role == "test" else [role]
    hypotheses = result["tables"]["hypotheses"]
    tables = {k: t[t["frame"].isin(frames)] for k, t in result["tables"].items() if k != "hypotheses"}
    r = tables["mz"][tables["mz"]["frame"] == role].set_index(["model", "method"])
    params = {
        "kpi_base": KPI_BASE,
        "har_ref": source.har_spec,
        "calibration.models": ",".join(MODELS),
        "calibration.maxlags": str(BLOCK),
        "calibration.sens_lags": ",".join(map(str, SENS_LAGS)),
    }
    metrics: dict[str, float] = {}
    for m in ("lgbm", "har", KPI_BASE):
        metrics |= {
            f"{m}_{method}_{k}": float(r.loc[(m, method), k])
            for method in ("ols", "gls")
            for k in ("b", "a_rel", "wald_p")
        }
        metrics |= {f"{m}_{k}": float(r.loc[(m, "ols"), k]) for k in ("ratio", "r2")}
    tags = {}
    if role == "test":
        h = hypotheses.iloc[0]
        metrics |= {"h9_accepted": float(h["accepted"]), "h9_solid": float(h["solid"])}
        tables["hypotheses"] = hypotheses
        tags = stress_tags(result["info"]["stress"])
    return log_stage(cfg, source, role, "calibration", params=params, metrics=metrics, tables=tables, tags=tags)


def _add_arguments(p: argparse.ArgumentParser) -> None:
    add_inputs(p, "base", "lgbm", "stress")
    add_outputs(p, artifacts.CALIBRATION)


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_calibration(cfg, a.out, a.base, a.lgbm, a.stress, log_mlflow=not a.no_mlflow)
    t = res["tables"]
    main_models = ["lgbm", "har", KPI_BASE]
    cols = ["frame", "model", "method", "n_cells", "a", "a_rel", "b", "b_ci_lo", "b_ci_hi", "wald_p", "r2", "ratio"]
    show("MZ", t["mz"][cols])
    cols = ["frame", "fold", "model", "method", "b", "b_ci_lo", "b_ci_hi", "wald_p", "ratio"]
    show("theo fold", t["folds"].loc[t["folds"]["model"].isin(main_models), cols])
    cols = ["frame", "model", "method", "maxlags", "b", "se_b", "b_ci_lo", "b_ci_hi", "wald_p"]
    show("độ nhạy trễ", t["lags"].loc[t["lags"]["model"].isin(["lgbm", "har"]), cols])
    show("decile", t["deciles"][t["deciles"]["model"].isin(main_models)])
    print("\n== H9 ==\n" + t["hypotheses"].T.to_string())
    print(json.dumps(res["info"], indent=1, ensure_ascii=False))


STAGE = Stage("T065: Mincer–Zarnowitz trên phương sai (OLS + GLS, Driscoll–Kraay), H9", _add_arguments, _execute)
