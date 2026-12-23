"""``train inference`` (T063): DM gộp và từng mã, bootstrap khối cho skill, MCS 90 %, luật H6 và H7."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage, add_inputs, add_outputs
from vnstock_ml.config import MLConfig
from vnstock_ml.evaluation.report import REPS, log_stage
from vnstock_ml.modeling import inference as inf
from vnstock_ml.modeling.baselines import BASES, KPI_BASE
from vnstock_ml.modeling.metrics import compare
from vnstock_ml.training.predictions import MODELS, Source, load_scored
from vnstock_ml.training.scorecard import ROLES, role_rows

log = logging.getLogger(__name__)

#: GARCH/GJR chỉ có ở top 50 mã nên không đưa vào: mọi phép kiểm chạy trên cùng tập ô.
DM_PAIRS = [("lgbm", m) for m in ("har", "har_lvl", KPI_BASE, "naive", "ewma_cal", "ewma")]
DM_PAIRS += [("har", m) for m in ("naive", KPI_BASE, "ewma", "ewma_cal")]
CI_PAIRS = [("lgbm", "har"), ("lgbm", KPI_BASE), ("har", KPI_BASE), ("har", "ewma_cal")]
STOCK_PAIRS = [("lgbm", "har"), ("lgbm", KPI_BASE), ("har", "ewma"), ("har", "ewma_cal"), ("har", KPI_BASE)]
SENS_BLOCKS = (5, 10, 21)
MIN_OBS = 63  # nửa số phiên của một vai (126)
MCS_SIZE = 0.10
TABLES = ("dm", "ci", "ci_sensitivity", "stocks", "stocks_summary", "mcs", "hypotheses")


def _tests(sc: pd.DataFrame, cfg: MLConfig) -> dict:
    """Mọi phép kiểm trên một vai (log T063 mục 1)."""
    h, seed = cfg.horizon_days, cfg.seed
    sums = inf.daily_sums(sc, list(MODELS))
    block = inf.block_length((sums["lgbm"] - sums["har"]) / sums["n"], minimum=h)

    def ci(k: int) -> list[dict]:
        return [inf.skill_ci(sums, a, b, k, REPS, seed) for a, b in CI_PAIRS]

    def mcs(models: tuple[str, ...], name: str) -> pd.DataFrame:
        return inf.model_confidence_set(sums, list(models), MCS_SIZE, block, REPS, seed).assign(set=name)

    stocks = [inf.per_stock_dm(sc, a, b, h, MIN_OBS) for a, b in STOCK_PAIRS]
    return {
        "block": block,
        "n_cells": int(len(sc)),
        "n_sessions": int(sc["sess"].nunique()),
        "dm": pd.DataFrame([{"model": a, "ref": b, **compare(sc, a, b, h)} for a, b in DM_PAIRS]),
        "ci": pd.DataFrame(ci(block)),
        "ci_sensitivity": pd.DataFrame([r for k in SENS_BLOCKS for r in ci(k)]),
        "stocks": pd.concat([t for t, _ in stocks], ignore_index=True),
        "stocks_summary": pd.DataFrame([s for _, s in stocks]),
        "mcs": pd.concat([mcs(MODELS, "all"), mcs(BASES, "baselines")], ignore_index=True),
    }


def _hypotheses(r: dict, min_skill: float) -> pd.DataFrame:
    """H6, H7 theo luật ghi trước (log T063 mục 1); kết luận đọc trên phần chấm. ``min_skill``: KPI của dự án."""
    dm = r["dm"].set_index(["model", "ref"])
    ci = r["ci"].set_index(["model", "ref"]).loc[("lgbm", "har")]
    mcs = r["mcs"][r["mcs"]["set"] == "all"].set_index("model")
    stocks = r["stocks_summary"].set_index(["model", "ref"]).loc[("lgbm", "har")]
    kpi = float(dm.loc[("lgbm", KPI_BASE), "skill"])
    p_har = float(dm.loc[("lgbm", "har"), "p_less"])
    h7 = {
        "hypothesis": "H7",
        "criterion": f"skill lgbm so với {KPI_BASE} ≥ {100 * min_skill:g} % và DM một phía so với har p < 0,05",
        "skill_vs_kpi_base": kpi,
        "dm_p_vs_har": p_har,
        "skill_vs_har": float(ci["skill"]),
        "skill_vs_har_ci_lo": float(ci["ci_lo"]),
        "skill_vs_har_ci_hi": float(ci["ci_hi"]),
        "mcs90": ",".join(mcs.index[mcs["in_mcs"]]),
        "share_stocks_win_sig": float(stocks["share_win_sig"]),
        "share_stocks_loss_sig": float(stocks["share_loss_sig"]),
        "accepted": kpi >= min_skill and p_har < 0.05,
        "solid": bool(ci["ci_lo"] > 0 and mcs["in_mcs"].sum() == 1 and mcs.loc["lgbm", "in_mcs"]),
    }
    p_h6 = {b: float(dm.loc[("har", b), "p_less"]) for b in ("naive", KPI_BASE, "ewma", "ewma_cal")}
    h6 = {
        "hypothesis": "H6",
        "criterion": "DM một phía har so với naive, naive_cal, ewma, ewma_cal đều p < 0,05",
        **{f"dm_p_har_vs_{b}": p for b, p in p_h6.items()},
        "accepted": all(p < 0.05 for p in p_h6.values()),
    }
    return pd.DataFrame([h7, h6])


def run_inference(cfg: MLConfig, out_dir: Path, base_dir: Path, lgbm_dir: Path, *, log_mlflow: bool = True) -> dict:
    """Kiểm định trên từng vai. Không fit mô hình nào: đọc dự báo của ``baselines`` và ``lgbm``, chấm cùng tập ô."""
    t0 = time.time()
    f, source = load_scored(base_dir, lgbm_dir)
    result: dict = {}
    for role in ROLES:
        r = _tests(role_rows(f, role, MODELS), cfg)
        r["hypotheses"] = _hypotheses(r, cfg.governance.min_skill_kpi)
        artifacts.write_tables(out_dir, f"inference_{role}", {k: r[k] for k in TABLES})
        result[role] = r
        log.info("%s: %d ô, khối %d: %.0fs", role, r["n_cells"], r["block"], time.time() - t0)
    if log_mlflow:
        result["run_ids"] = {role: _log_run(cfg, source, role, result[role]) for role in ROLES}
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_run(cfg: MLConfig, source: Source, role: str, r: dict) -> str:
    """Một run mỗi vai: số đo chính của H6/H7 + mọi bảng làm artifact."""
    params = {
        "kpi_base": KPI_BASE,
        "har_ref": source.har_spec,
        "inference.models": ",".join(MODELS),
        "inference.reps": str(REPS),
        "inference.block": str(r["block"]),
        "inference.mcs_size": str(MCS_SIZE),
        "inference.min_obs_stock": str(MIN_OBS),
        "inference.alpha": str(inf.ALPHA),
    }
    hyp = r["hypotheses"].set_index("hypothesis")
    h7 = hyp.loc["H7"]
    metrics = {k: h7[k] for k in ("skill_vs_kpi_base", "dm_p_vs_har", "skill_vs_har", "skill_vs_har_ci_lo")}
    metrics |= {k: h7[k] for k in ("skill_vs_har_ci_hi", "share_stocks_win_sig", "share_stocks_loss_sig")}
    metrics |= {"h7_accepted": float(h7["accepted"]), "h7_solid": float(h7["solid"])}
    metrics |= {"h6_accepted": float(hyp.loc["H6", "accepted"])}
    metrics |= {k: float(r[k]) for k in ("block", "n_cells", "n_sessions")}
    tables = {k: r[k] for k in TABLES}
    return log_stage(
        cfg, source, role, "inference", params=params, metrics=metrics, tables=tables, tags={"mcs90": h7["mcs90"]}
    )


def _add_arguments(p: argparse.ArgumentParser) -> None:
    add_inputs(p, "base", "lgbm")
    add_outputs(p, artifacts.INFERENCE)


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_inference(cfg, a.out, a.base, a.lgbm, log_mlflow=not a.no_mlflow)
    for role in ROLES:
        r = res[role]
        print(f"\n== {role}: {r['n_cells']} ô, {r['n_sessions']} phiên, khối {r['block']} ==")
        for name in ("dm", "ci", "stocks_summary", "mcs"):
            print(r[name].round(4).to_string(index=False))
        print(r["hypotheses"].T.to_string())


STAGE = Stage("T063: DM gộp + từng mã, bootstrap skill, MCS 90 % trên dự báo đã chấm", _add_arguments, _execute)
