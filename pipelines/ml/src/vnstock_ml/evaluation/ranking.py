"""``train ranking`` (T066): Spearman và precision@top 10 % theo phiên, so sánh cặp, xếp hạng trong từng sàn; luật H10.

Không fit mô hình nào: đọc dự báo đã chấm như T063 và dự báo cửa sổ stress của ``train stability``; sàn tại t lấy từ
panel (``ex_code``).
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
from vnstock_ml.evaluation.report import BLOCK, REPS, log_stage, stress_tags
from vnstock_ml.modeling.ranking import METRICS, daily_ranks, mean_ci, paired
from vnstock_ml.modeling.stability import EX_NAMES
from vnstock_ml.training.panel import build_panel
from vnstock_ml.training.predictions import Source, load_scored, load_stress
from vnstock_ml.training.scorecard import ROLES, role_rows, scored_rows

log = logging.getLogger(__name__)

#: Bản hiệu chỉnh trùng thứ hạng với bản thô (log T066 mục 1.2) nên chỉ kiểm, không báo cáo.
RANKED = ["naive", "ewma", "har", "har_lvl", "lgbm"]
SAME_RANK = {"naive_cal": "naive", "ewma_cal": "ewma"}
PAIRS = [("lgbm", "har"), ("lgbm", "ewma"), ("lgbm", "naive"), ("lgbm", "har_lvl"), ("har", "naive"), ("ewma", "naive")]
EXCHANGE_PAIRS = [("lgbm", "har"), ("lgbm", "naive")]
TOP = 0.10
MIN_GROUP = 10
#: Ngưỡng của H10.
MIN_SPEARMAN = 0.30
MIN_PRECISION = 0.20


def _by_exchange(sc: pd.DataFrame, horizon: int, boot: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Spearman trung bình, so sánh cặp) khi xếp hạng riêng trong từng sàn."""
    daily = daily_ranks(sc.dropna(subset=["exchange"]), RANKED, by="exchange", top=TOP, min_n=MIN_GROUP)
    means, pairs = [], []
    for name, part in daily.groupby("exchange", sort=False):
        w = part.pivot(index="sess", columns="model", values="spearman")
        if w.isna().any().any():
            raise ValueError(f"sàn {name}: Spearman NaN ở một số phiên")
        cells = float(part[part["model"] == "lgbm"]["n"].mean())
        means += [{"exchange": name, "model": m, "mean_cells": cells, **mean_ci(w[m], **boot)} for m in RANKED]
        pairs += [
            {"exchange": name, "a": a, "b": b, **paired(w[a], w[b], horizon=horizon, **boot)} for a, b in EXCHANGE_PAIRS
        ]
    return pd.DataFrame(means), pd.DataFrame(pairs)


def _tables(sc: pd.DataFrame, frame_name: str, cfg: MLConfig) -> dict[str, pd.DataFrame]:
    """Bảng của một khung: theo mô hình (trung bình + khoảng tin cậy), theo cặp, theo fold, theo sàn."""
    h, boot = cfg.horizon_days, {"block": BLOCK, "reps": REPS, "seed": cfg.seed}
    daily = daily_ranks(sc, [*RANKED, *SAME_RANK], top=TOP, min_n=MIN_GROUP)
    wide = {k: daily.pivot(index="sess", columns="model", values=k) for k in METRICS}
    for dup, raw in SAME_RANK.items():
        if not np.allclose(wide["spearman"][dup], wide["spearman"][raw], rtol=0, atol=1e-12):
            raise ValueError(f"{dup} không cùng thứ hạng với {raw}")
    random = float(daily[daily["model"] == "lgbm"]["random"].mean())
    fold = sc.groupby("sess")["fold"].first()
    ranked = daily[daily["model"].isin(RANKED)].assign(fold=lambda t: t["sess"].map(fold))
    exchange, exchange_pairs = _by_exchange(sc, h, boot)
    tables = {
        "models": pd.DataFrame(
            [
                {"model": m, "metric": k, **mean_ci(wide[k][m], **boot), "random": random}
                for m in RANKED
                for k in METRICS
            ]
        ),
        "pairs": pd.DataFrame(
            [
                {"a": a, "b": b, "metric": k, **paired(wide[k][a], wide[k][b], horizon=h, **boot)}
                for a, b in PAIRS
                for k in METRICS
            ]
        ),
        "folds": ranked.groupby(["fold", "model"], sort=True)[list(METRICS)].mean().reset_index(),
        "exchange": exchange,
        "exchange_pairs": exchange_pairs,
        "daily": daily,
    }
    return {name: t.assign(frame=frame_name) for name, t in tables.items()}


def _h10(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Luật H10 (log T066 mục 1.6), đọc trên phần chấm, LightGBM."""
    m, f, p = (tables[k][tables[k]["frame"] == "test"] for k in ("models", "folds", "pairs"))
    m = m[m["model"] == "lgbm"].set_index("metric")
    f = f[f["model"] == "lgbm"]
    p = p[(p["a"] == "lgbm") & (p["b"] == "har")].set_index("metric")
    sp, pr = m.loc["spearman"], m.loc["precision"]
    accepted = bool(sp["mean"] > MIN_SPEARMAN and pr["mean"] > MIN_PRECISION)
    ci_above = bool(sp["ci_lo"] > MIN_SPEARMAN and pr["ci_lo"] > MIN_PRECISION)
    folds_above = bool((f["spearman"] > MIN_SPEARMAN).all() and (f["precision"] > MIN_PRECISION).all())
    beats_har = bool(p.loc["spearman", "p_greater"] < 0.05)
    row = {
        "hypothesis": "H10",
        "criterion": f"Spearman/ngày > {MIN_SPEARMAN} và precision@top10 % > {MIN_PRECISION}",
        "spearman": float(sp["mean"]),
        "spearman_ci_lo": float(sp["ci_lo"]),
        "spearman_ci_hi": float(sp["ci_hi"]),
        "precision": float(pr["mean"]),
        "precision_ci_lo": float(pr["ci_lo"]),
        "precision_ci_hi": float(pr["ci_hi"]),
        "random": float(pr["random"]),
        "worst_fold_spearman": float(f["spearman"].min()),
        "worst_fold_precision": float(f["precision"].min()),
        "spearman_diff_vs_har": float(p.loc["spearman", "diff"]),
        "spearman_p_vs_har": float(p.loc["spearman", "p_greater"]),
        "precision_diff_vs_har": float(p.loc["precision", "diff"]),
        "precision_p_vs_har": float(p.loc["precision", "p_greater"]),
        "ci_above": ci_above,
        "all_folds_above": folds_above,
        "beats_har": beats_har,
        "accepted": accepted,
        "solid": accepted and ci_above and folds_above and beats_har,
    }
    return pd.DataFrame([row])


def run_ranking(
    cfg: MLConfig, out_dir: Path, base_dir: Path, lgbm_dir: Path, stress_path: Path | None, *, log_mlflow: bool = True
) -> dict:
    """Bảng xếp hạng của validation, phần chấm và cửa sổ stress (nếu có); luật H10."""
    t0 = time.time()
    p = build_panel(cfg)
    f, source = load_scored(base_dir, lgbm_dir, p.data_version)
    exchange = p.frame[["symbol", "sess"]].assign(exchange=p.frame["ex_code"].map(EX_NAMES))
    del p  # panel 4 triệu dòng: chỉ cần sàn tại t. Ô không rõ sàn để NaN: không vào bảng theo sàn

    def with_exchange(cells: pd.DataFrame) -> pd.DataFrame:
        return cells.merge(exchange, on=["symbol", "sess"], how="left", validate="one_to_one")

    models = [*RANKED, *SAME_RANK]
    f = with_exchange(f)
    frames = {role: role_rows(f, role, models) for role in ROLES}
    info: dict = {"stress": None}
    if stress := load_stress(stress_path, source.har_spec):
        frames["stress"], info["stress"] = scored_rows(with_exchange(stress[0]), models), stress[1]
    info["unknown_exchange_cells"] = {k: int(sc["exchange"].isna().sum()) for k, sc in frames.items()}
    info["n_cells"] = {k: int(len(sc)) for k, sc in frames.items()}
    log.info("panel + dự báo đã chấm: %.0fs", time.time() - t0)
    parts = [_tables(sc, k, cfg) for k, sc in frames.items()]
    tables = {name: pd.concat([q[name] for q in parts], ignore_index=True) for name in parts[0]}
    daily = tables.pop("daily")
    tables["hypotheses"] = _h10(tables)
    artifacts.write_tables(out_dir, "ranking", tables)
    daily.to_parquet(out_dir / "ranking_daily.parquet", index=False)
    artifacts.write_json(out_dir / "ranking_info.json", info)
    result: dict = {"tables": tables, "info": info}
    if log_mlflow:
        result["run_ids"] = {role: _log_run(cfg, source, role, result) for role in ROLES}
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_run(cfg: MLConfig, source: Source, role: str, result: dict) -> str:
    """Một run mỗi vai; run của phần chấm mang thêm bảng stress và luật H10."""
    frames = [role, "stress"] if role == "test" else [role]
    hypotheses = result["tables"]["hypotheses"]
    tables = {k: t[t["frame"].isin(frames)] for k, t in result["tables"].items() if k != "hypotheses"}
    m = tables["models"][tables["models"]["frame"] == role].set_index(["model", "metric"])
    p = tables["pairs"][tables["pairs"]["frame"] == role].set_index(["a", "b", "metric"])
    params = {
        "har_ref": source.har_spec,
        "ranking.models": ",".join(RANKED),
        "ranking.top": str(TOP),
        "ranking.block": str(BLOCK),
        "ranking.reps": str(REPS),
        "ranking.min_group": str(MIN_GROUP),
    }
    metrics: dict[str, float] = {}
    for k in ("spearman", "precision"):
        metrics |= {f"{name}_{k}": float(m.loc[(name, k), "mean"]) for name in RANKED}
        metrics |= {f"lgbm_{k}_ci_lo": float(m.loc[("lgbm", k), "ci_lo"])}
        metrics |= {f"lgbm_vs_{b}_{k}_p": float(p.loc[("lgbm", b, k), "p_greater"]) for b in ("har", "naive")}
    tags = {}
    if role == "test":
        h = hypotheses.iloc[0]
        metrics |= {"h10_accepted": float(h["accepted"]), "h10_solid": float(h["solid"])}
        tables["hypotheses"] = hypotheses
        tags = stress_tags(result["info"]["stress"])
    return log_stage(cfg, source, role, "ranking", params=params, metrics=metrics, tables=tables, tags=tags)


def _add_arguments(p: argparse.ArgumentParser) -> None:
    add_inputs(p, "base", "lgbm", "stress")
    add_outputs(p, artifacts.RANKING)


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_ranking(cfg, a.out, a.base, a.lgbm, a.stress, log_mlflow=not a.no_mlflow)
    t = res["tables"]
    for name in ("models", "pairs", "exchange", "exchange_pairs"):
        show(name, t[name])
    show("theo fold", t["folds"])
    print("\n== H10 ==\n" + t["hypotheses"].T.to_string())
    print(json.dumps(res["info"], indent=1, ensure_ascii=False))


STAGE = Stage("T066: Spearman và precision@top 10 % theo phiên, so sánh cặp, theo sàn (H10)", _add_arguments, _execute)
