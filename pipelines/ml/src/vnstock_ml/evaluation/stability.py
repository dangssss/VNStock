"""``train stability`` (T064): skill của LightGBM theo fold, sàn, nhóm thanh khoản, chế độ biến động; cửa sổ stress; H8.

Phần chấm đọc dự báo đã ghi (như T063) và gắn nhóm từ panel tại t. Cửa sổ stress là một đợt biến động cao trong quá khứ:
fit lại mốc và LightGBM với cấu hình đã chốt, không chọn lại gì.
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
from vnstock_ml.cli import Stage, add_inputs, add_outputs
from vnstock_ml.config import SESSIONS_PER_YEAR, MLConfig
from vnstock_ml.evaluation.report import BLOCK, REPS, log_stage
from vnstock_ml.features.v1 import FEATURES_V1
from vnstock_ml.modeling.baselines import KPI_BASE
from vnstock_ml.modeling.lgbm import lgbm_forecast
from vnstock_ml.modeling.metrics import by_fold
from vnstock_ml.modeling.split import Fold, assign_folds, eval_sessions, walk_forward
from vnstock_ml.modeling.stability import (
    EX_NAMES,
    EX_UNKNOWN,
    LIQ_NAMES,
    REGIME_NAMES,
    group_table,
    liquidity_tercile,
    stress_window,
    vol_regime,
)
from vnstock_ml.training.baselines import add_har_bases, add_simple_bases, har_specs
from vnstock_ml.training.panel import Panel, build_panel
from vnstock_ml.training.predictions import MODELS, Source, load_scored
from vnstock_ml.training.scorecard import ROLES, role_rows, scored_rows

log = logging.getLogger(__name__)

REFS = (KPI_BASE, "har")
SPLITS = ("fold", "exchange", "liquidity", "regime")
#: Cột của panel dùng để gắn nhóm.
GROUP_COLUMNS = ["ex_code", "log_adv", "mkt_cc20"]


def _with_groups(sc: pd.DataFrame) -> pd.DataFrame:
    """Gắn nhóm cho từng ô được chấm của một khung (vai hoặc cửa sổ stress)."""
    return sc.assign(
        exchange=sc["ex_code"].map(EX_NAMES).fillna(EX_UNKNOWN),
        liquidity=liquidity_tercile(sc),
        regime=vol_regime(sc),
    )


def _group_tables(sc: pd.DataFrame, cfg: MLConfig) -> pd.DataFrame:
    orders = {
        "fold": sorted(sc["fold"].unique()),
        "exchange": [*EX_NAMES.values(), EX_UNKNOWN],
        "liquidity": list(LIQ_NAMES),
        "regime": list(REGIME_NAMES),
    }
    parts = [
        group_table(sc, "lgbm", ref, by, orders[by], block=BLOCK, reps=REPS, seed=cfg.seed)
        for ref in REFS
        for by in SPLITS
    ]
    return pd.concat(parts, ignore_index=True)


def _worst_folds(sc: pd.DataFrame, frame_name: str) -> dict:
    """Fold có skill QLIKE của LightGBM thấp nhất so với naive thô và mốc KPI (điều kiện gate ADR-0013 mục 5)."""
    out: dict = {}
    for ref in ("naive", KPI_BASE):
        t = by_fold(sc, ["lgbm", ref])
        q = t[t["fold"] != "all"].pivot(index="fold", columns="model", values="qlike")
        s = 1 - q["lgbm"] / q[ref]
        out |= {f"{frame_name}_worst_fold_vs_{ref}": str(s.idxmin())}
        out |= {f"{frame_name}_worst_fold_skill_vs_{ref}": float(s.min())}
    return out


def _stress_folds(cfg: MLConfig, p: Panel) -> tuple[list[Fold], pd.Series, dict]:
    """(Fold của cửa sổ stress, biến động thị trường theo phiên, ràng buộc khi chọn); luật ở log T064 mục 1.4."""
    t, h = cfg.training, cfg.horizon_days
    mkt = p.frame.groupby("sess")["mkt_cc20"].first()
    first_ok = t.train_sessions + h + cfg.universe.min_history
    last_ok = min(fo.test_start for fo in p.folds) - h - 1
    start, end = stress_window(mkt, t.folds * t.fold_days, first_ok, last_ok)
    folds = walk_forward(len(p.calendar), h, t.folds, t.fold_days, t.train_sessions, 0, last_test_session=end)
    if folds[0].test_start != start or folds[0].train_start < cfg.universe.min_history:
        raise ValueError(f"fold stress không khớp cửa sổ đã chọn: {folds[0]}")
    bounds = {"first_ok": int(first_ok), "last_ok": int(last_ok), "start_sess": int(start), "end_sess": int(end)}
    return folds, mkt, bounds


def _stress_scored(cfg: MLConfig, p: Panel, har_name: str) -> tuple[pd.DataFrame, dict]:
    """(Ô đã chấm của cửa sổ stress, mô tả cửa sổ): fit lại mốc và LightGBM với cấu hình đã chốt."""
    folds, mkt, bounds = _stress_folds(cfg, p)
    f, ev = p.frame, eval_sessions(folds)  # stage này sở hữu panel nên thêm cột tại chỗ (tránh chép 4 triệu dòng)
    add_simple_bases(f, ev, cfg)
    add_har_bases(f, next(s for s in har_specs(cfg) if s.name == har_name), ev, cfg)
    fit = lgbm_forecast(f, folds, FEATURES_V1, cfg.lgbm, cfg.seed, cfg.horizon_days, cfg.label_floor)
    f["lgbm"] = fit.pred
    fold = assign_folds(f["sess"], folds).str.replace("test", "stress", regex=False)
    part = f[fold.notna()].assign(fold=fold[fold.notna()])
    keep = ["symbol", "sess", "trade_date", "fold", "in_universe", "y", *GROUP_COLUMNS, *MODELS]

    def day(sess: int) -> str:
        return str(pd.Timestamp(p.calendar.iloc[sess]).date())

    start, end = bounds["start_sess"], bounds["end_sess"]
    window, p67, per_year = mkt.loc[start:end], mkt.quantile(2 / 3), np.sqrt(SESSIONS_PER_YEAR)
    info = {
        "rule": "khối 126 phiên có mkt_cc20 trung bình lớn nhất; phiên đầu ≥ first_ok, phiên cuối ≤ last_ok",
        **bounds,
        "start_date": day(start),
        "end_date": day(end),
        "train_start_date": day(folds[0].train_start),
        "mkt_cc20_ann_mean": float(window.mean() * per_year),
        "mkt_cc20_ann_hist_p67": float(p67 * per_year),
        "share_sessions_above_hist_p67": float((window > p67).mean()),
        "har_spec": har_name,
        "lgbm_folds": [{**r, "fold": r["fold"].replace("test", "stress")} for r in fit.fold_table().to_dict("records")],
    }
    return scored_rows(part[keep], MODELS), info


def _split_summary(tab: pd.DataFrame, frame_name: str) -> list[dict]:
    """Mỗi (mốc, cách chia) một dòng: skill tệ nhất, số nhóm dương, số nhóm có cận dưới > 0."""
    rows = []
    for (ref, by), part in tab[tab["group"] != "all"].groupby(["ref", "by"], sort=False):
        w = part.loc[part["skill"].idxmin()]
        rows.append(
            {
                "frame": frame_name,
                "ref": ref,
                "by": by,
                "n_groups": len(part),
                "n_positive": int((part["skill"] > 0).sum()),
                "n_ci_lo_positive": int((part["ci_lo"] > 0).sum()),
                "worst_group": w["group"],
                "worst_skill": float(w["skill"]),
                "worst_ci_lo": float(w["ci_lo"]),
                "worst_ci_hi": float(w["ci_hi"]),
            }
        )
    return rows


def _h8(test: pd.DataFrame, stress: pd.DataFrame, gate: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Luật H8 (log T064 mục 1.6) + bảng chi tiết của :func:`_split_summary`."""
    detail = pd.DataFrame([*_split_summary(test, "test"), *_split_summary(stress, "stress")])
    d = detail[detail["frame"] == "test"]
    kpi = d[(d["ref"] == KPI_BASE) & d["by"].isin(["fold", "exchange"])]
    har = d[d["ref"] == "har"]
    worst = har.loc[har["worst_skill"].idxmin()]
    st = stress[(stress["ref"] == "har") & (stress["group"] == "all")].iloc[0]
    accepted = bool((kpi["n_positive"] == kpi["n_groups"]).all())
    solid = accepted and bool((har["n_positive"] == har["n_groups"]).all()) and float(st["skill"]) > 0
    row = {
        "hypothesis": "H8",
        "criterion": f"skill lgbm so với {KPI_BASE} > 0 ở cả 6 fold chấm và cả 3 sàn",
        "worst_skill_vs_kpi_fold_exchange": float(kpi["worst_skill"].min()),
        "worst_skill_vs_har_all_splits": float(worst["worst_skill"]),
        "worst_group_vs_har": f"{worst['by']}={worst['worst_group']}",
        "stress_skill_vs_har": float(st["skill"]),
        "stress_skill_vs_har_ci_lo": float(st["ci_lo"]),
        "stress_skill_vs_har_ci_hi": float(st["ci_hi"]),
        **gate,
        "accepted": accepted,
        "solid": solid,
    }
    return pd.DataFrame([row]), detail


def run_stability(cfg: MLConfig, out_dir: Path, base_dir: Path, lgbm_dir: Path, *, log_mlflow: bool = True) -> dict:
    """Bảng skill theo nhóm của validation, phần chấm và cửa sổ stress; luật H8."""
    t0 = time.time()
    p = build_panel(cfg, candidates=True)
    f, source = load_scored(base_dir, lgbm_dir, p.data_version)
    groups = p.frame[["symbol", "sess", *GROUP_COLUMNS]]
    f = f.merge(groups, on=["symbol", "sess"], how="left", validate="one_to_one")
    frames = {role: _with_groups(role_rows(f, role, MODELS)) for role in ROLES}
    del f, groups
    log.info("panel + dự báo đã chấm: %.0fs", time.time() - t0)
    stress, window = _stress_scored(cfg, p, source.har_spec)
    frames["stress"] = _with_groups(stress)
    log.info("stress %s → %s: %.0fs", window["start_date"], window["end_date"], time.time() - t0)
    tables = {k: _group_tables(sc, cfg) for k, sc in frames.items()}
    # fold tệ nhất của cửa sổ stress chỉ báo cáo; thêm sau khi thấy fold stress1 (log T064 mục 4)
    gate = {**_worst_folds(frames["test"], "gate"), **_worst_folds(frames["stress"], "stress")}
    hypotheses, detail = _h8(tables["test"], tables["stress"], gate)
    artifacts.write_tables(out_dir, "stability", {f"{k}_groups": t for k, t in tables.items()})
    artifacts.write_tables(out_dir, "stability", {"hypotheses": hypotheses, "detail": detail})
    keep = ["symbol", "sess", "trade_date", "fold", "y", *MODELS]
    frames["stress"][keep].to_parquet(out_dir / "predictions_stress.parquet", index=False)
    artifacts.write_json(out_dir / "stress_window.json", window)
    result = {"tables": tables, "stress": window, "hypotheses": hypotheses, "detail": detail}
    if log_mlflow:
        result["run_ids"] = {role: _log_run(cfg, source, role, result) for role in ROLES}
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_run(cfg: MLConfig, source: Source, role: str, result: dict) -> str:
    """Một run mỗi vai; run của phần chấm mang thêm bảng stress và luật H8."""
    tab = result["tables"][role]
    params = {
        "kpi_base": KPI_BASE,
        "har_ref": source.har_spec,
        "stability.splits": ",".join(SPLITS),
        "stability.block": str(BLOCK),
        "stability.reps": str(REPS),
    }
    by_split = tab[tab["group"] != "all"].groupby(["ref", "by"])
    metrics = {f"worst_skill_vs_{ref}_{by}": float(part["skill"].min()) for (ref, by), part in by_split}
    tables, tags = {"groups": tab}, {}
    if role == "test":
        h = result["hypotheses"].iloc[0]
        metrics |= {"h8_accepted": float(h["accepted"]), "h8_solid": float(h["solid"])}
        metrics |= {"stress_skill_vs_har": float(h["stress_skill_vs_har"])}
        tables |= {"stress_groups": result["tables"]["stress"], "detail": result["detail"]}
        tables |= {"hypotheses": result["hypotheses"]}
        tags = {"stress_window": f"{result['stress']['start_date']}..{result['stress']['end_date']}"}
    return log_stage(cfg, source, role, "stability", params=params, metrics=metrics, tables=tables, tags=tags)


def _add_arguments(p: argparse.ArgumentParser) -> None:
    add_inputs(p, "base", "lgbm")
    add_outputs(p, artifacts.STABILITY)


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_stability(cfg, a.out, a.base, a.lgbm, log_mlflow=not a.no_mlflow)
    cols = ["ref", "by", "group", "n_cells", "skill", "ci_lo", "ci_hi", "skill_mae"]
    for name, tab in res["tables"].items():
        print(f"\n== {name} ==")
        print(tab[cols].round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in res["stress"].items() if k != "lgbm_folds"}, indent=1, ensure_ascii=False))
    print(res["detail"].round(4).to_string(index=False))
    print(res["hypotheses"].T.to_string())


STAGE = Stage(
    "T064: skill theo fold, sàn, thanh khoản, chế độ biến động + cửa sổ stress (H8)", _add_arguments, _execute
)
