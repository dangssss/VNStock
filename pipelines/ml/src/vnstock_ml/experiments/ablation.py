"""``train lgbm-ablation`` (T062): LightGBM trên 21 bộ feature, chấm cùng ô với các mốc (log T062 mục 1).

- ``--role val``: 6 fold validation, áp luật đổi bộ feature (:data:`~vnstock_ml.modeling.ablation.RULE`), ghi
  ``decision.json``.
- ``--role test``: chỉ chạy khi đã có ``decision.json`` khớp dữ liệu, cấu hình và định nghĩa bộ; chấm cả 21 bộ (+ bộ gộp
  nếu có) một lần để báo cáo.

Không sửa cấu hình hay bộ feature của mô hình chính.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage, add_inputs, add_outputs, show
from vnstock_ml.config import MLConfig
from vnstock_ml.features import feature_set_version
from vnstock_ml.modeling.ablation import (
    ALPHA,
    REF,
    RULE,
    FeatureSet,
    ablation_sets,
    choose,
    combine,
    decide,
    run_sets,
)
from vnstock_ml.modeling.baselines import KPI_BASE
from vnstock_ml.modeling.lgbm import VariantRun, params_text
from vnstock_ml.modeling.metrics import by_fold, compare
from vnstock_ml.training.lgbm import lgbm_run_params
from vnstock_ml.training.panel import CELL_COLUMNS, Panel, build_panel
from vnstock_ml.training.predictions import attach_bases, load_baseline_predictions
from vnstock_ml.training.scorecard import ROLES, scored_rows, summarize, trial_folds

log = logging.getLogger(__name__)

#: Mốc chấm kèm mọi bộ.
REFS = ["naive", KPI_BASE, "har"]
#: Giả thuyết đọc thẳng từ bảng: (tên, bộ, so với, tiêu chí).
HYPOTHESES = (
    ("H11", "v1+bb_width", REF, "|skill| < 0,5 % → bandwidth thừa"),
    ("H12", REF, "v1-chieu_gia", "QLIKE thấp hơn và p một phía < 0,05 → nhóm chiều giá giúp dự báo"),
    ("H13", "v1+su_kien", REF, "QLIKE thấp hơn và p một phía < 0,05 → sự kiện có lịch giúp dự báo"),
)


def _score(p: Panel, base: pd.DataFrame, preds: pd.DataFrame, role: str) -> pd.DataFrame:
    """Ô chấm của vai ``role``: dự báo các bộ feature ghép với mốc."""
    f = attach_bases(p.frame.loc[preds.index, CELL_COLUMNS].join(preds), base, REFS)
    sc = scored_rows(f, [*REFS, *preds.columns])
    if not sc["fold"].str.startswith(role).all():
        raise AssertionError(f"ablation vai {role} chấm phải ô ngoài fold {role}")
    return sc


def _trials(sc: pd.DataFrame, sets: list[FeatureSet], run: VariantRun, horizon: int) -> pd.DataFrame:
    """Mỗi bộ một dòng: thước đo so với mốc và với v1, số cây, thời gian; cột ``param.``/``tag.`` cho run con MLflow."""
    names = [s.name for s in sets]
    keep = ["qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "worst_fold_skill_vs_base", "skill_qlike_vs_har"]
    keep += ["dm_p_vs_har", "worst_fold_skill_vs_har", f"skill_qlike_vs_{REF}", f"dm_stat_vs_{REF}"]
    keep += [f"dm_p_vs_{REF}", f"worst_fold_skill_vs_{REF}"]
    table = summarize(sc, [*REFS, *names], horizon=horizon, refs=("har", REF)).set_index("model")
    out = table.loc[names, keep].rename_axis("feature_set").reset_index()
    out.insert(1, "rank", out["qlike"].rank(method="first").astype(int))
    out.insert(2, "n_features", [len(s.features) for s in sets])
    out["param.features"] = [",".join(s.features) for s in sets]
    out["tag.kind"] = [s.kind for s in sets]
    out["tag.feature_set_version"] = [s.version for s in sets]
    trees = run.folds.groupby("feature_set")["best_iter"].agg(trees_min="min", trees_median="median", trees_max="max")
    return out.join(trees, on="feature_set").assign(seconds=out["feature_set"].map(run.seconds))


def _steps(sc: pd.DataFrame, trials: pd.DataFrame, path: list[str], horizon: int) -> pd.DataFrame:
    """Chuỗi thêm dần nhóm feature, mỗi bước so với bước trước."""
    t = trials.set_index("feature_set")
    rows = []
    for i, name in enumerate(path):
        row = {"step": i, "feature_set": name, "n_features": int(t.loc[name, "n_features"])}
        row |= {"qlike": float(t.loc[name, "qlike"]), "skill_vs_har": float(t.loc[name, "skill_qlike_vs_har"])}
        if i:
            c = compare(sc, name, path[i - 1], horizon)
            row |= {"vs": path[i - 1], "skill_vs_prev": c["skill"]} | {k: c[k] for k in ("dm_stat", "p_less", "p_two")}
        rows.append(row)
    return pd.DataFrame(rows)


def _hypotheses(sc: pd.DataFrame, horizon: int) -> pd.DataFrame:
    rows = []
    for h, a, b, criterion in HYPOTHESES:
        c = compare(sc, a, b, horizon)
        better = c["qlike"] < c["qlike_ref"] and c["p_less"] < 0.05
        supported = abs(c["skill"]) < 0.005 if h == "H11" else better
        rows.append({"hypothesis": h, "model": a, "vs": b, **c, "criterion": criterion, "supported": bool(supported)})
    return pd.DataFrame(rows)


def _read_decision(path: Path, want: dict) -> dict:
    """``decision.json`` của vai ``val``; dừng nếu chưa có hoặc khác lần chạy này ở một khoá của ``want``."""
    if not path.exists():
        raise FileNotFoundError(f"chưa có {path}: chạy `lgbm-ablation --role val` trước (luật chốt trên val)")
    decision = artifacts.read_json(path)
    diff = [k for k, v in want.items() if decision.get(k) != v]
    if diff:
        raise ValueError(f"decision.json lệch lần chạy này ở {diff}: chạy lại `lgbm-ablation --role val`")
    return decision


def run_lgbm_ablation(
    cfg: MLConfig, out_dir: Path, base_dir: Path, *, role: str = "val", log_mlflow: bool = True
) -> dict:
    """Chạy và chấm mọi bộ trên fold của ``role``; vai ``val`` áp luật chọn, vai ``test`` chỉ báo cáo."""
    if role not in ROLES:
        raise ValueError(f"role phải là val hoặc test, nhận {role!r}")
    t0 = time.time()
    p = build_panel(cfg, candidates=True)
    base, meta = load_baseline_predictions(base_dir, p.data_version)
    h = cfg.horizon_days
    sets, path = ablation_sets()
    context = {
        "data_version": p.data_version,
        "har_spec": meta["har_spec"],
        "lgbm": params_text(cfg.lgbm, cfg.seed),
        "sets": {s.name: list(s.features) for s in sets},
    }
    decision_path = out_dir / "decision.json"
    if role == "test":
        decision = _read_decision(decision_path, context)
        if decision["combined"]:
            sets.append(FeatureSet("combined", tuple(decision["combined"]["features"]), "combined"))
    folds = [fo for fo in p.folds if fo.role == role]

    def fit(chosen: list[FeatureSet]) -> VariantRun:
        return run_sets(p.frame, folds, chosen, cfg.lgbm, cfg.seed, h, cfg.label_floor)

    run = fit(sets)
    log.info("%d bộ × %d fold %s: %.0fs", len(sets), len(folds), role, time.time() - t0)
    sc = _score(p, base, run.preds, role)
    out_dir.mkdir(parents=True, exist_ok=True)
    rule = None
    if role == "val":
        changes = [s.name for s in sets if s.kind == "change"]
        rule = decide(sc, changes, h)
        accepted = rule.loc[rule["accepted"], "feature_set"].tolist()
        combined = None
        if len(accepted) >= 2:
            sets.append(combine(sets, accepted))
            run = run.join(fit(sets[-1:]))
            sc = _score(p, base, run.preds, role)
            c = compare(sc, "combined", REF, h)
            better = bool(c["qlike"] < c["qlike_ref"] and c["p_less"] < ALPHA)
            combined = {"features": list(sets[-1].features), **c, "accepted": better}
        chosen = next(s for s in sets if s.name == choose(rule, combined))
        decision = {
            "rule": RULE,
            "alpha": ALPHA,
            "family": len(changes),
            "accepted": accepted,
            "combined": combined,
            "chosen": chosen.name,
            "change_feature_set": chosen.name != REF,
            "chosen_features": list(chosen.features),
            "chosen_feature_set_version": chosen.version,
            "table": rule.to_dict(orient="records"),
            "feature_set_version_ref": feature_set_version(),
            **context,
            "seed": cfg.seed,
            "path": path,
            "folds": sorted(sc["fold"].unique()),
            "n_cells": int(len(sc)),
        }
        rule.to_csv(out_dir / "ablation_val_rule.csv", index=False)
        artifacts.write_json(decision_path, decision)
        log.info("quyết định: %s (nhận %s)", chosen.name, accepted)
    names = [s.name for s in sets]
    trials = _trials(sc, sets, run, h)
    if rule is not None:
        trials = trials.merge(rule[["feature_set", "p_holm", "accepted"]], on="feature_set", how="left")
        trials["accepted"] = trials["accepted"].astype("float64")
    tables = {"steps": _steps(sc, trials, path, h), "hypotheses": _hypotheses(sc, h)}
    by_fold_table = by_fold(sc, ["har", *names])
    trials.sort_values("rank").to_csv(out_dir / f"ablation_{role}.csv", index=False)
    artifacts.write_tables(out_dir, f"ablation_{role}", {**tables, "by_fold": by_fold_table, "folds": run.folds})
    sc[["symbol", "sess", "trade_date", "fold", "y", *names]].to_parquet(out_dir / f"predictions_{role}.parquet")
    result = {"role": role, "trials": trials, **tables, "by_fold": by_fold_table, "decision": decision}
    if log_mlflow:
        result["run_id"] = _log_run(cfg, p, result, int(len(sc)), time.time() - t0)
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_run(cfg: MLConfig, p: Panel, result: dict, n_cells: int, seconds: float) -> str:
    """Run cha (cấu hình chung + luật + quyết định) + một run con mỗi bộ feature, cho một vai."""
    import mlflow

    from vnstock_ml.tracking.mlflow_io import log_tuning

    mlflow.set_tracking_uri(cfg.tracking_uri)
    role, dec, trials = result["role"], result["decision"], result["trials"]
    params = {
        **lgbm_run_params(cfg),
        "har_ref": dec["har_spec"],
        "ablation.rule": RULE,
        "ablation.alpha": str(ALPHA),
        "ablation.chosen": dec["chosen"],
        "ablation.accepted": ",".join(dec["accepted"]) or "-",
        "ablation.path": ",".join(dec["path"]),
    }
    q = trials.set_index("feature_set")["qlike"]
    summary = {
        "ref_qlike": float(q[REF]),
        "best_qlike": float(q.min()),
        "n_sets": float(len(q)),
        "n_accepted": float(len(dec["accepted"])),
        "n_cells": float(n_cells),
        "seconds": seconds,
    }
    return log_tuning(
        experiment=cfg.experiment,
        model="lgbm",
        lineage=p.lineage(),
        params=params,
        trials=trials,
        fold_qlike=trial_folds(result["by_fold"], list(q.index), role, "feature_set"),
        summary=summary,
        n_folds=cfg.training.val_folds if role == "val" else cfg.training.folds,
        tables={
            f"ablation_{role}": trials,
            f"ablation_{role}_steps": result["steps"],
            f"ablation_{role}_hypotheses": result["hypotheses"],
        },
        extra_tags={"scope": "universe", "har_ref": dec["har_spec"], "chosen_feature_set": dec["chosen"]},
        role=role,
        run_kind="ablation",
        suffix=f"ablation-{role}",
        key="feature_set",
    )


def _add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--role", choices=ROLES, default="val", help="val: áp luật; test: chấm sau khi đã chốt")
    add_inputs(p, "base")
    add_outputs(p, artifacts.ABLATION)


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_lgbm_ablation(cfg, a.out, a.base, role=a.role, log_mlflow=not a.no_mlflow)
    cols = ["feature_set", "rank", "n_features", "qlike", "skill_qlike_vs_v1", "dm_p_vs_v1", "skill_qlike_vs_har"]
    cols += ["worst_fold_skill_vs_har", "trees_median", "seconds"]
    cols += ["p_holm", "accepted"] if a.role == "val" else []
    show(f"ablation · {a.role}", res["trials"].sort_values("rank")[cols])
    show("thêm dần", res["steps"])
    show("giả thuyết", res["hypotheses"].drop(columns=["criterion"]))
    d = res["decision"]
    print(f"\n== quyết định (val) ==\nnhận: {d['accepted']} · bộ gộp: {d['combined']} · chọn: {d['chosen']}")


STAGE = Stage("T062: LightGBM trên 21 bộ feature; val → decision.json, test → báo cáo", _add_arguments, _execute)
