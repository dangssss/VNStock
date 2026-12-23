"""T068: Spark ML GBT so với LightGBM về QLIKE, thời gian và RAM.

1. ``train spark-prepare``: panel + ``job.json`` cho hai job chạy trong container.
2. ``python -m vnstock_ml.modeling.spark_gbt`` (image ``vnstock/spark``) và ``python -m vnstock_ml.modeling.bench``.
3. ``train spark-compare``: chấm Spark GBT trên cùng ô với T060, kiểm LightGBM trong container tái lập T060.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage, add_inputs, show
from vnstock_ml.config import MLConfig
from vnstock_ml.data.snapshot import sha256_version
from vnstock_ml.features import feature_set_version
from vnstock_ml.features.v1 import CATEGORICAL, FEATURES_V1
from vnstock_ml.modeling.baselines import KPI_BASE
from vnstock_ml.modeling.metrics import by_fold, qlike
from vnstock_ml.training.panel import build_panel
from vnstock_ml.training.predictions import load_baseline_predictions, load_lgbm_predictions
from vnstock_ml.training.scorecard import ROLES, role_rows, run_metrics, summarize

log = logging.getLogger(__name__)

#: Mô hình chấm trong bảng T068: KPI, HAR-log tham chiếu, LightGBM của T060 và Spark GBT.
MODELS = ["naive", KPI_BASE, "har", "lgbm", "spark_gbt"]
#: Số ô chấm của T060–T067 (log T068 mục 1.2): Spark GBT phải có dự báo cho đúng các ô này.
SCORED_CELLS = {"val": 37_431, "test": 31_950}
#: LightGBM trong container được lệch T060 tối đa từng này (tương đối): khác nhau chỉ do nền tảng.
MAX_REL_DIFF = 1e-6
KEYS = ["symbol", "sess"]


# --- chuẩn bị --------------------------------------------------------------------------------------------------------


def _missing_codes(panel: pd.DataFrame) -> tuple[dict[str, float], dict[str, int]]:
    """(Mã thay cho NaN, số dòng NaN) của từng biến phân loại.

    Spark (``OneHotEncoder``) không nhận NaN; LightGBM coi NaN là nhánh "thiếu" riêng. Job Spark thay NaN bằng mã riêng
    = mã lớn nhất + 1 (log T068 mục 1.7: ACG có sàn lịch sử "HNX|UPCoM").
    """
    code, rows = {}, {}
    for c in CATEGORICAL:
        v = panel[c].dropna()
        if not (v >= 0).all() or not (v == v.round()).all():
            raise ValueError(f"{c}: mã phân loại phải là số nguyên ≥ 0 (OneHotEncoder)")
        code[c], rows[c] = float(v.max() + 1), int(panel[c].isna().sum())
    return code, rows


def run_spark_prepare(cfg: MLConfig, out_dir: Path) -> dict:
    """Panel + ``job.json`` cho job Spark GBT và runner LightGBM trong container (log T068 mục 1.2).

    Panel = dòng thuộc universe, có nhãn, phiên nằm trong cửa sổ train hoặc chấm của 12 fold, giữ nguyên thứ tự của
    ``build_panel`` (LightGBM trong container fit trên đúng các dòng, đúng thứ tự như T060).
    """
    t0 = time.time()
    p = build_panel(cfg)
    f = p.frame
    lo, hi = min(fo.train_start for fo in p.folds), max(fo.test_end for fo in p.folds)
    keep = f["in_universe"].to_numpy(bool) & f["y"].notna().to_numpy() & f["sess"].between(lo, hi).to_numpy()
    panel = f.loc[keep, [*KEYS, "in_universe", "y", *FEATURES_V1]].reset_index(drop=True)
    missing_code, missing_rows = _missing_codes(panel)
    if not (panel["y"] > 0).all():
        raise ValueError("nhãn y phải > 0 (ln y²)")
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_path = out_dir / "panel.parquet"
    panel.to_parquet(panel_path, index=False)
    nan = panel[list(FEATURES_V1)].isna().mean().rename("nan_share").rename_axis("feature").reset_index()
    nan.to_csv(out_dir / "panel_nan.csv", index=False)
    job = {
        "panel": panel_path.name,
        "panel_sha256": sha256_version(panel_path),
        "data_version": p.data_version,
        "feature_set_version": feature_set_version(),
        "n_rows": len(panel),
        "label_floor_share": float((panel["y"] <= cfg.label_floor).mean()),
        "folds": [asdict(fo) for fo in p.folds],
        "features": list(FEATURES_V1),
        "categorical": list(CATEGORICAL),
        "categorical_missing": missing_code,
        "categorical_nan_rows": missing_rows,
        "horizon": cfg.horizon_days,
        "label_floor": cfg.label_floor,
        "seed": cfg.seed,
        "keep_model": [fo.name for fo in p.folds if fo.role == "test"][-1],
        "lgbm": asdict(cfg.lgbm),
        "spark_gbt": asdict(cfg.spark_gbt),
    }
    artifacts.write_json(out_dir / "job.json", job)
    log.info("panel %d dòng, phiên %d–%d: %.0fs", len(panel), lo, hi, time.time() - t0)
    return {"job": job, "nan": nan}


# --- so sánh ---------------------------------------------------------------------------------------------------------


def _spark_outputs(spark_dir: Path, job: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """(dự báo, bảng fold, các lần chạy) của job Spark; thiếu fold nào thì dừng và nêu tên."""
    out = spark_dir / "spark_gbt"
    names = [f"{d['role']}{d['k']}" for d in job["folds"]]
    missing = [n for n in names if not (out / f"pred_{n}.parquet").exists() or not (out / f"fold_{n}.json").exists()]
    if missing:
        raise FileNotFoundError(
            f"job Spark chưa chạy xong các fold {missing} (python -m vnstock_ml.modeling.spark_gbt)"
        )
    pred = pd.concat([pd.read_parquet(out / f"pred_{n}.parquet") for n in names], ignore_index=True)
    folds = pd.DataFrame([artifacts.read_json(out / f"fold_{n}.json") for n in names])
    runs = artifacts.read_json(out / "run.json")
    wrong = [r["started"] for r in runs if r["panel_sha256"] != job["panel_sha256"]]
    if wrong:
        raise ValueError(f"lần chạy Spark {wrong} đọc panel khác job hiện tại: xoá spark_gbt/ rồi chạy lại")
    return pred, folds, runs


def _bench_outputs(spark_dir: Path, job: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(dự báo, bảng fold, lần chạy) của LightGBM trong container."""
    out = spark_dir / "lgbm_bench"
    run = artifacts.read_json(out / "run.json")
    if run["panel_sha256"] != job["panel_sha256"]:
        raise ValueError("LightGBM trong container đọc panel khác job hiện tại: chạy lại bench")
    return pd.read_parquet(out / "predictions.parquet"), pd.read_csv(out / "folds.csv"), run


def _resources(job: dict, gbt: pd.DataFrame, runs: list[dict], lgbm: pd.DataFrame, lgbm_run: dict) -> pd.DataFrame:
    """Bảng thời gian, số cây, RAM của hai mô hình (log T068 mục 1.4). ``gbt``, ``lgbm``: bảng fold."""
    used = [r for r in runs if r["folds_done"]]

    def peak_mib(records: list[dict], key: str) -> float:
        values = [r["memory"][key] for r in records if r["memory"][key]]
        return max(values) / 2**20 if values else np.nan

    def seconds_per_tree(folds: pd.DataFrame, patience: int) -> float:
        """Mỗi fold trồng số cây tốt nhất hai lần (early stopping, fit lại) + số cây chờ của early stopping."""
        return folds["seconds"].sum() / (folds["best_iter"].sum() * 2 + patience * len(folds))

    rows = [
        ("giây fit 12 fold", lgbm["seconds"].sum(), gbt["seconds"].sum()),
        ("giây cả job (gồm khởi động, đọc panel)", lgbm_run["seconds_total"], sum(r["seconds_total"] for r in used)),
        ("số lần chạy job", 1, len(used)),
        ("số cây tốt nhất: nhỏ nhất", lgbm["best_iter"].min(), gbt["best_iter"].min()),
        ("số cây tốt nhất: trung vị", lgbm["best_iter"].median(), gbt["best_iter"].median()),
        ("số cây tốt nhất: lớn nhất", lgbm["best_iter"].max(), gbt["best_iter"].max()),
        (
            "fold chạm trần số cây",
            int((lgbm["best_iter"] >= job["lgbm"]["max_rounds"]).sum()),
            int(gbt["hit_cap"].sum()),
        ),
        (
            "giây mỗi cây (fit có early stopping + fit lại)",
            seconds_per_tree(lgbm, job["lgbm"]["early_stopping_rounds"]),
            seconds_per_tree(gbt, 1),
        ),
    ]
    for label, key in (
        ("RSS đỉnh, MiB (cộng các tiến trình)", "rss_peak_sum_bytes"),
        ("memory.peak cgroup, MiB (gồm page cache)", "cgroup_peak_bytes"),
    ):
        rows.append((label, peak_mib([lgbm_run], key), peak_mib(used, key)))
    return pd.DataFrame(rows, columns=["đo", "lgbm", "spark_gbt"])


def _comparison_cells(base: pd.DataFrame, *others: pd.DataFrame) -> pd.DataFrame:
    """Dự báo mọi mô hình trên các ô của mốc; ``in_universe`` = ô có trong panel của job (bảng cuối của ``others``)."""
    f = base[[*KEYS, "fold", "y", "naive", KPI_BASE, "har"]]
    for other in others:
        f = f.merge(other, on=KEYS, how="left")
    f["in_universe"] = f["y_panel"].notna()
    both = f[f["in_universe"]]
    if not np.allclose(both["y"], both["y_panel"], rtol=0, atol=1e-12):
        raise ValueError("nhãn trong panel của job khác nhãn của dự báo mốc")
    return f


def _check_reproduced(f: pd.DataFrame) -> dict:
    """LightGBM trong container tái lập T060 (log T068 mục 1.5); lệch quá :data:`MAX_REL_DIFF` thì dừng."""
    rep = f.dropna(subset=["lgbm", "lgbm_bench"])
    rel = float((rep["lgbm_bench"] / rep["lgbm"] - 1).abs().max())
    if rel > MAX_REL_DIFF:
        raise ValueError(
            f"LightGBM trong container lệch T060 tới {rel:.2e} (> 1e−6): panel xuất ra khác panel của T060"
        )
    return {"rows": len(rep), "max_rel_diff": rel}


def run_spark_compare(
    cfg: MLConfig,
    spark_dir: Path,
    base_dir: Path,
    lgbm_dir: Path,
    *,
    log_mlflow: bool = True,
    cells: Mapping[str, int] = SCORED_CELLS,
) -> dict:
    """Chấm Spark GBT trên cùng ô với T060, bảng so sánh → MLflow.

    ``cells``: số ô chấm phải có của từng vai (mặc định của T060–T067; test truyền số riêng).
    """
    job = artifacts.read_json(spark_dir / "job.json")
    if job["panel_sha256"] != sha256_version(spark_dir / job["panel"]):
        raise ValueError("panel.parquet khác sha256 ghi trong job.json")
    base, meta = load_baseline_predictions(base_dir, job["data_version"])
    t060, _ = load_lgbm_predictions(lgbm_dir, meta)
    spark_pred, spark_folds, runs = _spark_outputs(spark_dir, job)
    bench_pred, bench_folds, bench_run = _bench_outputs(spark_dir, job)
    f = _comparison_cells(
        base,
        t060[[*KEYS, "lgbm"]],
        bench_pred.rename(columns={"lgbm": "lgbm_bench"}),
        spark_pred[[*KEYS, "sigma"]].rename(columns={"sigma": "spark_gbt"}),
        pd.read_parquet(spark_dir / job["panel"], columns=[*KEYS, "y"]).rename(columns={"y": "y_panel"}),
    )
    reproduce = _check_reproduced(f)
    result: dict = {"job": job, "har_spec": meta["har_spec"], "reproduce": reproduce, "tables": {}}
    for role in ROLES:
        sc = role_rows(f, role, MODELS)
        n_ref = len(role_rows(f, role, MODELS[:-1]))
        if len(sc) != n_ref or len(sc) != cells[role]:
            raise ValueError(f"{role}: Spark GBT chấm {len(sc)} ô, tập ô chuẩn {n_ref} (kỳ vọng {cells[role]})")
        tab = summarize(sc, MODELS, horizon=cfg.horizon_days, refs=("har", "lgbm"))
        result["tables"][role] = (tab, by_fold(sc, MODELS))
        reproduce[f"qlike_{role}_t060"] = float(tab.set_index("model").loc["lgbm", "qlike"])
        reproduce[f"qlike_{role}_bench"] = float(qlike(sc["y"], sc["lgbm_bench"]).mean())  # cùng ô với T060
    importance = pd.DataFrame({r["fold"]: r["importance"] for r in spark_folds.to_dict("records")})
    result["folds"] = spark_folds.drop(columns=["importance"])
    result["resources"] = _resources(job, spark_folds, runs, bench_folds, bench_run)
    result["importance"] = importance.rename_axis("feature").reset_index()
    result["env"] = runs[-1]["env"]
    out = spark_dir / "compare"
    out.mkdir(parents=True, exist_ok=True)
    for role, (tab, folds_tab) in result["tables"].items():
        tab.to_csv(out / f"spark_gbt_{role}.csv", index=False)
        folds_tab.to_csv(out / f"spark_gbt_{role}_by_fold.csv", index=False)
    artifacts.write_tables(out, "spark_gbt", {k: result[k] for k in ("folds", "importance")})
    result["resources"].to_csv(out / "spark_vs_lgbm_resources.csv", index=False)
    artifacts.write_json(out / "reproduce.json", reproduce)
    if log_mlflow:
        result["run_ids"] = _log_runs(cfg, result, spark_dir)
    return result


def _log_runs(cfg: MLConfig, result: dict, spark_dir: Path) -> dict:
    """Run cha + 6 run con cho mỗi vai, ``model = spark_gbt``, ``run_kind = candidate``; run ``test`` mang model Spark
    của fold chấm cuối (thư mục PipelineModel, nạp bằng pyspark trong image ``vnstock/spark``) và ``job.json``."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_walk_forward

    mlflow.set_tracking_uri(cfg.tracking_uri)
    job, env = result["job"], result["env"]
    params = {
        **cfg.as_params(),
        "features": ",".join(job["features"]),
        "kpi_base": KPI_BASE,
        "har_ref": result["har_spec"],
        "panel_sha256": job["panel_sha256"],
        "label": "ln(y^2)",
        "bias_correction": "smearing c = mean(y^2/exp(m)) trên đoạn early stopping",
    }
    shared = {"spark_vs_lgbm_resources": result["resources"], "spark_gbt_folds": result["folds"]}
    shared["spark_gbt_importance"] = result["importance"]
    per_fold = result["folds"].set_index("fold")[["best_iter", "smear", "es_qlike", "seconds"]]
    run_ids = {}
    for role, tables in result["tables"].items():
        run_ids[role] = log_walk_forward(
            experiment=cfg.experiment,
            model="spark_gbt",
            role=role,
            lineage=Lineage(job["data_version"], job["feature_set_version"], git_commit()),
            params=params,
            run_kind="candidate",
            tables={"summary": tables[0], **shared},
            extra_tags={
                "scope": "universe",
                "har_ref": result["har_spec"],
                "runtime": f"spark {env['spark']}, java {env['java']}",
            },
            **run_metrics(tables, "spark_gbt", role, per_fold),
        )
    client = mlflow.MlflowClient()
    client.log_artifact(run_ids["test"], str(spark_dir / "job.json"))
    model_dir = spark_dir / "spark_gbt" / f"model_{job['keep_model']}"
    if model_dir.exists():
        client.log_artifacts(run_ids["test"], str(model_dir), artifact_path=f"spark_model_{job['keep_model']}")
    return run_ids


# --- dòng lệnh -------------------------------------------------------------------------------------------------------


def _add_prepare_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--out", type=Path, default=artifacts.SPARK_GBT, help="thư mục panel, job.json và đầu ra của hai job"
    )


def _prepare(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_spark_prepare(cfg, a.out)
    j, nan = res["job"], res["nan"]
    print(f"panel {j['n_rows']} dòng → {a.out / j['panel']} ({j['panel_sha256'][:19]}…); job: {a.out / 'job.json'}")
    print("NaN theo feature:\n" + nan[nan["nan_share"] > 0].round(5).to_string(index=False))


def _add_compare_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spark", type=Path, default=artifacts.SPARK_GBT, help="thư mục của spark-prepare")
    add_inputs(p, "base", "lgbm")
    p.add_argument("--no-mlflow", action="store_true")


def _compare(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_spark_compare(cfg, a.spark, a.base, a.lgbm, log_mlflow=not a.no_mlflow)
    cols = ["model", "qlike", "mae", f"skill_qlike_vs_{KPI_BASE}", "skill_qlike_vs_lgbm", "dm_p_vs_lgbm"]
    cols += ["skill_qlike_vs_har", "dm_p_vs_har", "worst_fold_skill_vs_base"]
    for role, (tab, _) in res["tables"].items():
        show(f"spark_gbt · {role}", tab[cols])
    show("tài nguyên", res["resources"], digits=3)
    print("\n== LightGBM trong container so với T060 ==\n" + json.dumps(res["reproduce"], indent=2))


PREPARE = Stage(
    "T068: panel + job.json cho Spark GBT và LightGBM chạy trong container", _add_prepare_arguments, _prepare
)
COMPARE = Stage(
    "T068: chấm Spark GBT, so với LightGBM (QLIKE, thời gian, RAM) → MLflow", _add_compare_arguments, _compare
)
