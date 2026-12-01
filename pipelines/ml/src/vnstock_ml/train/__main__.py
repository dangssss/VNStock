"""Entry point: ``python -m vnstock_ml.train [--years 4] [--parquet bars.parquet] [--no-register | --promote]``.

Log lên MLflow (``ml.tracking_uri`` hoặc ``MLFLOW_TRACKING_URI``) 2 run cùng experiment để DS so sánh trên UI:
``naive-vol20`` (baseline) và ``hgb`` (model). Run ``hgb`` fit lại trên toàn bộ dữ liệu có nhãn rồi đăng ký vào
registry (tag ``candidate=true`` khi ``is_better``). Alias @champion: tự gán khi registry **chưa có** champion;
đổi champion đang có cần ``--promote`` sau khi PR được duyệt (ADR-0008, working-agreement §4).
MLflow có basic-auth → MLFLOW_TRACKING_USERNAME/PASSWORD.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings

log = logging.getLogger("vnstock_ml.train")
# MLflow 3.18 lưu sklearn bằng skops: chỉ tin kiểu nội bộ của HistGradientBoosting — file do chính job này tạo
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vnstock_ml.train", description=__doc__.split("\n")[0])
    p.add_argument("--years", type=float, help="số năm dữ liệu (mặc định ml.training.years)")
    p.add_argument("--parquet", type=Path, help="đọc bars từ Parquet (bản DVC) thay vì lake")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--no-register", action="store_true", help="chỉ đánh giá + log, không đăng ký model")
    g.add_argument("--promote", action="store_true", help="đổi @champion nếu tốt hơn (sau khi PR được duyệt)")
    args = p.parse_args(argv)

    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    from vnstock_ml import features
    from vnstock_ml.data import load_bars
    from vnstock_ml.train import MODEL_PARAMS, evaluate, is_better, make_model

    s = load_settings()
    setup_logging(s, "vnstock_ml.train")
    ml = s["ml"]
    cfg = ml.get("training", {})
    horizon = int(ml["prediction"]["horizon_days"])
    folds, fold_days = int(cfg.get("folds", 6)), int(cfg.get("fold_days", 21))
    years = args.years or float(cfg.get("years", 4))
    since = date.today() - timedelta(days=int(years * 365.25))
    name, alias = ml["registry"]["volatility_model"], ml["registry"]["champion_alias"]

    bars, data_version = load_bars(s, since, args.parquet)
    feats = features.build(bars, horizon, float(cfg.get("min_value_vnd", 1e9)))
    labeled = feats.dropna(subset=["target"])
    log.info(
        "bars=%d features=%d labeled=%d symbols=%d (%s)",
        len(bars),
        len(feats),
        len(labeled),
        labeled["symbol"].nunique(),
        data_version,
    )
    report = evaluate(labeled, horizon, folds, fold_days)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or ml["tracking_uri"])
    mlflow.set_experiment(ml.get("experiment", name))
    common = {
        "horizon_days": horizon,
        "folds": folds,
        "fold_days": fold_days,
        "since": since.isoformat(),
        "rows": len(labeled),
        "symbols": int(labeled["symbol"].nunique()),
        "features": ",".join(features.FEATURES),
    }
    tags = {"data_version": data_version, "git_commit": os.getenv("GIT_COMMIT", "unknown"), "target": "volatility"}

    def log_folds(t, tmp: str, fname: str) -> None:
        for r in t.itertuples():
            mlflow.log_metrics({"fold_mae": r.mae, "fold_rmse": r.rmse}, step=r.fold)
        t.to_csv(Path(tmp) / fname, index=False)
        mlflow.log_artifact(str(Path(tmp) / fname))

    naive, model = report.metrics["naive"], report.metrics["model"]
    with tempfile.TemporaryDirectory() as tmp:
        with mlflow.start_run(run_name="naive-vol20", tags={**tags, "model": "naive"}):
            mlflow.log_params({**common, "predictor": features.BASELINE})
            mlflow.log_metrics({"mae": naive["mae"].mean(), "rmse": naive["rmse"].mean()})
            log_folds(naive, tmp, "walk_forward_naive.csv")
        with mlflow.start_run(run_name="hgb", tags={**tags, "model": "HistGradientBoostingRegressor"}) as run:
            mlflow.log_params({**common, **MODEL_PARAMS})
            mae = float(model["mae"].mean())
            mlflow.log_metrics(
                {
                    "mae": mae,
                    "rmse": model["rmse"].mean(),
                    "skill_mae": model["skill_mae"].mean(),
                    "naive_mae": naive["mae"].mean(),
                }
            )
            log_folds(model, tmp, "walk_forward_model.csv")
            if args.no_register:
                log.info("walk-forward: model mae=%.5f naive mae=%.5f (không đăng ký)", mae, naive["mae"].mean())
                return 0
            final = make_model().fit(labeled[features.FEATURES], labeled["target"])
            info = mlflow.sklearn.log_model(
                final,
                name="model",
                registered_model_name=name,
                input_example=labeled[features.FEATURES].head(5),
                skops_trusted_types=TRUSTED_TYPES,
            )
            version = str(info.registered_model_version)

    client = MlflowClient()
    try:
        champ = client.get_model_version_by_alias(name, alias)
        champ_mae = client.get_run(champ.run_id).data.metrics.get("mae")
    except Exception:  # chưa có champion
        champ, champ_mae = None, None
    client.set_model_version_tag(name, version, "mae", f"{mae:.6f}")
    client.set_model_version_tag(name, version, "data_version", data_version)
    better = is_better(mae, float(naive["mae"].mean()), champ_mae)
    client.set_model_version_tag(name, version, "candidate", str(better).lower())
    promote = better and (champ is None or args.promote)
    if promote:
        client.set_registered_model_alias(name, alias, version)
    outcome = f"@{alias}" if promote else ("ứng viên — đổi champion qua PR rồi --promote" if better else "không đạt")
    log.info(
        "%s v%s (run %s): mae=%.5f naive=%.5f champion=%s → %s",
        name,
        version,
        run.info.run_id,
        mae,
        naive["mae"].mean(),
        f"v{champ.version} mae={champ_mae}" if champ else "—",
        outcome,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
