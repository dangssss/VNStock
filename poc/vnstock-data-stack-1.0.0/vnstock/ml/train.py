"""ml-trainer (chạy cục bộ): học mô hình dự báo biến động 5 phiên tới, ghi MLflow, đăng ký vào Model Registry.

    python -m vnstock.ml.train --data C:/master/bigdata/dnse-crawler/dnse-crawler/data

So với baseline "biến động 20 phiên gần nhất" trên 60 phiên cuối (không dùng để học). Phiên bản mới chỉ được gắn
alias `champion` (ml-prediction dùng alias này) khi thắng baseline VÀ thắng champion hiện tại.
"""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np

from .features import FEATURES, HORIZON, build, load_bars, load_sectors

log = logging.getLogger("vnstock.ml.train")
MODEL_NAME = "vnstock-volatility"
# MLflow lưu model sklearn bằng skops (định dạng an toàn). Model do chính ml-trainer tạo nên khai báo tin cậy đúng
# kiểu cây của HistGradientBoosting; không mở rộng danh sách này cho file từ nguồn khác.
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def train(data_dir: str, tracking_uri: str, test_days: int = 60, experiment: str = "vnstock-volatility") -> dict:
    import mlflow
    from mlflow import MlflowClient
    from sklearn.ensemble import HistGradientBoostingRegressor

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    df = build(load_bars(data_dir), load_sectors(data_dir)).dropna(subset=FEATURES + ["target"])
    df = df[df["target"] > 0]
    dates = sorted(df["date"].unique())
    if len(dates) < test_days + 60:
        raise ValueError(f"Cần ít nhất {test_days + 60} phiên có đủ đặc trưng, hiện có {len(dates)}")
    cutoff = dates[-test_days]
    purge = dates[-test_days - HORIZON]  # bỏ các phiên có nhãn nhìn sang giai đoạn kiểm tra
    train_df, test_df = df[df["date"] < purge], df[df["date"] >= cutoff]
    params = {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
        "random_state": 42,
    }
    model = HistGradientBoostingRegressor(**params).fit(train_df[FEATURES], np.log(train_df["target"]))
    pred = np.exp(model.predict(test_df[FEATURES]))
    mae = float(np.mean(np.abs(pred - test_df["target"])))
    base = float(np.mean(np.abs(test_df["vol20"] - test_df["target"])))
    skill = 1 - mae / base
    client = MlflowClient()
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                **params,
                "features": ",".join(FEATURES),
                "horizon_days": HORIZON,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "symbols": df["symbol"].nunique(),
                "test_from": str(cutoff),
            }
        )
        mlflow.log_metrics({"mae": mae, "baseline_mae": base, "skill_vs_baseline": skill})
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            input_example=test_df[FEATURES].head(3),
            skops_trusted_types=TRUSTED_TYPES,
        )
    version = str(info.registered_model_version)
    try:
        current = client.get_model_version_by_alias(MODEL_NAME, "champion")
        current_skill = client.get_run(current.run_id).data.metrics.get("skill_vs_baseline", -1.0)
    except Exception:
        current, current_skill = None, -1.0
    promote = skill > 0 and skill > current_skill
    if promote:
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
    log.info(
        "Phiên bản %s: MAE %.5f, baseline %.5f, skill %+.1f%% -> %s",
        version,
        mae,
        base,
        skill * 100,
        "champion mới" if promote else f"giữ champion {current.version if current else '(chưa có)'}",
    )
    return {
        "version": version,
        "run_id": run.info.run_id,
        "mae": mae,
        "baseline_mae": base,
        "skill": skill,
        "champion": promote,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="thư mục data của dnse-crawler")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(train(args.data, args.tracking_uri))


if __name__ == "__main__":
    main()
