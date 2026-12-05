"""ml-prediction (chạy cục bộ): chấm điểm mọi mã bằng model `champion`, đẩy dự báo vào Kafka `predictions`.

    python -m vnstock.ml.predict --data C:/master/bigdata/dnse-crawler/dnse-crawler/data      (Kafka localhost:9094)
    python -m vnstock.ml.predict --data ... --dry-run                                          (chỉ ghi predictions.csv)

Speed layer (Spark) đọc topic predictions -> MongoDB rt_predictions -> API /predictions và ngữ cảnh cảnh báo.
"""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np

from .features import FEATURES, HORIZON, build, load_bars, load_sectors
from .train import MODEL_NAME

log = logging.getLogger("vnstock.ml.predict")


def predict(data_dir: str, tracking_uri: str, publish=None):
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    df = build(load_bars(data_dir), load_sectors(data_dir))
    last_day = df["date"].max()
    latest = df[df["date"] == last_day].dropna(subset=FEATURES).copy()  # chỉ mã có phiên gần nhất
    latest["pred_vol"] = np.exp(model.predict(latest[FEATURES]))
    latest["pred_vol_sector"] = latest.groupby("sector")["pred_vol"].transform("mean")
    out = latest[["symbol", "sector", "pred_vol", "pred_vol_sector"]].sort_values("pred_vol", ascending=False)
    for r in out.itertuples(index=False):
        msg = {
            "symbol": r.symbol,
            "sector": r.sector,
            "pred_vol": float(r.pred_vol),
            "pred_vol_sector": float(r.pred_vol_sector),
            "model_version": f"{MODEL_NAME}/{version}",
            "horizon_days": HORIZON,
            "as_of": str(last_day),
        }
        if publish:
            publish("predictions", msg)
    log.info("Dự báo %d mã bằng %s v%s (dữ liệu tới %s)", len(out), MODEL_NAME, version, last_day)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    parser.add_argument("--kafka", default=os.environ.get("KAFKA_BOOTSTRAP", "localhost:9094"))
    parser.add_argument("--out", default="predictions.csv")
    parser.add_argument("--dry-run", action="store_true", help="không đẩy Kafka, chỉ ghi file CSV")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    publish, producer = None, None
    if not args.dry_run:
        from kafka import KafkaProducer

        from .. import bus

        producer = KafkaProducer(
            bootstrap_servers=args.kafka, key_serializer=lambda k: k.encode(), value_serializer=bus.encode
        )

        def publish(topic, data):
            return producer.send(topic, key=data["symbol"], value=bus.envelope(data, "ml-prediction"))  # noqa: E731

    out = predict(args.data, args.tracking_uri, publish)
    out.to_csv(args.out, index=False)
    if producer:
        producer.flush()
    print(f"Đã dự báo {len(out)} mã -> {args.out}" + ("" if args.dry_run else " và topic predictions"))


if __name__ == "__main__":
    main()
