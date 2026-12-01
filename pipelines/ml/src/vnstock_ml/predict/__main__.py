"""Entry point: ``python -m vnstock_ml.predict [--parquet bars.parquet] [--no-kafka]``.

Ghi gold.price_predictions (Delta, MERGE theo primary key), Mongo serving_batch.predictions (upsert) và
ml.predictions.v1 (validate theo contract; lỗi → dead-letter). Chạy lại trong ngày ghi đè đúng các dòng đó.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from vnstock_common.logs import setup_logging
from vnstock_common.settings import load_settings

log = logging.getLogger("vnstock_ml.predict")
PRODUCER = "pipelines/ml/predict"


def _mongo(settings: dict, ds, records: list[dict]) -> int:
    from pymongo import MongoClient, UpdateOne

    uri = os.getenv(settings["serving"]["mongo"]["uri_env"], "")
    targets = [t["target"] for t in ds.spec.get("serving", []) if t["system"] == "mongo"]
    if not uri or not targets:
        log.warning("không có MONGO_URI — bỏ qua bản phục vụ")
        return 0
    keys = list(ds.spec["primary_key"])
    with MongoClient(uri) as client:
        for target in targets:
            db, coll = target.split(".", 1)
            ops = []
            for r in records:
                doc = {**r, "created_at": datetime.fromisoformat(r["created_at"])}
                ops.append(UpdateOne({k: r[k] for k in keys}, {"$set": doc}, upsert=True))
            client[db][coll].bulk_write(ops, ordered=False)
            client[db][coll].create_index([("prediction_date", -1), ("symbol", 1)])
    return len(records)


def _kafka(settings: dict, registry, records: list[dict]) -> int:
    from vnstock_batch.kafka_util import json_producer
    from vnstock_common.kafka_io import ContractRouter

    producer = json_producer(settings, "ml-predict")
    router = ContractRouter(producer, PRODUCER, registry)
    sent = sum(router.send("gold.price_predictions", r["symbol"], r) for r in records)
    producer.flush(timeout=30)
    producer.close()
    return sent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vnstock_ml.predict", description=__doc__.split("\n")[0])
    p.add_argument("--parquet", type=Path, help="đọc bars từ Parquet thay vì lake")
    p.add_argument("--no-kafka", action="store_true", help="không publish ml.predictions.v1")
    p.add_argument("--no-lake", action="store_true", help="không ghi Delta (máy không có HDFS)")
    args = p.parse_args(argv)

    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    from vnstock_batch import lake
    from vnstock_common.contracts import load_registry, record_errors
    from vnstock_ml import features
    from vnstock_ml.data import load_bars
    from vnstock_ml.predict import DATASET, to_records

    s = load_settings()
    setup_logging(s, "vnstock_ml.predict")
    ml, reg = s["ml"], load_registry()
    ds = reg.dataset(DATASET)
    horizon = int(ml["prediction"]["horizon_days"])
    name, alias = ml["registry"]["volatility_model"], ml["registry"]["champion_alias"]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or ml["tracking_uri"])
    version = MlflowClient().get_model_version_by_alias(name, alias).version
    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")

    bars, data_version = load_bars(s, date.today() - timedelta(days=180), args.parquet)
    min_value = float(ml.get("training", {}).get("min_value_vnd", 1e9))
    last = features.latest(features.build(bars, horizon, min_value).dropna(subset=features.FEATURES))
    if last.empty:
        log.error("không có feature để dự báo (%s)", data_version)
        return 1
    run_date = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).date()
    records = to_records(last, model.predict(last[features.FEATURES]), name, version, horizon, run_date)
    bad = [e for r in records for e in record_errors(ds, r)]
    if bad:
        log.error("bản ghi sai contract: %s", bad[:5])
        return 1

    if not args.no_lake:
        lake.merge_records(ds, lake.dataset_uri(s, ds), records, lake.storage_options(s))
    served = _mongo(s, ds, records)
    sent = 0 if args.no_kafka else _kafka(s, reg, records)
    log.info(
        "%s@%s (v%s): %d mã, dữ liệu tới %s (%s) → lake=%s mongo=%d kafka=%d",
        name,
        alias,
        version,
        len(records),
        last["trade_date"].max(),
        data_version,
        not args.no_lake,
        served,
        sent,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
