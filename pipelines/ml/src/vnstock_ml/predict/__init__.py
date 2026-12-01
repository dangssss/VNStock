"""ml-prediction: nạp models:/vnstock-volatility@champion → score → ml.predictions.v1.

Outputs : gold.price_predictions
Port from: archive/v1-poc → (mới)

Một lần chạy: feature của ngày giao dịch cuối cùng → score → bản ghi theo contract gold.price_predictions, ghi
(idempotent theo primary key) vào Delta, Mongo ``serving_batch.predictions`` và topic ``ml.predictions.v1``.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

DATASET = "gold.price_predictions"


def to_records(
    latest: pd.DataFrame, scores, model_name: str, model_version: str, horizon: int, run_date: date
) -> list[dict]:
    """Feature ngày cuối + score → bản ghi JSON-ready đúng schema contract (date = 'YYYY-MM-DD', ts ISO UTC)."""
    now = datetime.now(UTC).isoformat()
    return [
        {
            "symbol": sym,
            "prediction_date": run_date.isoformat(),
            "horizon_days": int(horizon),
            "target": "volatility",
            "score": max(float(score), 0.0),  # độ lệch chuẩn không âm
            "model_name": model_name,
            "model_version": str(model_version),
            "created_at": now,
        }
        for sym, score in zip(latest["symbol"], scores, strict=True)
    ]
