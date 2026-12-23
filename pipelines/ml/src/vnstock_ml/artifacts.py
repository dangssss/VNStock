"""Nơi các bước của ``vnstock_ml.train`` ghi kết quả: thư mục mặc định và cách ghi bảng, JSON.

Bước sau đọc lại kết quả của bước trước qua chính các thư mục này (mốc → LightGBM → báo cáo → cổng duyệt), nên đường dẫn
khai một chỗ.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

PROCESSED = Path("data/processed")
BASELINES = PROCESSED / "ml_baselines"
LGBM = PROCESSED / "ml_lgbm"
CHALLENGER = PROCESSED / "ml_training"
GOVERNANCE = PROCESSED / "ml_governance"
INFERENCE = PROCESSED / "ml_inference"
STABILITY = PROCESSED / "ml_stability"
CALIBRATION = PROCESSED / "ml_calibration"
RANKING = PROCESSED / "ml_ranking"
IMPORTANCE = PROCESSED / "ml_importance"
TUNING = PROCESSED / "ml_lgbm_tune"
ABLATION = PROCESSED / "ml_ablation"
SPARK_GBT = PROCESSED / "ml_spark"
#: Dự báo của cửa sổ stress, do ``train stability`` ghi (kèm ``stress_window.json``).
STRESS = STABILITY / "predictions_stress.parquet"


def write_json(path: Path, obj: object, **kwargs: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, **kwargs), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_tables(out_dir: Path, prefix: str, tables: Mapping[str, pd.DataFrame]) -> None:
    """Mỗi bảng một file ``<prefix>_<tên>.csv`` trong ``out_dir`` (tạo thư mục nếu chưa có)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{prefix}_{name}.csv", index=False)
