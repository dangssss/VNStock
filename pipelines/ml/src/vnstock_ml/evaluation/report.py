"""Phần chung của các báo cáo: cỡ bootstrap, độ dài khối và cách ghi một run MLflow."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.training.predictions import Source

#: Số mẫu bootstrap của mọi khoảng tin cậy và MCS.
REPS = 10_000
#: Khối bootstrap và số trễ Driscoll–Kraay của T064–T066. Politis–White ở T063 cho 4,79 (validation) và 4,96 (chấm),
#: làm tròn lên; ước lượng lại trên từng nhóm 21 phiên không ổn định.
BLOCK = 5


def log_stage(
    cfg: MLConfig,
    source: Source,
    role: str,
    kind: str,
    *,
    params: Mapping[str, str],
    metrics: Mapping[str, float],
    tables: Mapping[str, pd.DataFrame],
    tags: Mapping[str, str] | None = None,
) -> str:
    """Một run ``run_kind = kind`` cho một vai; lineage, params nền và tag lấy từ lần chạy đã tạo dự báo."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_report

    mlflow.set_tracking_uri(cfg.tracking_uri)
    return log_report(
        experiment=cfg.experiment,
        model="lgbm",
        role=role,
        lineage=Lineage(source.data_version, source.lgbm["feature_set_version"], git_commit()),
        params={**cfg.as_params(), **{f"lgbm.{k}": v for k, v in source.lgbm["lgbm"].items()}, **params},
        metrics=metrics,
        n_folds=cfg.training.val_folds if role == "val" else cfg.training.folds,
        run_kind=kind,
        suffix=f"{kind}-{role}",
        tables=tables,
        extra_tags={"scope": "universe", "har_ref": source.har_spec, **(tags or {})},
    )


def stress_tags(info: Mapping | None) -> dict[str, str]:
    """Tag nói cửa sổ stress nào nằm trong báo cáo (nguồn từ :func:`~vnstock_ml.training.predictions.load_stress`)."""
    if not info:
        return {}
    return {"stress_window": f"{info['start_date']}..{info['end_date']}", "stress_sha256": info["sha256"]}
