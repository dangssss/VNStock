"""Ghi một lần walk-forward vào MLflow (task T054; ADR-0013 mục 4, 8).

Một mô hình × một vai (``val`` hoặc ``test``) = một run cha + một run con mỗi fold (cấu trúc của T006,
:mod:`vnstock_ml.tracking.conventions`). Mỗi run có:

- **tag bắt buộc** ``data_version``, ``feature_set_version``, ``git_commit``, ``fold`` — kiểm bằng ``validate_tags``
  *trước* khi mở run, để không có run thiếu mắt xích lineage;
- tag ``role`` (``val``/``test``), ``model``, ``run_kind`` (``baseline``/``candidate``/``sanity``), version thư viện
  (``lib.<tên>``) và phiên bản Python;
- **params**: toàn bộ cấu hình ``ml:`` (:meth:`MLConfig.as_params`) + tham số riêng của mô hình;
- **metric**: run con = thước đo của fold; run cha = thước đo gộp mọi fold, skill, fold tệ nhất;
- tuỳ chọn: bảng kết quả (CSV) làm artifact và một model ``pyfunc`` kèm **signature** suy từ ví dụ đầu vào.
"""

from __future__ import annotations

import platform
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

from vnstock_ml.tracking.conventions import ALL_FOLDS, run_name, validate_tags

LIBRARIES = ("numpy", "pandas", "scipy", "sklearn", "statsmodels", "arch", "lightgbm", "mlflow", "pyarrow")
_DIST = {"sklearn": "scikit-learn"}  # tên module → tên package khi khác nhau


def library_versions() -> dict[str, str]:
    """Version các thư viện ảnh hưởng tới kết quả (thư viện chưa cài thì bỏ qua).

    Đọc metadata của package, không import: import một thư viện chỉ để lấy version có thể làm hỏng cả run (LightGBM
    thiếu ``libgomp.so.1`` trong image slim ném ``OSError`` chứ không phải ``ImportError``), lại tốn thời gian.
    """
    out = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            out[name] = version(_DIST.get(name, name))
        except PackageNotFoundError:
            continue
    return out


@dataclass(frozen=True)
class Lineage:
    """Ba mắt xích lineage chung cho mọi run của một lần chạy."""

    data_version: str
    feature_set_version: str
    git_commit: str

    def tags(self, fold: int | str) -> dict[str, str]:
        return {
            "data_version": self.data_version,
            "feature_set_version": self.feature_set_version,
            "git_commit": self.git_commit,
            "fold": str(fold),
        }


def _metrics(row: Mapping[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in row.items() if isinstance(v, int | float) and pd.notna(v)}


def log_walk_forward(
    *,
    experiment: str,
    model: str,
    role: str,
    lineage: Lineage,
    params: Mapping[str, str],
    fold_metrics: pd.DataFrame,
    summary: Mapping[str, float],
    run_kind: str = "baseline",
    tables: Mapping[str, pd.DataFrame] | None = None,
    python_model: Any | None = None,
    input_example: pd.DataFrame | None = None,
    extra_tags: Mapping[str, str] | None = None,
) -> str:
    """Ghi run cha + run con từng fold; trả ``run_id`` của run cha.

    ``fold_metrics``: một dòng mỗi fold, cột ``k`` (0 … n−1, thứ tự thời gian trong vai) + các cột metric.
    """
    import mlflow
    from mlflow.models import infer_signature

    n_folds = len(fold_metrics)
    common = {"role": role, "model": model, "run_kind": run_kind, **(extra_tags or {})}
    common |= {f"lib.{k}": v for k, v in library_versions().items()}
    parent_tags = {**lineage.tags(ALL_FOLDS), **common}
    validate_tags(parent_tags, folds=n_folds)
    child_tags = []
    for k in fold_metrics["k"]:
        t = {**lineage.tags(int(k)), **common}
        validate_tags(t, folds=n_folds)
        child_tags.append(t)

    exp = mlflow.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else mlflow.create_experiment(experiment)
    name = f"{model}-{role}"
    with mlflow.start_run(
        experiment_id=exp_id, run_name=run_name(model, lineage.feature_set_version) + f"-{role}", tags=parent_tags
    ) as parent:
        mlflow.log_params({k: str(v)[:6000] for k, v in params.items()})
        mlflow.log_metrics(_metrics(summary))
        for tags, (_, row) in zip(child_tags, fold_metrics.iterrows(), strict=True):
            k = int(row["k"])
            with mlflow.start_run(
                experiment_id=exp_id,
                run_name=run_name(model, lineage.feature_set_version, k) + f"-{role}",
                tags=tags,
                nested=True,
            ):
                mlflow.log_metrics(_metrics(row.drop(labels=["k"])))
        with tempfile.TemporaryDirectory() as d:
            for tname, df in (tables or {}).items():
                path = Path(d) / f"{tname}.csv"
                df.to_csv(path, index=False)
                mlflow.log_artifact(str(path), artifact_path="tables")
        if python_model is not None:
            if input_example is None:
                raise ValueError("cần input_example để suy signature của model")
            out = python_model.predict(None, input_example)
            mlflow.pyfunc.log_model(
                name=name,
                python_model=python_model,
                signature=infer_signature(input_example, out),
                input_example=input_example.head(5),
            )
        return parent.info.run_id
