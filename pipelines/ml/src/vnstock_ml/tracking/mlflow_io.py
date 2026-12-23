"""Ghi một lần walk-forward vào MLflow (task T054; ADR-0013 mục 4, 8).

Một mô hình × một vai (``val`` hoặc ``test``) = một run cha + một run con mỗi fold (cấu trúc của T006,
:mod:`vnstock_ml.tracking.conventions`). Mỗi run có:

- **tag bắt buộc** ``data_version``, ``feature_set_version``, ``git_commit``, ``fold`` — kiểm bằng ``validate_tags``
  *trước* khi mở run, để không có run thiếu mắt xích lineage;
- tag ``role`` (``val``/``test``), ``model``, ``run_kind`` (``baseline``/``candidate``/``sanity``/``tuning``/
  ``ablation``/``inference``), version thư viện (``lib.<tên>``) và phiên bản Python;
- **params**: toàn bộ cấu hình ``ml:`` (:meth:`MLConfig.as_params`) + tham số riêng của mô hình;
- **metric**: run con = thước đo của fold; run cha = thước đo gộp mọi fold, skill, fold tệ nhất;
- tuỳ chọn: bảng kết quả (CSV) làm artifact và một model ``pyfunc`` kèm **signature** suy từ ví dụ đầu vào.

Tinh chỉnh (T061, :func:`log_tuning`) dùng cấu trúc khác: run cha ``<model>-<feature_set_version>-tune`` + **một run con
mỗi cấu hình**. Mọi run mang tag ``fold = all`` (mỗi cấu hình gộp mọi fold validation); QLIKE từng fold ghi thành metric
``qlike_fold`` có ``step = k``, nên MLflow UI vẽ được và so được các cấu hình (Compare). Ablation (T062) dùng cùng hàm:
run cha ``<model>-<feature_set_version>-ablation-<vai>`` + một run con mỗi bộ feature, run con mang
``feature_set_version`` của bộ mình.

Kiểm định (T063, :func:`log_report`): một run ``<model>-<feature_set_version>-inference-<vai>``, ``run_kind =
inference``, không fit mô hình, chỉ ghi số đo và bảng.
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
    #: T080: snapshot Delta của bảng feature đã đọc (``delta:gold.ml_features@v<n>``); trống = tính bằng pandas
    features_table: str = ""

    def tags(self, fold: int | str) -> dict[str, str]:
        out = {
            "data_version": self.data_version,
            "feature_set_version": self.feature_set_version,
            "git_commit": self.git_commit,
            "fold": str(fold),
        }
        return out | ({"features_table": self.features_table} if self.features_table else {})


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


def log_tuning(
    *,
    experiment: str,
    model: str,
    lineage: Lineage,
    params: Mapping[str, str],
    trials: pd.DataFrame,
    fold_qlike: pd.DataFrame,
    summary: Mapping[str, float],
    n_folds: int,
    tables: Mapping[str, pd.DataFrame] | None = None,
    extra_tags: Mapping[str, str] | None = None,
    role: str = "val",
    run_kind: str = "tuning",
    suffix: str = "tune",
    key: str = "config",
) -> str:
    """Ghi một lần tinh chỉnh (T061) hoặc ablation (T062); trả ``run_id`` của run cha.

    ``trials``: một dòng mỗi thử nghiệm — cột ``key`` (tên, thành tag của run con), các cột ``param.<tên>`` (params của
    run con), các cột ``tag.<tên>`` (tag của run con, đè tag chung, vd. ``tag.feature_set_version``) và các cột số còn
    lại (metric). ``fold_qlike``: cột ``key``, ``k``, ``qlike``. ``n_folds``: số fold của vai, để kiểm tag.
    """
    import mlflow

    common = {"role": role, "model": model, "run_kind": run_kind, **(extra_tags or {})}
    common |= {f"lib.{k}": v for k, v in library_versions().items()}
    tags = {**lineage.tags(ALL_FOLDS), **common}
    validate_tags(tags, folds=n_folds)
    exp = mlflow.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else mlflow.create_experiment(experiment)
    base = run_name(model, lineage.feature_set_version) + f"-{suffix}"
    pcols = [c for c in trials.columns if c.startswith("param.")]
    tcols = [c for c in trials.columns if c.startswith("tag.")]
    kids = []
    for _, row in trials.iterrows():
        kt = {**tags, key: str(row[key]), **{c.removeprefix("tag."): str(row[c]) for c in tcols}}
        validate_tags(kt, folds=n_folds)
        kids.append((str(row[key]), kt, row))
    with mlflow.start_run(experiment_id=exp_id, run_name=base, tags=tags) as parent:
        mlflow.log_params({k: str(v)[:6000] for k, v in params.items()})
        mlflow.log_metrics(_metrics(summary))
        for name, kt, row in kids:
            with mlflow.start_run(experiment_id=exp_id, run_name=f"{base}-{name}", tags=kt, nested=True):
                mlflow.log_params({c.removeprefix("param."): str(row[c])[:6000] for c in pcols})
                mlflow.log_metrics(_metrics(row.drop(labels=[key, *pcols, *tcols])))
                fq = fold_qlike[fold_qlike[key] == name].sort_values("k")
                for k, q in zip(fq["k"], fq["qlike"], strict=True):
                    mlflow.log_metric("qlike_fold", float(q), step=int(k))
        with tempfile.TemporaryDirectory() as d:
            for tname, df in (tables or {}).items():
                path = Path(d) / f"{tname}.csv"
                df.to_csv(path, index=False)
                mlflow.log_artifact(str(path), artifact_path="tables")
        return parent.info.run_id


def log_report(
    *,
    experiment: str,
    model: str,
    role: str,
    lineage: Lineage,
    params: Mapping[str, str],
    metrics: Mapping[str, float],
    n_folds: int,
    run_kind: str,
    suffix: str,
    tables: Mapping[str, pd.DataFrame] | None = None,
    extra_tags: Mapping[str, str] | None = None,
) -> str:
    """Một run báo cáo (vd. kiểm định T063): không fit mô hình, chỉ ghi số đo + bảng; tag ``fold = all``.

    Tag lineage kiểm bằng ``validate_tags`` trước khi mở run, như :func:`log_walk_forward`.
    """
    import mlflow

    tags = {**lineage.tags(ALL_FOLDS), "role": role, "model": model, "run_kind": run_kind, **(extra_tags or {})}
    tags |= {f"lib.{k}": v for k, v in library_versions().items()}
    validate_tags(tags, folds=n_folds)
    exp = mlflow.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else mlflow.create_experiment(experiment)
    name = run_name(model, lineage.feature_set_version) + f"-{suffix}"
    with mlflow.start_run(experiment_id=exp_id, run_name=name, tags=tags) as run:
        mlflow.log_params({k: str(v)[:6000] for k, v in params.items()})
        mlflow.log_metrics(_metrics(metrics))
        with tempfile.TemporaryDirectory() as d:
            for tname, df in (tables or {}).items():
                path = Path(d) / f"{tname}.csv"
                df.to_csv(path, index=False)
                mlflow.log_artifact(str(path), artifact_path="tables")
        return run.info.run_id
