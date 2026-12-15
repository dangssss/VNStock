"""T054 — run walk-forward ghi đủ trường: tag lineage, params, metric từng fold, version thư viện, model signature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.modeling.baselines import HarSpec
from vnstock_ml.modeling.har_model import HarModel
from vnstock_ml.tracking import validate_tags
from vnstock_ml.tracking.mlflow_io import Lineage, library_versions, log_walk_forward

LIN = Lineage("sha256:" + "a" * 64, "v1-01f8bd04", "b" * 40)


@pytest.fixture
def mlflow_tmp(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.create_experiment("t054", artifact_location=(tmp_path / "art").as_uri())
    yield mlflow
    mlflow.set_tracking_uri(None)


def test_run_du_truong(mlflow_tmp):
    mlflow = mlflow_tmp
    spec = HarSpec("log", True, False, 1000)
    model = HarModel(spec, np.array([-0.9, 0.2, 0.3, 0.3]), 1.9, 1e-3, "2026-12-03")
    x = pd.DataFrame({"cc5": [0.02, 0.03, 0.01], "cc20": [0.02, 0.025, 0.012], "cc60": [0.021, 0.02, 0.015]})
    folds = pd.DataFrame({"k": [0, 1], "qlike": [0.70, 0.66], "mae": [0.011, 0.010]})
    rid = log_walk_forward(
        experiment="t054",
        model="harlog",
        role="val",
        lineage=LIN,
        params={"training.folds": "6", **spec.params()},
        fold_metrics=folds,
        summary={"qlike": 0.68, "skill_qlike_vs_naive": 0.15},
        tables={"by_fold": folds},
        python_model=model,
        input_example=x,
    )
    parent = mlflow.get_run(rid)
    validate_tags(parent.data.tags, folds=2)
    assert parent.data.tags["fold"] == "all" and parent.data.tags["role"] == "val"
    assert parent.data.tags["lib.numpy"] == library_versions()["numpy"]
    assert parent.data.params["har.window"] == "1000"
    assert parent.data.metrics["skill_qlike_vs_naive"] == pytest.approx(0.15)
    exp = mlflow.get_experiment_by_name("t054")
    kids = mlflow.search_runs(
        [exp.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{rid}'", output_format="list"
    )
    assert sorted(r.data.tags["fold"] for r in kids) == ["0", "1"]
    for r in kids:
        validate_tags(r.data.tags, folds=2)
        assert "qlike" in r.data.metrics and "k" not in r.data.metrics
    # model có signature và chấm lại ra đúng số
    info = mlflow.models.get_model_info(f"runs:/{rid}/harlog-val")
    assert info.signature is not None
    assert [c.name for c in info.signature.inputs.inputs] == ["cc5", "cc20", "cc60"]
    loaded = mlflow.pyfunc.load_model(f"runs:/{rid}/harlog-val")
    np.testing.assert_allclose(np.asarray(loaded.predict(x)), model.predict(None, x))


def test_thieu_lineage_thi_khong_mo_run(mlflow_tmp):
    bad = Lineage("sha256:123", "v1-01f8bd04", "b" * 40)
    with pytest.raises(ValueError, match="data_version"):
        log_walk_forward(
            experiment="t054",
            model="naive",
            role="val",
            lineage=bad,
            params={},
            fold_metrics=pd.DataFrame({"k": [0], "qlike": [0.8]}),
            summary={},
        )
    assert mlflow_tmp.search_runs(experiment_names=["t054"], output_format="list") == []
