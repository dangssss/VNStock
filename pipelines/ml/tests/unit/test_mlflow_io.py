"""T054 — run walk-forward ghi đủ trường: tag lineage, params, metric từng fold, version thư viện, model signature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vnstock_ml.modeling.baselines import HarSpec
from vnstock_ml.modeling.har_model import HarModel
from vnstock_ml.tracking import validate_tags
from vnstock_ml.tracking.mlflow_io import Lineage, library_versions, log_tuning, log_walk_forward

LIN = Lineage("sha256:" + "a" * 64, "v1-01f8bd04", "b" * 40)


@pytest.fixture
def mlflow_tmp(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # experiment do code tự tạo để artifact ở ./mlruns của thư mục hiện hành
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


def test_run_tinh_chinh(mlflow_tmp):
    """T061: run cha + một run con mỗi cấu hình; tag lineage đủ, tham số và QLIKE từng fold (step = k) ở run con."""
    mlflow = mlflow_tmp
    trials = pd.DataFrame(
        {
            "config": ["cfg00", "cfg01"],
            "rank": [2, 1],
            "param.lgbm.num_leaves": [63, 15],
            "param.lgbm.learning_rate": [0.05, 0.02],
            "qlike": [0.63, 0.62],
            "skill_qlike_vs_incumbent": [0.0, 0.016],
            "dm_p_vs_incumbent": [np.nan, 0.04],
        }
    )
    fq = pd.DataFrame(
        {"config": ["cfg00", "cfg00", "cfg01", "cfg01"], "k": [1, 0, 0, 1], "qlike": [0.6, 0.66, 0.6, 0.64]}
    )
    rid = log_tuning(
        experiment="t054",
        model="lgbm",
        lineage=LIN,
        params={"tuning.rule": "qlike min"},
        trials=trials,
        fold_qlike=fq,
        summary={"best_qlike": 0.62},
        n_folds=2,
        tables={"tuning_val": trials},
        extra_tags={"selected_config": "cfg01"},
    )
    parent = mlflow.get_run(rid)
    validate_tags(parent.data.tags, folds=2)
    assert parent.data.tags["run_kind"] == "tuning" and parent.data.tags["fold"] == "all"
    assert parent.data.tags["selected_config"] == "cfg01" and parent.data.params["tuning.rule"] == "qlike min"
    exp = mlflow.get_experiment_by_name("t054")
    kids = mlflow.search_runs(
        [exp.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{rid}'", output_format="list"
    )
    by = {r.data.tags["config"]: r for r in kids}
    assert sorted(by) == ["cfg00", "cfg01"]
    for r in kids:
        validate_tags(r.data.tags, folds=2)
        assert r.data.tags["role"] == "val" and r.data.tags["run_kind"] == "tuning"
    assert by["cfg01"].data.params == {"lgbm.num_leaves": "15", "lgbm.learning_rate": "0.02"}
    assert by["cfg01"].data.metrics["rank"] == 1 and "dm_p_vs_incumbent" not in by["cfg00"].data.metrics
    hist = mlflow.MlflowClient().get_metric_history(by["cfg00"].info.run_id, "qlike_fold")
    assert sorted((m.step, m.value) for m in hist) == [(0, 0.66), (1, 0.6)]


def test_run_ablation(mlflow_tmp):
    """T062: cùng hàm với tinh chỉnh; vai test, khoá ``feature_set``, run con mang feature_set_version của bộ mình."""
    mlflow = mlflow_tmp
    trials = pd.DataFrame(
        {
            "feature_set": ["v1", "v1-pk5"],
            "qlike": [0.62, 0.63],
            "accepted": [np.nan, 0.0],
            "param.features": ["cc5,cc20,pk5", "cc5,cc20"],
            "tag.kind": ["ref", "change"],
            "tag.feature_set_version": ["v1-01f8bd04", "v1-874b95fd"],
        }
    )
    fq = pd.DataFrame({"feature_set": ["v1", "v1-pk5"], "k": [0, 0], "qlike": [0.62, 0.63]})
    kw = dict(experiment="t062", model="lgbm", lineage=LIN, params={"ablation.alpha": "0.05"}, fold_qlike=fq)
    kw |= dict(summary={"ref_qlike": 0.62}, n_folds=1, role="test", run_kind="ablation", key="feature_set")
    rid = log_tuning(trials=trials, suffix="ablation-test", **kw)
    parent = mlflow.get_run(rid)
    assert parent.info.run_name == "lgbm-v1-01f8bd04-ablation-test"
    assert parent.data.tags["role"] == "test" and parent.data.tags["run_kind"] == "ablation"
    exp = mlflow.get_experiment_by_name("t062")
    kids = mlflow.search_runs(
        [exp.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{rid}'", output_format="list"
    )
    by = {r.data.tags["feature_set"]: r for r in kids}
    assert by["v1-pk5"].data.tags["feature_set_version"] == "v1-874b95fd" and by["v1-pk5"].data.tags["kind"] == "change"
    assert by["v1-pk5"].data.params == {"features": "cc5,cc20"} and by["v1-pk5"].data.metrics["accepted"] == 0.0
    assert "accepted" not in by["v1"].data.metrics
    # tag sai định dạng ở một run con → dừng trước khi mở run nào
    bad = trials.assign(**{"tag.feature_set_version": ["v1-01f8bd04", "khong-hop-le"]})
    n_before = len(mlflow.search_runs([exp.experiment_id], output_format="list"))
    with pytest.raises(ValueError):
        log_tuning(trials=bad, suffix="ablation-test", **kw)
    assert len(mlflow.search_runs([exp.experiment_id], output_format="list")) == n_before


def test_run_bao_cao_kiem_dinh(mlflow_tmp):
    """T063: một run báo cáo (không run con), tag lineage đủ, fold = all, metric + bảng."""
    from vnstock_ml.tracking.mlflow_io import log_report

    mlflow = mlflow_tmp
    t = pd.DataFrame({"model": ["lgbm"], "p": [0.001]})
    rid = log_report(
        experiment="t063",
        model="lgbm",
        role="test",
        lineage=LIN,
        params={"inference.reps": "10000"},
        metrics={"dm_p_vs_har": 0.001, "h7_accepted": 1.0, "bo_qua": float("nan")},
        n_folds=6,
        run_kind="inference",
        suffix="inference-test",
        tables={"dm": t},
        extra_tags={"mcs90": "lgbm"},
    )
    r = mlflow.get_run(rid)
    validate_tags(r.data.tags, folds=6)
    assert r.info.run_name == "lgbm-v1-01f8bd04-inference-test" and r.data.tags["run_kind"] == "inference"
    assert r.data.tags["fold"] == "all" and r.data.tags["mcs90"] == "lgbm"
    assert r.data.metrics == {"dm_p_vs_har": 0.001, "h7_accepted": 1.0}
    arts = [a.path for a in mlflow.MlflowClient().list_artifacts(rid, "tables")]
    assert arts == ["tables/dm.csv"]
    with pytest.raises(ValueError):
        log_report(
            **{
                **dict(experiment="t063", model="lgbm", role="test", params={}, metrics={}, n_folds=6),
                "lineage": Lineage("khong-hop-le", "v1-01f8bd04", "b" * 40),
                "run_kind": "inference",
                "suffix": "x",
            }
        )
