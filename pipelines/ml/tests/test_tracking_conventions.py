"""Quy ước MLflow (T006): tag bắt buộc, tên run, tên experiment/model khớp configs/env/base.yaml."""

from __future__ import annotations

import pytest

from vnstock_common.settings import load_settings
from vnstock_ml.tracking import (
    ALL_FOLDS,
    REQUIRED_TAGS,
    experiment_name,
    git_commit,
    registered_model_name,
    run_name,
    validate_tags,
)

GOOD = {
    "data_version": "sha256:" + "a" * 64,
    "feature_set_version": "v1",
    "git_commit": "0123456789abcdef0123456789abcdef01234567",
    "fold": ALL_FOLDS,
}


def test_names_come_from_base_yaml():
    s = load_settings(env="dev", environ={})
    assert experiment_name(s) == "vnstock-volatility"
    assert registered_model_name(s) == "vnstock-volatility"


def test_run_name_parent_and_child():
    assert run_name("lgbm", "v1") == "lgbm-v1"
    assert run_name("har_log", "v1", 3) == "har_log-v1-fold3"
    with pytest.raises(ValueError):
        run_name("LightGBM", "v1")


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"fold": "5"},
        {"data_version": "delta:gold.bars_1d@v42"},
        {"feature_set_version": "v1-3f2a9c1b"},
        {"git_commit": GOOD["git_commit"] + "-dirty"},
    ],
)
def test_valid_tags_pass(override):
    validate_tags({**GOOD, **override}, folds=6)


@pytest.mark.parametrize("missing", REQUIRED_TAGS)
def test_each_required_tag_is_enforced(missing):
    tags = {k: v for k, v in GOOD.items() if k != missing}
    with pytest.raises(ValueError, match=f"thiếu tag {missing}"):
        validate_tags(tags, folds=6)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("fold", "6"),  # 6 fold → 0…5
        ("fold", "-1"),
        ("data_version", "abc"),
        ("data_version", "sha256:" + "a" * 63),
        ("feature_set_version", "1"),
        ("git_commit", "unknown"),
    ],
)
def test_bad_format_is_rejected(key, value):
    with pytest.raises(ValueError, match=key):
        validate_tags({**GOOD, key: value}, folds=6)


def test_git_commit_prefers_env(monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", GOOD["git_commit"])
    assert git_commit() == GOOD["git_commit"]


def test_git_commit_from_repo_has_valid_format(monkeypatch):
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    try:
        sha = git_commit()
    except RuntimeError:
        pytest.skip("không chạy trong git checkout")
    validate_tags({**GOOD, "git_commit": sha}, folds=6)


def test_runs_logged_to_mlflow_carry_required_tags(tmp_path):
    """Một walk-forward giả (cha + 2 fold) ghi vào tracking store SQLite tạm: mọi run đủ tag và tìm được theo tag."""
    mlflow = pytest.importorskip("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    exp_id = mlflow.create_experiment("vnstock-volatility", artifact_location=(tmp_path / "art").as_uri())
    with mlflow.start_run(experiment_id=exp_id, run_name=run_name("naive", "v1"), tags=GOOD) as parent:
        for k in range(2):
            tags = {**GOOD, "fold": str(k)}
            validate_tags(tags, folds=2)
            with mlflow.start_run(experiment_id=exp_id, run_name=run_name("naive", "v1", k), tags=tags, nested=True):
                mlflow.log_metric("qlike", 0.8 - 0.01 * k)
    runs = mlflow.search_runs([exp_id], filter_string="tags.feature_set_version = 'v1'", output_format="list")
    assert len(runs) == 3
    for r in runs:
        validate_tags(r.data.tags, folds=2)
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id]
    assert sorted(r.data.tags["fold"] for r in children) == ["0", "1"]
