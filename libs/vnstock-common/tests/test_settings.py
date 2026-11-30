from pathlib import Path

import pytest

from vnstock_common.settings import deep_merge, env_overrides, load_settings


def test_deep_merge_keeps_unrelated_keys():
    assert deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}}


def test_env_overrides_parse_nested_and_types():
    env = {"VNSTOCK__KAFKA__BOOTSTRAP": "kafka:29092", "VNSTOCK__SPARK__SHUFFLE_PARTITIONS": "8", "OTHER": "x"}
    assert env_overrides(env) == {"kafka": {"bootstrap": "kafka:29092"}, "spark": {"shuffle_partitions": 8}}


def test_load_settings_layers(tmp_path: Path):
    env_dir = tmp_path / "configs" / "env"
    env_dir.mkdir(parents=True)
    (env_dir / "base.yaml").write_text("kafka: {bootstrap: a, partitions: 3}\n")
    (env_dir / "dev.yaml").write_text("kafka: {bootstrap: b}\n")
    s = load_settings("dev", root=tmp_path, environ={"VNSTOCK__KAFKA__PARTITIONS": "1"})
    assert s["kafka"] == {"bootstrap": "b", "partitions": 1}
    assert s["env"] == "dev"


def test_unknown_env_fails(tmp_path: Path):
    (tmp_path / "configs" / "env").mkdir(parents=True)
    (tmp_path / "configs" / "env" / "base.yaml").write_text("{}\n")
    with pytest.raises(FileNotFoundError):
        load_settings("prod", root=tmp_path, environ={})


def test_repo_settings_load_for_every_env():
    from vnstock_common.settings import repo_root

    for path in (repo_root() / "configs" / "env").glob("*.yaml"):
        if path.stem != "base":
            s = load_settings(path.stem, environ={})
            assert s["kafka"]["bootstrap"], path
