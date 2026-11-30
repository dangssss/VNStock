import shutil
from pathlib import Path

import pytest
import yaml

from vnstock_common.contracts import dataset_json_schema, load_registry, main, record_errors
from vnstock_common.settings import repo_root

CONTRACTS = repo_root() / "contracts"


@pytest.fixture()
def tmp_contracts(tmp_path: Path) -> Path:
    dst = tmp_path / "contracts"
    shutil.copytree(CONTRACTS, dst)
    return dst


def _edit(path: Path, fn) -> None:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    fn(doc)
    path.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")


def test_repo_contracts_are_valid():
    reg = load_registry(CONTRACTS)
    assert reg.validate() == []
    assert reg.of_kind("Dataset"), "expected at least one dataset contract"


def test_cli_validate_exit_code(tmp_contracts: Path):
    assert main(["--root", str(tmp_contracts), "validate"]) == 0
    _edit(tmp_contracts / "datasets/silver/tick.yaml", lambda d: d["spec"].update(upstream=["bronze.missing"]))
    assert main(["--root", str(tmp_contracts), "validate"]) == 1


def test_unknown_owner_is_rejected(tmp_contracts: Path):
    _edit(tmp_contracts / "sources/dnse_rest.yaml", lambda d: d["metadata"].update(owner="marketing"))
    errors = load_registry(tmp_contracts).validate()
    assert any("metadata/owner" in e for e in errors)


def test_metric_dimension_must_exist(tmp_contracts: Path):
    def bad_dim(doc):
        doc["spec"]["metrics"][0]["dimensions"] = ["no_such_column"]

    _edit(tmp_contracts / "metrics/market.yaml", bad_dim)
    errors = load_registry(tmp_contracts).validate()
    assert any("no_such_column" in e for e in errors)


def test_topic_must_be_registered(tmp_contracts: Path):
    _edit(tmp_contracts / "datasets/bronze/dnse_tick.yaml", lambda d: d["spec"].update(topic="dnse.tick.v9"))
    errors = load_registry(tmp_contracts).validate()
    assert any("dnse.tick.v9" in e for e in errors)


def test_file_name_must_match_contract_name(tmp_contracts: Path):
    _edit(tmp_contracts / "datasets/gold/bars_1d.yaml", lambda d: d["metadata"].update(name="gold.bars_daily"))
    errors = load_registry(tmp_contracts).validate()
    assert any("file name convention" in e for e in errors)


def test_record_validation_against_dataset():
    ds = load_registry(CONTRACTS).dataset("silver.tick")
    good = {
        "event_id": "abc",
        "symbol": "FPT",
        "ts": "2026-11-27T02:15:00Z",
        "trade_date": "2026-11-27",
        "match_price_vnd": 46900,
        "ingest_time": "2026-11-27T02:15:00.120Z",
        "exchange": "HOSE",
        "pct_change": None,
    }
    assert record_errors(ds, good) == []
    bad = {**good, "match_price_vnd": "46.9", "exchange": "NYSE", "unexpected": 1}
    errors = record_errors(ds, bad)
    assert len(errors) == 3


def test_bronze_allows_extra_fields():
    schema = dataset_json_schema(load_registry(CONTRACTS).dataset("bronze.dnse_tick"))
    assert schema["additionalProperties"] is True
    assert "symbol" in schema["required"]


def test_field_names_cannot_use_sink_prefix(tmp_contracts: Path):
    """'_' prefix is reserved for columns the sinks add (bronze Delta ``_extra``)."""
    path = tmp_contracts / "datasets/bronze/dnse_tick.yaml"
    _edit(path, lambda d: d["spec"]["schema"].append({"name": "_extra", "type": "json", "description": "x"}))
    errors = load_registry(tmp_contracts).validate()
    assert any("_extra" in e and "does not match" in e for e in errors)


def test_es_daily_index_placeholder_must_be_a_date_column(tmp_contracts: Path):
    path = tmp_contracts / "datasets/bronze/dnse_tick.yaml"
    _edit(path, lambda d: d["spec"]["serving"][0].update(target="vnstock-tick-{symbol}"))
    errors = load_registry(tmp_contracts).validate()
    assert any("'symbol' is not a date column" in e for e in errors)
