"""Gộp dự báo theo ngành ``gold.sector_predictions`` (log 2026-12-24-ml-sector-forecast).

Phần tính và phần đọc bảng ngành; cả lần chạy predict kiểm ở ``test_predict.py``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from vnstock_common.contracts import load_registry
from vnstock_common.settings import load_settings
from vnstock_ml.config import load_config
from vnstock_ml.serving import records as rec
from vnstock_ml.serving import sectors as sec

SHARED = {
    "prediction_date": "2026-12-10",
    "horizon_days": 5,
    "target": "volatility",
    "model_name": "vnstock-volatility",
    "model_version": "1",
    "model_alias": "champion",
    "run_id": "run-1",
    "feature_date": "2026-12-10",
    "feature_set_version": "v1-4c9e186d",
    "created_at": "2026-12-10T10:00:00.000000Z",
}


@pytest.fixture(scope="module")
def reg():
    return load_registry()


@pytest.fixture(scope="module")
def settings():
    return load_settings("dev", environ={})


def release(scores: dict[str, float], baselines: dict[str, float | None] | None = None) -> list[dict]:
    base = baselines or scores
    return [{"symbol": s, "score": v, "baseline_score": base[s], **SHARED} for s, v in scores.items()]


BANKS = {"ACB": 10.0, "BID": 20.0, "CTG": 20.0, "MBB": 30.0, "VCB": 40.0}


# --- tính ------------------------------------------------------------------------------------------------------------


def test_diem_nganh_la_trung_binh_cac_ma(reg):
    base = {"ACB": 11.0, "BID": 12.0, "CTG": 13.0, "MBB": 14.0, "VCB": 30.0}
    (row,) = sec.sector_records(release(BANKS, base), dict.fromkeys(BANKS, "Ngân hàng"), 5)
    assert row["score"] == pytest.approx(24.0)  # căn trung bình phương sai là 26,1; trung vị là 20
    assert row["baseline_score"] == pytest.approx(16.0)
    assert (row["sector"], row["n_symbols"]) == ("Ngân hàng", 5)
    assert {k: row[k] for k in SHARED} == SHARED
    assert rec.schema_errors(reg.dataset(sec.DATASET), [row]) == []
    assert all(r["ok"] for r in rec.rule_results(reg, [row], sec.RULES))


def test_nhieu_nganh_va_khong_phu_thuoc_thu_tu_ma():
    rng = np.random.default_rng(3)
    scores = {f"S{k:02d}": float(v) for k, v in enumerate(rng.uniform(5, 90, 40))}
    sector_of = {s: f"N{k % 4}" for k, s in enumerate(scores)}
    rows = sec.sector_records(release(scores), sector_of, 5)
    assert [r["sector"] for r in rows] == ["N0", "N1", "N2", "N3"]
    for r in rows:
        members = [v for s, v in scores.items() if sector_of[s] == r["sector"]]
        assert r["score"] == pytest.approx(np.mean(members)) and r["n_symbols"] == len(members) == 10
    shuffled = [release(scores)[i] for i in rng.permutation(len(scores))]
    for a, b in zip(rows, sec.sector_records(shuffled, sector_of, 5), strict=True):
        assert a["score"] == pytest.approx(b["score"]) and a["n_symbols"] == b["n_symbols"]


def test_nganh_it_ma_va_ma_khong_co_nganh_thi_bo():
    scores = BANKS | {"FPT": 25.0, "CMG": 35.0, "ZZZ": 300.0}
    sector_of = dict.fromkeys(BANKS, "Ngân hàng") | {"FPT": "Công nghệ", "CMG": "Công nghệ"}  # ZZZ không có ngành
    (row,) = sec.sector_records(release(scores), sector_of, 5)
    assert (row["sector"], row["n_symbols"]) == ("Ngân hàng", 5) and row["score"] == pytest.approx(24.0)
    assert [r["sector"] for r in sec.sector_records(release(scores), sector_of, 2)] == ["Công nghệ", "Ngân hàng"]
    assert sec.sector_records(release(scores), {}, 1) == []
    assert sec.sector_records([], sector_of, 1) == []


def test_mot_ma_thieu_moc_so_thi_de_trong_moc_cua_nganh(reg):
    """Tính mốc trên 4 mã còn lại thì ``score`` và ``baseline_score`` là của hai nhóm mã khác nhau, không so được."""
    base = {**BANKS, "VCB": None}
    (row,) = sec.sector_records(release(BANKS, base), dict.fromkeys(BANKS, "Ngân hàng"), 5)
    assert row["baseline_score"] is None and row["score"] == pytest.approx(24.0)
    assert rec.schema_errors(reg.dataset(sec.DATASET), [row]) == []


def test_luat_contract_bat_nganh_it_ma_va_trung_khoa(reg):
    minimum = sec.min_symbols(reg)
    assert minimum == 5
    (row,) = sec.sector_records(release(BANKS), dict.fromkeys(BANKS, "Ngân hàng"), minimum)
    bad = {r["name"] for r in rec.rule_results(reg, [row, {**row, "n_symbols": 4}], sec.RULES) if not r["ok"]}
    assert bad == {"pk_unique", "enough_members"}


# --- đọc bảng ngành --------------------------------------------------------------------------------------------------

MAP = pd.DataFrame({"symbol": ["ACB", "FPT"], "sector": ["Ngân hàng", "Công nghệ"], "exchange": ["HOSE", "HOSE"]})


@pytest.fixture
def cfg(settings, tmp_path):
    c = load_config(settings)
    return replace(c, prediction=replace(c.prediction, sector_map=tmp_path / "sector_map.parquet"))


def test_doc_bang_nganh_tu_parquet(cfg, settings, reg):
    MAP.to_parquet(cfg.prediction.sector_map)
    assert sec.load_sector_map(cfg, settings, reg) == {"ACB": "Ngân hàng", "FPT": "Công nghệ"}


def test_doc_bang_nganh_tu_lake(cfg, settings, reg, tmp_path, monkeypatch):
    from deltalake import write_deltalake

    write_deltalake(str(tmp_path / "silver.sector_map"), MAP)
    monkeypatch.setattr(sec, "lake_table", lambda _s, ds: (str(tmp_path / ds.name), None))
    on_lake = replace(cfg, prediction=replace(cfg.prediction, sector_map=None))
    assert sec.load_sector_map(on_lake, settings, reg) == {"ACB": "Ngân hàng", "FPT": "Công nghệ"}


@pytest.mark.parametrize("content", [None, MAP[["symbol"]]], ids=["thieu_file", "thieu_cot"])
def test_khong_doc_duoc_bang_nganh_thi_tra_rong_va_canh_bao(cfg, settings, reg, content, caplog):
    if content is not None:
        content.to_parquet(cfg.prediction.sector_map)
    assert sec.load_sector_map(cfg, settings, reg) == {}
    assert "silver.sector_map" in caplog.text
