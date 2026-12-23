"""T084 — contract của khối ML khớp code (log 2026-12-20-ml-contracts-t084 mục 1.7).

Contract là nguồn sự thật giữa các role (ADR-0003); test này bắt chỗ code và contract đi lệch nhau: tên và thứ tự 19
feature, mã ``ex_code``, alias model, định dạng ``feature_set_version``. Cần PR contract đã merge trước nhánh ML.
"""

from __future__ import annotations

import re

import pytest

from vnstock_common.contracts import load_registry, record_errors
from vnstock_ml.features import FEATURES_V1, feature_set_version
from vnstock_ml.features.store import TABLE_COLUMNS
from vnstock_ml.features.v1 import CATEGORICAL, EX_CODE
from vnstock_ml.serving import sectors
from vnstock_ml.tracking.conventions import ALIASES


@pytest.fixture(scope="module")
def reg():
    return load_registry()


def _fields(reg, name: str) -> dict[str, dict]:
    return {f["name"]: f for f in reg.dataset(name).spec["schema"]}


def test_bang_feature_dung_ten_va_thu_tu_feature_v1(reg):
    cols = list(_fields(reg, "gold.ml_features"))
    keys = ["symbol", "trade_date", "feature_set_version", "in_universe"]
    extra = ["is_traded", "label_excluded", "after_last_bar", "source_data_version"]  # 1.1.0, T080
    assert cols == [*keys, *FEATURES_V1, *extra, "computed_at"]
    # người đọc chỉ xin các cột có trong contract (store.TABLE_COLUMNS)
    assert set(TABLE_COLUMNS) <= set(cols)


def test_ma_phan_loai_va_co_nhi_phan_khop_code(reg):
    f = _fields(reg, "gold.ml_features")
    assert CATEGORICAL == ("ex_code",)
    assert f["ex_code"]["allowed_values"] == sorted(EX_CODE.values())
    assert f["hit_up"]["allowed_values"] == f["hit_dn"]["allowed_values"] == [0, 1]
    assert not any(f[c].get("required") for c in FEATURES_V1)  # feature được để trống, có lý do trong mô tả


def test_feature_set_version_hien_tai_qua_schema_cua_bang(reg):
    fsv = feature_set_version()
    assert re.fullmatch(r"v\d+-[0-9a-f]{8}", fsv)
    row = {"symbol": "FPT", "trade_date": "2026-12-18", "feature_set_version": fsv, "in_universe": True}
    row |= {c: 0.0 for c in FEATURES_V1} | {"computed_at": "2026-12-18T16:00:00+07:00"}
    row |= {"is_traded": True, "label_excluded": False, "after_last_bar": False, "source_data_version": "sha256:ab"}
    assert record_errors(reg.dataset("gold.ml_features"), row) == []


def test_alias_cua_du_bao_khop_registry(reg):
    f = _fields(reg, "gold.price_predictions")
    challenger, champion, _previous = ALIASES
    assert set(f["model_alias"]["allowed_values"]) == {champion, challenger, "fallback"}
    assert f["score"]["unit"] == f["baseline_score"]["unit"] == "%"
    rules = reg.get("QualityRuleSet", "gold_price_predictions").spec["checks"]
    domain = next(c for c in rules if c["name"] == "score_domain")["params"]
    assert domain["min"] <= 0.001 * 252**0.5 * 100 < domain["max"]  # sàn nhãn năm hoá vẫn hợp lệ


def test_bang_theo_nganh_chep_dung_truong_cua_bang_theo_ma(reg):
    stock, sector = _fields(reg, "gold.price_predictions"), _fields(reg, sectors.DATASET)
    assert set(sector) == {"sector", "score", "baseline_score", "n_symbols", *sectors.RELEASE_FIELDS}
    assert all(sector[c]["type"] == stock[c]["type"] for c in ("score", "baseline_score", *sectors.RELEASE_FIELDS))
    assert sector["score"]["unit"] == sector["baseline_score"]["unit"] == "%"
    assert sector["model_alias"]["allowed_values"] == ["champion", "fallback"]  # không có dòng của bản chấm bóng
