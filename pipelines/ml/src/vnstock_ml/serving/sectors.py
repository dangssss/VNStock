"""Dự báo theo ngành ``gold.sector_predictions`` 1.0.0, gộp từ bản phát hành theo mã.

Điểm của ngành là trung bình đều ``score`` của các mã được chấm, cùng cách nhóm tính ``sector_volatility_20d``. Cách gộp
khác đã đo và lý do không dùng: log 2026-12-24-ml-sector-forecast mục 1.2.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from vnstock_common.contracts import ContractRegistry
from vnstock_ml.config import MLConfig
from vnstock_ml.contract_rules import get_check
from vnstock_ml.lake import lake_table

log = logging.getLogger(__name__)

DATASET = "gold.sector_predictions"
RULES = "gold_sector_predictions"
SECTOR_MAP = "silver.sector_map"
#: Trường giống nhau ở mọi dòng của bản phát hành, chép nguyên sang dòng theo ngành.
RELEASE_FIELDS = (
    "prediction_date",
    "horizon_days",
    "target",
    "model_name",
    "model_version",
    "model_alias",
    "run_id",
    "feature_date",
    "feature_set_version",
    "created_at",
)


def min_symbols(reg: ContractRegistry) -> int:
    """Số mã được chấm tối thiểu của một ngành (luật ``enough_members``)."""
    return int(get_check(reg, RULES, "enough_members")["params"]["min"])


def load_sector_map(cfg: MLConfig, settings: Mapping, reg: ContractRegistry) -> dict[str, str]:
    """Mã → ngành. Không đọc được thì trả bảng rỗng: thiếu phần ngành không được chặn dự báo theo mã."""
    columns, path = ["symbol", "sector"], cfg.prediction.sector_map
    try:
        if path is not None:
            table = pd.read_parquet(path, columns=columns)
        else:
            from vnstock_batch.lake import read_table

            uri, options = lake_table(settings, reg.dataset(SECTOR_MAP))
            table = read_table(uri, options, columns=columns).to_pandas()
    except Exception as e:  # noqa: BLE001 — ổ mạng, Delta, file thiếu: lỗi nào cũng chỉ bỏ phần ngành
        log.warning("không đọc được %s, bỏ dự báo theo ngành: %s: %s", SECTOR_MAP, type(e).__name__, e)
        return {}
    return dict(zip(table["symbol"], table["sector"], strict=True))


def sector_records(
    release: Sequence[Mapping[str, Any]], sector_of: Mapping[str, str], minimum: int
) -> list[dict[str, Any]]:
    """Một dòng mỗi ngành có từ ``minimum`` mã trong ``release`` (bản phát hành theo mã của một lần chạy)."""
    df = pd.DataFrame(list(release), columns=["symbol", "score", "baseline_score"])
    out = []
    for sector, stocks in df.groupby(df["symbol"].map(sector_of), sort=True):
        if len(stocks) < minimum:
            continue
        # skipna=False: một mã thiếu mốc so thì ngành không có mốc, thay vì so hai nhóm mã khác nhau
        mean = stocks[["score", "baseline_score"]].astype("float64").mean(skipna=False)
        out.append(
            {
                "sector": sector,
                "score": float(mean["score"]),
                "baseline_score": None if pd.isna(mean["baseline_score"]) else float(mean["baseline_score"]),
                "n_symbols": len(stocks),
                **{name: release[0][name] for name in RELEASE_FIELDS},
            }
        )
    return out
