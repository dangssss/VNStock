"""Bản ghi ``gold.price_predictions`` 1.1.0 và kiểm trước khi ghi (T081; ADR-0013 mục 7–8; contract T084).

- Bản ghi dạng JSON (ngày ``YYYY-MM-DD``, ``created_at`` ISO 8601 UTC): đúng dạng mà ``vnstock_batch.lake`` (Delta) và
  ``vnstock_batch.serving`` (Mongo) nhận, nên ba sink dùng chung một danh sách bản ghi.
- Kiểm hai lớp, đều đọc từ contract chứ không chép ngưỡng vào code:
  1. từng bản ghi theo JSON Schema sinh từ ``spec.schema`` (kiểu, trường bắt buộc, ``allowed_values``);
  2. cả tập theo bộ luật ``gold_price_predictions`` (khoá chính, miền ``score``, ``score`` khớp ``sigma_1d``, alias,
     ``score_rank``, point-in-time, số mã). Contract thêm luật mà code chưa có bản pandas thì báo lỗi, không bỏ qua.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator

from vnstock_common.contracts import Contract, ContractRegistry, dataset_json_schema
from vnstock_ml.contract_rules import Expression, checks, count_bad, get_check
from vnstock_ml.labels import ANNUAL

DATASET = "gold.price_predictions"
RULES = "gold_price_predictions"
TARGET = "volatility"
#: Điều kiện ``where`` duy nhất của luật ``row_count`` mà code hiểu: chỉ đếm bản phát hành, không đếm challenger.
PUBLISHED_WHERE = "model_alias in ('champion', 'fallback')"
PUBLISHED = ("champion", "fallback")


def score_domain(reg: ContractRegistry) -> tuple[float, float]:
    """Miền ``score`` (%/năm) của luật ``score_domain``."""
    p = get_check(reg, RULES, "score_domain")["params"]
    return float(p["min"]), float(p["max"])


def min_symbols(reg: ContractRegistry) -> int:
    """Số mã tối thiểu của bản phát hành (luật ``enough_symbols``, mức warn)."""
    return int(get_check(reg, RULES, "enough_symbols")["params"]["min_per_partition"])


# --- dựng ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Batch:
    """Phần chung của mọi bản ghi trong một lần chấm."""

    prediction_date: date
    feature_date: date
    feature_set_version: str
    horizon: int
    created_at: datetime
    baseline: pd.Series  # σ ngày của naive cc20, index theo mã

    def records(
        self, sigma: pd.Series, *, alias: str, model_name: str, model_version: str, run_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Một bản ghi mỗi mã có σ̂ hữu hạn (``sigma``: σ̂ ngày, index theo mã)."""
        sigma = sigma[np.isfinite(sigma)]
        rank = sigma.rank(pct=True, method="average")
        created = self.created_at.isoformat(timespec="microseconds").replace("+00:00", "Z")
        out = []
        for symbol, s in sigma.sort_index().items():
            b = self.baseline.get(symbol)
            out.append(
                {
                    "symbol": str(symbol),
                    "prediction_date": self.prediction_date.isoformat(),
                    "horizon_days": int(self.horizon),
                    "target": TARGET,
                    "score": float(s) * ANNUAL,
                    "model_name": model_name,
                    "model_version": str(model_version),
                    "created_at": created,
                    "model_alias": alias,
                    "sigma_1d": float(s),
                    "baseline_score": None if b is None or not math.isfinite(b) else float(b) * ANNUAL,
                    "score_rank": float(rank[symbol]),
                    "feature_date": self.feature_date.isoformat(),
                    "feature_set_version": self.feature_set_version,
                    "run_id": run_id,
                }
            )
        return out


# --- kiểm ------------------------------------------------------------------------------------------------------------


def schema_errors(dataset: Contract, records: Sequence[Mapping[str, Any]], limit: int = 20) -> list[str]:
    """Lỗi JSON Schema của từng bản ghi (tối đa ``limit`` dòng), validator dựng một lần."""
    v = Draft202012Validator(dataset_json_schema(dataset))
    key = dataset.spec["primary_key"]
    out: list[str] = []
    for i, r in enumerate(records):
        for e in v.iter_errors(dict(r)):
            row = "/".join(str(r.get(k)) for k in key)
            out.append(f"#{i} {row}: {'/'.join(map(str, e.path)) or '<root>'}: {e.message}")
            if len(out) >= limit:
                return out
    return out


def _score_matches_sigma(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:  # noqa: ARG001
    s = df["sigma_1d"]
    return s.isna() | ((df["score"] - s * ANNUAL).abs() <= 1e-6 * df["score"])


def _point_in_time(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:  # noqa: ARG001
    f = df["feature_date"]
    return f.isna() | (pd.to_datetime(f) <= pd.to_datetime(df["prediction_date"]))


#: Luật ``expression`` của hai bảng dự báo (theo mã, theo ngành) viết lại bằng pandas, theo tên luật.
EXPRESSIONS: dict[str, Expression] = {"score_matches_sigma": _score_matches_sigma, "point_in_time": _point_in_time}


def _small_partitions(df: pd.DataFrame, check: Mapping[str, Any]) -> tuple[int, str]:
    """Luật ``row_count``: số partition có ít dòng hơn mức tối thiểu + tên các partition đó."""
    p = check["params"]
    where = p.get("where")
    if where and where != PUBLISHED_WHERE:
        raise ValueError(f"luật {check['name']}: điều kiện where chưa hỗ trợ: {where!r}")
    counted = df[df["model_alias"].isin(PUBLISHED)] if where else df
    sizes = counted.groupby(p["partition"]).size()
    low = sizes[sizes < int(p["min_per_partition"])]
    return len(low), ", ".join(f"{k}: {v}" for k, v in low.items())


def _violations(df: pd.DataFrame, check: Mapping[str, Any]) -> tuple[int, str]:
    if check["type"] == "row_count":
        return _small_partitions(df, check)
    bad = count_bad(df, check, check.get("columns", []), EXPRESSIONS)
    if bad is None:
        raise ValueError(f"luật {check['type']} {check['name']!r} chưa có bản pandas")
    return bad, ""


def rule_results(
    reg: ContractRegistry, records: Sequence[Mapping[str, Any]], ruleset: str = RULES
) -> list[dict[str, Any]]:
    """Chấm bộ luật ``ruleset`` trên cả tập; mỗi luật một dòng ``{name, severity, ok, bad, detail}``."""
    df = pd.DataFrame(list(records))
    out = []
    for check in checks(reg, ruleset):
        bad, detail = (0, "") if df.empty else _violations(df, check)
        severity = check.get("severity", "error")
        out.append({"name": check["name"], "severity": severity, "ok": bad == 0, "bad": bad, "detail": detail})
    return out
