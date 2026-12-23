"""Bản ghi ``gold.price_predictions`` 1.1.0 và kiểm trước khi ghi (T081; ADR-0013 mục 7–8; contract T084).

- Bản ghi dạng JSON (ngày ``YYYY-MM-DD``, ``created_at`` ISO 8601 UTC): đúng dạng mà ``vnstock_batch.lake`` (Delta) và
  ``vnstock_batch.serving`` (Mongo) nhận, nên ba sink dùng chung một danh sách bản ghi.
- Kiểm hai lớp, đều đọc từ contract chứ không chép ngưỡng vào code:
  1. từng bản ghi theo JSON Schema sinh từ ``spec.schema`` (kiểu, trường bắt buộc, ``allowed_values``);
  2. cả tập theo bộ luật ``gold_price_predictions`` (khoá chính, miền ``score``, ``score`` khớp ``sigma_1d``, alias,
     ``score_rank``, point-in-time, số mã). Luật dạng ``expression`` chưa có trình đánh giá chung, nên mỗi biểu thức
     được viết lại bằng pandas theo tên; contract thêm biểu thức mới mà code chưa biết thì báo lỗi, không bỏ qua.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator

from vnstock_common.contracts import Contract, ContractRegistry, dataset_json_schema
from vnstock_ml.serving.scoring import ANNUAL

DATASET = "gold.price_predictions"
RULES = "gold_price_predictions"
FEATURE_RULES = "gold_ml_features"
TARGET = "volatility"
#: Điều kiện ``where`` duy nhất của luật ``row_count`` mà code hiểu: chỉ đếm bản phát hành, không đếm challenger.
PUBLISHED_WHERE = "model_alias in ('champion', 'fallback')"


def _rule(reg: ContractRegistry, ruleset: str, name: str) -> dict:
    checks = reg.get("QualityRuleSet", ruleset).spec["checks"]
    found = [c for c in checks if c["name"] == name]
    if len(found) != 1:
        raise KeyError(f"bộ luật {ruleset} không có đúng một luật {name!r}")
    return found[0]


def score_domain(reg: ContractRegistry) -> tuple[float, float]:
    """Miền ``score`` (%/năm) của luật ``score_domain``."""
    p = _rule(reg, RULES, "score_domain")["params"]
    return float(p["min"]), float(p["max"])


def min_symbols(reg: ContractRegistry) -> int:
    """Số mã tối thiểu của bản phát hành (luật ``enough_symbols``, mức warn)."""
    return int(_rule(reg, RULES, "enough_symbols")["params"]["min_per_partition"])


def core_features(reg: ContractRegistry) -> tuple[str, ...]:
    """Feature lõi phải có ở mọi dòng universe (luật ``universe_core_features`` của ``gold_ml_features``)."""
    cols = _rule(reg, FEATURE_RULES, "universe_core_features")["columns"]
    return tuple(c for c in cols if c != "in_universe")


def build(
    sigma: pd.Series,
    baseline: pd.Series,
    *,
    alias: str,
    model_name: str,
    model_version: str,
    run_id: str | None,
    prediction_date: date,
    feature_date: date,
    feature_set_version: str,
    horizon: int,
    created_at: datetime,
) -> list[dict[str, Any]]:
    """Một bản ghi mỗi mã. ``sigma`` và ``baseline`` (σ ngày của ``cc20``) đánh index theo mã."""
    sigma = sigma[np.isfinite(sigma)]
    rank = sigma.rank(pct=True, method="average")
    created = created_at.isoformat(timespec="microseconds").replace("+00:00", "Z")
    out = []
    for sym, s in sigma.sort_index().items():
        b = baseline.get(sym)
        out.append(
            {
                "symbol": str(sym),
                "prediction_date": prediction_date.isoformat(),
                "horizon_days": int(horizon),
                "target": TARGET,
                "score": float(s) * ANNUAL,
                "model_name": model_name,
                "model_version": str(model_version),
                "created_at": created,
                "model_alias": alias,
                "sigma_1d": float(s),
                "baseline_score": None if b is None or not math.isfinite(b) else float(b) * ANNUAL,
                "score_rank": float(rank[sym]),
                "feature_date": feature_date.isoformat(),
                "feature_set_version": feature_set_version,
                "run_id": run_id,
            }
        )
    return out


def schema_errors(dataset: Contract, records: Sequence[Mapping[str, Any]], limit: int = 20) -> list[str]:
    """Lỗi JSON Schema của từng bản ghi (tối đa ``limit`` dòng), validator dựng một lần."""
    v = Draft202012Validator(dataset_json_schema(dataset))
    out: list[str] = []
    for i, r in enumerate(records):
        for e in v.iter_errors(dict(r)):
            out.append(
                f"#{i} {r.get('symbol')}/{r.get('model_alias')}: {'/'.join(map(str, e.path)) or '<root>'}: {e.message}"
            )
            if len(out) >= limit:
                return out
    return out


def _expr_score_matches_sigma(df: pd.DataFrame) -> pd.Series:
    s = df["sigma_1d"]
    return s.isna() | ((df["score"] - s * ANNUAL).abs() <= 1e-6 * df["score"])


def _expr_point_in_time(df: pd.DataFrame) -> pd.Series:
    f = df["feature_date"]
    return f.isna() | (pd.to_datetime(f) <= pd.to_datetime(df["prediction_date"]))


#: Luật ``expression`` của ``gold_price_predictions`` viết lại bằng pandas (theo tên luật).
EXPRESSIONS = {"score_matches_sigma": _expr_score_matches_sigma, "point_in_time": _expr_point_in_time}


def rule_results(reg: ContractRegistry, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Chấm bộ luật ``gold_price_predictions`` trên cả tập; mỗi luật một dòng ``{name, severity, ok, bad, detail}``."""
    df = pd.DataFrame(list(records))
    out = []
    for chk in reg.get("QualityRuleSet", RULES).spec["checks"]:
        name, typ, cols = chk["name"], chk["type"], chk.get("columns", [])
        p = chk.get("params") or {}
        detail = ""
        if df.empty:
            bad = 0
        elif typ == "unique":
            bad = int(df.duplicated(subset=cols).sum())
        elif typ == "not_null":
            bad = int(df[cols].isna().any(axis=1).sum())
        elif typ == "range":
            v = df[cols].astype("float64")
            bad = int(((v < p.get("min", -np.inf)) | (v > p.get("max", np.inf))).any(axis=1).sum())
        elif typ == "accepted_values":
            v = df[cols[0]]
            bad = int((v.notna() & ~v.isin(p["values"])).sum())
        elif typ == "row_count":
            where = p.get("where")
            if where and where != PUBLISHED_WHERE:
                raise ValueError(f"luật {name}: điều kiện where chưa hỗ trợ: {where!r}")
            sub = df[df["model_alias"].isin(("champion", "fallback"))] if where else df
            counts = sub.groupby(p["partition"]).size()
            low = counts[counts < int(p["min_per_partition"])]
            bad = len(low)
            detail = ", ".join(f"{k}: {v}" for k, v in low.items())
        elif typ == "expression":
            if name not in EXPRESSIONS:
                raise ValueError(f"luật expression {name!r} của {RULES} chưa có bản pandas trong records.EXPRESSIONS")
            bad = int((~EXPRESSIONS[name](df)).sum())
        else:
            raise ValueError(f"loại luật {typ!r} ({name}) chưa hỗ trợ")
        out.append(
            {"name": name, "severity": chk.get("severity", "error"), "ok": bad == 0, "bad": bad, "detail": detail}
        )
    return out
