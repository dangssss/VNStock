"""Bộ luật ``gold_ml_features`` chấm bằng pandas trên một phiên (T082): predict kiểm feature lõi, monitor chấm cả bộ.

``row_count`` và ``freshness`` không chấm ở đây: số mã nằm ở lớp nghiệp vụ của monitor (``n_scored``), độ tươi ở
``freshness_sessions`` so với lịch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from vnstock_common.contracts import ContractRegistry
from vnstock_ml.contract_rules import Expression, checks, count_bad, get_check

RULES = "gold_ml_features"
SKIPPED = ("row_count", "freshness")
CORE_RULE = "universe_core_features"


def _core(cols: Sequence[str]) -> list[str]:
    return [c for c in cols if c != "in_universe"]


def core_features(reg: ContractRegistry) -> tuple[str, ...]:
    """Feature lõi phải có ở mọi dòng universe (luật ``universe_core_features``)."""
    return tuple(_core(get_check(reg, RULES, CORE_RULE)["columns"]))


def _universe_core_features(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    return ~df["in_universe"].astype(bool) | df[_core(cols)].notna().all(axis=1)


def _hit_null_iff_no_band(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:  # noqa: ARG001
    no_band = df["ex_code"].isna() | (df["ex_code"] == 2)
    return (df["hit_up"].isna() == no_band) & (df["hit_dn"].isna() == df["hit_up"].isna())


#: Luật ``expression`` của bộ luật viết lại bằng pandas (theo tên luật).
EXPRESSIONS: dict[str, Expression] = {
    CORE_RULE: _universe_core_features,
    "hit_null_iff_no_band": _hit_null_iff_no_band,
}


def _count(df: pd.DataFrame, check: Mapping[str, Any]) -> tuple[int | None, str]:
    """(Số vi phạm, ghi chú); ``None`` khi chưa chấm được."""
    cols = check.get("columns", [])
    present = [c for c in cols if c in df.columns]
    absent = [c for c in cols if c not in df.columns]
    is_expression = check["type"] == "expression"
    # cột chỉ có ở bảng gold.ml_features (feature_set_version, computed_at): chấm trên phần còn lại
    note = f"bỏ cột không có trên frame của monitor: {', '.join(absent)}" if absent else ""
    if not present and not is_expression:
        return None, note
    bad = None if is_expression and absent else count_bad(df, check, present, EXPRESSIONS)
    return bad, note if bad is not None else f"luật {check['type']} {check['name']!r} chưa có bản pandas"


def rule_results(reg: ContractRegistry, df: pd.DataFrame) -> list[dict[str, Any]]:
    """Một dòng mỗi luật: ``{name, type, severity, bad, rows, detail}``; ``bad = None`` khi chưa chấm được."""
    out = []
    for check in checks(reg, RULES):
        if check["type"] in SKIPPED:
            continue
        bad, detail = _count(df, check)
        severity = check.get("severity", "error")
        out.append({"name": check["name"], "type": check["type"], "severity": severity, "bad": bad, "rows": len(df),
                    "detail": detail})  # fmt: skip
    return out
