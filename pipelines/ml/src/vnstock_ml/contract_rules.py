"""Chấm luật của ``QualityRuleSet`` (``contracts/rules/quality``) bằng pandas; predict và monitor dùng chung.

Ngữ nghĩa giống ``vnstock_batch.quality.runner`` (bản Spark): đếm theo dòng; ``range`` và ``accepted_values`` bỏ qua ô
trống; biểu thức ra kết quả trống tính là vi phạm. Luật ``expression`` là SQL nên mỗi biểu thức được viết lại bằng
pandas theo tên luật và truyền vào qua ``expressions``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from vnstock_common.contracts import ContractRegistry

#: Nhận (bảng, các cột khai trong luật), trả ``True`` ở dòng đạt.
Expression = Callable[[pd.DataFrame, Sequence[str]], pd.Series]


def checks(reg: ContractRegistry, ruleset: str) -> list[dict[str, Any]]:
    return reg.get("QualityRuleSet", ruleset).spec["checks"]


def get_check(reg: ContractRegistry, ruleset: str, name: str) -> dict[str, Any]:
    found = [c for c in checks(reg, ruleset) if c["name"] == name]
    if len(found) != 1:
        raise KeyError(f"bộ luật {ruleset} không có đúng một luật {name!r}")
    return found[0]


def _duplicated(cells: pd.DataFrame, params: Mapping[str, Any]) -> pd.Series:  # noqa: ARG001
    return cells.duplicated()


def _missing(cells: pd.DataFrame, params: Mapping[str, Any]) -> pd.Series:  # noqa: ARG001
    return cells.isna().any(axis=1)


def _out_of_range(cells: pd.DataFrame, params: Mapping[str, Any]) -> pd.Series:
    v = cells.astype("float64")
    return ((v < params.get("min", -np.inf)) | (v > params.get("max", np.inf))).any(axis=1)


def _not_accepted(cells: pd.DataFrame, params: Mapping[str, Any]) -> pd.Series:
    return (cells.notna() & ~cells.isin(params["values"])).any(axis=1)


#: Loại luật theo dòng → cờ vi phạm của từng dòng.
_VIOLATIONS = {"unique": _duplicated, "not_null": _missing, "range": _out_of_range, "accepted_values": _not_accepted}


def count_bad(
    df: pd.DataFrame, check: Mapping[str, Any], cols: Sequence[str], expressions: Mapping[str, Expression]
) -> int | None:
    """Số dòng của ``df`` vi phạm luật ``check``; ``None`` khi loại luật hoặc biểu thức chưa có bản pandas."""
    if check["type"] == "expression":
        passes = expressions.get(check["name"])
        return None if passes is None else int((~passes(df, cols).fillna(False).astype(bool)).sum())
    violated = _VIOLATIONS.get(check["type"])
    return None if violated is None else int(violated(df[list(cols)], check.get("params") or {}).sum())
