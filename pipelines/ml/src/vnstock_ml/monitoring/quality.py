"""Lớp chất lượng dữ liệu của monitor: bộ luật ``gold_ml_features`` chấm bằng pandas trên phiên vừa chấm (T082).

Ngữ nghĩa giống ``vnstock_batch.quality.runner`` (bản Spark): ``range``/``accepted_values`` bỏ qua ô trống,
``expression`` viết lại bằng pandas theo tên luật. ``row_count`` và ``freshness`` không chấm ở đây: số mã nằm ở lớp
nghiệp vụ (``n_scored``), độ tươi ở ``freshness_sessions`` so với lịch.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from vnstock_common.contracts import ContractRegistry

FEATURE_RULES = "gold_ml_features"
SKIPPED = ("row_count", "freshness")


def _universe_core_features(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    core = [c for c in cols if c != "in_universe"]
    return ~df["in_universe"].astype(bool) | df[core].notna().all(axis=1)


def _hit_null_iff_no_band(df: pd.DataFrame, cols: list[str]) -> pd.Series:  # noqa: ARG001
    no_band = df["ex_code"].isna() | (df["ex_code"] == 2)
    return (df["hit_up"].isna() == no_band) & (df["hit_dn"].isna() == df["hit_up"].isna())


#: Luật ``expression`` của ``gold_ml_features`` viết lại bằng pandas (theo tên luật).
EXPRESSIONS: dict[str, Callable[[pd.DataFrame, list[str]], pd.Series]] = {
    "universe_core_features": _universe_core_features,
    "hit_null_iff_no_band": _hit_null_iff_no_band,
}


def feature_rule_results(reg: ContractRegistry, df: pd.DataFrame) -> list[dict]:
    """Một dòng mỗi luật: ``{name, type, severity, bad, rows, detail}``; ``bad = None`` khi chưa chấm được."""
    out = []
    for chk in reg.get("QualityRuleSet", FEATURE_RULES).spec["checks"]:
        name, typ, cols = chk["name"], chk["type"], list(chk.get("columns", []))
        if typ in SKIPPED:
            continue
        p = chk.get("params") or {}
        bad: int | None
        detail = ""
        absent = [c for c in cols if c not in df.columns]
        if absent:  # cột chỉ có ở bảng gold.ml_features (feature_set_version, computed_at): chấm trên phần còn lại
            cols = [c for c in cols if c in df.columns]
            detail = f"bỏ cột không có trên frame của monitor: {', '.join(absent)}"
        if not cols and typ != "expression":
            bad = None
        elif typ == "unique":
            bad = int(df.duplicated(subset=cols).sum())
        elif typ == "range":
            v = df[cols].astype("float64")
            bad = int(((v < p.get("min", -np.inf)) | (v > p.get("max", np.inf))).any(axis=1).sum())
        elif typ == "accepted_values":
            bad = int(sum((df[c].notna() & ~df[c].isin(p["values"])).sum() for c in cols))
        elif typ == "not_null":
            bad = int(df[cols].isna().any(axis=1).sum())
        elif typ == "expression" and name in EXPRESSIONS and not absent:
            bad = int((~EXPRESSIONS[name](df, cols).fillna(False).astype(bool)).sum())
        else:
            bad, detail = None, f"luật {typ} {name!r} chưa có bản pandas"
        out.append(
            {
                "name": name,
                "type": typ,
                "severity": chk.get("severity", "error"),
                "bad": bad,
                "rows": len(df),
                "detail": detail,
            }
        )
    return out
