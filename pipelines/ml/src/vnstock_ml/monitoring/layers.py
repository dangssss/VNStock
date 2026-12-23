"""Bốn lớp chỉ số tính trên ngày được đo: hệ thống, chất lượng dữ liệu, drift, nghiệp vụ (T082; ADR-0013 mục 9).

Lớp thứ năm (hiệu năng trên nhãn trễ) ở :mod:`vnstock_ml.monitoring.live_eval`.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from vnstock_common.contracts import ContractRegistry
from vnstock_ml.config import MLConfig
from vnstock_ml.data import TradingCalendar
from vnstock_ml.features import FEATURES_V1
from vnstock_ml.features.rules import core_features, rule_results
from vnstock_ml.monitoring.psi import psi
from vnstock_ml.monitoring.reference import Reference
from vnstock_ml.monitoring.report import Metric
from vnstock_ml.serving.scoring import FALLBACK
from vnstock_ml.tracking.registry import CHAMPION


def drift(rows: pd.DataFrame, today: pd.DataFrame, score: pd.Series, ref: Reference, cfg: MLConfig, version: str):
    """PSI của 19 feature và của ``score``: ``today`` (dòng universe của phiên được chấm) so với kỳ tham chiếu."""
    g = cfg.governance.monitoring
    common = {"watch": g.psi_watch, "alert": g.psi_alert, "reference": ref.label, "model_version": version}
    past = rows.loc[ref.mask]
    out = []
    for c in FEATURES_V1:
        r = psi(past[c], today[c])
        out.append(Metric.graded("drift", "psi", c, r.value, details=r.to_details(), **common))
    if ref.score is None:
        return [*out, Metric.unknown("drift", "psi", "score", ref.error, **common)]
    r = psi(ref.score.dropna(), score.dropna())
    details = {**r.to_details(), "reference_window": ref.details}
    return [*out, Metric.graded("drift", "psi", "score", r.value, details=details, **common)]


def _missing_shares(reg: ContractRegistry, today: pd.DataFrame) -> list[Metric]:
    """Tỉ lệ thiếu của từng feature; feature lõi thiếu một dòng là cảnh báo."""
    core, n = core_features(reg), len(today)
    out = []
    for c in FEATURES_V1:
        share = float(today[c].isna().mean()) if n else None
        out.append(
            Metric.graded("data_quality", "missing_share", c, share, alert=0.0 if c in core else None,
                          details={"core": c in core, "rows": n})
        )  # fmt: skip
    return out


def _rule_violations(reg: ContractRegistry, today: pd.DataFrame) -> list[Metric]:
    """Số dòng vi phạm từng luật của ``gold_ml_features``: luật mức error thì cảnh báo, mức warn thì theo dõi."""
    out = []
    for r in rule_results(reg, today):
        level = "alert" if r["severity"] == "error" else "watch"
        details = {k: r[k] for k in ("type", "severity", "rows", "detail")}
        out.append(
            Metric.graded("data_quality", "rule_violations", r["name"], r["bad"], details=details, **{level: 0.0})
        )
    return out


def _freshness(cfg: MLConfig, feature_date: date, calendar: TradingCalendar, asof: date | None) -> Metric:
    name = ("data_quality", "freshness_sessions", "all")
    limit = float(cfg.dq.max_stale_sessions)
    if asof is None:
        return Metric.unknown(*name, "không có --asof", alert=limit)
    expected = calendar.latest_session(asof)
    details = {"feature_date": feature_date.isoformat(), "expected": str(expected), "asof": asof.isoformat()}
    return Metric.graded(*name, calendar.sessions_between(feature_date, expected), alert=limit, details=details)


def data_quality(
    reg: ContractRegistry,
    cfg: MLConfig,
    today: pd.DataFrame,
    feature_date: date,
    calendar: TradingCalendar,
    asof: date | None,
) -> list[Metric]:
    return [
        *_missing_shares(reg, today),
        *_rule_violations(reg, today),
        _freshness(cfg, feature_date, calendar, asof),
    ]


def system(manifest: dict | None, published: str) -> list[Metric]:
    """Từ manifest của predict: có phải fallback không, alias nào bị loại, số ngành có dự báo, thời gian chạy."""
    out = [
        Metric.graded("system", "published_fallback", "all", float(published == FALLBACK), alert=0.0,
                      details={"published": published})
    ]  # fmt: skip
    if manifest is None:
        reason = "không có manifest.json của predict cho ngày này"
        return [*out, Metric.unknown("system", "alias_rejected", "all", reason)]
    for alias, s in manifest.get("aliases", {}).items():
        level = "alert" if alias == CHAMPION else "watch"  # challenger bị loại không ảnh hưởng bản phát hành
        details = {"kind": s.get("kind"), "model": s.get("model"), "reason": s.get("reason", "")}
        rejected = float(not s.get("ok", False))
        out.append(
            Metric.graded("system", "alias_rejected", alias, rejected, model_version=s.get("version"),
                          details=details, **{level: 0.0})
        )  # fmt: skip
    if sectors := manifest.get("sectors"):  # không có dòng nào: không đọc được silver.sector_map
        out.append(
            Metric.graded("system", "sector_rows", "all", sectors["rows"], watch=1.0, lower_is_worse=True,
                          details={"stocks_without_sector": sectors["stocks_without_sector"]})
        )  # fmt: skip
    details = {
        "part": "nạp model, đọc nến, chấm; không gồm ghi sink (manifest seconds_before_sinks)",
        "seconds_scoring": manifest.get("seconds_scoring"),
    }
    seconds = manifest.get("seconds_before_sinks")
    return [*out, Metric.graded("system", "task_seconds", "predict", seconds, details=details)]


def business(n_scored: int, min_symbols: int) -> list[Metric]:
    return [
        Metric.graded("business", "n_scored", "all", n_scored, alert=float(min_symbols), lower_is_worse=True,
                      details={"rule": "enough_symbols của gold_price_predictions"}),
        Metric.unknown("business", "n_ml_signal", "all", "luật ml_signal ở speed layer chưa có (T085)"),
    ]  # fmt: skip
