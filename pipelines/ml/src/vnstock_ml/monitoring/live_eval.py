"""Hiệu năng trên nhãn trễ và luật cảnh báo kết hợp (T082; ADR-0013 mục 9; notebook MLOps tham chiếu §31).

Dự báo của ``feature_date`` d chỉ có nhãn sau H phiên (RV 5 phiên sau d, ``make_labels``). Mỗi lần chạy lấy
``window`` ``feature_date`` gần nhất đã có nhãn trong prediction log, tính từng alias đã ghi và naive
(``baseline_score`` của chính dòng đó). QLIKE là trung bình của trung bình từng ngày (mỗi ngày nặng như nhau, như
số liệu ở log T082 mục 1.6).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.labels import ANNUAL
from vnstock_ml.modeling.metrics import qlike
from vnstock_ml.monitoring.report import ALERT, OK, UNKNOWN, Metric, finite, grade
from vnstock_ml.serving.records import PUBLISHED

ALIASES = ("champion", "challenger", "fallback")
LOG_COLUMNS = (
    "symbol",
    "prediction_date",
    "feature_date",
    "model_alias",
    "model_version",
    "sigma_1d",
    "baseline_score",
)
#: Tỉ số hiệu chỉnh Σy²/Σσ̂² trượt 20 phiên: theo dõi khi lệch quá 1,5 lần, cảnh báo khi quá 2 lần (hai phía). Năm
#: val+test: HAR 0,54–1,32, LightGBM 0,65–1,51, naive 0,49–1,38 (log T082 mục 2.4) → 0 ngày HAR/LightGBM vượt 2 lần.
CALIB_WATCH, CALIB_ALERT = 1.5, 2.0


def _day(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.normalize()


def attach_labels(log: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Nối dự báo với nhãn theo ``(symbol, feature_date)``; ``y`` trống khi chưa đủ H phiên.

    Một ``(symbol, feature_date, model_alias)`` chấm nhiều lần (chạy lại với ``--date`` khác) thì giữ lần có
    ``prediction_date`` muộn nhất. Kết quả có thêm ``sigma_naive`` (σ̂ ngày của ``baseline_score``).
    """
    lg = log.loc[:, list(LOG_COLUMNS)].copy()
    lg["feature_date"], lg["prediction_date"] = _day(lg["feature_date"]), _day(lg["prediction_date"])
    lg = lg.sort_values("prediction_date").drop_duplicates(["symbol", "feature_date", "model_alias"], keep="last")
    lg["sigma_1d"] = lg["sigma_1d"].astype("float64")
    lg["sigma_naive"] = lg["baseline_score"].astype("float64") / ANNUAL
    lab = labels.loc[:, ["symbol", "trade_date", "y"]].rename(columns={"trade_date": "feature_date"})
    lab["feature_date"], lab["y"] = _day(lab["feature_date"]), lab["y"].astype("float64")
    return lg.merge(lab, on=["symbol", "feature_date"], how="left")


def _mean_qlike(rows: pd.DataFrame, sigma: str) -> float:
    loss = pd.Series(qlike(rows["y"], rows[sigma]), index=rows.index)
    return float(loss.groupby(rows["feature_date"]).mean().mean())


@dataclass(frozen=True)
class _Window:
    """Các dòng đã có nhãn của ``size`` ``feature_date`` gần nhất."""

    rows: pd.DataFrame
    size: int
    complete: bool  # đủ ``size`` phiên

    @classmethod
    def last(cls, labelled: pd.DataFrame, size: int) -> _Window:
        have = labelled[np.isfinite(labelled["y"])]
        days = sorted(have["feature_date"].unique())[-size:]
        return cls(have[have["feature_date"].isin(days)], size, len(days) >= size)

    def of(self, alias: str) -> pd.DataFrame:
        return self.rows[self.rows["model_alias"] == alias]

    def metric(
        self,
        name: str,
        subject: str,
        value: float | None,
        rows: pd.DataFrame,
        *,
        status: str | None = None,
        watch: float | None = None,
        alert: float | None = None,
        **details: Any,
    ) -> Metric:
        """Chỉ số tính trên ``rows``. Chưa đủ cửa sổ hoặc không có số thì ``unknown``; ``status``: trạng thái khi đủ."""
        day = rows["feature_date"]
        versions = [] if subject == "naive" else sorted({str(v) for v in rows["model_version"].dropna()})
        return Metric(
            "performance",
            name,
            subject,
            value,
            (status or OK) if self.complete and finite(value) else UNKNOWN,
            watch,
            alert,
            window_sessions=self.size,
            model_version=versions[-1] if versions else None,
            details={
                "n_dates": int(day.nunique()),
                "n_obs": len(rows),
                "first_feature_date": day.min().date().isoformat() if len(rows) else None,
                "last_feature_date": day.max().date().isoformat() if len(rows) else None,
                "versions": versions,
                "complete": self.complete,
                **details,
            },
        )


def _errors(w: _Window, subject: str, rows: pd.DataFrame, sigma: str) -> list[Metric]:
    """QLIKE, MAE và tỉ số hiệu chỉnh của cột dự báo ``sigma``."""
    if rows.empty:
        names = ("qlike_20", "mae_20", "calib_ratio_20")
        return [w.metric(name, subject, None, rows, reason="chưa có dự báo đủ nhãn") for name in names]
    y, h = rows["y"], rows[sigma]
    mae = float((y - h).abs().mean() * ANNUAL)
    ratio = float((y.to_numpy() ** 2).sum() / (h.to_numpy() ** 2).sum())
    off = max(ratio, 1 / ratio) if ratio > 0 else None  # lệch bao nhiêu lần, bất kể phía nào
    return [
        w.metric("qlike_20", subject, _mean_qlike(rows, sigma), rows),
        w.metric("mae_20", subject, mae, rows, unit="điểm % năm hoá (cùng đơn vị score)"),
        w.metric("calib_ratio_20", subject, ratio, rows, status=grade(off, CALIB_WATCH, CALIB_ALERT),
                 watch=CALIB_WATCH, alert=CALIB_ALERT, rule="Σy²/Σσ̂²; xét max(r, 1/r) với hai ngưỡng"),
    ]  # fmt: skip


def _skill_vs_naive(w: _Window, rows: pd.DataFrame, min_skill: float) -> Metric:
    limits = {"watch": min_skill, "alert": 0.0}
    if rows.empty:
        return w.metric("skill_20", "champion", None, rows, reason="chưa có dự báo champion đủ nhãn", **limits)
    q_model, q_naive = _mean_qlike(rows, "sigma_1d"), _mean_qlike(rows, "sigma_naive")
    skill = 1 - q_model / q_naive
    status = grade(skill, min_skill, 0.0, lower_is_worse=True)
    return w.metric("skill_20", "champion", skill, rows, status=status, qlike_model=q_model, qlike_naive=q_naive,
                    **limits)  # fmt: skip


def _skill_vs_champion(w: _Window, rows: pd.DataFrame) -> Metric:
    """Challenger so với champion trên đúng các ô cả hai cùng chấm."""
    champ = w.of("champion")[["symbol", "feature_date", "sigma_1d"]]
    both = rows.merge(champ, on=["symbol", "feature_date"], suffixes=("", "_champ"))
    skill = None if both.empty else 1 - _mean_qlike(both, "sigma_1d") / _mean_qlike(both, "sigma_1d_champ")
    use = "bằng chứng promote: chấm bóng ≥ 2 tuần (ADR-0013 mục 11)"
    return w.metric("skill_vs_champion_20", "challenger", skill, rows if both.empty else both, use=use)


def performance(labelled: pd.DataFrame, window: int, *, min_skill: float) -> list[Metric]:
    """Chỉ số trượt ``window`` phiên có nhãn. Chưa đủ ``window`` phiên thì vẫn ghi số, ``status = unknown``."""
    w = _Window.last(labelled, window)
    logged = set(labelled["model_alias"])
    out: list[Metric] = []
    for alias in ALIASES:
        rows = w.of(alias)
        if alias == "champion" or alias in logged:
            out += _errors(w, alias, rows, "sigma_1d")
        if alias == "champion":
            out.append(_skill_vs_naive(w, rows, min_skill))
        if alias == "challenger" and not rows.empty:
            out.append(_skill_vs_champion(w, rows))
    return out + _errors(w, "naive", w.rows[w.rows["model_alias"].isin(PUBLISHED)], "sigma_naive")


def ml_alert(metrics: Iterable[Metric], *, psi_alert: float, min_skill: float) -> Metric:
    """Luật kết hợp (log T082 mục 1.6): (1) skill_20 champion < 0; (2) PSI score > psi_alert và skill_20 < min_skill.

    Drift một mình không bao giờ cảnh báo. Chưa có skill_20 đủ cửa sổ thì ``unknown``.
    """
    by_key = {(m.layer, m.metric, m.subject): m for m in metrics}
    skill = by_key.get(("performance", "skill_20", "champion"))
    psi_score = by_key.get(("drift", "psi", "score"))
    sk = skill.value if skill and skill.status != UNKNOWN else None
    ps = psi_score.value if psi_score else None
    rules: list[str] = []
    details = {"skill_20": sk, "psi_score": ps, "psi_alert": psi_alert, "min_skill": min_skill, "rules": rules}
    if sk is None:
        details["reason"] = "chưa có skill_20 của champion trên đủ cửa sổ"
        return Metric("performance", "ml_alert", "champion", None, UNKNOWN, details=details)
    if sk < 0:
        rules.append("skill_20 < 0: champion kém hơn naive (bản fallback sẽ thay nó)")
    if ps is not None and ps > psi_alert and sk < min_skill:
        rules.append(f"PSI score > {psi_alert} và skill_20 < {min_skill}")
    return Metric(
        "performance",
        "ml_alert",
        "champion",
        float(bool(rules)),
        ALERT if rules else OK,
        threshold_alert=0.0,
        details=details,
    )
