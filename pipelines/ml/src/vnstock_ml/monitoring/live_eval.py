"""Hiệu năng trên nhãn trễ và luật cảnh báo kết hợp (T082; ADR-0013 mục 9; notebook MLOps tham chiếu §31).

Dự báo của ``feature_date`` d chỉ có nhãn sau H phiên (RV 5 phiên sau d, ``make_labels``). Mỗi lần chạy lấy
``window`` ``feature_date`` gần nhất đã có nhãn trong prediction log, tính từng alias đã ghi và naive
(``baseline_score`` của chính dòng đó). QLIKE là trung bình của trung bình từng ngày (mỗi ngày nặng như nhau, như
số liệu ở log T082 mục 1.6).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from vnstock_ml.modeling.metrics import qlike
from vnstock_ml.monitoring.report import ALERT, OK, UNKNOWN, Metric, finite, grade
from vnstock_ml.serving.scoring import ANNUAL

PUBLISHED = ("champion", "fallback")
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


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.normalize()


def attach_labels(log: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Nối dự báo với nhãn theo ``(symbol, feature_date)``; ``y`` trống khi chưa đủ H phiên.

    Một ``(symbol, feature_date, model_alias)`` chấm nhiều lần (chạy lại với ``--date`` khác) thì giữ lần có
    ``prediction_date`` muộn nhất.
    """
    lg = log.loc[:, list(LOG_COLUMNS)].copy()
    lg["feature_date"], lg["prediction_date"] = _dates(lg["feature_date"]), _dates(lg["prediction_date"])
    lg = lg.sort_values("prediction_date").drop_duplicates(["symbol", "feature_date", "model_alias"], keep="last")
    lab = labels.loc[:, ["symbol", "trade_date", "y"]].rename(columns={"trade_date": "feature_date"})
    lab["feature_date"] = _dates(lab["feature_date"])
    return lg.merge(lab, on=["symbol", "feature_date"], how="left")


def _qlike(y: pd.Series, h: pd.Series, day: pd.Series) -> float:
    return float(pd.Series(qlike(y, h), index=y.index).groupby(day).mean().mean())


def _calib(y: pd.Series, h: pd.Series) -> float:
    return float((y.to_numpy() ** 2).sum() / (h.to_numpy() ** 2).sum())


def _calib_status(r: float, complete: bool) -> str:
    if not complete or not finite(r) or r <= 0:
        return UNKNOWN
    return grade(max(r, 1 / r), CALIB_WATCH, CALIB_ALERT)


def performance(labelled: pd.DataFrame, window: int, *, min_skill: float) -> list[Metric]:
    """Chỉ số trượt ``window`` phiên có nhãn. Chưa đủ ``window`` phiên thì vẫn ghi số, ``status = unknown``."""
    have = labelled[np.isfinite(labelled["y"].astype("float64"))]
    dates = sorted(have["feature_date"].unique())[-window:]
    w = have[have["feature_date"].isin(dates)]
    complete = len(dates) >= window
    out: list[Metric] = []

    def base(subject: str, rows: pd.DataFrame) -> dict:
        d = rows["feature_date"]
        return {
            "window_sessions": window,
            "details": {
                "n_dates": int(d.nunique()),
                "n_obs": len(rows),
                "first_feature_date": d.min().date().isoformat() if len(rows) else None,
                "last_feature_date": d.max().date().isoformat() if len(rows) else None,
                "versions": sorted({str(v) for v in rows["model_version"].dropna()}) if subject != "naive" else [],
                "complete": complete,
            },
        }

    def record(layer_metric: str, subject: str, value: float | None, rows: pd.DataFrame, **kw) -> Metric:
        kw.setdefault("status", OK if complete and finite(value) else UNKNOWN)
        b = base(subject, rows)
        b["details"].update(kw.pop("extra", {}))
        vers = b["details"]["versions"]
        return Metric("performance", layer_metric, subject, value, model_version=vers[-1] if vers else None, **b, **kw)

    def losses(subject: str, rows: pd.DataFrame, sigma: pd.Series) -> None:
        if rows.empty:
            for m in ("qlike_20", "mae_20", "calib_ratio_20"):
                out.append(record(m, subject, None, rows, status=UNKNOWN, extra={"reason": "chưa có dự báo đủ nhãn"}))
            return
        y = rows["y"].astype("float64")
        out.append(record("qlike_20", subject, _qlike(y, sigma, rows["feature_date"]), rows))
        mae = float((y - sigma).abs().mean() * ANNUAL)
        out.append(record("mae_20", subject, mae, rows, extra={"unit": "điểm % năm hoá (cùng đơn vị score)"}))
        r = _calib(y, sigma)
        out.append(
            record(
                "calib_ratio_20",
                subject,
                r,
                rows,
                status=_calib_status(r, complete),
                threshold_watch=CALIB_WATCH,
                threshold_alert=CALIB_ALERT,
                extra={"rule": "Σy²/Σσ̂²; xét max(r, 1/r) với hai ngưỡng"},
            )
        )

    present = set(labelled["model_alias"].unique())
    for alias in ALIASES:
        if alias not in present and alias != "champion":
            continue
        rows = w[w["model_alias"] == alias]
        losses(alias, rows, rows["sigma_1d"].astype("float64"))
        if alias == "champion":
            if rows.empty:
                out.append(
                    record(
                        "skill_20",
                        alias,
                        None,
                        rows,
                        status=UNKNOWN,
                        threshold_watch=min_skill,
                        threshold_alert=0.0,
                        extra={"reason": "chưa có dự báo champion đủ nhãn"},
                    )
                )
            else:
                y, day = rows["y"].astype("float64"), rows["feature_date"]
                q_m = _qlike(y, rows["sigma_1d"].astype("float64"), day)
                q_n = _qlike(y, rows["baseline_score"].astype("float64") / ANNUAL, day)
                sk = 1 - q_m / q_n
                st = grade(sk, min_skill, 0.0, lower_is_worse=True) if complete else UNKNOWN
                out.append(
                    record(
                        "skill_20",
                        alias,
                        sk,
                        rows,
                        status=st,
                        threshold_watch=min_skill,
                        threshold_alert=0.0,
                        extra={"qlike_model": q_m, "qlike_naive": q_n},
                    )
                )
        if alias == "challenger" and not rows.empty:
            champ = w[w["model_alias"] == "champion"][["symbol", "feature_date", "sigma_1d"]]
            j = rows.merge(champ, on=["symbol", "feature_date"], suffixes=("", "_champ"))
            if j.empty:
                sk = None
            else:
                y, day = j["y"].astype("float64"), j["feature_date"]
                sk = 1 - _qlike(y, j["sigma_1d"].astype("float64"), day) / _qlike(
                    y, j["sigma_1d_champ"].astype("float64"), day
                )
            out.append(
                record(
                    "skill_vs_champion_20",
                    alias,
                    sk,
                    j if not j.empty else rows,
                    extra={"use": "bằng chứng promote: chấm bóng ≥ 2 tuần (ADR-0013 mục 11)"},
                )
            )

    pub = w[w["model_alias"].isin(PUBLISHED)]
    losses("naive", pub, pub["baseline_score"].astype("float64") / ANNUAL)
    return out


def ml_alert(metrics: Iterable[Metric], *, psi_alert: float, min_skill: float) -> Metric:
    """Luật kết hợp (log T082 mục 1.6): (1) skill_20 champion < 0; (2) PSI score > psi_alert và skill_20 < min_skill.

    Drift một mình không bao giờ cảnh báo. Chưa có skill_20 đủ cửa sổ thì ``unknown``.
    """
    ms = list(metrics)
    skill = next((m for m in ms if m.metric == "skill_20" and m.subject == "champion"), None)
    psi_score = next((m for m in ms if m.layer == "drift" and m.metric == "psi" and m.subject == "score"), None)
    sk = skill.value if skill and skill.status != UNKNOWN else None
    ps = psi_score.value if psi_score else None
    details = {"skill_20": sk, "psi_score": ps, "psi_alert": psi_alert, "min_skill": min_skill, "rules": []}
    if sk is None:
        details["reason"] = "chưa có skill_20 của champion trên đủ cửa sổ"
        return Metric("performance", "ml_alert", "champion", None, UNKNOWN, details=details)
    if sk < 0:
        details["rules"].append("skill_20 < 0: champion kém hơn naive (bản fallback sẽ thay nó)")
    if ps is not None and ps > psi_alert and sk < min_skill:
        details["rules"].append(f"PSI score > {psi_alert} và skill_20 < {min_skill}")
    fired = bool(details["rules"])
    return Metric(
        "performance",
        "ml_alert",
        "champion",
        float(fired),
        ALERT if fired else OK,
        threshold_alert=0.0,
        details=details,
    )
