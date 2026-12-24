"""Dòng kết quả của monitor và cách xếp trạng thái (contract ``gold.ml_monitoring``, T082).

Mỗi chỉ số là một ``Metric``; ``to_records`` đổi sang bản ghi đúng contract. Trạng thái so ``value`` với hai ngưỡng theo
nghĩa "vượt": ``> ngưỡng`` khi số lớn là xấu (PSI, tỉ lệ thiếu), ``< ngưỡng`` khi số nhỏ là xấu (skill).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

LAYERS = ("system", "data_quality", "drift", "performance", "business")
OK, WATCH, ALERT, UNKNOWN = "ok", "watch", "alert", "unknown"


def finite(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def grade(value: float | None, watch: float | None, alert: float | None, *, lower_is_worse: bool = False) -> str:
    """``ok``/``watch``/``alert``; ``unknown`` khi không có giá trị. Ngưỡng trống thì bỏ qua mức đó."""
    if not finite(value):
        return UNKNOWN
    worse = (lambda v, t: v < t) if lower_is_worse else (lambda v, t: v > t)
    if alert is not None and worse(value, alert):
        return ALERT
    if watch is not None and worse(value, watch):
        return WATCH
    return OK


@dataclass
class Metric:
    layer: str
    metric: str
    subject: str
    value: float | None
    status: str
    threshold_watch: float | None = None
    threshold_alert: float | None = None
    window_sessions: int | None = None
    reference: str | None = None
    model_version: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.layer not in LAYERS:
            raise ValueError(f"layer {self.layer!r} không thuộc {LAYERS}")
        if self.status not in (OK, WATCH, ALERT, UNKNOWN):
            raise ValueError(f"status {self.status!r}")
        self.value = float(self.value) if finite(self.value) else None

    @classmethod
    def graded(
        cls,
        layer: str,
        metric: str,
        subject: str,
        value: float | None,
        *,
        watch: float | None = None,
        alert: float | None = None,
        lower_is_worse: bool = False,
        **fields: Any,
    ) -> Metric:
        """Chỉ số có trạng thái suy từ hai ngưỡng (:func:`grade`)."""
        status = grade(value, watch, alert, lower_is_worse=lower_is_worse)
        return cls(layer, metric, subject, value, status, watch, alert, **fields)

    @classmethod
    def unknown(
        cls,
        layer: str,
        metric: str,
        subject: str,
        reason: str,
        *,
        watch: float | None = None,
        alert: float | None = None,
        **fields: Any,
    ) -> Metric:
        """Chỉ số chưa tính được, kèm lý do."""
        return cls(layer, metric, subject, None, UNKNOWN, watch, alert, details={"reason": reason}, **fields)


def to_records(
    metrics: Iterable[Metric], *, run_date: date, model_name: str, feature_set_version: str | None, created_at: datetime
) -> list[dict[str, Any]]:
    out = []
    for m in metrics:
        r: dict[str, Any] = {
            "run_date": run_date.isoformat(),
            "layer": m.layer,
            "metric": m.metric,
            "subject": m.subject,
            "value": m.value,
            "status": m.status,
            "model_name": model_name,
            "created_at": created_at.isoformat(timespec="seconds"),
        }
        optional = {
            "threshold_watch": m.threshold_watch,
            "threshold_alert": m.threshold_alert,
            "window_sessions": m.window_sessions,
            "reference": m.reference,
            "model_version": m.model_version,
            "feature_set_version": feature_set_version,
            "details": m.details or None,
        }
        r.update({k: v for k, v in optional.items() if v is not None})
        out.append(r)
    return out


def alerts(metrics: Iterable[Metric], layers: Iterable[str]) -> list[Metric]:
    keep = set(layers)
    return [m for m in metrics if m.layer in keep and m.status == ALERT]
