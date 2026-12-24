"""Kỳ tham chiếu của PSI: phần dữ liệu mà bản phát hành đã học (T082; log 2026-12-21-ml-monitor-t082 mục 1.4).

Mỗi loại model một cách lấy: HAR là cửa sổ fit của chính phiên được chấm, LightGBM là các phiên cuối của cửa sổ train,
fallback là các phiên gần nhất đã có nhãn. Loại mới thì thêm một hàm vào ``_BY_KIND``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.config import MLConfig
from vnstock_ml.features.grid import UNIVERSE_WINDOW
from vnstock_ml.modeling.baselines import har_forecast
from vnstock_ml.modeling.har_model import HarModel
from vnstock_ml.serving.scoring import FALLBACK, WARMUP_SESSIONS, days_for, naive_sigma


def lookback_start(cfg: MLConfig, model: Any, feature_date: date) -> date | None:
    """Ngày đầu cần đọc; ``None`` = toàn bộ (HAR cửa sổ mở rộng).

    Ít nhất ``ml.prediction.lookback_days`` như predict: universe cần ``min_history`` phiên đã khớp nên đọc ngắn hơn thì
    vài mã thưa giao dịch chưa vào universe ở đầu cửa sổ (đo 10/12/2026: đọc 376 phiên cho fit HAR n = 68.826, predict
    đọc 741 phiên cho n = 68.843). Đọc cùng độ dài thì frame tham chiếu trùng frame predict đã chấm.
    """
    h, r = cfg.horizon_days, cfg.monitor.reference_sessions
    kind = getattr(model, "kind", None)
    warm = WARMUP_SESSIONS + max(cfg.universe.min_history, UNIVERSE_WINDOW)
    own = model.history(h) if kind == HarModel.kind else r + h + 1
    if own is None:
        return None
    need = max(own, cfg.governance.monitoring.live_window_sessions + h) + warm
    start = feature_date - timedelta(days=max(cfg.prediction.lookback_days, days_for(need)))
    if kind == "lgbm":  # kỳ tham chiếu nằm cuối cửa sổ train, có thể cũ hơn phiên được chấm nhiều tuần
        start = min(start, pd.Timestamp(model.fit_session).date() - timedelta(days=days_for(r + warm)))
    return start


@dataclass
class Reference:
    mask: np.ndarray  # dòng universe của kỳ tham chiếu trên frame
    label: str  # cột reference của contract
    score: pd.Series | None  # σ̂ ngày của model trên các dòng tham chiếu
    error: str = ""
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Frame:
    """Khung feature của ngày được đo và các tham số lấy kỳ tham chiếu."""

    rows: pd.DataFrame
    t: int  # phiên được chấm
    dates: pd.DatetimeIndex
    horizon: int
    size: int  # ml.monitor.reference_sessions
    floor: float

    def window(self, first: int, last: int) -> tuple[np.ndarray, str, dict]:
        """Dòng universe trong [first, last] (cắt ở phiên đầu của khung), nhãn khoảng ngày, chi tiết."""
        lo = max(first, 0)
        d = {
            "first": self.dates[lo].date().isoformat(),
            "last": self.dates[last].date().isoformat(),
            "sessions": last - lo + 1,
            "short_by": max(0, -first),
        }
        sess = self.rows["sess"].to_numpy()
        return self.rows["in_universe"].to_numpy(bool) & (sess >= lo) & (sess <= last), f"{d['first']}..{d['last']}", d

    def recent(self) -> tuple[np.ndarray, str, dict]:
        """``size`` phiên gần nhất đã có nhãn tại phiên t."""
        last = self.t - self.horizon - 1
        return self.window(last - self.size + 1, last)

    def scored(self, model: Any, mask: np.ndarray) -> pd.Series:
        rows = self.rows.loc[mask]
        return pd.Series(model.predict(None, rows), index=rows.index)


def _har(f: _Frame, model: Any, error: str) -> Reference:  # noqa: ARG001
    spec, last = model.spec, f.t - f.horizon - 1
    mask, span, d = f.window(0 if spec.window is None else last - spec.window + 1, last)
    label = f"cửa sổ fit {spec.name} của phiên {f.dates[f.t].date()}: {span}"
    coef = har_forecast(f.rows, spec, np.array([f.t]), f.horizon, f.floor).coef
    if coef.empty:
        return Reference(mask, label, None, "HAR không fit được tại phiên này", d)
    fit = coef.iloc[-1]
    d["fit"] = {"n": int(fit["n"]), "c": float(fit["c"]), "b": [float(fit[k]) for k in ("b0", "b1", "b2", "b3")]}
    return Reference(mask, label, f.scored(HarModel.from_fit(spec, fit, f.floor), mask), details=d)


def _lgbm(f: _Frame, model: Any, error: str) -> Reference:  # noqa: ARG001
    last = int(f.dates.searchsorted(pd.Timestamp(model.fit_session), side="right")) - 1
    mask, span, d = f.window(last - f.size + 1, last)
    label = f"{f.size} phiên cuối của cửa sổ train LightGBM (fit tới {model.fit_session}): {span}"
    return Reference(mask, label, f.scored(model, mask), details=d)


def _naive(f: _Frame, model: Any, error: str) -> Reference:  # noqa: ARG001
    mask, span, d = f.recent()
    last = f.t - f.horizon - 1
    score = naive_sigma(f.rows, range(max(last - f.size + 1, 0), last + 1), f.floor)
    return Reference(mask, f"naive cc20, {f.size} phiên kết thúc t − H − 1: {span}", score, details=d)


def _no_model(f: _Frame, model: Any, error: str) -> Reference:  # noqa: ARG001
    mask, span, d = f.recent()
    label = f"{f.size} phiên kết thúc t − H − 1: {span}"
    return Reference(mask, label, None, error or "không nạp được model", d)


_BY_KIND: dict[str, Callable[[_Frame, Any, str], Reference]] = {"har": _har, "lgbm": _lgbm, FALLBACK: _naive}


def reference(
    alias: str, model: Any, rows: pd.DataFrame, t: int, dates: pd.DatetimeIndex, cfg: MLConfig, error: str = ""
) -> Reference:
    """Kỳ tham chiếu của bản phát hành ``alias`` tại phiên ``t`` và σ̂ của model trên kỳ đó.

    ``error``: lý do không nạp được model; khi đó chỉ mất PSI của ``score``, PSI của feature vẫn tính.
    """
    f = _Frame(rows, t, dates, cfg.horizon_days, cfg.monitor.reference_sessions, cfg.label_floor)
    kind = FALLBACK if alias == FALLBACK else getattr(model, "kind", None)
    return _BY_KIND.get(kind, _no_model)(f, model, error)
