"""Các phép kiểm trước khi phát hành một model (T081; ADR-0013 mục 7; ngưỡng: log 2026-12-21-ml-predict-t081 mục 1.4).

``feature_set_version`` khớp, feature lõi đủ, miền ``score`` (đọc từ contract), độ phủ, trung vị so với naive cùng ngày
và so với 20 phiên trước. Hai phép so trung vị đều tương đối với naive, nên ngày thị trường sốc không làm báo nhầm.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.labels import ANNUAL


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    value: Any
    threshold: str
    #: ``error``: trượt thì model đó coi như lỗi; ``warn``: chỉ ghi vào manifest.
    severity: str = "error"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def failed(checks: Iterable[Check]) -> list[Check]:
    return [c for c in checks if c.severity == "error" and not c.ok]


def feature_set(got: str, expected: str) -> Check:
    return Check("feature_set_version", got == expected, got, f"= {expected}")


def core_features(frame_t: pd.DataFrame, core: Sequence[str]) -> Check:
    """Luật ``universe_core_features`` của ``gold_ml_features`` trên phiên cuối: dòng universe có đủ feature lõi."""
    absent = frame_t.loc[frame_t["in_universe"], list(core)].isna()
    n_bad = int(absent.any(axis=1).sum())
    worst = absent.sum()
    worst = worst[worst > 0].sort_values(ascending=False)
    detail = ", ".join(f"{k}: {int(v)}" for k, v in worst.head(5).items())
    return Check("universe_core_features", n_bad == 0, n_bad, "0 dòng universe thiếu feature lõi", detail=detail)


def score_domain(sigma: pd.Series, domain: tuple[float, float]) -> Check:
    """Miền ``score`` = σ̂ × √252 × 100 (luật ``score_domain`` của contract); rỗng cũng là trượt."""
    ann = sigma[np.isfinite(sigma)] * ANNUAL
    lo, hi = domain
    n_out = int(((ann < lo) | (ann > hi)).sum())
    rng = f"{ann.min():.2f}–{ann.max():.2f}" if len(ann) else "–"
    return Check("score_domain", n_out == 0 and len(ann) > 0, rng, f"[{lo}; {hi}] %/năm", detail=f"{n_out} ngoài miền")


def coverage(n: int, eligible: int, minimum: float) -> Check:
    share = n / eligible if eligible else 0.0
    return Check("coverage", share >= minimum, round(share, 6), f"≥ {minimum}", detail=f"{n}/{eligible}")


def medians(sigma: pd.Series, naive: pd.Series, ref: pd.Series, *, max_shift: float, ref_sessions: int) -> list[Check]:
    """Hai phép kiểm phân phối của phiên cuối, cùng ngưỡng ``max_shift``, trên ``d = ln(trung vị σ̂ / trung vị naive)``.

    - ``median_level``: ``exp|d_t|``. Bắt lỗi cố định của model (đơn vị, quên năm hoá ≈ 18 lần), vì các phiên tham chiếu
      được chấm lại bằng chính model đó nên lỗi cố định không hiện ra ở phép so thứ hai.
    - ``median_shift``: ``exp|d_t − trung vị d_s|``. Bắt hỏng chỉ xảy ra ở phiên cuối (nến ngày cuối sai đơn vị, thiếu
      nửa phiên). Dưới nửa số phiên tham chiếu thì bỏ qua, chỉ ghi vào manifest.
    """
    limit = f"≤ {max_shift}×"
    both = sigma.index.intersection(naive[np.isfinite(naive)].index)
    if len(both) == 0:
        return [Check("median_level", False, None, limit, detail="không có dòng nào có cả hai điểm")]
    d_t = math.log(float(sigma[both].median()) / float(naive[both].median()))
    level = math.exp(abs(d_t))
    out = [Check("median_level", level <= max_shift, round(level, 4), limit, detail=f"d_t {d_t:+.4f}")]
    past, enough = ref.dropna().tail(ref_sessions), max(1, ref_sessions // 2)
    if len(past) < enough:
        detail = f"chỉ có {len(past)} phiên tham chiếu (< {enough}): bỏ qua"
        return [*out, Check("median_shift", True, None, limit, severity="warn", detail=detail)]
    center = float(past.median())
    shift = math.exp(abs(d_t - center))
    detail = f"d_t {d_t:+.4f}, trung vị {len(past)} phiên trước {center:+.4f}"
    return [*out, Check("median_shift", shift <= max_shift, round(shift, 4), limit, detail=detail)]


def scores(
    sigma_t: pd.Series,
    naive_t: pd.Series,
    eligible: int,
    ref: pd.Series,
    *,
    domain: tuple[float, float],
    min_coverage: float,
    max_shift: float,
    ref_sessions: int,
) -> list[Check]:
    """Kiểm điểm của phiên cuối.

    ``sigma_t``, ``naive_t``: σ̂ ngày của model và naive trên các dòng universe của phiên cuối (cùng index).
    ``eligible``: số dòng universe chấm được. ``ref``: ``ln(trung vị σ̂ / trung vị naive)`` của các phiên trước.
    """
    finite = sigma_t[np.isfinite(sigma_t)]
    return [
        coverage(len(finite), eligible, min_coverage),
        score_domain(finite, domain),
        *medians(finite, naive_t, ref, max_shift=max_shift, ref_sessions=ref_sessions),
    ]


def enough_symbols(n: int, minimum: int) -> Check:
    return Check("enough_symbols", n >= minimum, n, f"≥ {minimum}", severity="warn")
