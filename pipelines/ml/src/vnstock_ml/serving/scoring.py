"""Chấm điểm của batch prediction (T081; ADR-0013 mục 7): champion, chấm bóng challenger, fallback naive.

Thiết kế và bằng chứng của từng ngưỡng: log 2026-12-21-ml-predict-t081 mục 1.

- **Ghim version.** Registry đọc một lần; model nạp theo số version, không theo alias, để alias bị dời giữa chừng không
  làm lệch tag với model thật.
- **Cách chấm thuộc về model** (:class:`~vnstock_ml.modeling.served.ServedModel`): HAR fit lại mỗi phiên như
  walk-forward, LightGBM dùng Booster đã lưu.
- **Kiểm điểm số** ở :mod:`vnstock_ml.serving.checks`; trượt thì phát hành **fallback** naive ``cc20`` (mục 1.5).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.modeling.served import ServedModel
from vnstock_ml.serving import checks
from vnstock_ml.serving.checks import Check
from vnstock_ml.tracking.registry import CHALLENGER, CHAMPION, RegistryView

FALLBACK = "fallback"
FALLBACK_MODEL = "naive_cc20"
#: Phiên làm nóng của feature dài nhất (``cc60``) và của universe (``age`` ≥ 60) — log T081 mục 1.8.
WARMUP_SESSIONS = 60


@dataclass
class Candidate:
    """Một alias của registry sau khi nạp: có ``model`` hoặc có ``error``."""

    alias: str
    version: str | None = None
    run_id: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)
    model: Any = None
    error: str | None = None

    @property
    def kind(self) -> str:
        return "–" if self.model is None else getattr(self.model, "kind", type(self.model).__name__)


def resolve(
    view: RegistryView | None,
    loader: Callable[[str, str], Any],
    name: str,
    aliases: Sequence[str] = (CHAMPION, CHALLENGER),
    view_error: str | None = None,
) -> dict[str, Candidate]:
    """Nạp model của từng alias. Lỗi (registry không đọc được, thiếu alias, nạp hỏng) ghi vào ``Candidate.error``."""
    return {alias: _resolve_one(view, loader, name, alias, view_error) for alias in aliases}


def _resolve_one(
    view: RegistryView | None, loader: Callable[[str, str], Any], name: str, alias: str, view_error: str | None
) -> Candidate:
    if view is None:
        return Candidate(alias, error=f"không đọc được registry: {view_error}")
    if not view.exists:
        return Candidate(alias, error=f"registry chưa có model {name}")
    v = view.by_alias(alias)
    if v is None:
        return Candidate(alias, error=f"registry chưa có @{alias}")
    try:
        return Candidate(alias, v.version, v.run_id, v.tags, loader(name, v.version))
    except Exception as e:  # noqa: BLE001 — mọi lỗi nạp model đều chuyển thành fallback, không làm dừng job
        return Candidate(alias, v.version, v.run_id, v.tags, error=f"không nạp được version {v.version}: {e}")


def sessions_needed(cands: Mapping[str, Candidate], horizon: int, ref_sessions: int) -> int | None:
    """Số phiên dữ liệu cần để chấm phiên cuối và ``ref_sessions`` phiên trước nó; ``None`` = cần toàn bộ lịch sử."""
    own = [c.model.history(horizon) for c in cands.values() if isinstance(c.model, ServedModel)]
    return None if None in own else max([1, *own]) + WARMUP_SESSIONS + ref_sessions


def days_for(sessions: int) -> int:
    """Ngày lịch để có ``sessions`` phiên: ~245 phiên/năm ở HOSE, cộng 2 tuần cho nghỉ Tết."""
    return math.ceil(sessions * 365 / 240) + 14


def score(c: Candidate, panel: pd.DataFrame, sessions: Sequence[int], horizon: int) -> tuple[pd.Series, dict]:
    """σ̂ ngày cho mọi dòng universe của ``sessions`` (index theo ``panel``) + thông tin cho manifest."""
    if not isinstance(c.model, ServedModel):
        raise TypeError(f"loại model chưa hỗ trợ: {type(c.model).__name__} (cần HarModel hoặc LgbmModel)")
    rows = panel["sess"].isin(sessions).to_numpy() & panel["in_universe"].to_numpy(bool)
    return c.model.score(panel, rows, sessions, horizon)


def naive_sigma(panel: pd.DataFrame, sessions: Sequence[int], floor: float) -> pd.Series:
    """Fallback và mốc so: ``cc20`` có sàn, trên dòng universe của ``sessions`` có ``cc20`` hữu hạn."""
    rows = panel["sess"].isin(sessions) & panel["in_universe"] & np.isfinite(panel["cc20"])
    return panel.loc[rows, "cc20"].clip(lower=floor).astype("float64")


def daily_log_ratio(sigma: pd.Series, naive: pd.Series, sess: pd.Series) -> pd.Series:
    """``ln(trung vị σ̂ / trung vị naive)`` theo phiên, trên các dòng có cả hai điểm."""
    both = sigma.index.intersection(naive.index)
    both = both[(np.isfinite(sigma[both]) & np.isfinite(naive[both])).to_numpy()]
    if len(both) == 0:
        return pd.Series(dtype="float64")
    s = sess.loc[both]
    return np.log(sigma[both].groupby(s).median() / naive[both].groupby(s).median())


@dataclass
class AliasResult:
    """Kết quả chấm một alias trên phiên cuối."""

    candidate: Candidate
    checks: list[Check] = field(default_factory=list)
    reason: str = ""  # vì sao không dùng được; trống = đạt
    sigma: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))  # σ̂ ngày, index theo panel
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.reason

    def summary(self) -> dict[str, Any]:
        c = self.candidate
        return {
            "alias": c.alias,
            "ok": self.ok,
            "version": c.version,
            "run_id": c.run_id,
            "model": c.tags.get("model") or c.kind,
            "kind": c.kind,
            "rows": int(np.isfinite(self.sigma).sum()) if self.ok else 0,
            "reason": self.reason,
            "checks": [k.to_dict() for k in self.checks],
            "info": self.info,
        }


def evaluate(
    c: Candidate,
    panel: pd.DataFrame,
    t: int,
    ref_sess: Sequence[int],
    *,
    fsv: str,
    horizon: int,
    floor: float,
    domain: tuple[float, float],
    min_coverage: float,
    max_shift: float,
    dq: Check,
) -> AliasResult:
    """Chấm alias ``c`` trên phiên ``t`` (cùng các phiên ``ref_sess`` để kiểm phân phối), rồi kiểm điểm số.

    Mọi lỗi (thiếu model, sai bộ feature, DQ feature trượt, exception khi chấm, kiểm trượt) cho ``ok = False`` kèm lý
    do; hàm không ném lỗi, để challenger hỏng không làm dừng job và champion hỏng thì gọi fallback.
    """
    if c.model is None:
        return AliasResult(c, reason=c.error or "không có model")
    done = [checks.feature_set(c.tags.get("feature_set_version", ""), fsv), dq]
    if bad := checks.failed(done):
        return AliasResult(c, done, "; ".join(f"{k.name}: {k.value}" for k in bad))
    try:
        sigma, info = score(c, panel, [*ref_sess, t], horizon)
    except Exception as e:  # noqa: BLE001 — lỗi chấm của một model không được làm dừng job
        return AliasResult(c, done, f"lỗi khi chấm: {type(e).__name__}: {e}")
    naive, sess = naive_sigma(panel, [*ref_sess, t], floor), panel["sess"]
    at_t = (sess.loc[sigma.index] == t).to_numpy()
    sigma_t = sigma[at_t]
    done += checks.scores(
        sigma_t,
        naive[sess.loc[naive.index] == t],
        _eligible(panel, t, c.model.needs),
        daily_log_ratio(sigma[~at_t], naive, sess),
        domain=domain,
        min_coverage=min_coverage,
        max_shift=max_shift,
        ref_sessions=len(ref_sess),
    )
    reason = "; ".join(f"{k.name}: {k.value} (cần {k.threshold})" for k in checks.failed(done))
    return AliasResult(c, done, reason, sigma_t[np.isfinite(sigma_t)], info)


def _eligible(panel: pd.DataFrame, t: int, needs: Sequence[str]) -> int:
    """Số dòng universe của phiên ``t`` mà model chấm được (mọi feature trong ``needs`` hữu hạn)."""
    rows = (panel["sess"] == t) & panel["in_universe"]
    return int((rows & np.isfinite(panel[list(needs)]).all(axis=1)).sum())
