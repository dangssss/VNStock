"""Chấm điểm của batch prediction (T081; ADR-0013 mục 7): champion, chấm bóng challenger, fallback naive.

Thiết kế và bằng chứng của từng ngưỡng: log 2026-12-21-ml-predict-t081 mục 1.

- **Ghim version.** Registry đọc một lần; model nạp theo số version, không theo alias, để alias bị dời giữa chừng không
  làm lệch tag với model thật.
- **HAR fit lại mỗi phiên** bằng đúng :func:`~vnstock_ml.modeling.baselines.har_forecast` của walk-forward, trên cửa sổ
  kết thúc tại t − H − 1 (mục 1.3). Model HAR trong registry chỉ cung cấp ``spec``.
- **LightGBM** chấm bằng booster đã lưu.
- **Kiểm điểm số** (mục 1.4): ``feature_set_version`` khớp, miền ``score`` (đọc từ contract), độ phủ, trung vị so với
  naive cùng ngày và so với 20 phiên trước (tương đối với naive, nên ngày thị trường sốc không làm báo nhầm).
- **Fallback** naive ``cc20`` (mục 1.5).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.modeling.baselines import HAR_REGRESSORS, har_forecast
from vnstock_ml.modeling.har_model import HarModel
from vnstock_ml.modeling.lgbm_model import LgbmModel
from vnstock_ml.tracking.registry import CHALLENGER, CHAMPION, RegistryView

#: σ ngày → %/năm, cùng hệ số với metric ``volatility_20d`` (contracts/metrics/risk.yaml).
ANNUAL = math.sqrt(252) * 100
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
        if isinstance(self.model, HarModel):
            return "har"
        if isinstance(self.model, LgbmModel):
            return "lgbm"
        return "–" if self.model is None else type(self.model).__name__


def resolve(
    view: RegistryView | None,
    loader: Callable[[str, str], Any],
    name: str,
    aliases: Sequence[str] = (CHAMPION, CHALLENGER),
    view_error: str | None = None,
) -> dict[str, Candidate]:
    """Nạp model của từng alias. Lỗi (registry không đọc được, thiếu alias, nạp hỏng) ghi vào ``Candidate.error``."""
    out: dict[str, Candidate] = {}
    for alias in aliases:
        if view is None:
            out[alias] = Candidate(alias, error=f"không đọc được registry: {view_error}")
            continue
        if not view.exists:
            out[alias] = Candidate(alias, error=f"registry chưa có model {name}")
            continue
        v = view.by_alias(alias)
        if v is None:
            out[alias] = Candidate(alias, error=f"registry chưa có @{alias}")
            continue
        try:
            model = loader(name, v.version)
        except Exception as e:  # noqa: BLE001 — mọi lỗi nạp model đều chuyển thành fallback, không làm dừng job
            out[alias] = Candidate(alias, v.version, v.run_id, v.tags, error=f"không nạp được version {v.version}: {e}")
            continue
        out[alias] = Candidate(alias, v.version, v.run_id, v.tags, model)
    return out


def sessions_needed(cands: Mapping[str, Candidate], horizon: int, ref_sessions: int) -> int | None:
    """Số phiên dữ liệu cần để chấm phiên cuối và ``ref_sessions`` phiên trước nó; ``None`` = cần toàn bộ lịch sử."""
    need = WARMUP_SESSIONS + ref_sessions + 1
    for c in cands.values():
        if isinstance(c.model, HarModel):
            if c.model.spec.window is None:
                return None
            need = max(need, c.model.spec.window + horizon + 1 + WARMUP_SESSIONS + ref_sessions)
    return need


def days_for(sessions: int) -> int:
    """Ngày lịch để có ``sessions`` phiên: ~245 phiên/năm ở HOSE, cộng 2 tuần cho nghỉ Tết."""
    return math.ceil(sessions * 365 / 240) + 14


# --- kiểm ------------------------------------------------------------------------------------------------------------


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
        return {
            "name": self.name,
            "ok": self.ok,
            "value": self.value,
            "threshold": self.threshold,
            "severity": self.severity,
            "detail": self.detail,
        }


def failed(checks: Sequence[Check]) -> list[Check]:
    return [c for c in checks if c.severity == "error" and not c.ok]


def feature_dq(frame_t: pd.DataFrame, core: Sequence[str]) -> Check:
    """Luật ``universe_core_features`` của ``gold_ml_features`` trên phiên cuối: dòng universe có đủ feature lõi."""
    u = frame_t[frame_t["in_universe"]]
    bad = u[list(core)].isna().any(axis=1)
    worst = u[list(core)].isna().sum()
    worst = worst[worst > 0].sort_values(ascending=False)
    return Check(
        "universe_core_features",
        not bool(bad.any()),
        int(bad.sum()),
        "0 dòng universe thiếu feature lõi",
        detail=", ".join(f"{k}: {int(v)}" for k, v in worst.head(5).items()),
    )


def check_fsv(c: Candidate, fsv: str) -> Check:
    got = c.tags.get("feature_set_version", "")
    return Check("feature_set_version", got == fsv, got, f"= {fsv}")


def domain_check(sigma: pd.Series, domain: tuple[float, float]) -> Check:
    """Miền ``score`` = σ̂ × √252 × 100 (luật ``score_domain`` của contract); rỗng cũng là trượt."""
    finite = sigma[np.isfinite(sigma)]
    ann = finite * ANNUAL
    lo, hi = domain
    n_out = int(((ann < lo) | (ann > hi)).sum())
    rng = f"{ann.min():.2f}–{ann.max():.2f}" if len(ann) else "–"
    return Check("score_domain", n_out == 0 and len(ann) > 0, rng, f"[{lo}; {hi}] %/năm", detail=f"{n_out} ngoài miền")


def check_scores(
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
    """Kiểm điểm của phiên cuối (log T081 mục 1.4).

    ``sigma_t``, ``naive_t``: σ̂ ngày của model và naive trên các dòng universe của phiên cuối (cùng index).
    ``eligible``: số dòng universe chấm được. ``ref``: ``d_s = ln(trung vị σ̂ / trung vị naive)`` của các phiên trước.

    Hai phép kiểm phân phối, cùng ngưỡng ``max_shift``:

    - ``median_level``: ``exp|d_t|``. Bắt lỗi cố định của model (đơn vị, quên năm hoá ≈ 18 lần), vì các phiên tham chiếu
      được chấm lại bằng chính model đó nên lỗi cố định không hiện ra ở phép so thứ hai.
    - ``median_shift``: ``exp|d_t − trung vị d_s|``. Bắt hỏng chỉ xảy ra ở phiên cuối (nến ngày cuối sai đơn vị, thiếu
      nửa phiên).
    """
    finite = sigma_t[np.isfinite(sigma_t)]
    cov = len(finite) / eligible if eligible else 0.0
    out = [
        Check("coverage", cov >= min_coverage, round(cov, 6), f"≥ {min_coverage}", detail=f"{len(finite)}/{eligible}")
    ]
    out.append(domain_check(finite, domain))
    both = finite.index.intersection(naive_t[np.isfinite(naive_t)].index)
    r = ref.dropna().tail(ref_sessions)
    if len(both) == 0:
        out.append(Check("median_level", False, None, f"≤ {max_shift}×", detail="không có dòng nào có cả hai điểm"))
        return out
    d_t = math.log(float(finite[both].median()) / float(naive_t[both].median()))
    level = math.exp(abs(d_t))
    out.append(Check("median_level", level <= max_shift, round(level, 4), f"≤ {max_shift}×", detail=f"d_t {d_t:+.4f}"))
    if len(r) < max(1, ref_sessions // 2):
        out.append(
            Check(
                "median_shift",
                True,
                None,
                f"≤ {max_shift}×",
                severity="warn",
                detail=f"chỉ có {len(r)} phiên tham chiếu (< {max(1, ref_sessions // 2)}): bỏ qua",
            )
        )
    else:
        shift = math.exp(abs(d_t - float(r.median())))
        out.append(
            Check(
                "median_shift",
                shift <= max_shift,
                round(shift, 4),
                f"≤ {max_shift}×",
                detail=f"d_t {d_t:+.4f}, trung vị {len(r)} phiên trước {float(r.median()):+.4f}",
            )
        )
    return out


def min_symbols_check(n: int, minimum: int) -> Check:
    return Check("enough_symbols", n >= minimum, n, f"≥ {minimum}", severity="warn")


# --- chấm ------------------------------------------------------------------------------------------------------------


def score(c: Candidate, panel: pd.DataFrame, sessions: Sequence[int], horizon: int) -> tuple[pd.Series, dict]:
    """σ̂ ngày cho mọi dòng universe của ``sessions`` (index theo ``panel``) + thông tin cho manifest."""
    m = c.model
    rows = panel["sess"].isin(sessions).to_numpy() & panel["in_universe"].to_numpy(bool)
    if isinstance(m, HarModel):
        res = har_forecast(panel, m.spec, np.asarray(sessions), horizon, m.floor)
        info: dict[str, Any] = {"spec": m.spec.name, "snapshot_fit_session": m.fit_session}
        if len(res.coef):
            last = res.coef.sort_values("sess").iloc[-1]
            info["fit"] = {k: (int(v) if k in ("sess", "n") else float(v)) for k, v in last.items()}
        return res.pred[rows].astype("float64"), info
    if isinstance(m, LgbmModel):
        x = panel.loc[rows, list(m.features)]
        pred = pd.Series(np.asarray(m.predict(None, x), dtype="float64"), index=x.index)
        return pred, {"fit_fold": m.fit_fold, "fit_session": m.fit_session, "features": len(m.features)}
    raise TypeError(f"loại model chưa hỗ trợ: {type(m).__name__} (cần HarModel hoặc LgbmModel)")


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

    alias: str
    candidate: Candidate
    ok: bool
    sigma: pd.Series  # σ̂ ngày theo index của panel, chỉ dòng của phiên cuối
    checks: list[Check] = field(default_factory=list)
    reason: str = ""
    info: dict = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        c = self.candidate
        return {
            "alias": self.alias,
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
    dq: Check | None = None,
) -> AliasResult:
    """Chấm alias ``c`` trên phiên ``t`` (cùng các phiên ``ref_sess`` để kiểm phân phối), rồi kiểm điểm số.

    Mọi lỗi (thiếu model, sai bộ feature, DQ feature trượt, exception khi chấm, kiểm trượt) cho ``ok = False`` kèm lý
    do; hàm không ném lỗi, để challenger hỏng không làm dừng job và champion hỏng thì gọi fallback.
    """
    empty = pd.Series(dtype="float64")
    if c.model is None:
        return AliasResult(c.alias, c, False, empty, reason=c.error or "không có model")
    checks = [check_fsv(c, fsv)]
    if dq is not None:
        checks.append(dq)
    if bad := failed(checks):
        return AliasResult(c.alias, c, False, empty, checks, "; ".join(f"{k.name}: {k.value}" for k in bad))
    try:
        sigma, info = score(c, panel, [*ref_sess, t], horizon)
    except Exception as e:  # noqa: BLE001 — lỗi chấm của một model không được làm dừng job
        return AliasResult(c.alias, c, False, empty, checks, f"lỗi khi chấm: {type(e).__name__}: {e}")
    naive = naive_sigma(panel, [*ref_sess, t], floor)
    sess = panel["sess"]
    at_t = sess.loc[sigma.index] == t
    sigma_t = sigma[at_t.to_numpy()]
    eligible = _eligible(panel, t, c)
    ref = daily_log_ratio(sigma[~at_t.to_numpy()], naive, sess)
    checks += check_scores(
        sigma_t,
        naive[sess.loc[naive.index] == t],
        eligible,
        ref,
        domain=domain,
        min_coverage=min_coverage,
        max_shift=max_shift,
        ref_sessions=len(ref_sess),
    )
    bad = failed(checks)
    reason = "; ".join(f"{k.name}: {k.value} (cần {k.threshold})" for k in bad)
    return AliasResult(c.alias, c, not bad, sigma_t[np.isfinite(sigma_t)], checks, reason, info)


def _eligible(panel: pd.DataFrame, t: int, c: Candidate) -> int:
    """Số dòng universe của phiên ``t`` mà model chấm được: HAR cần ``cc5, cc20, cc60`` hữu hạn; LightGBM nhận NaN."""
    rows = (panel["sess"] == t) & panel["in_universe"]
    if isinstance(c.model, HarModel):
        rows &= np.isfinite(panel[list(HAR_REGRESSORS)]).all(axis=1)
    return int(rows.sum())
