"""Population Stability Index (T082; ADR-0013 mục 9; notebook MLOps tham chiếu §29).

``PSI = Σ (a_i − e_i) · ln(a_i / e_i)`` trên các ô chia theo phân phối tham chiếu (``e``) và hiện tại (``a``).

Khác bản minh hoạ của notebook ở ba chỗ (log 2026-12-21-ml-monitor-t082 mục 1.3):

- **Hai ô ngoài cùng mở** (−∞, +∞): ``np.histogram`` với mép là min/max của tham chiếu bỏ qua giá trị hiện tại nằm ngoài
  khoảng đó, đúng phần lệch cần bắt.
- **Ô riêng cho NaN** khi một trong hai bên có NaN: ``hit_up``/``hit_dn`` để trống cho UPCoM theo thiết kế, nên tỉ lệ
  trống đổi cũng là lệch phân phối.
- **Biến rời rạc** (số giá trị khác nhau của tham chiếu ≤ số ô): mỗi giá trị một ô, giá trị mới gộp vào một ô "khác".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BINS = 10
#: Sàn tỉ lệ của ô rỗng: ô rỗng một bên làm ln(a/e) vô hạn. 1e-4 nhỏ hơn 1 quan sát trên 235 mã/ngày (4,3e-3) và vẫn
#: lớn hơn 1 quan sát trên ~68 nghìn dòng tham chiếu (1,5e-5), nên chỉ chặn trên phần đóng góp của ô rỗng.
EPS = 1e-4


@dataclass(frozen=True)
class PsiResult:
    value: float
    kind: str  # "continuous" | "categorical" | "empty"
    n_ref: int
    n_cur: int
    bins: list[dict] = field(default_factory=list)  # {"bin", "ref", "cur"} — tỉ lệ từng ô, cho details của contract

    def to_details(self) -> dict:
        return {"kind": self.kind, "n_ref": self.n_ref, "n_cur": self.n_cur, "bins": self.bins}


def _psi(e: np.ndarray, a: np.ndarray) -> float:
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi(reference: pd.Series | np.ndarray, current: pd.Series | np.ndarray, bins: int = BINS) -> PsiResult:
    """PSI của ``current`` so với ``reference``. Ô liên tục: ``bins`` phân vị của tham chiếu."""
    ref = pd.Series(np.asarray(reference, dtype="float64"))
    cur = pd.Series(np.asarray(current, dtype="float64"))
    ref_nan, cur_nan = ref.isna(), cur.isna()
    n_ref, n_cur = len(ref), len(cur)
    if n_ref == 0 or n_cur == 0 or ref_nan.all():
        return PsiResult(float("nan"), "empty", n_ref, n_cur)
    r, c = ref[~ref_nan].to_numpy(), cur[~cur_nan].to_numpy()
    uniq = np.unique(r)
    if len(uniq) <= bins:
        labels = [f"={v:g}" for v in uniq]
        e = np.array([(r == v).sum() for v in uniq], dtype="float64")
        a = np.array([(c == v).sum() for v in uniq], dtype="float64")
        other = (~np.isin(c, uniq)).sum()
        if other:
            labels.append("khác")
            e, a = np.append(e, 0.0), np.append(a, float(other))
        kind = "categorical"
    else:
        cuts = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
        edges = np.concatenate([[-np.inf], cuts[1:-1], [np.inf]])
        e = np.histogram(r, bins=edges)[0].astype("float64")
        a = np.histogram(c, bins=edges)[0].astype("float64")
        labels = [f"[{lo:.4g}; {hi:.4g})" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]  # np.histogram: [a, b)
        kind = "continuous"
    if ref_nan.any() or cur_nan.any():
        labels.append("NaN")
        e, a = np.append(e, float(ref_nan.sum())), np.append(a, float(cur_nan.sum()))
    e, a = e / n_ref, a / n_cur
    out = [
        {"bin": b, "ref": round(float(x), 6), "cur": round(float(y), 6)} for b, x, y in zip(labels, e, a, strict=True)
    ]
    return PsiResult(_psi(e, a), kind, n_ref, n_cur, out)


def expected_noise(n_ref: int, n_cur: int, bins: int = BINS) -> float:
    """PSI kỳ vọng khi hai mẫu cùng phân phối: ≈ (k − 1)(1/n_ref + 1/n_cur) (xấp xỉ χ², vì PSI ≈ χ²/n khi lệch nhỏ)."""
    return (bins - 1) * (1 / n_ref + 1 / n_cur)
