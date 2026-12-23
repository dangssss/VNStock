"""Walk-forward có khoảng trống (task T050; ADR-0013 mục 4).

Chia theo **phiên** (chỉ số ``sess`` trên lịch giao dịch), không theo dòng: mọi mã cùng phiên thì cùng fold, nên mô hình
không học được "ngày mai" của thị trường qua một mã khác.

Hai chế độ, chung một luật chống rò rỉ nhãn:

    phiên s được dùng để train cho dự báo tại phiên t  ⇔  s + H < t

vì nhãn tại s nhìn H phiên tới (s+1 … s+H, xem :mod:`vnstock_ml.labels`). Luật này đúng bằng tiêu chí C03
"max(ngày train) + 5 phiên < min(ngày test)".

1. :func:`walk_forward` — fold cố định cho mô hình train một lần mỗi fold (LightGBM, Spark GBT, GARCH):
   ``folds`` fold chấm × ``fold_days`` phiên, nối liền nhau, kết thúc ở phiên cuối còn đủ nhãn; trước chúng là
   ``val_folds`` fold validation cùng cỡ. Train của mỗi fold = ``train_sessions`` phiên kết thúc tại
   ``test_start − H − 1``.
2. :func:`rolling_window` — cửa sổ cuộn cho mô hình fit lại **mỗi phiên** (HAR-log, ADR-0013 mục 5): tại phiên t,
   train trên ``window`` phiên kết thúc tại ``t − H − 1`` (``window=None`` = mọi phiên từ đầu dữ liệu, kiểu expanding).

Fold validation dùng để chọn (biến thể HAR, ablation feature, tham số); fold chấm chỉ để báo kết quả (ADR-0013 mục 4).
Số liệu lịch (bản kéo DNSE 10/12/2026): 3.677 phiên 20/03/2012 → 10/12/2026; 2013–2025 trung bình 249,6 phiên/năm, nên
một năm = :data:`SESSIONS_PER_YEAR` = 250 phiên (cùng quy ước với ``ml.training.har_windows`` 250/500/750/1.000).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Số phiên một năm (đo trên lịch 2013–2025: 247–252, trung bình 249,6).
SESSIONS_PER_YEAR = 250
ROLES = ("val", "test")


@dataclass(frozen=True)
class Fold:
    """Một fold; mọi mốc là chỉ số phiên ``sess`` (bao gồm cả hai đầu)."""

    role: str  # "val" | "test"
    k: int  # 0 … n−1 trong cùng vai, theo thời gian; cũng là tag ``fold`` của run con MLflow
    train_start: int
    train_end: int
    test_start: int
    test_end: int

    @property
    def name(self) -> str:
        return f"{self.role}{self.k}"

    def train_mask(self, sess: pd.Series | np.ndarray) -> np.ndarray:
        s = np.asarray(sess)
        return (s >= self.train_start) & (s <= self.train_end)

    def test_mask(self, sess: pd.Series | np.ndarray) -> np.ndarray:
        s = np.asarray(sess)
        return (s >= self.test_start) & (s <= self.test_end)


def last_labeled_session(n_sessions: int, horizon: int) -> int:
    """Phiên cuối còn đủ H phiên tương lai trên lịch (nhãn đầy đủ)."""
    return n_sessions - 1 - horizon


def walk_forward(
    n_sessions: int,
    horizon: int,
    folds: int,
    fold_days: int,
    train_sessions: int,
    val_folds: int = 0,
    last_test_session: int | None = None,
) -> list[Fold]:
    """Danh sách fold theo thời gian: ``val_folds`` fold ``val`` rồi ``folds`` fold ``test``.

    ``last_test_session`` mặc định là phiên cuối còn đủ nhãn. Fold đầu không đủ ``train_sessions`` phiên train thì
    dùng phần có được (từ phiên 0); không còn phiên train nào thì báo lỗi.
    """
    if min(horizon, folds, fold_days, train_sessions) < 1 or val_folds < 0:
        raise ValueError("horizon, folds, fold_days, train_sessions ≥ 1; val_folds ≥ 0")
    last = last_labeled_session(n_sessions, horizon) if last_test_session is None else last_test_session
    total = val_folds + folds
    out: list[Fold] = []
    for i in range(total):
        test_end = last - (total - 1 - i) * fold_days
        test_start = test_end - fold_days + 1
        train_end = test_start - horizon - 1
        train_start = max(0, train_end - train_sessions + 1)
        if test_start < 0 or train_end < 0:
            raise ValueError(f"lịch {n_sessions} phiên không đủ cho {total} fold × {fold_days} phiên + gap {horizon}")
        role, k = ("val", i) if i < val_folds else ("test", i - val_folds)
        out.append(Fold(role, k, train_start, train_end, test_start, test_end))
    return out


def eval_sessions(folds: list[Fold], role: str | None = None) -> np.ndarray:
    """Mọi phiên được chấm (của một vai, hoặc cả hai), tăng dần."""
    parts = [np.arange(f.test_start, f.test_end + 1) for f in folds if role is None or f.role == role]
    return np.concatenate(parts) if parts else np.array([], dtype=int)


def assign_folds(sess: pd.Series, folds: list[Fold]) -> pd.Series:
    """Tên fold (``val0`` … ``test5``) của từng dòng theo phiên; dòng ngoài mọi fold chấm là NaN."""
    out = pd.Series(np.nan, index=sess.index, dtype="object")
    for f in folds:
        out[f.test_mask(sess)] = f.name
    return out


def rolling_window(t: int, window: int | None, horizon: int) -> tuple[int, int]:
    """Khoảng phiên train ``(lo, hi)`` (bao gồm) cho dự báo tại phiên ``t``: ``hi = t − H − 1``."""
    hi = t - horizon - 1
    lo = 0 if window is None else max(0, hi - window + 1)
    return lo, hi


def iter_rolling(sessions: np.ndarray, window: int | None, horizon: int) -> Iterator[tuple[int, int, int]]:
    """``(t, lo, hi)`` cho từng phiên dự báo ``t``."""
    for t in np.asarray(sessions, dtype=int):
        lo, hi = rolling_window(int(t), window, horizon)
        if hi >= lo:
            yield int(t), lo, hi
