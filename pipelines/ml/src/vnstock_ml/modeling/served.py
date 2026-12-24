"""Giao diện của model mà predict (T081) và monitor (T082) dùng, và lớp cơ sở ``PythonModel`` của MLflow.

Predict không hỏi "model này là HAR hay LightGBM": mỗi lớp tự biết cần đọc bao nhiêu phiên, cần feature nào và chấm thế
nào. Thêm loại model mới là thêm một lớp có đủ các phần của :class:`ServedModel` và một kỳ tham chiếu ở
:mod:`vnstock_ml.monitoring.reference`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

try:  # mlflow chỉ có ở extra "train"; image vnstock/spark không cài
    from mlflow.pyfunc import PythonModel
except ImportError:  # pragma: no cover
    PythonModel = object  # type: ignore[assignment,misc]

__all__ = ["PythonModel", "ServedModel"]


@runtime_checkable
class ServedModel(Protocol):
    kind: str  # tên loại model, ghi vào manifest và bảng monitoring
    needs: tuple[str, ...]  # feature phải hữu hạn thì mới chấm được dòng đó
    floor: float  # σ̂ chặn dưới, như nhãn
    fit_session: str  # phiên cuối của dữ liệu đã fit (YYYY-MM-DD)

    def history(self, horizon: int) -> int | None:
        """Số phiên cần có để chấm một phiên, tính cả phiên đó; ``None`` = từ đầu dữ liệu."""
        ...

    def score(
        self, panel: pd.DataFrame, rows: np.ndarray, sessions: Sequence[int], horizon: int
    ) -> tuple[pd.Series, dict[str, Any]]:
        """σ̂ ngày trên các dòng ``rows`` (thuộc ``sessions``) của ``panel`` + thông tin cho manifest."""
        ...
