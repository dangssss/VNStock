"""HAR dạng model MLflow ``pyfunc`` (T052, T054): đóng gói hệ số của lần fit mới nhất để ghi kèm signature.

HAR fit lại mỗi phiên (ADR-0013 mục 5), nên model ghi vào MLflow là **ảnh chụp** hệ số tại phiên fit cuối; khi chạy hằng
ngày (M5) job sẽ fit lại trên cửa sổ mới rồi chấm, model này dùng để chấm nhanh và để registry có artifact có signature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vnstock_ml.modeling.baselines import HAR_REGRESSORS, HarSpec, _predict

try:  # mlflow chỉ có ở extra "train"
    from mlflow.pyfunc import PythonModel
except ImportError:  # pragma: no cover
    PythonModel = object  # type: ignore[assignment,misc]


class HarModel(PythonModel):
    """Đầu vào: DataFrame có ``cc5, cc20, cc60`` (σ ngày); đầu ra: σ̂ 5 phiên tới (σ ngày)."""

    def __init__(self, spec: HarSpec, beta: np.ndarray, c: float, floor: float, fit_session: str) -> None:
        if not spec.pooled:
            raise ValueError("chỉ đóng gói bản gộp (một bộ hệ số); bản từng mã lưu bảng hệ số riêng")
        self.spec, self.beta, self.c, self.floor, self.fit_session = (
            spec,
            np.asarray(beta, float),
            float(c),
            floor,
            fit_session,
        )

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:  # noqa: ARG002
        cc = model_input[list(HAR_REGRESSORS)].to_numpy("float64")
        x = np.log(np.clip(cc, self.floor, None)) if self.spec.form == "log" else (100 * cc) ** 2
        n = len(x)
        out = _predict(x, np.repeat(self.beta[None, :], n, 0), np.full(n, self.c), self.spec.form, self.floor)
        return np.clip(out, self.floor, None)
