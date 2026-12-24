"""HAR dạng model MLflow ``pyfunc`` (T052, T054): đóng gói hệ số của lần fit mới nhất để ghi kèm signature.

HAR fit lại mỗi phiên (ADR-0013 mục 5), nên model ghi vào MLflow là **ảnh chụp** hệ số tại phiên fit cuối: registry có
artifact có signature, còn job hằng ngày (:meth:`HarModel.score`) chỉ lấy ``spec`` rồi fit lại trên cửa sổ mới.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.modeling.baselines import HAR_REGRESSORS, HarSpec, har_forecast, har_predict
from vnstock_ml.modeling.served import PythonModel


class HarModel(PythonModel):
    """Đầu vào: DataFrame có ``cc5, cc20, cc60`` (σ ngày); đầu ra: σ̂ 5 phiên tới (σ ngày)."""

    kind = "har"
    needs = HAR_REGRESSORS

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

    @classmethod
    def from_fit(cls, spec: HarSpec, fit: Mapping[str, float], floor: float, fit_session: str = "") -> HarModel:
        """Từ một dòng của ``HarResult.coef`` (hệ số ``b0…b3`` và hằng số ``c`` của một phiên)."""
        beta = np.array([fit[f"b{i}"] for i in range(len(HAR_REGRESSORS) + 1)])
        return cls(spec, beta, float(fit["c"]), floor, fit_session)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:  # noqa: ARG002
        cc = model_input[list(HAR_REGRESSORS)].to_numpy("float64")
        x = np.log(np.clip(cc, self.floor, None)) if self.spec.form == "log" else (100 * cc) ** 2
        n = len(x)
        out = har_predict(x, np.repeat(self.beta[None, :], n, 0), np.full(n, self.c), self.spec.form, self.floor)
        return np.clip(out, self.floor, None)

    def history(self, horizon: int) -> int | None:
        return None if self.spec.window is None else self.spec.window + horizon + 1

    def score(
        self, panel: pd.DataFrame, rows: np.ndarray, sessions: Sequence[int], horizon: int
    ) -> tuple[pd.Series, dict[str, Any]]:
        """Fit lại mỗi phiên bằng đúng :func:`har_forecast` của walk-forward (log T081 mục 1.3)."""
        res = har_forecast(panel, self.spec, np.asarray(sessions), horizon, self.floor)
        info: dict[str, Any] = {"spec": self.spec.name, "snapshot_fit_session": self.fit_session}
        if len(res.coef):
            last = res.coef.sort_values("sess").iloc[-1]
            info["fit"] = {k: (int(v) if k in ("sess", "n") else float(v)) for k, v in last.items()}
        return res.pred[rows].astype("float64"), info
