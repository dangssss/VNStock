"""LightGBM dạng model MLflow ``pyfunc`` (T060, T054): Booster của một fold + danh sách feature + sàn.

Cùng giao diện với :class:`vnstock_ml.modeling.har_model.HarModel`: đầu ra là σ̂ (độ lệch chuẩn ngày) 5 phiên tới,
nên predict (M5) chấm champion và challenger theo một kiểu dù mô hình khác nhau. Booster dự báo phương sai
(``objective="gamma"`` trên y²) nên đổi bằng căn bậc hai, có sàn như nhãn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:  # mlflow chỉ có ở extra "train"
    from mlflow.pyfunc import PythonModel
except ImportError:  # pragma: no cover
    PythonModel = object  # type: ignore[assignment,misc]


class LgbmModel(PythonModel):
    """Đầu vào: DataFrame có các cột ``features`` (bộ ``feature_set_version``); đầu ra: σ̂ ngày."""

    def __init__(self, booster, features: tuple[str, ...], floor: float, fit_fold: str, fit_session: str) -> None:
        self.model_str = booster.model_to_string()  # chuỗi thay cho đối tượng C++: pickle được, đọc lại ở mọi máy
        self.features, self.floor, self.fit_fold, self.fit_session = tuple(features), floor, fit_fold, fit_session
        self._booster = booster

    def _get(self):
        if getattr(self, "_booster", None) is None:
            import lightgbm as lgb

            self._booster = lgb.Booster(model_str=self.model_str)
        return self._booster

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_booster"] = None
        return state

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:  # noqa: ARG002
        var = self._get().predict(model_input[list(self.features)])
        return np.sqrt(np.clip(var, self.floor**2, None))
