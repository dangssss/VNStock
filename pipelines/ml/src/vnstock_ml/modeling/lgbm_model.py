"""LightGBM dạng model MLflow ``pyfunc`` (T060, T054): Booster của một fold + danh sách feature + sàn.

Cùng giao diện với :class:`~vnstock_ml.modeling.har_model.HarModel` (:mod:`vnstock_ml.modeling.served`): đầu ra là σ̂
(độ lệch chuẩn ngày) 5 phiên tới, nên predict (M5) chấm champion và challenger theo một kiểu dù mô hình khác nhau.
Booster dự báo phương sai (``objective="gamma"`` trên y²) nên đổi bằng căn bậc hai, có sàn như nhãn.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.modeling.lgbm import to_sigma
from vnstock_ml.modeling.served import PythonModel


class LgbmModel(PythonModel):
    """Đầu vào: DataFrame có các cột ``features`` (bộ ``feature_set_version``); đầu ra: σ̂ ngày."""

    kind = "lgbm"
    needs: tuple[str, ...] = ()  # cây nhận NaN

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
        return to_sigma(var, self.floor)

    def history(self, horizon: int) -> int | None:  # noqa: ARG002 — chỉ cần dòng của phiên chấm
        return 1

    def score(
        self,
        panel: pd.DataFrame,
        rows: np.ndarray,
        sessions: Sequence[int],  # noqa: ARG002
        horizon: int,  # noqa: ARG002
    ) -> tuple[pd.Series, dict[str, Any]]:
        """Chấm bằng Booster đã lưu, không fit lại."""
        x = panel.loc[rows, list(self.features)]
        pred = pd.Series(np.asarray(self.predict(None, x), dtype="float64"), index=x.index)
        return pred, {"fit_fold": self.fit_fold, "fit_session": self.fit_session, "features": len(self.features)}
