"""ml-trainer: train + log MLflow, đăng ký model, gán alias @champion khi đạt tiêu chí.

Outputs : MLflow model vnstock-volatility
Port from: archive/v1-poc → (mới)

Đánh giá **walk-forward theo thời gian** (working-agreement §4): ``folds`` cửa sổ test liên tiếp, mỗi cửa sổ
``fold_days`` phiên; model của fold k chỉ học các phiên mà nhãn (H phiên sau) kết thúc *trước* cửa sổ test.
So với baseline naive (biến động 20 phiên vừa qua). Model là *ứng viên* khi MAE trung bình thấp hơn cả naive lẫn
champion hiện tại; đổi @champion đang có cần PR + ``--promote`` (ADR-0008).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from vnstock_ml.features import BASELINE, FEATURES

MODEL_PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 1.0}


@dataclass
class Fold:
    k: int
    train_until: object  # trade_date cuối cùng được học (nhãn kết thúc trước test_from)
    test_from: object
    test_to: object


@dataclass
class Report:
    folds: list[Fold]
    metrics: dict[str, pd.DataFrame] = field(default_factory=dict)  # model → bảng metric từng fold

    def mean(self, model: str, metric: str = "mae") -> float:
        return float(self.metrics[model][metric].mean())


def make_model():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(random_state=0, **MODEL_PARAMS)


def walk_forward_folds(dates: list, horizon: int, folds: int, fold_days: int) -> list[Fold]:
    """Cửa sổ test là ``folds × fold_days`` phiên cuối *có nhãn*; khoảng trống ``horizon`` phiên trước mỗi cửa sổ."""
    dates = sorted(dates)
    need = folds * fold_days + horizon + 1
    if len(dates) < need + 60:
        raise ValueError(f"cần ≥ {need + 60} phiên có nhãn, chỉ có {len(dates)}")
    out = []
    for k in range(folds):
        start = len(dates) - (folds - k) * fold_days
        out.append(Fold(k, dates[start - horizon - 1], dates[start], dates[start + fold_days - 1]))
    return out


def _scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))), "n": int(len(y))}


def evaluate(labeled: pd.DataFrame, horizon: int, folds: int, fold_days: int, model_factory=make_model) -> Report:
    """Walk-forward trên các dòng có nhãn. Trả metric từng fold cho ``naive`` và ``model``."""
    fs = walk_forward_folds(labeled["trade_date"].unique().tolist(), horizon, folds, fold_days)
    rows: dict[str, list[dict]] = {"naive": [], "model": []}
    for f in fs:
        train = labeled[labeled["trade_date"] <= f.train_until]
        test = labeled[(labeled["trade_date"] >= f.test_from) & (labeled["trade_date"] <= f.test_to)]
        y = test["target"].to_numpy()
        m = model_factory().fit(train[FEATURES], train["target"])
        for name, pred in (("naive", test[BASELINE].to_numpy()), ("model", m.predict(test[FEATURES]))):
            rows[name].append({"fold": f.k, "test_from": f.test_from, "test_to": f.test_to, **_scores(y, pred)})
    report = Report(fs, {k: pd.DataFrame(v) for k, v in rows.items()})
    for name in ("model",):
        t = report.metrics[name]
        t["skill_mae"] = 1 - t["mae"] / report.metrics["naive"]["mae"]
    return report


def is_better(new_mae: float, naive_mae: float, champion_mae: float | None) -> bool:
    """Tiêu chí lên @champion: thắng naive, và thắng champion hiện tại (nếu có)."""
    return new_mae < naive_mae and (champion_mae is None or new_mae < champion_mae)
