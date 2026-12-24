"""LightGBM — ứng viên chính (task T060; ADR-0013 mục 1, 4, 5).

- **Loss = thước đo chính.** ``objective="gamma"`` trên nhãn phương sai ``y²`` (log-link, dự báo luôn dương).
  Deviance của phân phối Gamma bằng 2·QLIKE, nên mô hình được fit đúng theo thước đo dùng để chọn và tính KPI
  (Patton 2011).
- **Walk-forward.** Fit một lần mỗi fold (:mod:`vnstock_ml.modeling.split`) trên cửa sổ train của fold (1.000 phiên,
  khoảng trống ``H`` trước phiên chấm đầu), rồi chấm cả 21 phiên của fold. HAR thì fit lại mỗi phiên.
  - Production train lại theo DAG tuần (ADR-0013 mục 4), tức mô hình cũ tối đa 5 + H phiên. Ở đây mô hình cũ tới
    21 + H phiên, nên phép chấm thiệt cho LightGBM hơn là lợi.
  - 12 fold (fit có early stopping + fit lại) mất ~50 s, nên tinh chỉnh (T061, ≤ 30 cấu hình × 6 fold) vẫn rẻ.
- **Early stopping** trên ``es_sessions`` phiên cuối cửa sổ train. Phần fit bên trong dừng sớm hơn ``H`` phiên, cùng
  luật ``s + H < t`` của split: nhãn của phần fit không đọc lợi suất nằm trong đoạn early stopping.
  - Metric ``gamma_deviance`` của LightGBM = 2·Σ QLIKE trên đoạn đó, với nhãn lưu float32 và dự báo cộng 1e-9 (test
    ``test_lgbm.py``). Dừng theo nó vì vậy là dừng theo QLIKE.
  - ``refit_full``: fit lại trên cả cửa sổ với số cây tốt nhất, để dùng cả ``es_sessions + H`` phiên mới nhất.
- **Tái lập (C08).** ``seed`` = ``ml.seed``, ``deterministic=True``, ``force_col_wise=True``. Số luồng chỉ đổi tốc độ:
  đo trên fold val0 và test5, 1, 4 và 8 luồng cho dự báo trùng tuyệt đối (log T060, mục 8).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from vnstock_ml.config import LgbmConfig
from vnstock_ml.features.v1 import CATEGORICAL
from vnstock_ml.modeling.split import Fold, in_folds

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LgbmFoldInfo:
    fold: str
    train_start: int
    train_end: int
    fit_end: int  # phiên cuối của phần fit khi early stopping
    es_start: int  # phiên đầu đoạn early stopping
    n_fit: int
    n_es: int
    n_train: int  # số dòng của lần fit cuối (= n_fit nếu không refit)
    best_iter: int
    es_qlike: float  # QLIKE trung bình trên đoạn early stopping tại best_iter
    seconds: float


@dataclass
class LgbmResult:
    pred: np.ndarray  # σ̂ (độ lệch chuẩn ngày) cho mọi dòng thuộc fold, NaN ở dòng khác
    folds: list[LgbmFoldInfo]
    features: tuple[str, ...]
    boosters: dict[str, object] = field(default_factory=dict)  # tên fold → Booster

    def fold_table(self) -> pd.DataFrame:
        return pd.DataFrame([vars(x) for x in self.folds])


def lgbm_params(lc: LgbmConfig, seed: int) -> dict:
    """Tham số LightGBM đầy đủ: cấu hình ``ml.lgbm`` + phần cố định (objective, metric, tái lập)."""
    return {
        "objective": "gamma",
        "metric": "gamma_deviance",
        "learning_rate": lc.learning_rate,
        "num_leaves": lc.num_leaves,
        "min_data_in_leaf": lc.min_data_in_leaf,
        "feature_fraction": lc.feature_fraction,
        "bagging_fraction": lc.bagging_fraction,
        "bagging_freq": lc.bagging_freq,
        "lambda_l2": lc.lambda_l2,
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": lc.num_threads,
        "verbose": -1,
    }


def params_text(lc: LgbmConfig, seed: int) -> dict[str, str]:
    """:func:`lgbm_params` dạng chuỗi: ghi vào meta, params của MLflow, và so với lần chạy trước."""
    return {k: str(v) for k, v in lgbm_params(lc, seed).items()}


def inner_split(fold: Fold, es_sessions: int, horizon: int) -> tuple[int, int]:
    """(phiên cuối phần fit, phiên đầu đoạn early stopping) trong cửa sổ train của ``fold``.

    Đoạn early stopping = ``es_sessions`` phiên cuối; phần fit kết thúc ở ``es_start − H − 1`` (luật ``s + H < t``).
    """
    es_start = fold.train_end - es_sessions + 1
    fit_end = es_start - horizon - 1
    if fit_end <= fold.train_start:
        raise ValueError(f"{fold.name}: cửa sổ train quá ngắn cho đoạn early stopping {es_sessions} phiên")
    return fit_end, es_start


def _dataset(lgb, frame: pd.DataFrame, idx: np.ndarray, features: tuple[str, ...], reference=None):
    x = frame.iloc[idx][list(features)]
    y2 = np.square(frame["y"].to_numpy("float64")[idx])
    cat = [c for c in CATEGORICAL if c in features]
    return lgb.Dataset(x, label=y2, categorical_feature=cat, reference=reference, free_raw_data=True)


def to_sigma(var: np.ndarray, floor: float) -> np.ndarray:
    """σ̂ từ phương sai dự báo, chặn dưới ở ``floor`` như nhãn."""
    return np.sqrt(np.clip(var, floor**2, None))


def lgbm_forecast(
    panel: pd.DataFrame,
    folds: list[Fold],
    features: tuple[str, ...],
    lc: LgbmConfig,
    seed: int,
    horizon: int,
    floor: float,
    *,
    keep_boosters: tuple[str, ...] = (),
) -> LgbmResult:
    """Fit + chấm mọi fold. ``panel`` cần ``sess, in_universe, y`` và các cột ``features``.

    Dòng train: trong universe, có nhãn, phiên thuộc cửa sổ train của fold. Dòng chấm: mọi dòng có phiên thuộc fold
    (lọc universe khi tính điểm). ``keep_boosters``: tên fold cần giữ Booster (vd. fold chấm cuối, để ghi model).
    """
    import lightgbm as lgb

    params = lgbm_params(lc, seed)
    sess = panel["sess"].to_numpy()
    labeled = panel["in_universe"].to_numpy(bool) & panel["y"].notna().to_numpy()
    out = np.full(len(panel), np.nan)
    infos: list[LgbmFoldInfo] = []
    boosters: dict[str, object] = {}
    for fold in folds:
        t0 = time.time()
        fit_end, es_start = inner_split(fold, lc.es_sessions, horizon)
        fit_idx = np.flatnonzero(labeled & (sess >= fold.train_start) & (sess <= fit_end))
        es_idx = np.flatnonzero(labeled & (sess >= es_start) & (sess <= fold.train_end))
        d_fit = _dataset(lgb, panel, fit_idx, features)
        d_es = _dataset(lgb, panel, es_idx, features, reference=d_fit)
        ev: dict = {}
        booster = lgb.train(
            params,
            d_fit,
            num_boost_round=lc.max_rounds,
            valid_sets=[d_es],
            valid_names=["es"],
            callbacks=[lgb.early_stopping(lc.early_stopping_rounds, verbose=False), lgb.record_evaluation(ev)],
        )
        best = int(booster.best_iteration) or lc.max_rounds
        es_q = float(ev["es"]["gamma_deviance"][best - 1]) / (2 * len(es_idx))
        n_train = len(fit_idx)
        if lc.refit_full:
            all_idx = np.flatnonzero(labeled & (sess >= fold.train_start) & (sess <= fold.train_end))
            booster = lgb.train(params, _dataset(lgb, panel, all_idx, features), num_boost_round=best)
            n_train = len(all_idx)
        test_idx = np.flatnonzero((sess >= fold.test_start) & (sess <= fold.test_end))
        var = booster.predict(panel.iloc[test_idx][list(features)], num_iteration=best)
        out[test_idx] = to_sigma(var, floor)
        if fold.name in keep_boosters:
            boosters[fold.name] = booster
        infos.append(
            LgbmFoldInfo(
                fold=fold.name,
                train_start=fold.train_start,
                train_end=fold.train_end,
                fit_end=fit_end,
                es_start=es_start,
                n_fit=len(fit_idx),
                n_es=len(es_idx),
                n_train=n_train,
                best_iter=best,
                es_qlike=es_q,
                seconds=time.time() - t0,
            )
        )
    return LgbmResult(out, infos, tuple(features), boosters)


@dataclass(frozen=True)
class Variant:
    """Một phương án LightGBM: bộ feature + cấu hình cây."""

    features: tuple[str, ...]
    config: LgbmConfig


@dataclass
class VariantRun:
    preds: pd.DataFrame  # cột = tên phương án, index = dòng panel thuộc cửa sổ chấm của các fold đã chạy
    folds: pd.DataFrame  # một dòng mỗi (phương án, fold): số cây, QLIKE đoạn early stopping, số dòng, thời gian
    seconds: dict[str, float]  # thời gian fit + dự báo của mỗi phương án

    def join(self, other: VariantRun) -> VariantRun:
        return VariantRun(
            self.preds.join(other.preds),
            pd.concat([self.folds, other.folds], ignore_index=True),
            self.seconds | other.seconds,
        )


def run_variants(
    panel: pd.DataFrame,
    folds: Sequence[Fold],
    variants: Mapping[str, Variant],
    key: str,
    seed: int,
    horizon: int,
    floor: float,
) -> VariantRun:
    """:func:`lgbm_forecast` cho từng phương án, cùng fold, seed và ô chấm.

    ``key``: tên cột ghi tên phương án trong ``VariantRun.folds``.
    """
    idx = np.flatnonzero(in_folds(panel["sess"], folds))
    preds, infos, seconds = {}, [], {}
    for name, v in variants.items():
        t0 = time.time()
        r = lgbm_forecast(panel, list(folds), v.features, v.config, seed, horizon, floor)
        preds[name], seconds[name] = r.pred[idx], time.time() - t0
        infos.append(r.fold_table().assign(**{key: name}))
        trees = [x.best_iter for x in r.folds]
        log.info("%s: %d feature, %.0fs, số cây %s", name, len(v.features), seconds[name], trees)
    return VariantRun(pd.DataFrame(preds, index=panel.index[idx]), pd.concat(infos, ignore_index=True), seconds)
