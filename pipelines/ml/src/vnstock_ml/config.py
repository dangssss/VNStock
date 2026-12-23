"""Cấu hình khối ML (task T030; ADR-0013).

Mọi tham số của khối ML nằm ở mục ``ml:`` trong ``configs/env/base.yaml`` (ghi đè theo môi trường hoặc biến môi trường
``VNSTOCK__ML__...``). Module này đọc mục đó **một lần**, kiểm giá trị, rồi trả về một đối tượng bất biến. Code còn lại
không đọc YAML trực tiếp, nên:

- một tham số chỉ có một chỗ khai (không có hằng số trùng trong code, vd. horizon 5 vừa ở nhãn vừa ở split);
- sai cấu hình (vd. ``folds: 0``) bị chặn ngay lúc khởi động, không đợi tới giữa lần train;
- ``MLConfig.as_params()`` đưa nguyên cấu hình vào MLflow, nên run nào cũng biết mình chạy với tham số gì.

Seed tập trung ở ``ml.seed``: mọi chỗ cần ngẫu nhiên gọi :func:`rng` thay vì tự đặt seed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vnstock_common.settings import load_settings, repo_root
from vnstock_ml.modeling.split import SESSIONS_PER_YEAR

SOURCES = ("delta", "parquet", "dnse_crawl")
FEATURE_SOURCES = ("table", "compute")
SINKS = ("delta", "mongo", "parquet")
MONITOR_SINKS = ("delta", "parquet")


@dataclass(frozen=True)
class DataConfig:
    source: str
    path: Path
    exchange_history: Path
    last_good: Path


@dataclass(frozen=True)
class FeaturesConfig:
    """T080: bảng ``gold.ml_features`` (ADR-0013 mục 3). Log 2026-12-22-ml-features-spark-t080 mục 1.6."""

    source: str  # table = đọc bảng | compute = tính bằng pandas (parity, ablation, test)
    path: Path | None  # None = dataset trên lake; dev: thư mục Delta cục bộ
    master: str
    driver_memory: str


@dataclass(frozen=True)
class DQConfig:
    price_tol: float
    tick_vnd: int
    min_coverage: float
    max_stale_sessions: int


@dataclass(frozen=True)
class UniverseConfig:
    min_value_vnd: int
    min_traded_ratio: float
    min_history: int


@dataclass(frozen=True)
class TrainingConfig:
    years: int
    folds: int
    val_folds: int
    fold_days: int
    har_windows: tuple[int, ...]


@dataclass(frozen=True)
class LgbmConfig:
    """LightGBM (T060): tham số cây + early stopping; objective ``gamma`` cố định trong code."""

    learning_rate: float
    num_leaves: int
    min_data_in_leaf: int
    feature_fraction: float
    bagging_fraction: float
    bagging_freq: int
    lambda_l2: float
    max_rounds: int
    early_stopping_rounds: int
    es_sessions: int
    refit_full: bool
    num_threads: int


#: Tham số cây được tinh chỉnh ở T061 (kế hoạch: num_leaves, min_data_in_leaf, learning_rate, feature_fraction).
TUNED_PARAMS: tuple[str, ...] = ("num_leaves", "min_data_in_leaf", "learning_rate", "feature_fraction")


@dataclass(frozen=True)
class LgbmTuningConfig:
    """T061: số cấu hình và lưới giá trị của từng tham số trong :data:`TUNED_PARAMS`."""

    n_configs: int
    num_leaves: tuple[int, ...]
    min_data_in_leaf: tuple[int, ...]
    learning_rate: tuple[float, ...]
    feature_fraction: tuple[float, ...]

    def space(self) -> dict[str, tuple]:
        return {k: getattr(self, k) for k in TUNED_PARAMS}


@dataclass(frozen=True)
class SparkGbtConfig:
    """Spark ML GBTRegressor (T068): tham số cây dịch từ :class:`LgbmConfig`; loss ``squared`` trên ``ln y²``."""

    max_depth: int
    step_size: float
    max_iter: int
    validation_tol: float
    subsampling_rate: float
    feature_subset: str
    min_instances_per_node: int
    max_bins: int
    master: str
    driver_memory: str


@dataclass(frozen=True)
class MonitoringConfig:
    """Ngưỡng monitoring (ADR-0013 mục 9): T071 in vào model card, T082 dùng khi chấm hằng ngày."""

    psi_watch: float
    psi_alert: float
    live_window_sessions: int


@dataclass(frozen=True)
class GovernanceConfig:
    """T071: ngưỡng của cổng duyệt (ADR-0013 mục 5) và chủ model (notebook MLOps §61)."""

    owner: str
    min_skill_kpi: float
    alpha: float
    min_worst_fold_skill: float
    monitoring: MonitoringConfig


@dataclass(frozen=True)
class PredictionConfig:
    """T081: batch prediction (ADR-0013 mục 7). Ngưỡng có bằng chứng ở log 2026-12-21-ml-predict-t081 mục 1.4, 1.8."""

    lookback_days: int
    ref_sessions: int
    max_median_shift: float
    min_coverage: float
    out_dir: Path
    sinks: tuple[str, ...]


@dataclass(frozen=True)
class MonitorConfig:
    """T082: monitor (ADR-0013 mục 9). Ngưỡng PSI và cửa sổ trượt ở ``governance.monitoring``."""

    reference_sessions: int
    out_dir: Path
    sinks: tuple[str, ...]
    notify: bool


@dataclass(frozen=True)
class MLConfig:
    tracking_uri: str
    experiment: str
    registered_model: str
    seed: int
    horizon_days: int
    label_floor: float
    data: DataConfig
    features: FeaturesConfig
    dq: DQConfig
    universe: UniverseConfig
    training: TrainingConfig
    lgbm: LgbmConfig
    lgbm_tuning: LgbmTuningConfig
    spark_gbt: SparkGbtConfig
    governance: GovernanceConfig
    prediction: PredictionConfig
    monitor: MonitorConfig
    #: T072: promote đòi URL PR và run cổng trên commit sạch (staging, prod); ``False`` ở dev (log T072 mục 1.3).
    strict_promote: bool
    #: Số ngày tối thiểu một ``@challenger`` được chấm bóng trước khi train tuần thay nó (T083).
    challenger_hold_days: int

    @property
    def gap_days(self) -> int:
        """Khoảng trống giữa train và test của walk-forward = horizon (nhãn nhìn trước ``H`` phiên, ADR-0013 mục 4)."""
        return self.horizon_days

    def as_params(self) -> dict[str, str]:
        """Cấu hình phẳng ``training.folds`` → ``"6"`` để log vào MLflow (params chỉ nhận chuỗi)."""
        out: dict[str, str] = {}

        def walk(prefix: str, obj: Any) -> None:
            for f in fields(obj):
                v = getattr(obj, f.name)
                key = f"{prefix}{f.name}"
                if is_dataclass(v):
                    walk(f"{key}.", v)
                else:
                    out[key] = ",".join(map(str, v)) if isinstance(v, tuple) else str(v)

        walk("", self)
        return out


def _resolve(path: str, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def _fraction(text: str) -> bool:
    """``True`` nếu ``text`` là số trong (0; 1] — dạng tỉ lệ của ``featureSubsetStrategy`` trong Spark."""
    try:
        return 0 < float(text) <= 1
    except ValueError:
        return False


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"Cấu hình ml không hợp lệ: {msg}")


def load_config(settings: Mapping | None = None, root: Path | None = None) -> MLConfig:
    """Đọc và kiểm mục ``ml:``. ``settings`` mặc định là :func:`load_settings` của môi trường hiện tại."""
    settings = load_settings() if settings is None else settings
    root = repo_root() if root is None else root
    ml = settings["ml"]
    d, q, u, t, g, gt = ml["data"], ml["dq"], ml["universe"], ml["training"], ml["lgbm"], ml["lgbm_tuning"]
    gv = ml["governance"]
    mo = gv["monitoring"]
    sg = ml["spark_gbt"]
    pr = ml["prediction"]
    mn = ml["monitor"]
    fe = ml["features"]
    cfg = MLConfig(
        tracking_uri=str(ml["tracking_uri"]),
        experiment=str(ml["experiment"]),
        registered_model=str(ml["registry"]["volatility_model"]),
        seed=int(ml["seed"]),
        horizon_days=int(ml["prediction"]["horizon_days"]),
        label_floor=float(ml["label"]["floor"]),
        data=DataConfig(
            source=str(d["source"]),
            path=_resolve(d["path"], root),
            exchange_history=_resolve(d["exchange_history"], root),
            last_good=_resolve(d["last_good"], root),
        ),
        features=FeaturesConfig(
            source=str(fe["source"]),
            path=_resolve(fe["path"], root) if fe.get("path") else None,
            master=str(fe["master"]),
            driver_memory=str(fe["driver_memory"]),
        ),
        dq=DQConfig(
            price_tol=float(q["price_tol"]),
            tick_vnd=int(q["tick_vnd"]),
            min_coverage=float(q["min_coverage"]),
            max_stale_sessions=int(q["max_stale_sessions"]),
        ),
        universe=UniverseConfig(
            min_value_vnd=int(u["min_value_vnd"]),
            min_traded_ratio=float(u["min_traded_ratio"]),
            min_history=int(u["min_history"]),
        ),
        training=TrainingConfig(
            years=int(t["years"]),
            folds=int(t["folds"]),
            val_folds=int(t["val_folds"]),
            fold_days=int(t["fold_days"]),
            har_windows=tuple(int(w) for w in t["har_windows"]),
        ),
        lgbm=LgbmConfig(
            learning_rate=float(g["learning_rate"]),
            num_leaves=int(g["num_leaves"]),
            min_data_in_leaf=int(g["min_data_in_leaf"]),
            feature_fraction=float(g["feature_fraction"]),
            bagging_fraction=float(g["bagging_fraction"]),
            bagging_freq=int(g["bagging_freq"]),
            lambda_l2=float(g["lambda_l2"]),
            max_rounds=int(g["max_rounds"]),
            early_stopping_rounds=int(g["early_stopping_rounds"]),
            es_sessions=int(g["es_sessions"]),
            refit_full=_bool(g["refit_full"]),
            num_threads=int(g["num_threads"]),
        ),
        lgbm_tuning=LgbmTuningConfig(
            n_configs=int(gt["n_configs"]),
            num_leaves=tuple(int(v) for v in gt["num_leaves"]),
            min_data_in_leaf=tuple(int(v) for v in gt["min_data_in_leaf"]),
            learning_rate=tuple(float(v) for v in gt["learning_rate"]),
            feature_fraction=tuple(float(v) for v in gt["feature_fraction"]),
        ),
        spark_gbt=SparkGbtConfig(
            max_depth=int(sg["max_depth"]),
            step_size=float(sg["step_size"]),
            max_iter=int(sg["max_iter"]),
            validation_tol=float(sg["validation_tol"]),
            subsampling_rate=float(sg["subsampling_rate"]),
            feature_subset=str(sg["feature_subset"]),
            min_instances_per_node=int(sg["min_instances_per_node"]),
            max_bins=int(sg["max_bins"]),
            master=str(sg["master"]),
            driver_memory=str(sg["driver_memory"]),
        ),
        governance=GovernanceConfig(
            owner=str(gv["owner"]).strip(),
            min_skill_kpi=float(gv["min_skill_kpi"]),
            alpha=float(gv["alpha"]),
            min_worst_fold_skill=float(gv["min_worst_fold_skill"]),
            monitoring=MonitoringConfig(
                psi_watch=float(mo["psi_watch"]),
                psi_alert=float(mo["psi_alert"]),
                live_window_sessions=int(mo["live_window_sessions"]),
            ),
        ),
        prediction=PredictionConfig(
            lookback_days=int(pr["lookback_days"]),
            ref_sessions=int(pr["ref_sessions"]),
            max_median_shift=float(pr["max_median_shift"]),
            min_coverage=float(pr["min_coverage"]),
            out_dir=_resolve(pr["out_dir"], root),
            sinks=tuple(str(x) for x in pr["sinks"]),
        ),
        monitor=MonitorConfig(
            reference_sessions=int(mn["reference_sessions"]),
            out_dir=_resolve(mn["out_dir"], root),
            sinks=tuple(str(x) for x in mn["sinks"]),
            notify=bool(mn["notify"]),
        ),
        strict_promote=ml["registry"]["strict_promote"],
        challenger_hold_days=int(ml["registry"]["challenger_hold_days"]),
    )
    _check(isinstance(cfg.strict_promote, bool), "ml.registry.strict_promote phải là true/false")
    _check(cfg.challenger_hold_days >= 14, "ml.registry.challenger_hold_days ≥ 14 (ADR-0013 mục 11: ≥ 2 tuần)")
    _check(cfg.data.source in SOURCES, f"ml.data.source phải thuộc {SOURCES}, đang là {cfg.data.source!r}")
    _check(
        cfg.features.source in FEATURE_SOURCES,
        f"ml.features.source phải thuộc {FEATURE_SOURCES}, đang là {cfg.features.source!r}",
    )
    _check(cfg.horizon_days >= 1, "ml.prediction.horizon_days ≥ 1")
    _check(cfg.label_floor > 0, "ml.label.floor > 0 (nhãn đi qua log và QLIKE)")
    _check(0 < cfg.dq.price_tol < 0.05, "ml.dq.price_tol trong (0; 0,05)")
    _check(cfg.dq.tick_vnd > 0, "ml.dq.tick_vnd > 0")
    _check(0 < cfg.dq.min_coverage < 1, "ml.dq.min_coverage trong (0; 1)")
    _check(cfg.dq.max_stale_sessions >= 0, "ml.dq.max_stale_sessions ≥ 0")
    _check(0 < cfg.universe.min_traded_ratio <= 1, "ml.universe.min_traded_ratio trong (0; 1]")
    _check(
        cfg.universe.min_history >= 1 and cfg.universe.min_value_vnd >= 0,
        "ml.universe: min_history ≥ 1, min_value_vnd ≥ 0",
    )
    _check(
        cfg.training.years >= 1
        and cfg.training.folds >= 1
        and cfg.training.val_folds >= 1
        and cfg.training.fold_days >= 1,
        "ml.training: years, folds, val_folds, fold_days ≥ 1",
    )
    _check(
        len(cfg.training.har_windows) > 0 and all(w > 22 for w in cfg.training.har_windows),
        "ml.training.har_windows: ít nhất một cửa sổ, mỗi cửa sổ > 22 phiên (HAR cần lag tháng)",
    )
    lg = cfg.lgbm
    _check(
        0 < lg.learning_rate <= 1 and lg.num_leaves >= 2 and lg.min_data_in_leaf >= 1,
        "ml.lgbm: 0 < learning_rate ≤ 1, num_leaves ≥ 2, min_data_in_leaf ≥ 1",
    )
    _check(
        0 < lg.feature_fraction <= 1 and 0 < lg.bagging_fraction <= 1 and lg.bagging_freq >= 0 and lg.lambda_l2 >= 0,
        "ml.lgbm: feature_fraction, bagging_fraction trong (0; 1], bagging_freq ≥ 0, lambda_l2 ≥ 0",
    )
    _check(
        lg.max_rounds >= 1 and lg.early_stopping_rounds >= 1 and lg.num_threads >= 1,
        "ml.lgbm: max_rounds, early_stopping_rounds, num_threads ≥ 1",
    )
    _check(
        cfg.lgbm.es_sessions >= cfg.training.fold_days
        and cfg.lgbm.es_sessions + cfg.horizon_days < cfg.training.years * SESSIONS_PER_YEAR // 2,
        "ml.lgbm.es_sessions: ≥ fold_days và đoạn early stopping (+ gap) < nửa cửa sổ train",
    )
    tu = cfg.lgbm_tuning
    _check(
        all(len(v) >= 1 and len(set(v)) == len(v) for v in tu.space().values())
        and all(v >= 2 for v in tu.num_leaves)
        and all(v >= 1 for v in tu.min_data_in_leaf)
        and all(0 < v <= 1 for v in (*tu.learning_rate, *tu.feature_fraction)),
        "ml.lgbm_tuning: mỗi tham số có ít nhất một giá trị, không trùng, cùng miền hợp lệ như ml.lgbm",
    )
    n_grid = math.prod(len(v) for v in tu.space().values())
    _check(
        2 <= tu.n_configs <= min(30, n_grid + 1),
        f"ml.lgbm_tuning.n_configs trong [2; 30] (kế hoạch T061) và ≤ số điểm lưới + 1 = {n_grid + 1}",
    )
    sp = cfg.spark_gbt
    _check(
        1 <= sp.max_depth <= 30 and 0 < sp.step_size <= 1 and sp.max_iter >= 1 and sp.validation_tol >= 0,
        "ml.spark_gbt: max_depth trong [1; 30] (giới hạn Spark), 0 < step_size ≤ 1, max_iter ≥ 1, validation_tol ≥ 0",
    )
    _check(
        0 < sp.subsampling_rate <= 1 and sp.min_instances_per_node >= 1 and sp.max_bins >= 2,
        "ml.spark_gbt: subsampling_rate trong (0; 1], min_instances_per_node ≥ 1, max_bins ≥ 2",
    )
    _check(
        sp.feature_subset in ("auto", "all", "onethird", "sqrt", "log2") or _fraction(sp.feature_subset),
        'ml.spark_gbt.feature_subset: tên chiến lược của Spark hoặc tỉ lệ trong (0; 1] dạng chuỗi, vd "0.5"',
    )
    _check(
        sp.master.startswith("local[") and bool(sp.driver_memory),
        "ml.spark_gbt: master là local[n] (local mode, ADR-0013) và driver_memory không rỗng",
    )
    gov = cfg.governance
    _check(bool(gov.owner), "ml.governance.owner không được rỗng (notebook MLOps §61: thiếu chủ model → từ chối)")
    _check(
        0 <= gov.min_skill_kpi < 1 and 0 < gov.alpha < 1 and -1 < gov.min_worst_fold_skill < 1,
        "ml.governance: min_skill_kpi trong [0; 1), alpha trong (0; 1), min_worst_fold_skill trong (−1; 1)",
    )
    _check(
        0 < gov.monitoring.psi_watch < gov.monitoring.psi_alert and gov.monitoring.live_window_sessions >= 1,
        "ml.governance.monitoring: 0 < psi_watch < psi_alert, live_window_sessions ≥ 1",
    )
    pc = cfg.prediction
    _check(
        pc.ref_sessions >= 1 and pc.max_median_shift > 1 and 0 < pc.min_coverage <= 1,
        "ml.prediction: ref_sessions ≥ 1, max_median_shift > 1, min_coverage trong (0; 1]",
    )
    _check(
        len(pc.sinks) >= 1 and len(set(pc.sinks)) == len(pc.sinks) and set(pc.sinks) <= set(SINKS),
        f"ml.prediction.sinks: ít nhất một sink, không trùng, thuộc {SINKS}",
    )
    need = min(cfg.training.har_windows) + cfg.horizon_days + 1 + 60 + pc.ref_sessions
    _check(
        pc.lookback_days * 5 // 7 >= need,
        f"ml.prediction.lookback_days quá ngắn: ~{pc.lookback_days * 5 // 7} phiên < {need} phiên cần"
        " (cửa sổ HAR nhỏ nhất + H + 1 + 60 phiên cho cc60 + ref_sessions). Champion HAR cửa sổ lớn hơn thì predict tự"
        " đọc dài hơn",
    )
    mc = cfg.monitor
    _check(
        mc.reference_sessions >= 60
        and len(mc.sinks) >= 1
        and len(set(mc.sinks)) == len(mc.sinks)
        and set(mc.sinks) <= set(MONITOR_SINKS),
        f"ml.monitor: reference_sessions ≥ 60 (cửa sổ dài nhất của feature), sinks thuộc {MONITOR_SINKS}, không trùng",
    )
    return cfg


def _bool(v: Any) -> bool:
    """YAML cho bool thật; biến môi trường cho chuỗi ("true"/"false") — không dùng bool("false") = True."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s not in {"true", "false", "1", "0"}:
        raise ValueError(f"Cấu hình ml không hợp lệ: cần true/false, đang là {v!r}")
    return s in {"true", "1"}


def rng(cfg: MLConfig, stream: int = 0) -> np.random.Generator:
    """Bộ sinh số ngẫu nhiên từ ``ml.seed``; ``stream`` tách luồng độc lập (vd. mỗi seed lặp của LightGBM)."""
    return np.random.default_rng([cfg.seed, stream])


def to_dict(cfg: MLConfig) -> dict[str, Any]:
    """Dạng dict (đường dẫn thành chuỗi) — cho model card và log."""
    d = asdict(cfg)
    for k in ("path", "exchange_history", "last_good"):
        d["data"][k] = str(d["data"][k])
    d["features"]["path"] = None if d["features"]["path"] is None else str(d["features"]["path"])
    d["prediction"]["out_dir"] = str(d["prediction"]["out_dir"])
    d["monitor"]["out_dir"] = str(d["monitor"]["out_dir"])
    return d
