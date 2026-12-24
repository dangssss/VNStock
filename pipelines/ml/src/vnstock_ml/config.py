"""Cấu hình khối ML (task T030; ADR-0013).

Mọi tham số của khối ML nằm ở mục ``ml:`` trong ``configs/env/base.yaml`` (ghi đè theo môi trường hoặc biến môi trường
``VNSTOCK__ML__...``). Module này đọc mục đó **một lần**, kiểm giá trị, rồi trả về một đối tượng bất biến. Code còn lại
không đọc YAML trực tiếp, nên:

- một tham số chỉ có một chỗ khai (không có hằng số trùng trong code, vd. horizon 5 vừa ở nhãn vừa ở split);
- sai cấu hình (vd. ``folds: 0``) bị chặn ngay lúc khởi động, không đợi tới giữa lần train;
- ``MLConfig.as_params()`` đưa nguyên cấu hình vào MLflow, nên run nào cũng biết mình chạy với tham số gì.

Seed tập trung ở ``ml.seed``: LightGBM, xáo nhãn, bootstrap và hoán vị đều lấy seed từ đó.
"""

from __future__ import annotations

import math
import types
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

from vnstock_common.settings import load_settings, repo_root

SOURCES = ("delta", "parquet", "dnse_crawl")
FEATURE_SOURCES = ("table", "compute")
SINKS = ("delta", "mongo", "parquet")
MONITOR_SINKS = ("delta", "parquet")
#: Số phiên một năm (đo trên lịch 2013–2025: 247–252, trung bình 249,6).
SESSIONS_PER_YEAR = 250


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

    @property
    def train_sessions(self) -> int:
        """Độ dài cửa sổ train tính theo phiên."""
        return self.years * SESSIONS_PER_YEAR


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
    sector_map: Path | None  # None = silver.sector_map trên lake; dev: bản export Parquet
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


# --- đọc: kiểu khai trong dataclass quyết định cách đổi giá trị ------------------------------------------------------


def _bool(v: Any) -> bool:
    """YAML cho bool thật; biến môi trường cho chuỗi ("true"/"false") — không dùng bool("false") = True."""
    s = str(v).strip().lower()
    if s not in {"true", "false", "1", "0"}:
        raise ValueError(f"Cấu hình ml không hợp lệ: cần true/false, đang là {v!r}")
    return s in {"true", "1"}


def _path(v: Any) -> Path:
    """Đường dẫn tương đối tính từ gốc repo."""
    p = Path(v)
    return p if p.is_absolute() else repo_root() / p


_CONVERT = {bool: _bool, Path: _path, str: lambda v: str(v).strip()}


def _convert(value: Any, kind: Any) -> Any:
    if is_dataclass(kind):
        return _section(kind, value)
    if get_origin(kind) is types.UnionType:  # X | None: khoá để trống trong YAML
        return _convert(value, get_args(kind)[0]) if value else None
    if get_origin(kind) is tuple:  # tuple[X, ...]
        return tuple(_convert(v, get_args(kind)[0]) for v in value)
    return _CONVERT.get(kind, kind)(value)


def _section(cls: type, raw: Mapping[str, Any]) -> Any:
    """Một mục YAML → dataclass ``cls`` cùng tên khoá."""
    return cls(**{name: _convert(raw[name], kind) for name, kind in get_type_hints(cls).items()})


def load_config(settings: Mapping | None = None) -> MLConfig:
    """Đọc và kiểm mục ``ml:``. ``settings`` mặc định là :func:`load_settings` của môi trường hiện tại."""
    ml = (load_settings() if settings is None else settings)["ml"]
    registry = ml["registry"]
    renamed = {  # khoá YAML khác tên trường của MLConfig
        "registered_model": registry["volatility_model"],
        "strict_promote": registry["strict_promote"],
        "challenger_hold_days": registry["challenger_hold_days"],
        "horizon_days": ml["prediction"]["horizon_days"],
        "label_floor": ml["label"]["floor"],
    }
    cfg = _section(MLConfig, {**ml, **renamed})
    for check in _CHECKS:
        check(cfg)
    return cfg


# --- kiểm giá trị, mỗi mục một hàm -----------------------------------------------------------------------------------


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"Cấu hình ml không hợp lệ: {msg}")


def _check_common(c: MLConfig) -> None:
    _check(c.challenger_hold_days >= 14, "ml.registry.challenger_hold_days ≥ 14 (ADR-0013 mục 11: ≥ 2 tuần)")
    _check(c.horizon_days >= 1, "ml.prediction.horizon_days ≥ 1")
    _check(c.label_floor > 0, "ml.label.floor > 0 (nhãn đi qua log và QLIKE)")


def _check_data(c: MLConfig) -> None:
    source, features, dq, u = c.data.source, c.features.source, c.dq, c.universe
    _check(source in SOURCES, f"ml.data.source phải thuộc {SOURCES}, đang là {source!r}")
    _check(features in FEATURE_SOURCES, f"ml.features.source phải thuộc {FEATURE_SOURCES}, đang là {features!r}")
    _check(0 < dq.price_tol < 0.05, "ml.dq.price_tol trong (0; 0,05)")
    _check(dq.tick_vnd > 0, "ml.dq.tick_vnd > 0")
    _check(0 < dq.min_coverage < 1, "ml.dq.min_coverage trong (0; 1)")
    _check(dq.max_stale_sessions >= 0, "ml.dq.max_stale_sessions ≥ 0")
    _check(0 < u.min_traded_ratio <= 1, "ml.universe.min_traded_ratio trong (0; 1]")
    _check(u.min_history >= 1 and u.min_value_vnd >= 0, "ml.universe: min_history ≥ 1, min_value_vnd ≥ 0")


def _check_training(c: MLConfig) -> None:
    t = c.training
    _check(min(t.years, t.folds, t.val_folds, t.fold_days) >= 1, "ml.training: years, folds, val_folds, fold_days ≥ 1")
    _check(
        len(t.har_windows) > 0 and all(w > 22 for w in t.har_windows),
        "ml.training.har_windows: ít nhất một cửa sổ, mỗi cửa sổ > 22 phiên (HAR cần lag tháng)",
    )


def _check_lgbm(c: MLConfig) -> None:
    lg = c.lgbm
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
        lg.es_sessions >= c.training.fold_days and lg.es_sessions + c.horizon_days < c.training.train_sessions // 2,
        "ml.lgbm.es_sessions: ≥ fold_days và đoạn early stopping (+ gap) < nửa cửa sổ train",
    )


def _check_tuning(c: MLConfig) -> None:
    tu, space = c.lgbm_tuning, c.lgbm_tuning.space()
    _check(
        all(len(v) >= 1 and len(set(v)) == len(v) for v in space.values())
        and all(v >= 2 for v in tu.num_leaves)
        and all(v >= 1 for v in tu.min_data_in_leaf)
        and all(0 < v <= 1 for v in (*tu.learning_rate, *tu.feature_fraction)),
        "ml.lgbm_tuning: mỗi tham số có ít nhất một giá trị, không trùng, cùng miền hợp lệ như ml.lgbm",
    )
    n_grid = math.prod(len(v) for v in space.values())
    _check(
        2 <= tu.n_configs <= min(30, n_grid + 1),
        f"ml.lgbm_tuning.n_configs trong [2; 30] (kế hoạch T061) và ≤ số điểm lưới + 1 = {n_grid + 1}",
    )


def _fraction(text: str) -> bool:
    """``True`` nếu ``text`` là số trong (0; 1] — dạng tỉ lệ của ``featureSubsetStrategy`` trong Spark."""
    try:
        return 0 < float(text) <= 1
    except ValueError:
        return False


def _check_spark_gbt(c: MLConfig) -> None:
    sp = c.spark_gbt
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


def _check_governance(c: MLConfig) -> None:
    gov, mon = c.governance, c.governance.monitoring
    _check(bool(gov.owner), "ml.governance.owner không được rỗng (notebook MLOps §61: thiếu chủ model → từ chối)")
    _check(
        0 <= gov.min_skill_kpi < 1 and 0 < gov.alpha < 1 and -1 < gov.min_worst_fold_skill < 1,
        "ml.governance: min_skill_kpi trong [0; 1), alpha trong (0; 1), min_worst_fold_skill trong (−1; 1)",
    )
    _check(
        0 < mon.psi_watch < mon.psi_alert and mon.live_window_sessions >= 1,
        "ml.governance.monitoring: 0 < psi_watch < psi_alert, live_window_sessions ≥ 1",
    )


def _sinks_ok(sinks: tuple[str, ...], allowed: tuple[str, ...]) -> bool:
    return len(sinks) >= 1 and len(set(sinks)) == len(sinks) and set(sinks) <= set(allowed)


def _check_serving(c: MLConfig) -> None:
    pc, mc = c.prediction, c.monitor
    _check(
        pc.ref_sessions >= 1 and pc.max_median_shift > 1 and 0 < pc.min_coverage <= 1,
        "ml.prediction: ref_sessions ≥ 1, max_median_shift > 1, min_coverage trong (0; 1]",
    )
    _check(_sinks_ok(pc.sinks, SINKS), f"ml.prediction.sinks: ít nhất một sink, không trùng, thuộc {SINKS}")
    have = pc.lookback_days * 5 // 7
    need = min(c.training.har_windows) + c.horizon_days + 1 + 60 + pc.ref_sessions
    _check(
        have >= need,
        f"ml.prediction.lookback_days quá ngắn: ~{have} phiên < {need} phiên cần (cửa sổ HAR nhỏ nhất + H + 1 + 60"
        " phiên cho cc60 + ref_sessions). Champion HAR cửa sổ lớn hơn thì predict tự đọc dài hơn",
    )
    _check(
        mc.reference_sessions >= 60 and _sinks_ok(mc.sinks, MONITOR_SINKS),
        f"ml.monitor: reference_sessions ≥ 60 (cửa sổ dài nhất của feature), sinks thuộc {MONITOR_SINKS}, không trùng",
    )


_CHECKS = (
    _check_common,
    _check_data,
    _check_training,
    _check_lgbm,
    _check_tuning,
    _check_spark_gbt,
    _check_governance,
    _check_serving,
)


def to_dict(cfg: MLConfig) -> dict[str, Any]:
    """Dạng dict (đường dẫn thành chuỗi) — cho manifest và log."""

    def plain(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        return str(v) if isinstance(v, Path) else v

    return plain(asdict(cfg))
