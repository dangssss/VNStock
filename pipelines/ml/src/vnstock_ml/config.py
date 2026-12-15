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

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vnstock_common.settings import load_settings, repo_root

SOURCES = ("delta", "parquet", "dnse_crawl")


@dataclass(frozen=True)
class DataConfig:
    source: str
    path: Path
    exchange_history: Path
    last_good: Path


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
class MLConfig:
    tracking_uri: str
    experiment: str
    registered_model: str
    seed: int
    horizon_days: int
    label_floor: float
    data: DataConfig
    dq: DQConfig
    universe: UniverseConfig
    training: TrainingConfig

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


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"Cấu hình ml không hợp lệ: {msg}")


def load_config(settings: Mapping | None = None, root: Path | None = None) -> MLConfig:
    """Đọc và kiểm mục ``ml:``. ``settings`` mặc định là :func:`load_settings` của môi trường hiện tại."""
    settings = load_settings() if settings is None else settings
    root = repo_root() if root is None else root
    ml = settings["ml"]
    d, q, u, t = ml["data"], ml["dq"], ml["universe"], ml["training"]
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
    )
    _check(cfg.data.source in SOURCES, f"ml.data.source phải thuộc {SOURCES}, đang là {cfg.data.source!r}")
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
    return cfg


def rng(cfg: MLConfig, stream: int = 0) -> np.random.Generator:
    """Bộ sinh số ngẫu nhiên từ ``ml.seed``; ``stream`` tách luồng độc lập (vd. mỗi seed lặp của LightGBM)."""
    return np.random.default_rng([cfg.seed, stream])


def to_dict(cfg: MLConfig) -> dict[str, Any]:
    """Dạng dict (đường dẫn thành chuỗi) — cho model card và log."""
    d = asdict(cfg)
    for k in ("path", "exchange_history", "last_good"):
        d["data"][k] = str(d["data"][k])
    return d
