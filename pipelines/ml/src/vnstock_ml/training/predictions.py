"""Đọc lại dự báo đã ghi (mốc, LightGBM, cửa sổ stress), kiểm chúng cùng dữ liệu rồi ghép để chấm."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vnstock_ml.artifacts import read_json
from vnstock_ml.data.snapshot import sha256_version
from vnstock_ml.features import feature_set_version
from vnstock_ml.modeling.baselines import BASES

log = logging.getLogger(__name__)

KEYS = ["symbol", "sess"]
#: Mọi cột dự báo của ``baselines`` + ``lgbm``, theo thứ tự trong bảng của các báo cáo.
MODELS: tuple[str, ...] = (*BASES, "lgbm")


@dataclass(frozen=True)
class Source:
    """Lần chạy đã tạo ra các dự báo đang chấm; ghi vào tag và params của mọi báo cáo."""

    data_version: str
    har_spec: str
    lgbm: dict  # nội dung predictions_lgbm.meta.json


def _load(pred_path: Path, stage: str) -> tuple[pd.DataFrame, dict]:
    meta_path = pred_path.with_suffix(".meta.json")
    if not meta_path.exists() or not pred_path.exists():
        raise FileNotFoundError(f"thiếu {pred_path} hoặc {meta_path.name}: chạy `python -m vnstock_ml.train {stage}`")
    return pd.read_parquet(pred_path), read_json(meta_path)


def load_baseline_predictions(base_dir: Path, data_version: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Dự báo của các mốc + meta. Có ``data_version`` thì phải trùng nó và bộ feature hiện tại, không thì dừng.

    Bước không dựng panel (kiểm định, hiệu chuẩn) để trống ``data_version``: chỉ chấm lại dự báo đã ghi.
    """
    pred, meta = _load(base_dir / "predictions.parquet", "baselines")
    if data_version is not None:
        want = {"data_version": data_version, "feature_set_version": feature_set_version()}
        diff = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
        if diff:
            raise ValueError(f"dự báo mốc ở {base_dir} lệch lần chạy này {diff}: chạy lại baselines")
    return pred, meta


def load_lgbm_predictions(lgbm_dir: Path, base_meta: dict) -> tuple[pd.DataFrame, dict]:
    """Dự báo LightGBM + meta của ``train lgbm``; dừng nếu khác dữ liệu, bộ feature hay HAR của dự báo mốc."""
    pred, meta = _load(lgbm_dir / "predictions_lgbm.parquet", "lgbm")
    keys = ("data_version", "feature_set_version", "har_spec")
    diff = {k: (meta.get(k), base_meta.get(k)) for k in keys if meta.get(k) != base_meta.get(k)}
    if diff:
        raise ValueError(f"dự báo LightGBM và dự báo mốc lệch nhau {diff}: chạy lại `train lgbm`")
    return pred, meta


def _same_labels(a: pd.Series, b: pd.Series) -> bool:
    return np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=True)


def attach_bases(cells: pd.DataFrame, base: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Ghép dự báo của các mốc ``models`` vào ``cells``; nhãn hai bên phải trùng."""
    f = cells.merge(base[[*KEYS, "y", *models]], on=KEYS, suffixes=("", "_base"))
    if not _same_labels(f["y"], f.pop("y_base")):
        raise ValueError("nhãn ở panel và ở dự báo mốc khác nhau dù cùng data_version")
    return f


def load_scored(base_dir: Path, lgbm_dir: Path, data_version: str | None = None) -> tuple[pd.DataFrame, Source]:
    """Dự báo của mốc và LightGBM trên cùng các ô (thuộc fold và universe) + nguồn của chúng."""
    base, base_meta = load_baseline_predictions(base_dir, data_version)
    lgbm, meta = load_lgbm_predictions(lgbm_dir, base_meta)
    f = base.merge(lgbm[[*KEYS, "y", "lgbm"]], on=KEYS, suffixes=("", "_lgbm"))
    if len(f) != len(base) or not _same_labels(f["y"], f.pop("y_lgbm")):
        raise ValueError("dự báo LightGBM không phủ đúng các ô của dự báo mốc, hoặc nhãn khác nhau")
    f["in_universe"] = True  # cả hai file chỉ chứa ô thuộc fold và universe
    return f, Source(base_meta["data_version"], base_meta["har_spec"], meta)


def load_stress(path: Path | None, har_spec: str) -> tuple[pd.DataFrame, dict] | None:
    """Dự báo cửa sổ stress của ``train stability`` + nguồn (đường dẫn, sha256, khoảng ngày); chưa có file thì ``None``.

    Dừng nếu cửa sổ đó dùng biến thể HAR khác ``har_spec``.
    """
    if path is None:
        return None
    if not path.exists():
        log.warning("không thấy %s: bỏ cửa sổ stress (chạy `train stability` trước)", path)
        return None
    win = read_json(path.parent / "stress_window.json")
    if win.get("har_spec") != har_spec:
        raise ValueError(f"dự báo stress dùng HAR {win.get('har_spec')}, khác {har_spec}")
    info = {"path": str(path), "sha256": sha256_version(path)}
    info |= {k: win[k] for k in ("start_date", "end_date", "har_spec")}
    return pd.read_parquet(path).assign(in_universe=True), info
