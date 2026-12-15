"""Quy ước MLflow của khối ML (task T006; ADR-0013 mục 4, 6, 8).

Mục đích: mọi dự báo phải lần ngược được về model version → MLflow run → dữ liệu (``data_version``) + bộ feature
(``feature_set_version``) → code (``git_commit``). Thiếu một mắt xích là validation gate từ chối promote
(ADR-0013 mục 5), nên tag được kiểm ngay lúc ghi run, không đợi tới lúc promote.

Cấu trúc run cho một lần walk-forward:

    <model>-<feature_set_version>            run cha, fold = "all"   (metric tổng hợp, model card)
    ├── <model>-<feature_set_version>-fold0  run con, fold = "0"     (metric của fold 0)
    └── ...                                   fold = "1" … "<folds−1>"

Tên chỉ để người đọc; truy vấn và kiểm tra luôn dựa trên tag.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

from vnstock_common.settings import load_settings

#: Tag phải có trên MỌI run (cha và con).
REQUIRED_TAGS: tuple[str, ...] = ("data_version", "feature_set_version", "git_commit", "fold")
#: Giá trị ``fold`` của run cha (gộp mọi fold).
ALL_FOLDS = "all"
#: Alias trong Model Registry (ADR-0013 mục 6): ứng viên → đang chạy → bản trước để rollback.
ALIASES: tuple[str, ...] = ("challenger", "champion", "previous")

# data_version: SHA-256 của file Parquet (máy DS) hoặc phiên bản Delta của bảng gold (lake) — T033.
_DATA_VERSION = re.compile(r"^(sha256:[0-9a-f]{64}|delta:[a-z0-9_]+\.[a-z0-9_]+@v\d+)$")
# feature_set_version: nhãn bộ feature (v1, v2…), tuỳ chọn kèm 8 ký tự hash danh sách + tham số — T040.
_FEATURE_SET = re.compile(r"^v\d+(-[0-9a-f]{8})?$")
# git_commit: SHA đầy đủ; thêm "-dirty" khi cây làm việc có thay đổi chưa commit (run đó không tái lập được).
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}(-dirty)?$")
_MODEL = re.compile(r"^[a-z][a-z0-9_]*$")


def experiment_name(settings: Mapping | None = None) -> str:
    """Tên experiment, lấy từ ``ml.experiment`` trong configs/env (mặc định ``vnstock-volatility``)."""
    settings = load_settings() if settings is None else settings
    return str(settings["ml"]["experiment"])


def registered_model_name(settings: Mapping | None = None) -> str:
    """Tên model trong Model Registry, lấy từ ``ml.registry.volatility_model``."""
    settings = load_settings() if settings is None else settings
    return str(settings["ml"]["registry"]["volatility_model"])


def run_name(model: str, feature_set_version: str, fold: int | str = ALL_FOLDS) -> str:
    """``lgbm-v1`` cho run cha, ``lgbm-v1-fold3`` cho run con."""
    if not _MODEL.match(model):
        raise ValueError(f"model phải là chữ thường/số/gạch dưới, bắt đầu bằng chữ: {model!r}")
    base = f"{model}-{feature_set_version}"
    return base if str(fold) == ALL_FOLDS else f"{base}-fold{int(fold)}"


def validate_tags(tags: Mapping[str, str], folds: int) -> None:
    """Báo lỗi nếu thiếu tag bắt buộc hoặc tag sai định dạng; ``folds`` là số fold của walk-forward."""
    problems = [f"thiếu tag {k}" for k in REQUIRED_TAGS if not str(tags.get(k, "")).strip()]
    checks = {"data_version": _DATA_VERSION, "feature_set_version": _FEATURE_SET, "git_commit": _GIT_COMMIT}
    for key, pattern in checks.items():
        value = str(tags.get(key, ""))
        if value and not pattern.match(value):
            problems.append(f"{key} sai định dạng: {value!r}")
    fold = str(tags.get("fold", ""))
    valid_folds = {ALL_FOLDS, *map(str, range(folds))}
    if fold and fold not in valid_folds:
        problems.append(f"fold phải là {ALL_FOLDS!r} hoặc 0…{folds - 1}: {fold!r}")
    if problems:
        raise ValueError("Run MLflow không hợp lệ: " + "; ".join(problems))


def git_commit(repo: Path | None = None) -> str:
    """SHA của code đang chạy.

    Trong container không có git: lấy biến ``GIT_COMMIT`` ghi sẵn trong image lúc build (Makefile tính rồi truyền qua
    build arg, xem infra/compose/ml.yml). Trên máy DS: ``git rev-parse HEAD``, thêm ``-dirty`` nếu file đã track có thay
    đổi chưa commit.
    """
    if (env := os.getenv("GIT_COMMIT", "").strip()) and env != "unknown":
        return env
    exe = shutil.which("git")
    if exe is None:
        raise RuntimeError(
            "không có git và không có biến GIT_COMMIT: không ghi được git_commit. "
            "Trong container: build lại image qua Makefile (make build S=ml-train) để image mang GIT_COMMIT"
        )
    cwd = repo or Path(__file__).resolve().parent

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True, check=False)  # noqa: S603

    head = run("rev-parse", "HEAD")
    if head.returncode != 0:
        raise RuntimeError(f"git rev-parse lỗi: {head.stderr.strip()}")
    dirty = run("diff", "--quiet", "HEAD").returncode != 0
    return head.stdout.strip() + ("-dirty" if dirty else "")
