"""Phần dùng chung của các lệnh ``python -m vnstock_ml.*``: khai một bước, tham số hay gặp, cách in bảng, log."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.config import MLConfig

#: Đầu vào là kết quả của bước khác: tên cờ → (thư mục hoặc file mặc định, mô tả).
INPUTS: dict[str, tuple[Path, str]] = {
    "base": (artifacts.BASELINES, "thư mục kết quả baselines"),
    "lgbm": (artifacts.LGBM, "thư mục kết quả lgbm"),
    "stress": (artifacts.STRESS, "dự báo cửa sổ stress của `train stability`"),
    "ablation": (artifacts.ABLATION, "bảng T062"),
}


@dataclass(frozen=True)
class Stage:
    """Một bước của ``vnstock_ml.train``: mô tả, tham số dòng lệnh, hàm chạy rồi in kết quả."""

    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    execute: Callable[[MLConfig, argparse.Namespace], None]


def add_inputs(p: argparse.ArgumentParser, *names: str) -> None:
    for name in names:
        default, text = INPUTS[name]
        p.add_argument(f"--{name}", type=Path, default=default, help=text)


def add_outputs(p: argparse.ArgumentParser, out: Path) -> None:
    p.add_argument("--out", type=Path, default=out, help="thư mục bảng kết quả")
    p.add_argument("--no-mlflow", action="store_true")


def show(title: str, table: pd.DataFrame, digits: int = 4) -> None:
    """In một bảng, số làm tròn ``digits`` chữ số."""
    print(f"\n== {title} ==\n" + table.round(digits).to_string(index=False))


def add_sinks(p: argparse.ArgumentParser, names: Sequence[str], key: str) -> None:
    p.add_argument("--sink", action="append", choices=names, help=f"ghi đè {key} (lặp được)")


def chosen(names: list[str] | None) -> tuple[str, ...] | None:
    """Các sink của ``--sink`` (bỏ lặp, giữ thứ tự); ``None`` = theo cấu hình."""
    return tuple(dict.fromkeys(names)) if names else None


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def limit_mlflow_wait() -> None:
    """Job hằng ngày: server MLflow chết thì báo lỗi sau vài chục giây, không treo vài phút."""
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "20")
