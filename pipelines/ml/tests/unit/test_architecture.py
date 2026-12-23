"""Luật phụ thuộc giữa các gói của ``vnstock_ml`` (README, mục "Cấu trúc package").

Đọc câu ``import`` bằng AST, kể cả import trong hàm; không nạp module nào.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[2] / "src" / "vnstock_ml"
MODULES = {
    ".".join(p.relative_to(SRC).with_suffix("").parts).removesuffix("__init__").rstrip("."): p
    for p in SRC.rglob("*.py")
}
PREFIX = "vnstock_ml."


def imports(name: str) -> set[str]:
    """Các module của gói mà ``name`` import (tên không kèm ``vnstock_ml.``)."""
    out = set()
    for n in ast.walk(ast.parse(MODULES[name].read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("vnstock_ml"):
            base = n.module.removeprefix("vnstock_ml").lstrip(".")
            names = {f"{base}.{a.name}".lstrip(".") for a in n.names}
            out |= {m if m in MODULES else base for m in names}
        elif isinstance(n, ast.Import):
            out |= {a.name.removeprefix(PREFIX) for a in n.names if a.name.startswith(PREFIX)}
    return out & set(MODULES)


GRAPH = {name: imports(name) for name in MODULES}


def package(name: str) -> str:
    return name.split(".")[0]


def reachable(name: str) -> set[str]:
    seen, todo = set(), [name]
    while todo:
        new = GRAPH[todo.pop()] - seen
        seen |= new
        todo += new
    return seen


def test_khong_co_vong_lap_import():
    assert [name for name in MODULES if name in reachable(name)] == []


@pytest.mark.parametrize(
    ("layer", "allowed"),
    [
        ("config", set()),
        ("data", {"config"}),
        ("modeling", {"config", "features"}),  # phép tính thuần: không đọc nguồn nến, không ghi MLflow, không sink
        ("tracking", set()),
    ],
)
def test_goi_nen_khong_phu_thuoc_goi_phia_tren(layer, allowed):
    used = {package(t) for name in MODULES if package(name) == layer for t in GRAPH[name]} - {layer}
    assert used <= allowed


@pytest.mark.parametrize("job", ["predict", "monitor", "features.job"])
def test_job_hang_ngay_khong_keo_theo_train_va_thi_nghiem(job):
    heavy = {"training", "evaluation", "experiments", "governance"}
    assert {name for name in reachable(job) if package(name) in heavy} == set()
