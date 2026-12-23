"""Lệnh của bảng feature ``gold.ml_features`` (T080; ADR-0013 mục 3): ghi bảng, và so Spark với pandas (C11).

    python -m vnstock_ml.features.job build [--asof YYYY-MM-DD]   # image vnstock/spark (Spark local mode)
    python -m vnstock_ml.features.job self-check                  # image vnstock/spark: dữ liệu giả, không ghi gì
    python -m vnstock_ml.features.job parity                      # host hoặc image ML: đọc bảng, so với pandas

``build`` (:mod:`.build`): gate trượt → mã thoát 1, không ghi gì; ``--asof`` kiểm độ tươi theo lịch như predict.
``self-check`` (:mod:`.selfcheck`), ``parity`` (:mod:`.parity`): C11 trên nến giả và trên dữ liệu thật.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping
from datetime import date

from vnstock_ml.cli import setup_logging
from vnstock_ml.config import MLConfig, load_config
from vnstock_ml.data import DQGateError
from vnstock_ml.features.store import DATASET

log = logging.getLogger("vnstock_ml.features.job")


def _build(cfg: MLConfig, settings: Mapping, a: argparse.Namespace) -> dict:
    from vnstock_ml.features.build import build

    return build(cfg, settings, a.asof)


def _self_check(cfg: MLConfig, settings: Mapping, a: argparse.Namespace) -> dict:
    from vnstock_ml.features.selfcheck import self_check

    return self_check(cfg)


def _parity(cfg: MLConfig, settings: Mapping, a: argparse.Namespace) -> dict:
    from vnstock_ml.features.parity import parity

    return parity(cfg, settings)


COMMANDS = {
    "build": (_build, "DQ gate → Spark → ghi gold.ml_features"),
    "self-check": (_self_check, "Spark và pandas trên nến giả có đủ ca biên (không ghi gì)"),
    "parity": (_parity, "C11: so bảng với bản pandas trên cùng bản nến"),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vnstock_ml.features.job", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {name: sub.add_parser(name, help=text) for name, (_, text) in COMMANDS.items()}
    parsers["build"].add_argument(
        "--asof", type=date.fromisoformat, help="ngày của lịch để gate kiểm độ tươi (DAG truyền vào)"
    )
    a = ap.parse_args(argv)
    from vnstock_common.settings import load_settings

    setup_logging()
    run, _ = COMMANDS[a.cmd]
    try:
        out = run(load_config(), load_settings(), a)
    except DQGateError as e:
        log.error("DQ gate của nến fail, không ghi %s: %s", DATASET, e)
        return 1
    print(json.dumps(out, ensure_ascii=False, default=str))
    return 0 if out.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
