"""Lệnh huấn luyện và đánh giá: ``python -m vnstock_ml.train <bước>``.

Luồng (ADR-0013 mục 4): DQ gate → lưới phiên + universe → nhãn + feature → walk-forward 6 fold validation + 6 fold chấm,
gap 5 phiên → mốc → LightGBM → kiểm định, báo cáo → cổng duyệt → Model Registry.

- **Chạy thật** (:mod:`vnstock_ml.training`): ``baselines``, ``lgbm``, ``governance``, ``registry``; ``challenger``
  gộp hai bước đầu cho DAG train tuần.
- **Báo cáo** (:mod:`vnstock_ml.evaluation`): ``inference``, ``stability``, ``calibration``, ``ranking``,
  ``importance``, đọc lại dự báo của hai bước đầu.
- **Thí nghiệm** (:mod:`vnstock_ml.experiments`): ``lgbm-tune``, ``lgbm-ablation``, ``spark-prepare``,
  ``spark-compare``.

Thêm một bước: viết module có ``STAGE`` rồi khai vào :data:`STAGES`.
"""

from __future__ import annotations

import argparse

from vnstock_ml.cli import Stage, setup_logging
from vnstock_ml.config import load_config
from vnstock_ml.evaluation import calibration, importance, inference, ranking, stability
from vnstock_ml.experiments import ablation, spark_gbt, tuning
from vnstock_ml.training import baselines, challenger, governance, lgbm, registry

STAGES: dict[str, Stage] = {
    "baselines": baselines.STAGE,
    "lgbm": lgbm.STAGE,
    "lgbm-tune": tuning.STAGE,
    "lgbm-ablation": ablation.STAGE,
    "inference": inference.STAGE,
    "stability": stability.STAGE,
    "calibration": calibration.STAGE,
    "ranking": ranking.STAGE,
    "importance": importance.STAGE,
    "governance": governance.STAGE,
    "spark-prepare": spark_gbt.PREPARE,
    "spark-compare": spark_gbt.COMPARE,
    "challenger": challenger.STAGE,
    "registry": registry.STAGE,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m vnstock_ml.train")
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, stage in STAGES.items():
        stage.add_arguments(stages.add_parser(name, help=stage.help.replace("%", "%%")))  # argparse coi % là định dạng
    args = parser.parse_args(argv)
    setup_logging()
    STAGES[args.stage].execute(load_config(), args)


if __name__ == "__main__":
    main()
