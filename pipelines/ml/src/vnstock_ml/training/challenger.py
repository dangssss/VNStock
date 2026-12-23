"""``train challenger`` (T083): lần train hằng tuần của DAG ``vnstock_ml_training`` (ADR-0013 mục 11).

Mốc → LightGBM → đăng ký ``@challenger``. Không bao giờ đụng ``@champion``.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage
from vnstock_ml.config import MLConfig
from vnstock_ml.tracking import registry as rg
from vnstock_ml.training.baselines import run_baselines
from vnstock_ml.training.lgbm import run_lgbm


def run_challenger(cfg: MLConfig, work_dir: Path) -> dict:
    """Train rồi đăng ký, nếu ``hold_reason`` cho thay challenger hiện tại.

    - Mốc không có GARCH, sanity và không ghi MLflow: chỉ cần file dự báo để chấm LightGBM. Bảng ``summary`` của run
      LightGBM đã có số của các mốc.
    - Đăng ký qua :func:`~vnstock_ml.tracking.registry.hold_reason`; chưa được thay challenger thì run vẫn nằm trong
      MLflow, đăng ký tay được bằng ``train registry register --run``.
    """
    import mlflow
    import pyarrow as pa

    mlflow.set_tracking_uri(cfg.tracking_uri)
    client = mlflow.MlflowClient()
    rg.view(client, cfg.registered_model)  # server hoặc tài khoản lỗi thì dừng ngay, không train rồi mới biết
    run_baselines(cfg, work_dir / "baselines", log_mlflow=False)
    gc.collect()
    pa.default_memory_pool().release_unused()  # trả RAM của panel thứ nhất trước khi dựng panel cho LightGBM
    run_id = run_lgbm(cfg, work_dir / "lgbm", work_dir / "baselines")["run_ids"]["test"]
    before = rg.view(client, cfg.registered_model)
    reason = rg.hold_reason(before, client.get_run(run_id).data.tags, cfg.challenger_hold_days)
    result = None if reason else rg.register(client, cfg.registered_model, run_id)
    client.set_tag(run_id, "challenger_decision", reason or f"đăng ký version {result.version}")
    after = rg.view(client, cfg.registered_model)
    return {"run_id": run_id, "held": reason, "result": result, "view": after, "table": rg.format_view(after)}


def _add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--work", type=Path, default=artifacts.CHALLENGER, help="thư mục bảng trung gian")


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_challenger(cfg, a.work)
    done = f"giữ challenger cũ: {res['held']}" if res["held"] else f"đăng ký version {res['result'].version}"
    print(f"run {res['run_id']} → {done}")
    print(res["table"])


STAGE = Stage("T083: train tuần: mốc → LightGBM → @challenger (không promote)", _add_arguments, _execute)
