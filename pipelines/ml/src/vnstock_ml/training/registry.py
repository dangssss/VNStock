"""``train registry`` (T072): Model Registry ``@challenger`` / ``@champion`` / ``@previous`` từ dòng lệnh.

Luật nằm ở :mod:`vnstock_ml.tracking.registry`; ở đây chỉ nối tham số, in và ghi bảng trạng thái. Điều kiện không đạt
thì lệnh thoát kèm lý do, registry không đổi.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vnstock_ml.cli import Stage
from vnstock_ml.config import MLConfig
from vnstock_ml.features import feature_set_version
from vnstock_ml.tracking import registry as rg


def _register(client, cfg: MLConfig, a: argparse.Namespace):
    return rg.register(client, cfg.registered_model, a.run)


def _promote(client, cfg: MLConfig, a: argparse.Namespace):
    gate = rg.load_gate(client, a.gate_run)
    return rg.promote(client, cfg.registered_model, a.version, gate, a.approval, strict=cfg.strict_promote)


def _rollback(client, cfg: MLConfig, a: argparse.Namespace):
    return rg.rollback(client, cfg.registered_model, a.reason)


def _retire_stale(client, cfg: MLConfig, a: argparse.Namespace) -> dict:
    fsv = feature_set_version()
    return {"retired": rg.retire_stale(client, cfg.registered_model, fsv, a.reason), "fsv": fsv}


#: Hành động có đổi registry; ``show`` chỉ in trạng thái.
ACTIONS = {"register": _register, "promote": _promote, "rollback": _rollback, "retire-stale": _retire_stale}


def _add_arguments(p: argparse.ArgumentParser) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=None, help="ghi bảng trạng thái registry (markdown)")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("show", parents=[common], help="in version, alias, status, bản ghi duyệt")
    q = sub.add_parser("register", parents=[common], help="đăng ký model của một run cha làm @challenger")
    q.add_argument("--run", required=True, help="run id (run cha, fold = all, có model đã log)")
    q = sub.add_parser("promote", parents=[common], help="đưa version lên @champion; cần run cổng cho qua + approval")
    q.add_argument("--version", required=True)
    q.add_argument("--gate-run", required=True, help="run id của `train governance` cho version này")
    q.add_argument("--approval", required=True, help="URL PR duyệt promote (dev: ghi chú, xem ml.registry)")
    q = sub.add_parser("rollback", parents=[common], help="@champion về @previous, không train lại")
    q.add_argument("--reason", required=True)
    q = sub.add_parser("retire-stale", parents=[common], help="T080: cho nghỉ version mang feature_set_version cũ")
    q.add_argument("--reason", required=True)


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking_uri)
    client = mlflow.MlflowClient()
    action = ACTIONS.get(a.action)
    try:
        result = action(client, cfg, a) if action else None
        text = rg.format_view(rg.view(client, cfg.registered_model))
    except rg.RegistryError as e:
        raise SystemExit(f"registry {a.action}: {e}") from e
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(f"# Registry `{cfg.registered_model}` ({cfg.tracking_uri})\n\n{text}\n", encoding="utf-8")
    if result is not None:
        print(result)
    print(text)


STAGE = Stage("T072: Model Registry @challenger/@champion/@previous", _add_arguments, _execute)
