"""``train governance`` (T071, T072): gom bằng chứng, sinh model card, chạy cổng duyệt G1–G8. Không promote."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import pandas as pd

from vnstock_ml import artifacts
from vnstock_ml.cli import Stage
from vnstock_ml.config import MLConfig
from vnstock_ml.data import load_checked_bars
from vnstock_ml.governance import evaluate
from vnstock_ml.governance.evidence import Evidence, ModelEvidence, Source, registry_state
from vnstock_ml.governance.evidence_har import HarEvidence
from vnstock_ml.governance.evidence_lgbm import LgbmEvidence
from vnstock_ml.governance.model_card import CardContext, fixed_sections, render, with_gate
from vnstock_ml.training.panel import training_folds

log = logging.getLogger(__name__)

#: Tên ở dòng lệnh → (lớp gom bằng chứng, tên thuật toán và ghi chú trong tiêu đề card).
MODELS: dict[str, tuple[type[ModelEvidence], str]] = {
    "lgbm": (LgbmEvidence, "LightGBM dự báo biến động {h} phiên (`{model}`, `{fsv}`)"),
    "har": (HarEvidence, "HAR-log dự báo biến động {h} phiên (`{model}`), champion đầu tiên"),
}


def _evidence(cfg: MLConfig, model: str, client) -> tuple[str, Evidence]:
    """(Tiêu đề card, bằng chứng). ``client`` là ``None`` thì không đọc run và registry trong MLflow."""
    checked = load_checked_bars(cfg)
    source = Source(
        cfg,
        calendar=pd.Series(checked.calendar.sessions),
        folds=training_folds(cfg, len(checked.calendar)),
        snapshot_version=checked.snapshot.data_version,
        client=client,
        registry=None if client is None else registry_state(client, cfg.registered_model),
    )
    collector, title = MODELS[model]
    ev = collector(source).collect()
    return title.format(h=cfg.horizon_days, model=ev.gate.model, fsv=ev.gate.feature_set_version), ev


def run_governance(
    cfg: MLConfig, out_dir: Path, sample_path: Path | None, *, use_mlflow: bool = True, model: str = "lgbm"
) -> dict:
    """Một lần chạy cổng cho ``model``; ghi card (markdown) và kết quả cổng (JSON).

    - ``lgbm`` (T071): bằng chứng T060–T067 (log T071 mục 1).
    - ``har`` (T072): HAR-log ở chế độ champion đầu tiên, bằng chứng T052, T063, T065, T066 (log T072 mục 1.4).
      Registry đã có ``@champion`` thì báo lỗi.

    ``use_mlflow``: đọc run và registry trong MLflow, ghi một run ``run_kind=governance``. Tắt thì cổng trượt G2, G3
    (và G6, G8 với LightGBM) vì không kiểm được lineage và registry.
    """
    if model not in MODELS:
        raise ValueError(f"model phải thuộc {tuple(MODELS)}: {model!r}")
    t0 = time.time()
    client = None
    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri(cfg.tracking_uri)
        client = mlflow.MlflowClient()
    title, ev = _evidence(cfg, model, client)
    g = ev.gate
    fixed = fixed_sections(cfg, model=g.model, har_model=g.har_model, first_champion=g.first_champion)
    body = render(CardContext(g.model, title, f"{date.today():%d/%m/%Y}", ev.lineage, {**fixed, **ev.sections}))
    gate = evaluate(replace(g, card_text=body), cfg.governance)
    card = with_gate(body, gate, ev.sources)
    out_dir.mkdir(parents=True, exist_ok=True)
    card_path, gate_path = out_dir / f"model_card_{g.model}.md", out_dir / f"gate_{g.model}.json"
    card_path.write_text(card, encoding="utf-8")
    artifacts.write_json(gate_path, {**gate.to_dict(), "registry": asdict(g.registry), **ev.info}, default=str)
    if sample_path is not None:
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_text(card, encoding="utf-8")
    result = {"gate": gate, "card": str(card_path), "gate_path": str(gate_path)}
    if use_mlflow:
        result["run_id"] = _log_run(cfg, g, gate, [card_path, gate_path])
    log.info("xong: %.0fs", time.time() - t0)
    return result


def _log_run(cfg: MLConfig, g, gate, files: list[Path]) -> str:
    """Một run vai ``test``, ``run_kind=governance``: kết quả cổng là metric/tag, card và JSON là artifact."""
    import mlflow

    from vnstock_ml.tracking import git_commit
    from vnstock_ml.tracking.mlflow_io import Lineage, log_report

    gv = cfg.governance
    params = {**cfg.as_params(), "governance.first_champion": str(gate.first_champion)}
    params |= {"governance.min_skill_kpi": str(gv.min_skill_kpi), "governance.alpha": str(gv.alpha)}
    tags = {
        "gate_decision": gate.decision,
        "gate_failed": ",".join(gate.failed()) or "none",
        "candidate_run_id": g.run_id or "none",
        "har_ref": g.har_model,
    }
    run_id = log_report(
        experiment=cfg.experiment,
        model=g.model,
        role="test",
        lineage=Lineage(g.data_version, g.feature_set_version, git_commit()),
        params=params,
        metrics={"gate_allowed": float(gate.allowed), "gate_n_failed": float(len(gate.failed()))},
        n_folds=cfg.training.folds,
        run_kind="governance",
        suffix="governance-test",
        tables={"gate": pd.DataFrame([vars(c) for c in gate.checks])},
        extra_tags=tags,
    )
    client = mlflow.MlflowClient()
    for path in files:
        client.log_artifact(run_id, str(path), artifact_path="governance")
    return run_id


def _add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model", choices=MODELS, default="lgbm", help="lgbm (T071) | har: HAR-log, champion đầu tiên (T072)"
    )
    p.add_argument("--out", type=Path, default=artifacts.GOVERNANCE, help="thư mục card + kết quả")
    p.add_argument("--sample", type=Path, default=None, help="ghi thêm bản mẫu của card (vd. vào docs/log)")
    p.add_argument("--no-mlflow", action="store_true", help="không đọc/ghi MLflow: G2, G3 (và G6, G8) sẽ trượt")


def _execute(cfg: MLConfig, a: argparse.Namespace) -> None:
    res = run_governance(cfg, a.out, a.sample, use_mlflow=not a.no_mlflow, model=a.model)
    gate = res["gate"]
    for c in gate.checks:
        print(f"{c.code} {c.status:>13}  {c.value:>16}  {c.threshold:>12}  {c.detail}")
    print(f"quyết định: {gate.decision}; card: {res['card']}; run: {res.get('run_id', '-')}")


STAGE = Stage("T071/T072: cổng duyệt G1–G8 + model card (không promote)", _add_arguments, _execute)
