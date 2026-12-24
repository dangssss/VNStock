"""Monitor 5 lớp sau batch prediction (T082; ADR-0013 mục 9; notebook MLOps tham chiếu §28–§32).

    python -m vnstock_ml.monitor [--date YYYY-MM-DD] [--asof YYYY-MM-DD] [--sink parquet|delta] [--no-notify]

Một lần chạy đo một ``prediction_date`` (mặc định ngày mới nhất trong prediction log):

1. Đọc prediction log ``gold.price_predictions`` tới ngày đó (Delta nếu predict ghi Delta, không thì Parquet).
2. Nạp đúng version model đã phát hành (theo ``model_version`` trong log, không theo alias vì alias có thể đã dời).
3. Đọc bảng feature (hoặc nến) tới ngày đó bằng đúng hàm của train (``features.store``).
4. Tính 5 lớp (:mod:`.monitoring.layers`, :mod:`.monitoring.live_eval`), ghi ``gold.ml_monitoring`` (dạng dài, một dòng
   một chỉ số), báo #stock-ops theo luật ở ``live_eval.ml_alert`` và lớp hệ thống, chất lượng dữ liệu, nghiệp vụ. Drift
   một mình không bao giờ báo.

Monitor không chặn pipeline: chỉ số tính lỗi thì mang ``status = unknown``, lý do ở ``details``. Thiết kế, ngưỡng và số
liệu: log 2026-12-21-ml-monitor-t082.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from vnstock_common.contracts import ContractRegistry, load_registry
from vnstock_ml.cli import add_sinks, chosen, limit_mlflow_wait, setup_logging
from vnstock_ml.config import MONITOR_SINKS, MLConfig, load_config
from vnstock_ml.data import CheckedBars, DQGateError
from vnstock_ml.features.store import FeatureFrame, FeatureTableError, as_frame, load_frame
from vnstock_ml.lake import lake_table
from vnstock_ml.monitoring import layers, live_eval
from vnstock_ml.monitoring.inputs import MonitorError, as_date, read_log, read_manifest, release_of
from vnstock_ml.monitoring.reference import lookback_start, reference
from vnstock_ml.monitoring.report import ALERT, WATCH, Metric, alerts, to_records
from vnstock_ml.serving import records as rec
from vnstock_ml.serving import sinks
from vnstock_ml.serving.scoring import FALLBACK
from vnstock_ml.tracking.registry import load_model

log = logging.getLogger("vnstock_ml.monitor")

DATASET = "gold.ml_monitoring"
NOTIFY_LAYERS = ("system", "data_quality", "business")


@dataclass
class Result:
    run_date: date
    feature_date: date
    published: str
    model_version: str
    metrics: list[Metric]
    records: list[dict]
    notified: list[str] = field(default_factory=list)
    sinks: dict = field(default_factory=dict)


# --- tính ------------------------------------------------------------------------------------------------------------


def _records(cfg: MLConfig, reg: ContractRegistry, metrics: list[Metric], **stamp: Any) -> list[dict]:
    """Bản ghi đúng contract; ném :class:`MonitorError` khi trùng khoá hoặc sai schema."""
    records = to_records(metrics, model_name=cfg.registered_model, **stamp)
    keys = {(r["layer"], r["metric"], r["subject"]) for r in records}
    if len(keys) != len(records):
        raise MonitorError("trùng khoá (layer, metric, subject) trong một lần chạy")
    if errs := rec.schema_errors(reg.dataset(DATASET), records):
        raise MonitorError("bản ghi monitor sai contract: " + " | ".join(errs))
    return records


def run(
    cfg: MLConfig,
    reg: ContractRegistry,
    log_df: pd.DataFrame,
    checked: CheckedBars | FeatureFrame,
    *,
    run_date: date,
    model: Any,
    model_error: str,
    manifest: dict | None,
    asof: date | None = None,
    now: datetime | None = None,
    t0: float | None = None,
) -> Result:
    """Tính 5 lớp cho ``run_date`` (không ghi). ``log_df`` là cả prediction log; chỉ dùng phần ``≤ run_date``."""
    t0 = t0 or time.time()
    pub = release_of(log_df, run_date)
    data = as_frame(checked, cfg)
    f, dates = data.frame, data.calendar.sessions
    t = int(dates.get_indexer([pd.Timestamp(pub.feature_date)])[0])
    if t < 0:
        raise MonitorError(f"feature_date {pub.feature_date} không có trong lịch của nến đã đọc")
    today = f[f["in_universe"].to_numpy(bool) & (f["sess"].to_numpy() == t)]
    ref = reference(pub.alias, model, f, t, dates, cfg, error=model_error)
    g = cfg.governance

    metrics = layers.system(manifest, pub.alias)
    metrics += layers.data_quality(reg, cfg, today, pub.feature_date, data.calendar, asof)
    metrics += layers.drift(f, today, pub.rows["sigma_1d"].astype("float64"), ref, cfg, pub.version)
    past = log_df[as_date(log_df["prediction_date"]) <= run_date]
    labelled = live_eval.attach_labels(past, f)
    metrics += live_eval.performance(labelled, g.monitoring.live_window_sessions, min_skill=g.min_skill_kpi)
    metrics.append(live_eval.ml_alert(metrics, psi_alert=g.monitoring.psi_alert, min_skill=g.min_skill_kpi))
    metrics += layers.business(len(pub.rows), rec.min_symbols(reg))
    seconds, part = round(time.time() - t0, 2), {"part": "cả lần chạy trừ ghi sink"}
    metrics.append(Metric.graded("system", "task_seconds", "monitor", seconds, details=part))

    records = _records(cfg, reg, metrics, run_date=run_date, feature_set_version=pub.feature_set_version,
                       created_at=now or datetime.now(UTC))  # fmt: skip
    return Result(run_date, pub.feature_date, pub.alias, pub.version, metrics, records)


# --- ghi, báo --------------------------------------------------------------------------------------------------------


def publish(result: Result, cfg: MLConfig, reg: ContractRegistry, settings: Mapping, names: Sequence[str]) -> None:
    ds, records = reg.dataset(DATASET), result.records

    def to_parquet() -> str:
        path = cfg.monitor.out_dir / f"run_date={result.run_date.isoformat()}" / "monitoring.parquet"
        return str(sinks.write_parquet_file(ds, records, path))

    def to_delta() -> dict[str, Any]:
        from vnstock_batch.lake import merge_records

        uri, options = lake_table(settings, ds)
        merge_records(ds, uri, records, options)
        return {"uri": uri, "rows": len(records)}

    writers = {"parquet": to_parquet, "delta": to_delta}
    result.sinks = {name: writers[name]() for name in names}


def to_notify(metrics: list[Metric]) -> list[Metric]:
    """Cảnh báo gửi #stock-ops: luật kết hợp, cộng lớp hệ thống, chất lượng dữ liệu, nghiệp vụ. Không gồm drift."""
    combined = [m for m in metrics if m.metric == "ml_alert" and m.status == ALERT]
    return combined + alerts(metrics, NOTIFY_LAYERS)


def notify(result: Result) -> list[str]:
    hits = {f"{m.layer}/{m.metric}/{m.subject}": m.value for m in to_notify(result.metrics)}
    if hits:
        from vnstock_common.slack import ops_alert

        title = f"ML monitor {result.run_date}: {len(hits)} cảnh báo (bản phát hành: {result.published})"
        ops_alert(title, **dict(list(hits.items())[:9]))
    return list(hits)


# --- một lần chạy ----------------------------------------------------------------------------------------------------


def load_version(cfg: MLConfig, version: str) -> Any:
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking_uri)
    return load_model(f"{cfg.registered_model}/{version}")


def monitor(
    cfg: MLConfig,
    *,
    settings: Mapping,
    reg: ContractRegistry | None = None,
    log_df: pd.DataFrame | None = None,
    loader: Callable[..., CheckedBars | FeatureFrame] | None = None,
    model_loader: Callable[[MLConfig, str], Any] = load_version,
    manifest_reader: Callable[[MLConfig, date], dict | None] = read_manifest,
    run_date: date | None = None,
    asof: date | None = None,
    chosen_sinks: tuple[str, ...] | None = None,
    send: bool | None = None,
) -> Result:
    """Cả lần chạy: đọc log, nạp model, đọc dữ liệu, tính, ghi, báo. Các tham số hàm thay được trong test."""
    t0 = time.time()
    reg = reg or load_registry()
    if log_df is None:
        log_df = read_log(cfg, settings, reg, "delta" if "delta" in cfg.prediction.sinks else "parquet")
    if log_df.empty:
        raise MonitorError("prediction log trống: chưa có lần predict nào")
    pub = release_of(log_df, run_date or max(as_date(log_df["prediction_date"])))
    model, model_error = None, ""
    if pub.alias != FALLBACK:
        try:
            model = model_loader(cfg, pub.version)
        except Exception as e:  # noqa: BLE001 — không nạp được model thì PSI score unknown, các lớp khác vẫn chạy
            model_error = f"{type(e).__name__}: {str(e)[:300]}"
            log.warning("không nạp được %s v%s: %s", cfg.registered_model, pub.version, model_error)
    start = lookback_start(cfg, model, pub.feature_date)
    what = "gold.ml_features" if cfg.features.source == "table" else "nến"
    log.info("đo %s (%s v%s); đọc %s từ %s", pub.run_date, pub.alias, pub.version, what, start or "đầu")
    load = loader or (lambda s, e: load_frame(cfg, settings, start=s, end=e))
    result = run(
        cfg,
        reg,
        log_df,
        load(start, pub.run_date),
        run_date=pub.run_date,
        model=model,
        model_error=model_error,
        manifest=manifest_reader(cfg, pub.run_date),
        asof=asof,
        t0=t0,
    )
    publish(result, cfg, reg, settings, chosen_sinks or cfg.monitor.sinks)
    if cfg.monitor.notify if send is None else send:
        result.notified = notify(result)
    return result


def summary(result: Result) -> dict:
    by_layer: dict[str, Counter] = {}
    for m in result.metrics:
        by_layer.setdefault(m.layer, Counter())[m.status] += 1
    return {
        "run_date": result.run_date.isoformat(),
        "feature_date": result.feature_date.isoformat(),
        "published": f"{result.published} v{result.model_version}",
        "rows": len(result.records),
        "status_by_layer": by_layer,
        "ml_alert": next(m.status for m in result.metrics if m.metric == "ml_alert"),
        "notified": result.notified,
        "sinks": result.sinks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.monitor", description=__doc__.splitlines()[0])
    ap.add_argument("--date", type=date.fromisoformat, help="prediction_date cần đo (mặc định: mới nhất trong log)")
    ap.add_argument("--asof", type=date.fromisoformat, help="ngày của lịch để đo độ tươi (DAG truyền vào)")
    add_sinks(ap, MONITOR_SINKS, "ml.monitor.sinks")
    ap.add_argument("--no-notify", action="store_true", help="không gửi #stock-ops dù ml.monitor.notify bật")
    a = ap.parse_args(argv)
    from vnstock_common.settings import load_settings

    setup_logging()
    limit_mlflow_wait()
    try:
        res = monitor(
            load_config(),
            settings=load_settings(),
            run_date=a.date,
            asof=a.asof,
            chosen_sinks=chosen(a.sink),
            send=False if a.no_notify else None,
        )
    except (MonitorError, DQGateError, FeatureTableError) as e:
        log.error("%s", e)
        return 1
    print(json.dumps(summary(res), ensure_ascii=False, default=str))
    for m in res.metrics:
        if m.status in (WATCH, ALERT):
            v = "–" if m.value is None else f"{m.value:.4g}"
            print(f"  {m.status:5} {m.layer}/{m.metric}/{m.subject} = {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
