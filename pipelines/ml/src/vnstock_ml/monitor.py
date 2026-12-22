"""Monitor 5 lớp sau batch prediction (T082; ADR-0013 mục 9; notebook MLOps tham chiếu §28–§32).

    python -m vnstock_ml.monitor [--date YYYY-MM-DD] [--asof YYYY-MM-DD] [--sink parquet|delta] [--no-notify]

Một lần chạy đo một ``prediction_date`` (mặc định ngày mới nhất trong prediction log):

1. Đọc prediction log ``gold.price_predictions`` tới ngày đó (Delta nếu predict ghi Delta, không thì Parquet).
2. Nạp đúng version model đã phát hành (theo ``model_version`` trong log, không theo alias vì alias có thể đã dời).
3. Đọc nến tới ngày đó, dựng feature và nhãn bằng đúng hàm của train (``predict.build_frame``).
4. Tính 5 lớp, ghi ``gold.ml_monitoring`` (dạng dài, một dòng một chỉ số), báo #stock-ops theo luật ở
   ``live_eval.ml_alert`` và lớp hệ thống, chất lượng dữ liệu, nghiệp vụ. Drift một mình không bao giờ báo.

Monitor không chặn pipeline: chỉ số tính lỗi thì mang ``status = unknown``, lý do ở ``details``. Thiết kế, ngưỡng và số
liệu: log 2026-12-21-ml-monitor-t082.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from vnstock_common.contracts import ContractRegistry, load_registry
from vnstock_ml.config import MONITOR_SINKS, MLConfig, load_config
from vnstock_ml.data import CheckedBars, DQGateError, TradingCalendar
from vnstock_ml.features import FEATURES_V1
from vnstock_ml.features.grid import UNIVERSE_WINDOW
from vnstock_ml.features.store import FeatureFrame, FeatureTableError, as_frame, load_frame
from vnstock_ml.modeling.baselines import har_forecast
from vnstock_ml.modeling.har_model import HarModel
from vnstock_ml.modeling.lgbm_model import LgbmModel
from vnstock_ml.monitoring import live_eval, quality
from vnstock_ml.monitoring.psi import psi
from vnstock_ml.monitoring.report import ALERT, OK, UNKNOWN, WATCH, Metric, alerts, finite, grade, to_records
from vnstock_ml.predict import build_frame
from vnstock_ml.serving import records as rec
from vnstock_ml.serving import scoring as sc
from vnstock_ml.serving import sinks

log = logging.getLogger("vnstock_ml.monitor")

DATASET = "gold.ml_monitoring"
NOTIFY_LAYERS = ("system", "data_quality", "business")
LOG_READ_COLUMNS = [*live_eval.LOG_COLUMNS, "feature_set_version"]


class MonitorError(RuntimeError):
    """Không đo được: prediction log không có ngày cần đo, hoặc bản ghi của monitor sai contract."""


# --- đầu vào ---------------------------------------------------------------------------------------------------------


def read_log(cfg: MLConfig, settings: Mapping, reg: ContractRegistry, source: str) -> pd.DataFrame:
    """Prediction log: bảng Delta ``gold.price_predictions`` hoặc các file Parquet của predict."""
    if source == "delta":
        from vnstock_batch.lake import dataset_uri, exists, read_table, storage_options

        uri, opts = dataset_uri(dict(settings), reg.dataset(rec.DATASET)), storage_options(dict(settings))
        if not exists(uri, opts):
            return pd.DataFrame(columns=LOG_READ_COLUMNS)
        return read_table(uri, opts, columns=LOG_READ_COLUMNS).to_pandas()
    files = sorted(cfg.prediction.out_dir.glob("prediction_date=*/predictions.parquet"))
    if not files:
        return pd.DataFrame(columns=LOG_READ_COLUMNS)
    return pd.concat([pd.read_parquet(f, columns=LOG_READ_COLUMNS) for f in files], ignore_index=True)


def read_manifest(cfg: MLConfig, d: date) -> dict | None:
    path = sinks.parquet_path(cfg.prediction.out_dir, d.isoformat()).with_name("manifest.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_model(cfg: MLConfig, version: str) -> Any:
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking_uri)
    return mlflow.pyfunc.load_model(f"models:/{cfg.registered_model}/{version}").unwrap_python_model()


def kind_of(model: Any) -> str | None:
    if isinstance(model, HarModel):
        return "har"
    if isinstance(model, LgbmModel):
        return "lgbm"
    return None


def lookback_start(cfg: MLConfig, kind: str | None, model: Any, feature_date: date) -> date | None:
    """Ngày đầu cần đọc; ``None`` = toàn bộ (HAR cửa sổ mở rộng).

    Ít nhất ``ml.prediction.lookback_days`` như predict: universe cần ``min_history`` phiên đã khớp nên đọc ngắn hơn thì
    vài mã thưa giao dịch chưa vào universe ở đầu cửa sổ (đo 10/12/2026: đọc 376 phiên cho fit HAR n = 68.826, predict
    đọc 741 phiên cho n = 68.843). Đọc cùng độ dài thì frame tham chiếu trùng frame predict đã chấm.
    """
    h, r = cfg.horizon_days, cfg.monitor.reference_sessions
    warm = sc.WARMUP_SESSIONS + max(cfg.universe.min_history, UNIVERSE_WINDOW)
    perf = cfg.governance.monitoring.live_window_sessions + h + warm
    if kind == "har":
        if model.spec.window is None:
            return None
        need = model.spec.window + h + 1 + warm
    else:
        need = r + h + 1 + warm
    start = feature_date - timedelta(days=max(cfg.prediction.lookback_days, sc.days_for(max(need, perf))))
    if kind == "lgbm":
        start = min(start, pd.Timestamp(model.fit_session).date() - timedelta(days=sc.days_for(r + warm)))
    return start


# --- tham chiếu của PSI ----------------------------------------------------------------------------------------------


@dataclass
class Reference:
    mask: np.ndarray  # dòng universe của kỳ tham chiếu trên frame
    label: str  # cột reference của contract
    score: pd.Series | None  # σ̂ ngày của model trên các dòng tham chiếu
    error: str = ""
    details: dict = field(default_factory=dict)


def reference(
    kind: str | None, model: Any, f: pd.DataFrame, t: int, dates: pd.DatetimeIndex, cfg: MLConfig, error: str = ""
) -> Reference:
    """Kỳ tham chiếu ("tập train" của bản phát hành ngày t, log T082 mục 1.4) và σ̂ của model trên kỳ đó."""
    h, r, floor = cfg.horizon_days, cfg.monitor.reference_sessions, cfg.label_floor
    u, sess = f["in_universe"].to_numpy(bool), f["sess"].to_numpy()

    def window(lo: int, hi: int) -> tuple[np.ndarray, str, dict]:
        lo_c = max(lo, 0)
        d = {
            "first": dates[lo_c].date().isoformat(),
            "last": dates[hi].date().isoformat(),
            "sessions": hi - lo_c + 1,
            "short_by": max(0, -lo),
        }
        return u & (sess >= lo_c) & (sess <= hi), f"{d['first']}..{d['last']}", d

    if kind == "har":
        w = model.spec.window
        mask, span, d = window(0 if w is None else t - h - w, t - h - 1)
        res = har_forecast(f, model.spec, np.array([t]), h, floor)
        label = f"cửa sổ fit {model.spec.name} của phiên {dates[t].date()}: {span}"
        if res.coef.empty:
            return Reference(mask, label, None, "HAR không fit được tại phiên này", d)
        b = res.coef.iloc[-1]
        m = HarModel(model.spec, np.array([b["b0"], b["b1"], b["b2"], b["b3"]]), float(b["c"]), floor, "")
        d["fit"] = {"n": int(b["n"]), "c": float(b["c"]), "b": [float(b[k]) for k in ("b0", "b1", "b2", "b3")]}
        return Reference(mask, label, pd.Series(m.predict(None, f.loc[mask]), index=f.index[mask]), details=d)
    if kind == "lgbm":
        fs = int(dates.searchsorted(pd.Timestamp(model.fit_session), side="right")) - 1
        mask, span, d = window(fs - r + 1, fs)
        label = f"{r} phiên cuối của cửa sổ train LightGBM (fit tới {model.fit_session}): {span}"
        return Reference(mask, label, pd.Series(model.predict(None, f.loc[mask]), index=f.index[mask]), details=d)
    mask, span, d = window(t - h - r, t - h - 1)
    if kind == "fallback":
        score = sc.naive_sigma(f, range(max(t - h - r, 0), t - h), floor)
        return Reference(mask, f"naive cc20, {r} phiên kết thúc t − H − 1: {span}", score, details=d)
    return Reference(mask, f"{r} phiên kết thúc t − H − 1: {span}", None, error or "không nạp được model", d)


# --- 5 lớp -----------------------------------------------------------------------------------------------------------


def drift_metrics(
    f: pd.DataFrame, t: int, ref: Reference, score_cur: pd.Series, cfg: MLConfig, version: str | None
) -> list[Metric]:
    g = cfg.governance.monitoring
    u, sess = f["in_universe"].to_numpy(bool), f["sess"].to_numpy()
    cur = u & (sess == t)
    out = []
    for c in FEATURES_V1:
        r = psi(f.loc[ref.mask, c], f.loc[cur, c])
        out.append(
            Metric(
                "drift",
                "psi",
                c,
                r.value,
                grade(r.value, g.psi_watch, g.psi_alert),
                g.psi_watch,
                g.psi_alert,
                reference=ref.label,
                model_version=version,
                details=r.to_details(),
            )
        )
    if ref.score is None:
        out.append(
            Metric(
                "drift",
                "psi",
                "score",
                None,
                UNKNOWN,
                g.psi_watch,
                g.psi_alert,
                reference=ref.label,
                model_version=version,
                details={"reason": ref.error},
            )
        )
    else:
        r = psi(ref.score.dropna(), score_cur.dropna())
        out.append(
            Metric(
                "drift",
                "psi",
                "score",
                r.value,
                grade(r.value, g.psi_watch, g.psi_alert),
                g.psi_watch,
                g.psi_alert,
                reference=ref.label,
                model_version=version,
                details={**r.to_details(), "reference_window": ref.details},
            )
        )
    return out


def dq_metrics(
    reg: ContractRegistry,
    cfg: MLConfig,
    f: pd.DataFrame,
    t: int,
    feature_date: date,
    calendar: TradingCalendar,
    asof: date | None,
) -> list[Metric]:
    rows = f[f["in_universe"].to_numpy(bool) & (f["sess"].to_numpy() == t)]
    core = set(rec.core_features(reg))
    out = []
    for c in FEATURES_V1:
        share = float(rows[c].isna().mean()) if len(rows) else None
        if c in core:
            out.append(
                Metric(
                    "data_quality",
                    "missing_share",
                    c,
                    share,
                    grade(share, None, 0.0),
                    threshold_alert=0.0,
                    details={"core": True, "rows": len(rows)},
                )
            )
        else:
            out.append(
                Metric(
                    "data_quality",
                    "missing_share",
                    c,
                    share,
                    OK if finite(share) else UNKNOWN,
                    details={"core": False, "rows": len(rows)},
                )
            )
    for r in quality.feature_rule_results(reg, rows):
        err = r["severity"] == "error"
        watch, alert = (None, 0.0) if err else (0.0, None)
        st = UNKNOWN if r["bad"] is None else grade(r["bad"], watch, alert)
        out.append(
            Metric(
                "data_quality",
                "rule_violations",
                r["name"],
                r["bad"],
                st,
                watch,
                alert,
                details={k: r[k] for k in ("type", "severity", "rows", "detail")},
            )
        )
    if asof is None:
        out.append(
            Metric(
                "data_quality",
                "freshness_sessions",
                "all",
                None,
                UNKNOWN,
                threshold_alert=float(cfg.dq.max_stale_sessions),
                details={"reason": "không có --asof"},
            )
        )
    else:
        expected = calendar.latest_session(asof)
        lag = calendar.sessions_between(feature_date, expected)
        out.append(
            Metric(
                "data_quality",
                "freshness_sessions",
                "all",
                lag,
                grade(lag, None, float(cfg.dq.max_stale_sessions)),
                threshold_alert=float(cfg.dq.max_stale_sessions),
                details={"feature_date": feature_date.isoformat(), "expected": str(expected), "asof": asof.isoformat()},
            )
        )
    return out


def system_metrics(manifest: dict | None, published: str) -> list[Metric]:
    fb = published == "fallback"
    out = [
        Metric(
            "system",
            "published_fallback",
            "all",
            float(fb),
            ALERT if fb else OK,
            threshold_alert=0.0,
            details={"published": published},
        )
    ]
    if manifest is None:
        out.append(
            Metric(
                "system",
                "alias_rejected",
                "all",
                None,
                UNKNOWN,
                details={"reason": "không có manifest.json của predict cho ngày này"},
            )
        )
        return out
    for alias, s in manifest.get("aliases", {}).items():
        rejected = not s.get("ok", False)
        champ = alias == "champion"
        st = (ALERT if champ else WATCH) if rejected else OK
        out.append(
            Metric(
                "system",
                "alias_rejected",
                alias,
                float(rejected),
                st,
                threshold_watch=None if champ else 0.0,
                threshold_alert=0.0 if champ else None,
                model_version=s.get("version"),
                details={"kind": s.get("kind"), "model": s.get("model"), "reason": s.get("reason", "")},
            )
        )
    sec = manifest.get("seconds_before_sinks")
    out.append(
        Metric(
            "system",
            "task_seconds",
            "predict",
            sec,
            OK if finite(sec) else UNKNOWN,
            details={
                "part": "nạp model, đọc nến, chấm; không gồm ghi sink (manifest seconds_before_sinks)",
                "seconds_scoring": manifest.get("seconds_scoring"),
            },
        )
    )
    return out


def business_metrics(n_scored: int, min_symbols: int) -> list[Metric]:
    return [
        Metric(
            "business",
            "n_scored",
            "all",
            n_scored,
            grade(n_scored, None, float(min_symbols), lower_is_worse=True),
            threshold_alert=float(min_symbols),
            details={"rule": "enough_symbols của gold_price_predictions"},
        ),
        Metric(
            "business",
            "n_ml_signal",
            "all",
            None,
            UNKNOWN,
            details={"reason": "luật ml_signal ở speed layer chưa có (T085)"},
        ),
    ]


# --- một lần chạy ----------------------------------------------------------------------------------------------------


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


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date


def published_rows(log_df: pd.DataFrame, run_date: date) -> pd.DataFrame:
    day = log_df[_dates(log_df["prediction_date"]) == run_date]
    pub = day[day["model_alias"].isin(live_eval.PUBLISHED)]
    if pub.empty:
        raise MonitorError(f"prediction log không có bản phát hành ngày {run_date}")
    if pub["model_alias"].nunique() != 1 or pub["model_version"].nunique() != 1:
        raise MonitorError(f"bản phát hành ngày {run_date} lẫn nhiều alias/version")
    return pub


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
    now = now or datetime.now(UTC)
    pub = published_rows(log_df, run_date)
    published, version = str(pub["model_alias"].iloc[0]), str(pub["model_version"].iloc[0])
    feature_date = max(_dates(pub["feature_date"]))
    fsv = next(iter(pub["feature_set_version"].dropna()), None)
    checked = as_frame(checked, cfg)  # T080: bảng gold.ml_features, hoặc tính bằng pandas khi được truyền nến
    f, _ = build_frame(checked, cfg)
    dates = checked.calendar.sessions
    t = int(dates.get_indexer([pd.Timestamp(feature_date)])[0])
    if t < 0:
        raise MonitorError(f"feature_date {feature_date} không có trong lịch của nến đã đọc")
    kind = "fallback" if published == "fallback" else kind_of(model)
    ref = reference(kind, model, f, t, dates, cfg, error=model_error)
    score_cur = pd.Series(pub["sigma_1d"].astype("float64").to_numpy())
    g = cfg.governance

    metrics = system_metrics(manifest, published)
    metrics += dq_metrics(reg, cfg, f, t, feature_date, checked.calendar, asof)
    metrics += drift_metrics(f, t, ref, score_cur, cfg, version)
    past = log_df[_dates(log_df["prediction_date"]) <= run_date]
    labels = f.loc[:, ["symbol", "trade_date", "y"]]
    metrics += live_eval.performance(
        live_eval.attach_labels(past, labels), g.monitoring.live_window_sessions, min_skill=g.min_skill_kpi
    )
    metrics.append(live_eval.ml_alert(metrics, psi_alert=g.monitoring.psi_alert, min_skill=g.min_skill_kpi))
    metrics += business_metrics(len(pub), rec.min_symbols(reg))
    metrics.append(
        Metric(
            "system",
            "task_seconds",
            "monitor",
            round(time.time() - t0, 2),
            OK,
            details={"part": "cả lần chạy trừ ghi sink"},
        )
    )

    records = to_records(
        metrics, run_date=run_date, model_name=cfg.registered_model, feature_set_version=fsv, created_at=now
    )
    keys = [(r["layer"], r["metric"], r["subject"]) for r in records]
    if len(set(keys)) != len(keys):
        raise MonitorError("trùng khoá (layer, metric, subject) trong một lần chạy")
    if errs := rec.schema_errors(reg.dataset(DATASET), records):
        raise MonitorError("bản ghi monitor sai contract: " + " | ".join(errs))
    return Result(run_date, feature_date, published, version, metrics, records)


def publish(result: Result, cfg: MLConfig, reg: ContractRegistry, settings: Mapping, chosen: tuple[str, ...]) -> dict:
    ds = reg.dataset(DATASET)
    d = result.run_date.isoformat()
    written: dict[str, Any] = {}
    for s in chosen:
        if s == "parquet":
            path = cfg.monitor.out_dir / f"run_date={d}" / "monitoring.parquet"
            written["parquet"] = str(sinks.write_parquet_file(ds, result.records, path))
        elif s == "delta":
            from vnstock_batch.lake import dataset_uri, merge_records, storage_options

            uri = dataset_uri(dict(settings), ds)
            merge_records(ds, uri, result.records, storage_options(dict(settings)))
            written["delta"] = {"uri": uri, "rows": len(result.records)}
    result.sinks = written
    return written


def to_notify(metrics: list[Metric]) -> list[Metric]:
    """Cảnh báo gửi #stock-ops: luật kết hợp, cộng lớp hệ thống, chất lượng dữ liệu, nghiệp vụ. Không gồm drift."""
    combined = [m for m in metrics if m.metric == "ml_alert" and m.status == ALERT]
    return combined + alerts(metrics, NOTIFY_LAYERS)


def notify(result: Result) -> list[str]:
    hits = to_notify(result.metrics)
    if not hits:
        return []
    from vnstock_common.slack import ops_alert

    fields = {f"{m.layer}/{m.metric}/{m.subject}": m.value for m in hits[:9]}
    ops_alert(f"ML monitor {result.run_date}: {len(hits)} cảnh báo (bản phát hành: {result.published})", **fields)
    return [f"{m.layer}/{m.metric}/{m.subject}" for m in hits]


def monitor(
    cfg: MLConfig,
    *,
    settings: Mapping,
    reg: ContractRegistry | None = None,
    log_df: pd.DataFrame | None = None,
    loader: Callable[..., CheckedBars] | None = None,
    model_loader: Callable[[MLConfig, str], Any] | None = None,
    manifest_reader: Callable | None = None,
    run_date: date | None = None,
    asof: date | None = None,
    chosen_sinks: tuple[str, ...] | None = None,
    send: bool | None = None,
) -> Result:
    """Cả lần chạy: đọc log, nạp model, đọc nến, tính, ghi, báo. Các tham số hàm thay được trong test."""
    t0 = time.time()
    reg = reg or load_registry()
    if log_df is None:
        log_df = read_log(cfg, settings, reg, "delta" if "delta" in cfg.prediction.sinks else "parquet")
    if log_df.empty:
        raise MonitorError("prediction log trống: chưa có lần predict nào")
    run_date = run_date or max(_dates(log_df["prediction_date"]))
    pub = published_rows(log_df, run_date)
    published, version = str(pub["model_alias"].iloc[0]), str(pub["model_version"].iloc[0])
    model, model_error = None, ""
    if published != "fallback":
        try:
            model = (model_loader or load_model)(cfg, version)
        except Exception as e:  # noqa: BLE001 — không nạp được model thì PSI score unknown, các lớp khác vẫn chạy
            model_error = f"{type(e).__name__}: {str(e)[:300]}"
            log.warning("không nạp được %s v%s: %s", cfg.registered_model, version, model_error)
    kind = "fallback" if published == "fallback" else kind_of(model)
    start = lookback_start(cfg, kind, model, max(_dates(pub["feature_date"])))
    what = "gold.ml_features" if cfg.features.source == "table" else "nến"
    log.info("đo %s (%s v%s); đọc %s từ %s tới %s", run_date, published, version, what, start or "đầu", run_date)
    checked = (loader or (lambda s, e: load_frame(cfg, settings, start=s, end=e)))(start, run_date)
    manifest = (manifest_reader or (lambda d: read_manifest(cfg, d)))(run_date)
    result = run(
        cfg,
        reg,
        log_df,
        checked,
        run_date=run_date,
        model=model,
        model_error=model_error,
        manifest=manifest,
        asof=asof,
        t0=t0,
    )
    publish(result, cfg, reg, settings, chosen_sinks or cfg.monitor.sinks)
    if cfg.monitor.notify if send is None else send:
        result.notified = notify(result)
    return result


def summary(result: Result) -> dict:
    by: dict[str, dict[str, int]] = {}
    for m in result.metrics:
        by.setdefault(m.layer, {}).setdefault(m.status, 0)
        by[m.layer][m.status] += 1
    combined = next(m for m in result.metrics if m.metric == "ml_alert")
    return {
        "run_date": result.run_date.isoformat(),
        "feature_date": result.feature_date.isoformat(),
        "published": f"{result.published} v{result.model_version}",
        "rows": len(result.records),
        "status_by_layer": by,
        "ml_alert": combined.status,
        "notified": result.notified,
        "sinks": result.sinks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.monitor", description=__doc__.splitlines()[0])
    ap.add_argument("--date", type=date.fromisoformat, help="prediction_date cần đo (mặc định: mới nhất trong log)")
    ap.add_argument("--asof", type=date.fromisoformat, help="ngày của lịch để đo độ tươi (DAG truyền vào)")
    ap.add_argument("--sink", action="append", choices=MONITOR_SINKS, help="ghi đè ml.monitor.sinks (lặp được)")
    ap.add_argument("--no-notify", action="store_true", help="không gửi #stock-ops dù ml.monitor.notify bật")
    a = ap.parse_args(argv)
    from vnstock_common.settings import load_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for k, v in {"MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2", "MLFLOW_HTTP_REQUEST_TIMEOUT": "20"}.items():
        os.environ.setdefault(k, v)
    cfg = load_config()
    try:
        res = monitor(
            cfg,
            settings=load_settings(),
            run_date=a.date,
            asof=a.asof,
            chosen_sinks=tuple(dict.fromkeys(a.sink)) if a.sink else None,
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
