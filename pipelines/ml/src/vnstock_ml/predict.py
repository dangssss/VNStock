"""Batch prediction hằng ngày (T081; ADR-0013 mục 7–8): ``python -m vnstock_ml.predict``.

Một lần chạy (log 2026-12-21-ml-predict-t081 mục 1.2):

1. đọc registry, ghim version của ``@champion`` và ``@challenger``, nạp model (lỗi → ghi lý do, không dừng);
2. đọc nến của cửa sổ đủ cho model (``ml.prediction.lookback_days``, kéo dài nếu HAR cần), chấm DQ gate của nến — gate
   fail thì dừng với mã lỗi, không ghi gì;
3. dựng lưới, universe, nhãn, feature bằng đúng hàm của train; ``feature_date`` = phiên cuối;
4. DQ feature ngày cuối → chấm champion → kiểm điểm; hỏng ở bất kỳ bước nào thì chấm fallback naive ``cc20``;
5. chấm bóng challenger (hỏng thì bỏ, ghi lý do);
6. bản ghi đúng contract ``gold.price_predictions`` 1.1.0, kiểm JSON Schema + bộ luật ``gold_price_predictions``;
7. ghi các sink của ``ml.prediction.sinks`` (thay trọn ngày), ghi ``manifest.json``.

Mã thoát: 0 khi đã ghi bản phát hành (champion hoặc fallback); 1 khi DQ gate của nến fail, fallback cũng hỏng hoặc bản
ghi sai contract.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from vnstock_common.contracts import ContractRegistry, load_registry
from vnstock_ml.config import SINKS, MLConfig, load_config, to_dict
from vnstock_ml.data import CheckedBars, DQGateError
from vnstock_ml.features import feature_set_version
from vnstock_ml.features.store import FeatureFrame, FeatureTableError, as_frame, load_frame
from vnstock_ml.serving import records as rec
from vnstock_ml.serving import scoring as sc
from vnstock_ml.serving import sinks
from vnstock_ml.tracking.registry import CHALLENGER, CHAMPION, view

log = logging.getLogger("vnstock_ml.predict")


class PredictError(RuntimeError):
    """Không có bản phát hành hợp lệ để ghi (fallback hỏng hoặc bản ghi sai contract)."""


def build_frame(checked: CheckedBars | FeatureFrame, cfg: MLConfig) -> tuple[pd.DataFrame, int]:
    """Feature + nhãn + universe trên lưới phiên (cùng khung với ``train.build_panel``); trả (bảng, phiên cuối).

    T080: ``FeatureFrame`` đọc từ ``gold.ml_features``; nến đã qua gate (test, ``ml.features.source: compute``) thì tính
    bằng pandas như trước (:func:`~vnstock_ml.features.store.from_bars`, kéo mã nghỉ tới phiên cuối).
    """
    ff = as_frame(checked, cfg)
    return ff.frame, len(ff.calendar) - 1


def lookback_start(cfg: MLConfig, cands: Mapping[str, sc.Candidate], today: date) -> tuple[date | None, int | None]:
    """Ngày đầu cần đọc và số phiên cần (``None`` = đọc toàn bộ: HAR cửa sổ mở rộng)."""
    need = sc.sessions_needed(cands, cfg.horizon_days, cfg.prediction.ref_sessions)
    if need is None:
        return None, None
    days = max(cfg.prediction.lookback_days, sc.days_for(need))
    return today - timedelta(days=days), need


@dataclass
class Outcome:
    prediction_date: date
    feature_date: date
    published: str  # champion | fallback
    records: list[dict[str, Any]]
    manifest: dict[str, Any]


def run(
    cfg: MLConfig,
    reg: ContractRegistry,
    cands: Mapping[str, sc.Candidate],
    checked: CheckedBars | FeatureFrame,
    *,
    model_name: str,
    prediction_date: date | None = None,
    now: datetime | None = None,
) -> Outcome:
    """Chấm và dựng bản ghi (chưa ghi sink). Ném :class:`PredictError` khi không có bản phát hành hợp lệ."""
    t0 = time.time()
    now = now or datetime.now(UTC)
    checked = as_frame(checked, cfg)
    frame, t = checked.frame, len(checked.calendar) - 1
    feature_date = pd.Timestamp(checked.calendar.sessions[t]).date()
    pdate = prediction_date or feature_date
    if pdate < feature_date:
        raise ValueError(f"prediction_date {pdate} < feature_date {feature_date} (luật point_in_time của contract)")
    fsv = feature_set_version()
    floor, h, pc = cfg.label_floor, cfg.horizon_days, cfg.prediction
    domain = rec.score_domain(reg)
    at_t = frame[frame["sess"] == t]
    dq = sc.feature_dq(at_t, rec.core_features(reg))
    ref_sess = list(range(max(0, t - pc.ref_sessions), t))
    common = {
        "fsv": fsv,
        "horizon": h,
        "floor": floor,
        "domain": domain,
        "min_coverage": pc.min_coverage,
        "max_shift": pc.max_median_shift,
        "dq": dq,
    }
    results = {a: sc.evaluate(c, frame, t, ref_sess, **common) for a, c in cands.items()}
    for a, r in results.items():
        level = logging.INFO if r.ok else logging.WARNING
        log.log(level, "@%s v%s (%s): %s", a, r.candidate.version, r.candidate.kind, "đạt" if r.ok else r.reason)

    sym = frame["symbol"]
    naive_t = sc.naive_sigma(frame, [t], floor)
    baseline = pd.Series(naive_t.to_numpy(), index=sym.loc[naive_t.index].to_numpy())
    champ = results.get(CHAMPION)
    rows: list[dict[str, Any]] = []
    kw = {
        "prediction_date": pdate,
        "feature_date": feature_date,
        "feature_set_version": fsv,
        "horizon": h,
        "created_at": now,
    }
    fallback_checks: list[sc.Check] = []
    if champ is not None and champ.ok:
        published = CHAMPION
        c = champ.candidate
        sig = pd.Series(champ.sigma.to_numpy(), index=sym.loc[champ.sigma.index].to_numpy())
        rows += rec.build(sig, baseline, alias=CHAMPION, model_name=model_name, model_version=c.version or "",
                          run_id=c.run_id, **kw)  # fmt: skip
    else:
        published = sc.FALLBACK
        fallback_checks = [sc.domain_check(naive_t, domain)]
        if sc.failed(fallback_checks):
            raise PredictError(f"fallback naive cũng hỏng: {[k.to_dict() for k in fallback_checks]}")
        log.warning("phát hành fallback %s: %s", sc.FALLBACK_MODEL, champ.reason if champ else "không chấm champion")
        rows += rec.build(baseline, baseline, alias=sc.FALLBACK, model_name=sc.FALLBACK_MODEL,
                          model_version=sc.FALLBACK, run_id=None, **kw)  # fmt: skip
    n_published = len(rows)
    chal = results.get(CHALLENGER)
    if chal is not None and chal.ok and champ is not None and chal.candidate.version == champ.candidate.version:
        # cùng một version mang cả hai alias: chấm bóng không thêm gì, và trùng khoá chính với dòng champion
        chal.ok, chal.reason = False, f"cùng version {chal.candidate.version} với @champion"
    if chal is not None and chal.ok:
        c = chal.candidate
        sig = pd.Series(chal.sigma.to_numpy(), index=sym.loc[chal.sigma.index].to_numpy())
        rows += rec.build(sig, baseline, alias=CHALLENGER, model_name=model_name, model_version=c.version or "",
                          run_id=c.run_id, **kw)  # fmt: skip

    ds = reg.dataset(rec.DATASET)
    if errs := rec.schema_errors(ds, rows):
        raise PredictError("bản ghi sai contract: " + " | ".join(errs))
    rules = rec.rule_results(reg, rows)
    if bad := [r for r in rules if r["severity"] == "error" and not r["ok"]]:
        raise PredictError(f"bản ghi trượt luật {rec.RULES}: {bad}")
    enough = sc.min_symbols_check(n_published, rec.min_symbols(reg))
    if not enough.ok:
        log.warning("bản phát hành chỉ có %d mã (luật enough_symbols: %s)", n_published, enough.threshold)

    manifest = {
        "prediction_date": pdate.isoformat(),
        "feature_date": feature_date.isoformat(),
        "feature_set_version": fsv,
        "data_version": checked.snapshot.data_version,
        "data_source": checked.snapshot.source,
        "features_table": checked.table,  # delta:gold.ml_features@v<n>; None = tính bằng pandas (T080)
        "data_first_date": checked.snapshot.first_date,
        "sessions_loaded": int(len(checked.calendar)),
        "published": published,
        "rows": {"total": len(rows), "published": n_published, "challenger": len(rows) - n_published},
        "universe_at_feature_date": int(at_t["in_universe"].sum()),
        "feature_dq": dq.to_dict(),
        "aliases": {a: r.summary() for a, r in results.items()},
        "fallback_checks": [k.to_dict() for k in fallback_checks],
        "enough_symbols": enough.to_dict(),
        "contract_rules": rules,
        "model_name": model_name,
        "created_at": now.isoformat(timespec="seconds"),
        "seconds_scoring": round(time.time() - t0, 2),
        "config": to_dict(cfg)["prediction"],
    }
    return Outcome(pdate, feature_date, published, rows, manifest)


def load_candidates(cfg: MLConfig, aliases: tuple[str, ...]) -> dict[str, sc.Candidate]:
    """Đọc registry MLflow thật. Server không trả lời thì mọi alias mang lỗi → fallback, job vẫn chạy."""
    if not aliases:
        return {}
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking_uri)
    try:
        reg_view = view(mlflow.MlflowClient(), cfg.registered_model)
        err = None
    except Exception as e:  # noqa: BLE001 — registry không đọc được thì fallback, không dừng job
        reg_view, err = None, f"{type(e).__name__}: {str(e)[:300]}"

    def loader(name: str, version: str) -> Any:
        return mlflow.pyfunc.load_model(f"models:/{name}/{version}").unwrap_python_model()

    return sc.resolve(reg_view, loader, cfg.registered_model, aliases, view_error=err)


def publish(
    outcome: Outcome, cfg: MLConfig, reg: ContractRegistry, settings: Mapping, chosen: tuple[str, ...]
) -> dict[str, Any]:
    """Ghi các sink đã chọn, rồi ``manifest.json`` (luôn ghi, cạnh bản Parquet)."""
    ds = reg.dataset(rec.DATASET)
    d = outcome.prediction_date.isoformat()
    written: dict[str, Any] = {}
    for s in chosen:
        if s == "parquet":
            written["parquet"] = str(sinks.write_parquet(ds, outcome.records, cfg.prediction.out_dir, d))
        elif s == "delta":
            from vnstock_batch.lake import dataset_uri, storage_options

            uri = dataset_uri(dict(settings), ds)
            written["delta"] = {
                "uri": uri,
                "rows": sinks.write_delta(ds, outcome.records, uri, d, storage_options(dict(settings))),
            }
        elif s == "mongo":
            written["mongo"] = sinks.write_mongo(settings, ds, outcome.records, d)
    outcome.manifest["sinks"] = written
    path = sinks.parquet_path(cfg.prediction.out_dir, d).with_name("manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(outcome.manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    written["manifest"] = str(path)
    return written


def predict(
    cfg: MLConfig,
    *,
    settings: Mapping,
    reg: ContractRegistry | None = None,
    cands: Mapping[str, sc.Candidate] | None = None,
    loader: Callable[..., CheckedBars | FeatureFrame] | None = None,
    prediction_date: date | None = None,
    asof: date | None = None,
    challenger: bool = True,
    use_registry: bool = True,
    chosen_sinks: tuple[str, ...] | None = None,
    today: date | None = None,
    feature_date: date | None = None,
) -> Outcome:
    """Cả lần chạy: nạp model, đọc nến, chấm, ghi. ``cands``/``loader(start, end)`` thay được trong test.

    ``feature_date``: chấm lại một ngày quá khứ (chỉ đọc nến tới ngày đó), để có lịch sử dự báo cho lớp hiệu năng của
    monitor khi chạy thử (T082). Model vẫn là version hiện tại của alias, nên đây là chấm bù, không phải bản đã phát
    hành ngày đó; manifest ghi ``backfill = true``.
    """
    t0 = time.time()
    reg = reg or load_registry()
    aliases = (CHAMPION, CHALLENGER) if challenger else (CHAMPION,)
    if cands is None:
        cands = load_candidates(cfg, aliases) if use_registry else {
            CHAMPION: sc.Candidate(CHAMPION, error="--no-registry: không đọc registry")
        }  # fmt: skip
    start, need = lookback_start(cfg, cands, feature_date or today or date.today())
    what = "gold.ml_features" if cfg.features.source == "table" else "nến (tính feature bằng pandas)"
    log.info("đọc %s từ %s tới %s (cần ~%s phiên)", what, start or "đầu", feature_date or "hết", need or "toàn bộ")
    load = loader or (lambda s, e: load_frame(cfg, settings, start=s, end=e, asof=asof))
    checked = load(start, feature_date)
    outcome = run(cfg, reg, cands, checked, model_name=cfg.registered_model, prediction_date=prediction_date)
    if feature_date is not None:
        if outcome.feature_date != feature_date:
            raise PredictError(f"--feature-date {feature_date} không phải phiên (phiên cuối {outcome.feature_date})")
        outcome.manifest["backfill"] = True
    outcome.manifest["seconds_before_sinks"] = round(time.time() - t0, 2)
    written = publish(outcome, cfg, reg, settings, chosen_sinks or cfg.prediction.sinks)
    log.info("xong: %s, %d dòng → %s", outcome.published, len(outcome.records), ", ".join(written))
    return outcome


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.predict", description=__doc__.splitlines()[0])
    ap.add_argument("--date", type=date.fromisoformat, help="prediction_date (mặc định = feature_date, phiên cuối)")
    ap.add_argument("--asof", type=date.fromisoformat, help="ngày của lịch để DQ gate kiểm độ tươi (DAG truyền vào)")
    ap.add_argument("--feature-date", type=date.fromisoformat, help="chấm bù một phiên quá khứ (đọc nến tới ngày đó)")
    ap.add_argument("--sink", action="append", choices=SINKS, help="ghi đè ml.prediction.sinks (lặp được)")
    ap.add_argument("--no-challenger", action="store_true", help="không chấm bóng @challenger")
    ap.add_argument("--no-registry", action="store_true", help="không đọc registry: phát hành thẳng fallback")
    a = ap.parse_args(argv)
    from vnstock_common.settings import load_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for k, v in {"MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2", "MLFLOW_HTTP_REQUEST_TIMEOUT": "20"}.items():
        os.environ.setdefault(k, v)  # server MLflow chết thì fallback sau vài chục giây, không treo vài phút
    cfg = load_config()
    try:
        out = predict(
            cfg,
            settings=load_settings(),
            prediction_date=a.date,
            asof=a.asof,
            challenger=not a.no_challenger,
            use_registry=not a.no_registry,
            chosen_sinks=tuple(dict.fromkeys(a.sink)) if a.sink else None,
            feature_date=a.feature_date,
        )
    except DQGateError as e:
        log.error("DQ gate của nến fail, không ghi dự báo: %s", e)
        return 1
    except FeatureTableError as e:
        log.error("bảng feature không dùng được, không ghi dự báo: %s", e)
        return 1
    except PredictError as e:
        log.error("%s", e)
        return 1
    m = out.manifest
    print(
        json.dumps(
            {k: m[k] for k in ("prediction_date", "feature_date", "published", "rows", "sinks")}, ensure_ascii=False
        )
    )
    for alias, s in m["aliases"].items():
        print(f"@{alias}: v{s['version'] or '–'} {s['model']} → {'đạt' if s['ok'] else 'bỏ: ' + s['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
