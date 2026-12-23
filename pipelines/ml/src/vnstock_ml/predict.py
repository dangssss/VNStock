"""Batch prediction hằng ngày (T081; ADR-0013 mục 7–8): ``python -m vnstock_ml.predict``.

Một lần chạy (log 2026-12-21-ml-predict-t081 mục 1.2):

1. đọc registry, ghim version của ``@champion`` và ``@challenger``, nạp model (lỗi → ghi lý do, không dừng);
2. đọc bảng feature (hoặc nến, chấm DQ gate rồi tính feature) của cửa sổ đủ cho model (``ml.prediction.lookback_days``,
   kéo dài nếu model cần) — bảng cũ hay gate fail thì dừng với mã lỗi, không ghi gì; ``feature_date`` = phiên cuối;
3. DQ feature ngày cuối → chấm champion → kiểm điểm; hỏng ở bất kỳ bước nào thì phát hành fallback naive ``cc20``;
4. chấm bóng challenger (hỏng thì bỏ, ghi lý do);
5. bản ghi đúng contract ``gold.price_predictions`` 1.1.0, kiểm JSON Schema + bộ luật ``gold_price_predictions``;
6. gộp bản phát hành theo ngành thành ``gold.sector_predictions``; thiếu bảng ngành thì bỏ phần này, không dừng;
7. ghi các sink của ``ml.prediction.sinks`` (thay trọn ngày), ghi ``manifest.json``.

Mã thoát: 0 khi đã ghi bản phát hành (champion hoặc fallback); 1 khi dữ liệu vào không dùng được, fallback cũng hỏng
hoặc bản ghi sai contract.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from vnstock_common.contracts import ContractRegistry, load_registry
from vnstock_ml.cli import add_sinks, chosen, limit_mlflow_wait, setup_logging
from vnstock_ml.config import SINKS, MLConfig, load_config, to_dict
from vnstock_ml.data import CheckedBars, DQGateError
from vnstock_ml.features import feature_set_version
from vnstock_ml.features.rules import core_features
from vnstock_ml.features.store import FeatureFrame, FeatureTableError, as_frame, load_frame
from vnstock_ml.lake import lake_table
from vnstock_ml.serving import checks, sinks
from vnstock_ml.serving import records as rec
from vnstock_ml.serving import scoring as sc
from vnstock_ml.serving import sectors as sec
from vnstock_ml.tracking.registry import CHALLENGER, CHAMPION, load_model, view

log = logging.getLogger("vnstock_ml.predict")


class PredictError(RuntimeError):
    """Không có bản phát hành hợp lệ để ghi (fallback hỏng hoặc bản ghi sai contract)."""


@dataclass
class Outcome:
    prediction_date: date
    feature_date: date
    published: str  # champion | fallback
    records: list[dict[str, Any]]
    sector_records: list[dict[str, Any]]
    manifest: dict[str, Any]


# --- đầu vào ---------------------------------------------------------------------------------------------------------


def lookback_start(cfg: MLConfig, cands: Mapping[str, sc.Candidate], today: date) -> tuple[date | None, int | None]:
    """Ngày đầu cần đọc và số phiên cần (``None`` = đọc toàn bộ: HAR cửa sổ mở rộng)."""
    need = sc.sessions_needed(cands, cfg.horizon_days, cfg.prediction.ref_sessions)
    if need is None:
        return None, None
    days = max(cfg.prediction.lookback_days, sc.days_for(need))
    return today - timedelta(days=days), need


def load_candidates(cfg: MLConfig, aliases: Sequence[str]) -> dict[str, sc.Candidate]:
    """Đọc registry MLflow thật. Server không trả lời thì mọi alias mang lỗi → fallback, job vẫn chạy."""
    import mlflow

    mlflow.set_tracking_uri(cfg.tracking_uri)
    try:
        reg_view, err = view(mlflow.MlflowClient(), cfg.registered_model), None
    except Exception as e:  # noqa: BLE001 — registry không đọc được thì fallback, không dừng job
        reg_view, err = None, f"{type(e).__name__}: {str(e)[:300]}"
    return sc.resolve(reg_view, lambda name, version: load_model(f"{name}/{version}"), cfg.registered_model, aliases,
                      view_error=err)  # fmt: skip


# --- chấm, dựng bản ghi ----------------------------------------------------------------------------------------------


def _evaluate(
    cfg: MLConfig,
    cands: Mapping[str, sc.Candidate],
    frame: pd.DataFrame,
    t: int,
    domain: tuple[float, float],
    dq: checks.Check,
) -> dict[str, sc.AliasResult]:
    """Chấm và kiểm từng alias trên phiên ``t``."""
    pc = cfg.prediction
    results = {
        alias: sc.evaluate(
            c,
            frame,
            t,
            range(max(0, t - pc.ref_sessions), t),
            fsv=feature_set_version(),
            horizon=cfg.horizon_days,
            floor=cfg.label_floor,
            domain=domain,
            min_coverage=pc.min_coverage,
            max_shift=pc.max_median_shift,
            dq=dq,
        )
        for alias, c in cands.items()
    }
    champ, chal = results.get(CHAMPION), results.get(CHALLENGER)
    if champ and chal and chal.ok and chal.candidate.version == champ.candidate.version:
        # cùng một version mang cả hai alias: chấm bóng không thêm gì, và trùng khoá chính với dòng champion
        chal.reason = f"cùng version {chal.candidate.version} với @champion"
    for alias, r in results.items():
        level = logging.INFO if r.ok else logging.WARNING
        log.log(level, "@%s v%s (%s): %s", alias, r.candidate.version, r.candidate.kind, r.reason or "đạt")
    return results


def _validate(reg: ContractRegistry, dataset: str, ruleset: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Kết quả của bộ luật contract; ném :class:`PredictError` khi bản ghi sai schema hoặc trượt luật mức error."""
    if errs := rec.schema_errors(reg.dataset(dataset), records):
        raise PredictError(f"bản ghi sai contract {dataset}: " + " | ".join(errs))
    rules = rec.rule_results(reg, records, ruleset)
    if bad := [r for r in rules if r["severity"] == "error" and not r["ok"]]:
        raise PredictError(f"bản ghi trượt luật {ruleset}: {bad}")
    return rules


def run(
    cfg: MLConfig,
    reg: ContractRegistry,
    cands: Mapping[str, sc.Candidate],
    checked: CheckedBars | FeatureFrame,
    *,
    model_name: str,
    sector_of: Mapping[str, str] | None = None,
    prediction_date: date | None = None,
    now: datetime | None = None,
) -> Outcome:
    """Chấm và dựng bản ghi (chưa ghi sink). Ném :class:`PredictError` khi không có bản phát hành hợp lệ.

    ``sector_of``: mã → ngành để gộp dự báo theo ngành; trống thì không có dòng theo ngành nào.
    """
    t0 = time.time()
    now = now or datetime.now(UTC)
    data = as_frame(checked, cfg)
    frame, t = data.frame, len(data.calendar) - 1
    feature_date = data.calendar.last.date()
    prediction_date = prediction_date or feature_date
    if prediction_date < feature_date:
        raise ValueError(
            f"prediction_date {prediction_date} < feature_date {feature_date} (luật point_in_time của contract)"
        )
    at_t = frame[frame["sess"] == t]
    domain, dq = rec.score_domain(reg), checks.core_features(at_t, core_features(reg))
    results = _evaluate(cfg, cands, frame, t, domain, dq)

    def by_symbol(sigma: pd.Series) -> pd.Series:
        return sigma.set_axis(frame.loc[sigma.index, "symbol"].to_numpy())

    def of_model(r: sc.AliasResult) -> list[dict[str, Any]]:
        c = r.candidate
        return batch.records(by_symbol(r.sigma), alias=c.alias, model_name=model_name, model_version=c.version or "",
                             run_id=c.run_id)  # fmt: skip

    naive = sc.naive_sigma(frame, [t], cfg.label_floor)
    batch = rec.Batch(prediction_date, feature_date, feature_set_version(), cfg.horizon_days, now, by_symbol(naive))
    champ, chal = results.get(CHAMPION), results.get(CHALLENGER)
    fallback_checks: list[checks.Check] = []
    if champ and champ.ok:
        published, records = CHAMPION, of_model(champ)
    else:
        fallback_checks = [checks.score_domain(naive, domain)]
        if checks.failed(fallback_checks):
            raise PredictError(f"fallback naive cũng hỏng: {[k.to_dict() for k in fallback_checks]}")
        log.warning("phát hành fallback %s: %s", sc.FALLBACK_MODEL, champ.reason if champ else "không chấm champion")
        published = sc.FALLBACK
        records = batch.records(batch.baseline, alias=sc.FALLBACK, model_name=sc.FALLBACK_MODEL,
                                model_version=sc.FALLBACK)  # fmt: skip
    n_published, sector_of = len(records), sector_of or {}
    without_sector = sum(r["symbol"] not in sector_of for r in records)
    sector_records = sec.sector_records(records, sector_of, sec.min_symbols(reg))
    if chal and chal.ok:
        records += of_model(chal)
    rules = _validate(reg, rec.DATASET, rec.RULES, records)
    _validate(reg, sec.DATASET, sec.RULES, sector_records)
    enough = checks.enough_symbols(n_published, rec.min_symbols(reg))
    if not enough.ok:
        log.warning("bản phát hành chỉ có %d mã (luật enough_symbols: %s)", n_published, enough.threshold)
    manifest = {
        "prediction_date": prediction_date.isoformat(),
        "feature_date": feature_date.isoformat(),
        "feature_set_version": feature_set_version(),
        "data_version": data.snapshot.data_version,
        "data_source": data.snapshot.source,
        "features_table": data.table,  # delta:gold.ml_features@v<n>; None = tính bằng pandas (T080)
        "data_first_date": data.snapshot.first_date,
        "sessions_loaded": len(data.calendar),
        "published": published,
        "rows": {"total": len(records), "published": n_published, "challenger": len(records) - n_published},
        "sectors": {
            "rows": len(sector_records),
            "stocks": sum(r["n_symbols"] for r in sector_records),
            "stocks_without_sector": without_sector,
        },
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
    return Outcome(prediction_date, feature_date, published, records, sector_records, manifest)


# --- ghi -------------------------------------------------------------------------------------------------------------


def publish(
    outcome: Outcome, cfg: MLConfig, reg: ContractRegistry, settings: Mapping, names: Sequence[str]
) -> dict[str, Any]:
    """Ghi bảng theo mã rồi bảng theo ngành ra các sink đã chọn, rồi ``manifest.json`` (luôn ghi, cạnh bản Parquet)."""
    day = outcome.prediction_date.isoformat()

    def write(sink: str, dataset: str, records: list[dict[str, Any]], file: str) -> Any:
        ds = reg.dataset(dataset)
        if sink == "parquet":
            return str(sinks.write_parquet_file(ds, records, sinks.parquet_path(cfg.prediction.out_dir, day, file)))
        if sink == "mongo":
            return sinks.write_mongo(settings, ds, records, day)
        uri, options = lake_table(settings, ds)
        return {"uri": uri, "rows": sinks.write_delta(ds, records, uri, day, options)}

    written = {name: write(name, rec.DATASET, outcome.records, "predictions") for name in names}
    by_sector = {name: write(name, sec.DATASET, outcome.sector_records, "sectors") for name in names}
    outcome.manifest["sinks"] = written
    outcome.manifest["sectors"]["sinks"] = by_sector
    path = sinks.manifest_path(cfg.prediction.out_dir, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(outcome.manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    written["manifest"] = str(path)
    return written


# --- một lần chạy ----------------------------------------------------------------------------------------------------


def predict(
    cfg: MLConfig,
    *,
    settings: Mapping,
    reg: ContractRegistry | None = None,
    cands: Mapping[str, sc.Candidate] | None = None,
    loader: Callable[..., CheckedBars | FeatureFrame] | None = None,
    sector_of: Mapping[str, str] | None = None,
    prediction_date: date | None = None,
    asof: date | None = None,
    challenger: bool = True,
    use_registry: bool = True,
    chosen_sinks: tuple[str, ...] | None = None,
    feature_date: date | None = None,
) -> Outcome:
    """Cả lần chạy: nạp model, đọc dữ liệu, chấm, ghi. Test thay được ``cands``, ``loader(start, end)``, ``sector_of``.

    ``feature_date``: chấm lại một ngày quá khứ (chỉ đọc dữ liệu tới ngày đó), để có lịch sử dự báo cho lớp hiệu năng
    của monitor khi chạy thử (T082). Model vẫn là version hiện tại của alias, nên đây là chấm bù, không phải bản đã phát
    hành ngày đó; manifest ghi ``backfill = true``.
    """
    t0 = time.time()
    reg = reg or load_registry()
    if cands is None and use_registry:
        cands = load_candidates(cfg, (CHAMPION, CHALLENGER) if challenger else (CHAMPION,))
    elif cands is None:
        cands = {CHAMPION: sc.Candidate(CHAMPION, error="--no-registry: không đọc registry")}
    start, need = lookback_start(cfg, cands, feature_date or date.today())
    what = "gold.ml_features" if cfg.features.source == "table" else "nến (tính feature bằng pandas)"
    log.info("đọc %s từ %s tới %s (cần ~%s phiên)", what, start or "đầu", feature_date or "hết", need or "toàn bộ")
    load = loader or (lambda s, e: load_frame(cfg, settings, start=s, end=e, asof=asof))
    if sector_of is None:
        sector_of = sec.load_sector_map(cfg, settings, reg)
    outcome = run(cfg, reg, cands, load(start, feature_date), model_name=cfg.registered_model, sector_of=sector_of,
                  prediction_date=prediction_date)  # fmt: skip
    if feature_date is not None:
        if outcome.feature_date != feature_date:
            raise PredictError(f"--feature-date {feature_date} không phải phiên (phiên cuối {outcome.feature_date})")
        outcome.manifest["backfill"] = True
    outcome.manifest["seconds_before_sinks"] = round(time.time() - t0, 2)
    written = publish(outcome, cfg, reg, settings, chosen_sinks or cfg.prediction.sinks)
    log.info("xong: %s, %d dòng theo mã, %d dòng theo ngành → %s", outcome.published, len(outcome.records),
             len(outcome.sector_records), ", ".join(written))  # fmt: skip
    return outcome


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vnstock_ml.predict", description=__doc__.splitlines()[0])
    ap.add_argument("--date", type=date.fromisoformat, help="prediction_date (mặc định = feature_date, phiên cuối)")
    ap.add_argument("--asof", type=date.fromisoformat, help="ngày của lịch để DQ gate kiểm độ tươi (DAG truyền vào)")
    ap.add_argument("--feature-date", type=date.fromisoformat, help="chấm bù một phiên quá khứ (đọc nến tới ngày đó)")
    add_sinks(ap, SINKS, "ml.prediction.sinks")
    ap.add_argument("--no-challenger", action="store_true", help="không chấm bóng @challenger")
    ap.add_argument("--no-registry", action="store_true", help="không đọc registry: phát hành thẳng fallback")
    a = ap.parse_args(argv)
    from vnstock_common.settings import load_settings

    setup_logging()
    limit_mlflow_wait()
    try:
        out = predict(
            load_config(),
            settings=load_settings(),
            prediction_date=a.date,
            asof=a.asof,
            challenger=not a.no_challenger,
            use_registry=not a.no_registry,
            chosen_sinks=chosen(a.sink),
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
    head = {k: m[k] for k in ("prediction_date", "feature_date", "published", "rows", "sectors", "sinks")}
    print(json.dumps(head, ensure_ascii=False))
    for alias, s in m["aliases"].items():
        print(f"@{alias}: v{s['version'] or '–'} {s['model']} → {'đạt' if s['ok'] else 'bỏ: ' + s['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
