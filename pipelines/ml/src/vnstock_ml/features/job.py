"""Job ghi ``gold.ml_features`` (T080; ADR-0013 mục 3) và phép so Spark với pandas (C11).

    python -m vnstock_ml.features.job build [--asof YYYY-MM-DD]   # image vnstock/spark (Spark local mode)
    python -m vnstock_ml.features.job self-check                  # image vnstock/spark: dữ liệu giả, không ghi gì
    python -m vnstock_ml.features.job parity                      # host hoặc image ML: đọc bảng, so với pandas

``build``:

1. DQ gate bằng pandas trong driver (:func:`~vnstock_ml.data.load_checked_bars`, không đổi); gate fail → thoát mã 1,
   không ghi gì. ``--asof``: kiểm độ tươi theo lịch như predict.
2. Nến đã qua gate ghi ra Parquet tạm, Spark đọc lại; lưới, universe, 19 feature bằng Window
   (:mod:`vnstock_ml.features.spark`). Spark chạy local trong container: Parquet tạm nằm trên đĩa của driver.
3. Luật ``run_on: write`` của ``gold_ml_features`` chặn ghi nếu có lỗi mức ``error``. Riêng luật độ tươi: gate đã
   kiểm theo lịch giao dịch tại ``--asof``.
4. Ghi đè partition ``feature_set_version`` hiện tại trong một commit Delta (contract 1.1.0, ``write_mode: overwrite``).

``self-check`` (như ``spark_gbt --self-check`` của T068): máy DS và CI không có Java 17 nên test pytest không chạy được
phần Spark; lệnh này chạy cả hai bản trên nến giả có đủ ca biên rồi so như C11. ``parity``: C11 trên dữ liệu thật.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vnstock_ml.config import MLConfig, UniverseConfig, load_config
from vnstock_ml.data import CheckedBars, DQGateError, Snapshot, load_checked_bars
from vnstock_ml.data.quality import clean_bars
from vnstock_ml.features.store import DATASET, compare, frame_from_table, from_bars, read_table, table_location
from vnstock_ml.features.v1 import FEATURES_V1, feature_set_version

log = logging.getLogger("vnstock_ml.features.job")
#: Cột phải trùng tuyệt đối (cờ, mã, tập dòng); các cột còn lại lệch tuyệt đối ≤ :data:`TOL`.
EXACT = ("in_universe", "after_last_bar", "hit_up", "hit_dn", "ex_code")
TOL = 1e-9  # tiêu chí C11 (kế hoạch T080)
COMPARED = ["in_universe", "after_last_bar", *FEATURES_V1, "y"]


def _rss_mib() -> int:
    import resource  # chỉ có trên Linux: build chạy trong image vnstock/spark

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def spark_uri(cfg: MLConfig, settings: Mapping) -> str:
    """URI cho Spark: thư mục cục bộ phải có ``file://`` vì ``fs.defaultFS`` của image là HDFS."""
    uri, _ = table_location(cfg, settings)
    return Path(uri).resolve().as_uri() if cfg.features.path is not None else uri


def spark_rows(spark: Any, checked: CheckedBars, cfg: MLConfig, tmp: Path) -> Any:
    """Nến đã qua gate → Parquet tạm → DataFrame Spark đúng các cột của contract 1.1.0 (chưa ghi)."""
    from vnstock_ml.features import spark as S  # noqa: N812

    bars = checked.bars[checked.bars["sess"] >= 0][S.BAR_COLS]
    span = bars.groupby("symbol")["sess"].agg(["min", "max"])
    longest = int((span["max"] - span["min"]).max() + 1) if len(span) else 0
    if longest > S.MAX_EWMA_SESSIONS:
        raise ValueError(f"mã dài {longest} phiên > {S.MAX_EWMA_SESSIONS}: EWMA dạng đóng sẽ tràn số")
    bars.to_parquet(tmp / "bars.parquet", index=False)
    cal = checked.calendar
    pd.DataFrame({"sess": np.arange(len(cal)), "trade_date": cal.sessions.date}).to_parquet(tmp / "cal.parquet")
    b = spark.read.parquet((tmp / "bars.parquet").as_uri())
    c = spark.read.parquet((tmp / "cal.parquet").as_uri())
    u = cfg.universe
    grid = S.build_grid(b, c, extend_to=len(cal) - 1)
    grid = S.add_universe(grid, u.min_value_vnd, u.min_traded_ratio, u.min_history)
    return S.table_rows(S.build_features(grid, cfg.label_floor), feature_set_version(), checked.snapshot.data_version)


def enforce(df: Any, asof: date | None) -> list[dict]:
    """Luật ``run_on: write`` của dataset. Độ tươi: gate đã kiểm tại ``asof``. ``row_count`` có ``where``: lọc trước."""
    from vnstock_batch.quality.runner import QualityError, rulesets_for, run_check
    from vnstock_common.contracts import load_registry

    reg = load_registry()
    out, blocking = [], []
    for rs in rulesets_for(reg, DATASET, "write"):
        for check in rs.spec["checks"]:
            if check["type"] == "freshness":
                detail = f"gate kiểm theo lịch tại {asof}" if asof else "bỏ qua: không có --asof (train trên bản cũ)"
                out.append({"name": check["name"], "severity": check["severity"], "passed": True, "detail": detail})
                continue
            p = check.get("params") or {}
            data = df.where(p["where"]) if check["type"] == "row_count" and p.get("where") else df
            r = run_check(data, check, reg.dataset(DATASET))
            out.append({"name": r.name, "severity": r.severity, "passed": r.passed, "failed": r.failed,
                        "total": r.total, "samples": [str(s) for s in r.samples[:3]]})  # fmt: skip
            if not r.passed and r.severity == "error" and rs.spec.get("on_failure", "block") == "block":
                blocking.append(out[-1])
    if blocking:
        raise QualityError(f"{DATASET} bị chặn ghi: {blocking}")
    return out


def build(cfg: MLConfig, settings: Mapping, asof: date | None) -> dict:
    from delta.tables import DeltaTable
    from pyspark.sql import functions as F  # noqa: N812

    from vnstock_batch.jobs.spark_io import conform
    from vnstock_common.contracts import load_registry
    from vnstock_ml.features.spark import spark_session

    t0 = time.time()
    checked = load_checked_bars(cfg, asof=asof)
    t_gate = time.time() - t0
    spark = spark_session(cfg.features.master, cfg.features.driver_memory)
    spark.sparkContext.setLogLevel("WARN")
    fsv, snap = feature_set_version(), checked.snapshot
    with tempfile.TemporaryDirectory(prefix="ml_features_") as tmp:
        rows = spark_rows(spark, checked, cfg, Path(tmp)).persist()
        del checked
        n = rows.count()
        t_spark = time.time() - t0 - t_gate
        rules = enforce(rows, asof)
        uri = spark_uri(cfg, settings)
        writer = conform(rows, load_registry().dataset(DATASET)).write.format("delta")
        writer = writer.partitionBy("feature_set_version").mode("overwrite")
        if DeltaTable.isDeltaTable(spark, uri):
            writer = writer.option("replaceWhere", f"feature_set_version = '{fsv}'")
        writer.save(uri)
        last = rows.agg(F.max("trade_date")).first()[0]
        universe_last = rows.where((F.col("trade_date") == F.lit(last)) & F.col("in_universe")).count()
        rows.unpersist()
    version = DeltaTable.forPath(spark, uri).history(1).select("version").first()[0]
    spark.stop()
    return {
        "table": f"delta:{DATASET}@v{version}",
        "uri": uri,
        "feature_set_version": fsv,
        "source_data_version": snap.data_version,
        "rows": n,
        "last_trade_date": str(last),
        "universe_at_last": universe_last,
        "rules_not_passed": [r for r in rules if not r["passed"]],
        "seconds": {"gate": round(t_gate, 1), "spark": round(t_spark, 1), "total": round(time.time() - t0, 1)},
        "driver_maxrss_mib": _rss_mib(),
    }


def verdict(res: dict[str, dict]) -> list[str]:
    """Cột trượt C11: NaN khác chỗ, cột chính xác có ô khác, hoặc lệch tuyệt đối > :data:`TOL`."""
    return sorted(
        k for k, v in res.items() if v["nan_mismatch"] or (k in EXACT and v["cells_different"]) or v["max_abs"] > TOL
    )


def parity(cfg: MLConfig, settings: Mapping) -> dict:
    """C11 trên dữ liệu thật: đọc bảng, tính lại bằng pandas từ cùng bản nến, so mọi ô (log T080 mục 1.9)."""
    ref = from_bars(load_checked_bars(cfg), cfg, extend=True)
    tab = read_table(cfg, settings)
    if ref.snapshot.data_version != tab.snapshot.data_version:
        raise AssertionError(f"bảng tính từ {tab.snapshot.data_version}, nến hiện tại là {ref.snapshot.data_version}")
    res = compare(ref.frame, tab.frame, COMPARED)
    bad = verdict(res)
    return {"rows": len(ref.frame), "symbols": int(ref.frame["symbol"].nunique()), "table": tab.table,
            "columns": res, "passed": not bad, "failed": bad}  # fmt: skip


# ── self-check: nến giả có đủ ca biên ────────────────────────────────
SESSIONS = pd.bdate_range("2015-10-01", periods=220)  # qua mốc 01/01/2016 đổi biên độ HOSE 7 %, HNX 10 %
SYNTH = {  # mã → (sàn, phiên bắt đầu, phiên kết thúc)
    "AAA": ("HOSE", 0, 220),  # chạm trần, chạm sàn
    "BBB": ("HOSE", 0, 220),  # một bước nhảy +40 % (gate gắn cờ, nhãn bỏ)
    "CCC": ("HNX", 10, 220),
    "DDD": ("UPCoM", 0, 220),  # hit để trống
    "EEE": ("HOSE", 0, 216),  # nghỉ 4 phiên cuối → dòng kéo sau nến cuối
    "FFF": ("HOSE", 0, 220),  # 30 phiên không khớp liền nhau → giá đứng yên, độ lệch chuẩn 0
}


def synthetic_raw(seed: int = 7) -> pd.DataFrame:
    rows = []
    for k, (sym, (ex, a, z)) in enumerate(SYNTH.items()):
        rng = np.random.default_rng([seed, k])
        p = 20_000.0
        for i in range(a, z):
            idle = (sym == "FFF" and 120 <= i < 150) or (sym == "CCC" and i % 13 == 4)
            vol = 0 if idle else int(rng.integers(60_000, 160_000))
            prev = round(p / 100) * 100
            if vol:
                move = float(np.clip(rng.normal(0, 0.015), -0.03, 0.03))
                if sym == "AAA" and i in (150, 151):
                    move = 0.0699 if i == 150 else -0.0699  # sát trần rồi sát sàn (biên độ HOSE 7 % sau 2016)
                if sym == "BBB" and i == 100:
                    move = 0.40
                p = p * float(np.exp(move))
            c = round(p / 100) * 100
            hi = max(prev, c) + 100 * int(rng.integers(0, 3)) if vol else c
            lo = min(prev, c) - 100 * int(rng.integers(0, 3)) if vol else c
            rows.append({"symbol": sym, "trade_date": SESSIONS[i], "exchange": ex, "open_vnd": prev if vol else c,
                         "high_vnd": hi, "low_vnd": lo, "close_vnd": c, "volume_shares": vol,
                         "bar_time": "09:00"})  # fmt: skip
    return pd.DataFrame(rows)


def synthetic_checked() -> CheckedBars:
    res = clean_bars(synthetic_raw(), price_tol=0.005, tick_vnd=100, min_coverage=0.5)
    if not res.report.passed:
        raise AssertionError(f"nến giả trượt DQ gate: {res.report.to_frame()}")
    b = res.bars
    snap = Snapshot.now("sha256:" + "5" * 64, "self-check", len(b), int(b["symbol"].nunique()),
                        f"{b['trade_date'].min():%Y-%m-%d}", f"{b['trade_date'].max():%Y-%m-%d}")  # fmt: skip
    return CheckedBars(b, res.calendar, res.report, snap)


def self_check(cfg: MLConfig) -> dict:
    """Spark và pandas trên nến giả; lỗi thì ``AssertionError``. Kiểm luôn rằng dữ liệu giả có đủ các ca biên."""
    from vnstock_ml.features.spark import spark_session

    t0 = time.time()
    cfg = replace(cfg, universe=UniverseConfig(min_value_vnd=1e9, min_traded_ratio=0.9, min_history=60))
    checked = synthetic_checked()
    ref = from_bars(checked, cfg, extend=True).frame
    spark = spark_session("local[2]", "1g")
    spark.sparkContext.setLogLevel("WARN")
    with tempfile.TemporaryDirectory(prefix="ml_features_check_") as tmp:
        sdf = spark_rows(spark, checked, cfg, Path(tmp)).persist()
        rules = enforce(sdf, None)
        rows = sdf.toPandas()
        sdf.unpersist()
    spark.stop()
    got, _ = frame_from_table(rows, cfg, training=False)
    res = compare(ref, got, COMPARED)
    bad = verdict(res)
    f = got.set_index("symbol")
    cases = {
        "hit_up": int((got["hit_up"] == 1).sum()),
        "hit_dn": int((got["hit_dn"] == 1).sum()),
        "ex_codes": sorted(int(x) for x in got["ex_code"].dropna().unique()),
        "upcom_hit_null": bool(f.loc["DDD", "hit_up"].isna().all()),
        "after_last_bar": int(got["after_last_bar"].sum()),
        "sd0_abs_pctb_null": int(f.loc["FFF", "abs_pctb"].isna().sum()),
        "label_excluded": int(rows["label_excluded"].sum()),
        "in_universe": int(got["in_universe"].sum()),
        "ret_exact_zero": int((got["ret5"] == 0).sum()),
    }
    need = {
        "hit_up": cases["hit_up"] >= 1,
        "hit_dn": cases["hit_dn"] >= 1,
        "ex_codes": cases["ex_codes"] == [0, 1, 2],
        "upcom_hit_null": cases["upcom_hit_null"],
        "after_last_bar": cases["after_last_bar"] == 4,
        "sd0_abs_pctb_null": cases["sd0_abs_pctb_null"] >= 10,
        "label_excluded": cases["label_excluded"] >= 1,
        "in_universe": cases["in_universe"] > 0,
    }
    missing = [k for k, ok in need.items() if not ok]
    failed_rules = [r for r in rules if not r["passed"] and r["severity"] == "error"]
    out = {"rows": len(got), "columns": res, "cases": cases, "rules_failed": failed_rules,
           "seconds": round(time.time() - t0, 1)}  # fmt: skip
    if bad or missing or failed_rules:
        raise AssertionError(json.dumps({"failed": bad, "missing_cases": missing, **out}, default=str))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vnstock_ml.features.job", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="DQ gate → Spark → ghi gold.ml_features")
    b.add_argument("--asof", type=date.fromisoformat, help="ngày của lịch để gate kiểm độ tươi (DAG truyền vào)")
    sub.add_parser("self-check", help="Spark và pandas trên nến giả có đủ ca biên (không ghi gì)")
    sub.add_parser("parity", help="C11: so bảng với bản pandas trên cùng bản nến")
    a = ap.parse_args(argv)
    from vnstock_common.settings import load_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg, settings = load_config(), load_settings()
    try:
        if a.cmd == "build":
            out = build(cfg, settings, a.asof)
        elif a.cmd == "self-check":
            out = self_check(cfg)
        else:
            out = parity(cfg, settings)
    except DQGateError as e:
        log.error("DQ gate của nến fail, không ghi %s: %s", DATASET, e)
        return 1
    print(json.dumps(out, ensure_ascii=False, default=str))
    return 0 if out.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
