"""Chạy cả bản Spark và bản pandas trên nến giả có đủ ca biên rồi so như C11. Lệnh ``features.job self-check``.

Máy DS và CI không có Java 17 nên pytest không chạy được phần Spark (như ``spark_gbt --self-check`` của T068); lệnh này
chạy trong image ``vnstock/spark``, không ghi gì.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from vnstock_ml.config import MLConfig, UniverseConfig
from vnstock_ml.data import CheckedBars
from vnstock_ml.data.quality import clean_bars
from vnstock_ml.features.build import enforce, spark_rows
from vnstock_ml.features.parity import COMPARED, compare, verdict
from vnstock_ml.features.store import frame_from_table, from_bars

SESSIONS = pd.bdate_range("2015-10-01", periods=220)  # qua mốc 01/01/2016 đổi biên độ HOSE 7 %, HNX 10 %
SYNTH = {  # mã → (sàn, phiên bắt đầu, phiên kết thúc)
    "AAA": ("HOSE", 0, 220),  # chạm trần, chạm sàn
    "BBB": ("HOSE", 0, 220),  # một bước nhảy +40 % (gate gắn cờ, nhãn bỏ)
    "CCC": ("HNX", 10, 220),
    "DDD": ("UPCoM", 0, 220),  # hit để trống
    "EEE": ("HOSE", 0, 216),  # nghỉ 4 phiên cuối → dòng kéo sau nến cuối
    "FFF": ("HOSE", 0, 220),  # 30 phiên không khớp liền nhau → giá đứng yên, độ lệch chuẩn 0
}


def _move(symbol: str, i: int, rng: np.random.Generator) -> float:
    """Log-lợi suất của phiên ``i``: ngẫu nhiên nhỏ, trừ các ca biên đặt sẵn."""
    move = float(np.clip(rng.normal(0, 0.015), -0.03, 0.03))
    if symbol == "AAA" and i in (150, 151):
        return 0.0699 if i == 150 else -0.0699  # sát trần rồi sát sàn (biên độ HOSE 7 % sau 2016)
    return 0.40 if symbol == "BBB" and i == 100 else move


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
                p = p * float(np.exp(_move(sym, i, rng)))
            c = round(p / 100) * 100
            hi = max(prev, c) + 100 * int(rng.integers(0, 3)) if vol else c
            lo = min(prev, c) - 100 * int(rng.integers(0, 3)) if vol else c
            rows.append({"symbol": sym, "trade_date": SESSIONS[i], "exchange": ex, "open_vnd": prev if vol else c,
                         "high_vnd": hi, "low_vnd": lo, "close_vnd": c, "volume_shares": vol,
                         "bar_time": "09:00"})  # fmt: skip
    return pd.DataFrame(rows)


def synthetic_checked() -> CheckedBars:
    res = clean_bars(synthetic_raw(), price_tol=0.005, tick_vnd=100, min_coverage=0.5)
    return CheckedBars.of(res, "sha256:" + "5" * 64, "self-check")


def _cases(got: pd.DataFrame, rows: pd.DataFrame) -> tuple[dict, list[str]]:
    """(Số đếm của từng ca biên trong bản Spark, tên các ca biên bị thiếu)."""
    s = got.set_index("symbol")
    cases = {
        "hit_up": int((got["hit_up"] == 1).sum()),
        "hit_dn": int((got["hit_dn"] == 1).sum()),
        "ex_codes": sorted(int(x) for x in got["ex_code"].dropna().unique()),
        "upcom_hit_null": bool(s.loc["DDD", "hit_up"].isna().all()),
        "after_last_bar": int(got["after_last_bar"].sum()),
        "sd0_abs_pctb_null": int(s.loc["FFF", "abs_pctb"].isna().sum()),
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
    return cases, [k for k, ok in need.items() if not ok]


def self_check(cfg: MLConfig) -> dict:
    """Hai bản lệch nhau, thiếu ca biên hay trượt luật mức ``error`` thì ``AssertionError``."""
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
    cases, missing = _cases(got, rows)
    failed_rules = [r for r in rules if not r["passed"] and r["severity"] == "error"]
    seconds = round(time.time() - t0, 1)
    out = {"rows": len(got), "columns": res, "cases": cases, "rules_failed": failed_rules, "seconds": seconds}
    if bad or missing or failed_rules:
        raise AssertionError(json.dumps({"failed": bad, "missing_cases": missing, **out}, default=str))
    return out
