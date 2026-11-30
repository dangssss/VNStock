"""Data quality runner on local Spark (skipped without pyspark / Java, like test_jobs_spark)."""

from __future__ import annotations

import shutil
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("delta")
if not shutil.which("java"):
    pytest.skip("no Java runtime", allow_module_level=True)

from vnstock_batch.jobs.spark_io import Lake, spark_session  # noqa: E402
from vnstock_batch.quality.runner import (  # noqa: E402
    QualityError,
    in_window,
    parse_duration,
    rulesets_for,
    run_check,
    run_checks,
)
from vnstock_common.contracts import load_registry  # noqa: E402

REG = load_registry()
VN = ZoneInfo("Asia/Ho_Chi_Minh")


@pytest.fixture(scope="module")
def spark():
    s = spark_session("tests-dq", local=True)
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


def bars(spark, rows):
    return spark.createDataFrame(
        [(s, d, d.year, "HOSE", "Thép", o, h, lo, c, v, c * v, None) for s, d, o, h, lo, c, v in rows],
        "symbol string, trade_date date, year int, exchange string, sector string, open_vnd long, high_vnd long, "
        "low_vnd long, close_vnd long, volume_shares long, value_vnd long, pct_change double",
    )


D1, D2 = date(2026, 11, 27), date(2026, 11, 30)
GOOD = [("FPT", D1, 100, 110, 90, 105, 10), ("HPG", D1, 20, 21, 19, 20, 5), ("FPT", D2, 105, 107, 100, 106, 9)]


def test_window_and_duration():
    assert parse_duration("PT60S") == timedelta(seconds=60) and parse_duration("P1DT2H") == timedelta(days=1, hours=2)
    spec = "09:00-11:30,13:00-14:45 Mon-Fri"
    assert in_window(spec, datetime(2026, 11, 30, 10, 0, tzinfo=VN))  # Monday
    assert not in_window(spec, datetime(2026, 11, 30, 12, 0, tzinfo=VN))  # lunch
    assert not in_window(spec, datetime(2026, 11, 29, 10, 0, tzinfo=VN))  # Sunday
    assert in_window(None, datetime(2026, 11, 29, 3, 0, tzinfo=VN))


def test_gold_bars_rules(spark):
    (rs,) = rulesets_for(REG, "gold.bars_1d", "write")
    (src,) = rulesets_for(REG, "gold.bars_1d", "schedule")  # OHLC consistency: source data → alert only
    assert rs.spec["on_failure"] == "block" and src.spec["on_failure"] == "alert"
    ds = REG.dataset("gold.bars_1d")
    ok = {r.name: r for r in run_checks(bars(spark, GOOD), rs, ds) + run_checks(bars(spark, GOOD), src, ds)}
    assert all(ok[n].passed for n in ("pk_unique", "ohlc_present", "ohlc_consistent"))
    assert not ok["enough_symbols"].passed and ok["enough_symbols"].severity == "warn"  # 2 symbols < 1,500
    bad = bars(spark, [*GOOD, ("FPT", D2, 105, 104, 100, 106, 9), ("VNM", D2, None, 1, 1, 1, 1)])
    res = {r.name: r for r in run_checks(bad, rs, ds) + run_checks(bad, src, ds)}
    assert res["pk_unique"].failed == 1 and res["pk_unique"].samples == [["FPT", D2]]
    assert res["ohlc_consistent"].failed == 1  # high < close (Spark least/greatest skip nulls: not_null catches it)
    assert res["ohlc_present"].failed == 1


def test_lake_write_is_blocked_by_error_checks(spark, tmp_path: Path):
    lake = Lake(spark, {"lake": {"uri": f"file://{tmp_path}"}, "serving": {"mongo": {"uri_env": "NONE"}}}, REG)
    lake.write(bars(spark, GOOD), "gold.bars_1d")
    with pytest.raises(QualityError, match="ohlc_present"):
        lake.write(bars(spark, [("VNM", D2, None, 1, 1, 1, 1)]), "gold.bars_1d")
    assert sorted(r.high_vnd for r in lake.read("gold.bars_1d").collect()) == [21, 107, 110]  # old data kept
    lake.write(bars(spark, [("FPT", D2, 105, 104, 100, 106, 9)]), "gold.bars_1d")  # inconsistent OHLC: not blocked
    assert {r.name for r in lake.quality["gold.bars_1d"]} >= {"pk_unique", "enough_symbols"}


def test_news_rules_with_daily_scope(spark):
    (rs,) = rulesets_for(REG, "silver.news_tagged")
    df = spark.createDataFrame(
        [
            ("1", "https://x/1", "a", ["FPT"], D1),
            ("2", "https://x/2", "b", [], D1),
            ("3", "ftp://x/3", "c", ["HPG"], D2),
        ],
        "article_id string, url string, title string, symbols array<string>, crawl_date date",
    )
    res = {r.name: r for r in run_checks(df, rs, REG.dataset("silver.news_tagged"))}
    assert res["url_format"].failed == 1 and res["keys_present"].passed
    assert res["tagged_ratio"].failed == 1 and res["tagged_ratio"].samples == [str(D1)]  # 50% < 60% on D1


def test_tick_rules_and_freshness(spark):
    (rs,) = rulesets_for(REG, "silver.tick", "schedule")
    now = datetime(2026, 11, 30, 10, 0, tzinfo=VN)
    df = spark.createDataFrame(
        [
            ("e1", "FPT", now - timedelta(seconds=30), 106_000, 100_000, 112_000, 100, "HOSE"),
            ("e2", "HPG", now - timedelta(seconds=90), 30_000, 18_000, 22_000, 0, "NYSE"),
        ],
        "event_id string, symbol string, ts timestamp, match_price_vnd long, floor_price_vnd long, "
        "ceiling_price_vnd long, match_volume_shares long, exchange string",
    )
    res = {r.name: r for r in run_checks(df, rs, REG.dataset("silver.tick"), now=now)}
    assert res["price_within_band"].failed == 1 and res["volume_positive"].failed == 1
    assert res["exchange_known"].failed == 1 and res["fresh_in_session"].passed
    stale = run_check(df.where("event_id = 'e2'"), rs.spec["checks"][-1], now=now)
    assert not stale.passed
    lunch = run_check(df.where("event_id = 'e2'"), rs.spec["checks"][-1], now=now.replace(hour=12))
    assert lunch.passed and lunch.detail == "outside only_during window"
