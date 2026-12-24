"""Batch views on a local Spark + Delta (skipped where pyspark / Java are not installed, e.g. CI's lint job).

Run locally: ``uv sync --all-packages --extra spark && uv run pytest pipelines/batch/tests/test_jobs_spark.py``.
"""

from __future__ import annotations

import math
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("delta")
if not shutil.which("java"):
    pytest.skip("no Java runtime", allow_module_level=True)

from pyspark.sql import functions as F  # noqa: E402, N812

from vnstock_batch.jobs import views  # noqa: E402
from vnstock_batch.jobs.spark_io import Lake, conform, spark_session  # noqa: E402
from vnstock_common.contracts import load_registry  # noqa: E402

REG = load_registry()
VN = ZoneInfo("Asia/Ho_Chi_Minh")
UTC = ZoneInfo("UTC")


@pytest.fixture(scope="module")
def spark():
    s = spark_session("tests", local=True)
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


@pytest.fixture()
def lake(spark, tmp_path: Path) -> Lake:
    settings = {"lake": {"uri": f"file://{tmp_path}"}, "serving": {"mongo": {"uri_env": "NO_MONGO_FOR_TESTS"}}}
    return Lake(spark, settings, REG)


def ts(d: date, hh: int = 0) -> datetime:
    return datetime(d.year, d.month, d.day, hh, tzinfo=UTC)


def bronze_bars(spark, rows):
    cols = "symbol string, resolution string, kind string, bar_time timestamp, open double, high double, low double, "
    cols += "close double, volume long, asset_type string, run_id string, ingest_time timestamp, trade_date date"
    return spark.createDataFrame(rows, cols)


def days(n: int, start: date = date(2026, 10, 1)) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def bar(sym, d, close, volume=1000, ingest_h=10, kind="history", asset="STOCK"):
    return (sym, "1D", kind, ts(d), close, close * 1.01, close * 0.99, close, volume, asset, "r", ts(d, ingest_h), d)


def test_session_fraction():
    d = date(2026, 11, 30)
    assert views.session_fraction(d, datetime(2026, 11, 30, 8, 0, tzinfo=VN)) == views.MIN_SESSION_FRACTION
    assert views.session_fraction(d, datetime(2026, 11, 30, 11, 30, tzinfo=VN)) == pytest.approx(150 / 255)
    assert views.session_fraction(d, datetime(2026, 11, 30, 12, 15, tzinfo=VN)) == pytest.approx(150 / 255)
    assert views.session_fraction(d, datetime(2026, 11, 30, 15, 0, tzinfo=VN)) == 1.0
    assert views.session_fraction(d, datetime(2026, 12, 1, 10, 0, tzinfo=VN)) == 1.0


def test_sector_map_uses_latest_snapshots(spark):
    sectors = spark.createDataFrame(
        [
            ("FPT", "1", "cong-nghe", "Công nghệ", 10, date(2026, 11, 22), "r1", ts(date(2026, 11, 22))),
            ("FPT", "2", "old", "Cũ", 10, date(2026, 11, 15), "r0", ts(date(2026, 11, 15))),
            ("HPG", "3", "thep", "Thép", 5, date(2026, 11, 22), "r1", ts(date(2026, 11, 22))),
            ("XYZ", "3", "thep", "Thép", 5, date(2026, 11, 22), "r1", ts(date(2026, 11, 22))),
        ],
        "symbol string, sector_id string, sector_slug string, sector_name string, sector_size int, "
        "snapshot_date date, run_id string, ingest_time timestamp",
    )
    instruments = spark.createDataFrame(
        [
            ("FPT", "STO", "ST", date(2026, 11, 30)),
            ("HPG", "STX", "ST", date(2026, 11, 30)),
            ("XYZ", "DVX", "FU", date(2026, 11, 30)),
        ],
        "symbol string, marketId string, securityGroupId string, snapshot_date date",
    ).withColumn("ingest_time", F.current_timestamp())
    rows = {r.symbol: r for r in views.sector_map(sectors, instruments).collect()}
    assert sorted(rows) == ["FPT", "HPG"]
    assert rows["FPT"].sector == "Công nghệ" and rows["FPT"].exchange == "HOSE" and rows["HPG"].exchange == "HNX"
    assert rows["FPT"].name is None  # the test instruments carry no shortName


def test_bars_1d_latest_ingest_wins_and_converts_units(spark):
    d1, d2 = days(2)
    raw = bronze_bars(
        spark,
        [
            bar("FPT", d1, 100.0),
            bar("FPT", d2, 110.0, ingest_h=9, kind="snapshot"),
            bar("FPT", d2, 105.5, ingest_h=12),  # later ingest (history, adjusted) wins
            bar("VNINDEX", d2, 1687.0, asset="INDEX"),
            ("FPT", "1m", "snapshot", ts(d2), 1.0, 1.0, 1.0, 1.0, 1, "STOCK", "r", ts(d2), d2),
        ],
    )
    sectors = spark.createDataFrame([("FPT", "HOSE", "Công nghệ")], "symbol string, exchange string, sector string")
    rows = {r.trade_date: r for r in views.bars_1d(raw, sectors).collect()}
    assert sorted(rows) == [d1, d2]
    r = rows[d2]
    assert r.close_vnd == 105_500 and r.volume_shares == 1000 and r.value_vnd == 105_500_000
    assert r.pct_change == 5.5 and r.sector == "Công nghệ" and r.year == d2.year
    assert [x.trade_date for x in views.bars_1d(raw, sectors, since=d2).collect()] == [d2]


def test_bars_1d_two_bars_on_one_day_keep_the_larger_volume(spark):
    """27/12/2022, 07/04 and 10/04/2023: DNSE answers with a 07:00 and a 09:00 bar, both ingested at the same time."""
    d = days(3)

    def stamped(day, hh, close, volume):
        return (
            "FPT",
            "1D",
            "history",
            ts(day, hh),
            close,
            close,
            close,
            close,
            volume,
            "STOCK",
            "r",
            ts(d[2], 10),
            day,
        )

    raw = [
        *(stamped(d[0], 0, 90.0, 900), stamped(d[0], 2, 91.0, 40)),  # the early stamp has the full session
        *(stamped(d[1], 0, 92.0, 30), stamped(d[1], 2, 93.0, 800)),
        *(stamped(d[2], 0, 94.0, 500), stamped(d[2], 2, 95.0, 500)),  # tie: 09:00 Vietnam time (02:00 UTC)
    ]
    sectors = spark.createDataFrame([("FPT", "HOSE", "Công nghệ")], "symbol string, exchange string, sector string")
    for rows in (raw, raw[::-1]):  # whatever order the files are read in
        got = views.bars_1d(bronze_bars(spark, rows), sectors).orderBy("trade_date").collect()
        assert [(r.close_vnd, r.volume_shares) for r in got] == [(90_000, 900), (93_000, 800), (95_000, 500)]


def test_job_bars_sends_a_rescaled_history_to_mongo_again(lake, spark, monkeypatch):
    """Ex-date: rest_ingest pulled FPT again at half the price. Mongo needs all its days, HPG only the recent ones."""
    recent = views.default_since(2)
    d = [*days(3), recent]
    sent: list[set] = []
    monkeypatch.setattr(
        lake,
        "to_mongo",
        lambda df, *_: sent.append({(r.symbol, r.trade_date) for r in df.collect()}) or len(sent[-1]),
    )
    first = [bar(s, x, c) for s, c in (("FPT", 100.0), ("HPG", 25.0)) for x in d]
    lake.write(bronze_bars(spark, first), "bronze.dnse_bars")
    assert views.job_bars(lake)["rewritten"] == 2  # nothing in gold yet: the first run fills Mongo
    assert sent[-1] == {(s, x) for s in ("FPT", "HPG") for x in d}
    assert views.job_bars(lake)["rewritten"] == 0
    assert sent[-1] == {("FPT", recent), ("HPG", recent)}

    again = [bar("FPT", x, 50.0)[:11] + (ts(recent, 23), x) for x in d]
    lake.write(bronze_bars(spark, again), "bronze.dnse_bars")
    assert views.job_bars(lake)["rewritten"] == 1
    assert sent[-1] == {("FPT", x) for x in d} | {("HPG", recent)}
    gold = {(r.symbol, r.trade_date): r.close_vnd for r in lake.read("gold.bars_1d").collect()}
    assert {gold[("FPT", x)] for x in d} == {50_000} and {gold[("HPG", x)] for x in d} == {25_000}
    assert views.job_bars(lake, since=recent)["rewritten"] == 0  # intraday run: only the days it was asked for
    assert sent[-1] == {("FPT", recent), ("HPG", recent)}


def test_zero_prices_in_history_give_null_changes_not_a_failed_job(spark):
    d = days(3)
    raw = bronze_bars(spark, [bar("OLD", d[0], 0.0), bar("OLD", d[1], 12.0), bar("OLD", d[2], 13.0)])
    sectors = spark.createDataFrame([("OLD", "HOSE", "Thép")], "symbol string, exchange string, sector string")
    rows = {r.trade_date: r.pct_change for r in views.bars_1d(raw, sectors).collect()}  # ANSI: x / 0 raises
    assert rows[d[1]] is None and rows[d[2]] == 8.33


def gold_bars(spark, closes: dict[str, list[float]], volumes=None, sector="Thép"):
    rows = []
    for sym, cs in closes.items():
        for i, (d, c) in enumerate(zip(days(len(cs)), cs, strict=True)):
            v = (volumes or {}).get(sym, [1000] * len(cs))[i]
            rows.append((sym, d, d.year, "HOSE", sector, int(c), int(c), int(c), int(c), v, int(c) * v, None))
    return spark.createDataFrame(
        rows,
        "symbol string, trade_date date, year int, exchange string, sector string, open_vnd long, high_vnd long, "
        "low_vnd long, close_vnd long, volume_shares long, value_vnd long, pct_change double",
    )


def test_market_snapshot(spark):
    closes = [10_000 + 100 * i for i in range(25)]
    closes[-1] = 9_000  # last day: drops, not ATH
    vols = [1000] * 24 + [3000]
    bars = gold_bars(spark, {"HPG": closes, "NEW": [5_000] * 25}, {"HPG": vols})
    day = days(25)[-1]
    refs = spark.createDataFrame(
        [("HPG", 12.4, day, ts(day, 1)), ("HPG", 99.0, day - timedelta(days=1), ts(day, 1))],
        "symbol string, basicPrice double, trade_date date, ingest_time timestamp",
    )
    rows = {r.symbol: r for r in views.market_snapshot(bars, refs, day, fraction=0.5).collect()}
    h = rows["HPG"]
    assert h.trade_date == day and h.close_vnd == 9_000
    assert h.pct_change == round((9_000 / 12_400 - 1) * 100, 2)  # vs official reference, not previous close
    assert h.pct_change_7d == round((9_000 / closes[-8] - 1) * 100, 2)
    assert h.avg_volume_20d == 1000 and h.volume_ratio == 6.0  # 3000 shares at half session ⇒ 6× pace
    assert h.is_ath is False and rows["NEW"].is_ath is True
    assert h.ath_vnd == closes[-2] and h.ath_date == days(25)[-2]  # highest high so far: the day before the drop
    assert rows["NEW"].ath_date == days(25)[0]  # flat series: the earliest day of the top
    assert rows["NEW"].pct_change == 0.0  # no reference that day → previous close


def test_sector_volatility(spark):
    up = [10_000 * (1.01**i) for i in range(30)]  # constant log-return ⇒ stdev 0
    zigzag = [10_000 * (1.02 if i % 2 else 0.98) for i in range(30)]
    bars = gold_bars(spark, {"A": up, "B": zigzag})
    rows = sorted(views.sector_volatility(bars).collect(), key=lambda r: r.trade_date)
    assert len(rows) == 30 - 20  # first value needs 20 returns = 21 closes
    last = rows[-1]
    assert last.n_symbols == 2 and last.sector == "Thép"
    lr = [math.log(int(zigzag[i]) / int(zigzag[i - 1])) for i in range(10, 30)]
    mean = sum(lr) / 20
    vol_b = math.sqrt(sum((x - mean) ** 2 for x in lr) / 19) * math.sqrt(252) * 100
    assert last.volatility_20d == pytest.approx(vol_b / 2, abs=0.05)  # A contributes ~0
    assert last.return_20d == pytest.approx(
        ((int(up[29]) / int(up[9]) - 1) * 100 + (int(zigzag[29]) / int(zigzag[9]) - 1) * 100) / 2, abs=1e-3
    )


def test_lake_write_modes(lake, spark):
    bars = gold_bars(spark, {"HPG": [10_000, 10_100]})
    lake.write(bars, "gold.bars_1d")  # merge, first run creates
    bumped = bars.withColumn("close_vnd", bars.close_vnd + 1).withColumn("high_vnd", bars.high_vnd + 1)
    lake.write(bumped, "gold.bars_1d")  # same keys → updated, not added (high bumped too: DQ blocks close > high)
    out = lake.read("gold.bars_1d").orderBy("trade_date").collect()
    assert [r.close_vnd for r in out] == [10_001, 10_101]
    assert lake.read("gold.bars_1d").columns == [f["name"] for f in REG.dataset("gold.bars_1d").spec["schema"]]

    d1, d2 = days(2)
    snap = conform(views.market_snapshot(bars, lake.empty("bronze.dnse_refs"), d1), REG.dataset("gold.market_snapshot"))
    lake.write(snap, "gold.market_snapshot", replace_where=f"trade_date = '{d1}'")
    lake.write(
        views.market_snapshot(bars, lake.empty("bronze.dnse_refs"), d2),
        "gold.market_snapshot",
        replace_where=f"trade_date = '{d2}'",
    )
    lake.write(
        views.market_snapshot(bars, lake.empty("bronze.dnse_refs"), d2),
        "gold.market_snapshot",
        replace_where=f"trade_date = '{d2}'",
    )
    assert sorted(r.trade_date for r in lake.read("gold.market_snapshot").collect()) == [d1, d2]

    assert lake.export_parquet("gold.bars_1d")[0].endswith("/lake/exports/gold/bars_1d")
    assert spark.read.parquet(lake.root + "/lake/exports/gold/bars_1d").count() == 2
    assert lake.to_mongo(bars, "gold.market_snapshot") == 0  # no MONGO_URI → skipped
    assert lake.read("gold.sector_volatility").count() == 0  # missing table → empty frame with contract schema


def test_to_mongo_indexes_what_the_api_filters_on(lake, monkeypatch):
    """3.5 M bars without an index: the price chart of one symbol takes over a second."""
    made: list = []

    class Fake:
        def __init__(self, *path: str) -> None:
            self.path = path

        def __getitem__(self, name: str) -> Fake:
            return Fake(*self.path, name)

        def create_index(self, cols: list) -> None:
            made.append((".".join(self.path), cols))

    monkeypatch.setenv(lake.settings["serving"]["mongo"]["uri_env"], "mongodb://none")
    monkeypatch.setattr("pymongo.MongoClient", lambda uri, **_: Fake())
    monkeypatch.setattr("vnstock_batch.jobs.spark_io._upsert_partitions", lambda *_: 7)
    empty = lake.read("gold.bars_1d")
    assert lake.to_mongo(empty, "gold.bars_1d") == 7 and made == []
    assert lake.to_mongo(empty, "gold.bars_1d", views.MONGO_BARS_INDEXES) == 7
    target = "serving_batch.bars_1d"
    assert made == [(target, [("symbol", 1), ("trade_date", 1)]), (target, [("trade_date", 1)])]


def test_jobs_end_to_end_and_compact(lake, spark):
    d = days(30)
    raw = bronze_bars(
        spark,
        [
            bar(s, x, 10.0 + i * (0.1 if s == "FPT" else -0.05), 1000 + i)
            for s in ("FPT", "HPG")
            for i, x in enumerate(d)
        ],
    )
    raw.write.format("delta").partitionBy("resolution").save(lake.uri("bronze.dnse_bars"))
    for x in d[:3]:  # several small appends, like the sink
        ref = spark.createDataFrame(
            [("FPT", 10.0, x, ts(x, 1))], "symbol string, basicPrice double, trade_date date, ingest_time timestamp"
        )
        ref.write.mode("append").format("delta").save(lake.uri("bronze.dnse_refs"))
    assert views.job_sectors(lake)["symbols"] == 0  # no sector snapshots yet → empty map, jobs still run
    assert views.job_bars(lake)["rows"] == 60
    res = views.job_market(lake)
    assert res["trade_date"] == d[-1].isoformat() and res["rows"] == 2
    assert views.job_volatility(lake)["rows"] == 0  # sectors unknown → no sector rows
    compact = views.job_compact(lake, retain_hours=168)
    assert compact["bronze.dnse_refs"]["removed"] == 3 and compact["bronze.dnse_refs"]["added"] == 1
    assert set(compact) >= {"bronze.dnse_bars", "gold.bars_1d", "gold.market_snapshot", "silver.sector_map"}


def test_market_snapshot_uses_ex_date_reference(spark):
    bars = gold_bars(spark, {"FPT": [46_050, 45_050], "HPG": [20_000, 20_500], "VNM": [60_000, 58_000]})
    day = days(2)[-1]
    no_refs = spark.createDataFrame([], "symbol string, basicPrice double, trade_date date, ingest_time timestamp")
    events = spark.createDataFrame([("FPT", 45_050), ("VNM", None)], "symbol string, event_ref_vnd long")
    rows = {r.symbol: r for r in views.market_snapshot(bars, no_refs, day, event_refs=events).collect()}
    assert rows["FPT"].pct_change == 0.0  # 1,000 VND dividend: flat, not −2.17%
    assert rows["VNM"].pct_change is None  # ex-date with unknown terms: no guess
    assert rows["HPG"].pct_change == 2.5  # no event: previous close


def test_speed_vs_batch_reconcile(spark):
    d = date(2026, 12, 7)
    t = datetime(2026, 12, 7, 7, 0, tzinfo=UTC)
    ticks = spark.createDataFrame(
        [
            ("FPT", t, t, d, 100_000, 1_000),
            ("FPT", t + timedelta(minutes=1), t, d, 101_000, 2_000),  # last tick wins
            ("VNM", t, t, d, 60_000, 500),
            ("HPG", t, t, d, 30_000, 10),  # no batch bar → not compared
        ],
        "symbol string, ts timestamp, ingest_time timestamp, trade_date date, match_price_vnd long, "
        "total_volume_shares long",
    )
    bars = spark.createDataFrame(
        [("FPT", d, 101_000, 2_000), ("VNM", d, 66_000, 500), ("FPT", date(2026, 12, 4), 1, 1)],
        "symbol string, trade_date date, close_vnd long, volume_shares long",
    )
    rows = {r.symbol: r for r in views.speed_vs_batch(ticks, bars, d, 0.5, 5.0).collect()}
    assert set(rows) == {"FPT", "VNM"}
    assert rows["FPT"].rt_close_vnd == 101_000 and not rows["FPT"].mismatch
    assert rows["VNM"].mismatch and round(rows["VNM"].close_diff_pct, 2) == 9.09
