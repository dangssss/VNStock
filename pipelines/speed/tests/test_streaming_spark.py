"""Speed layer micro-batch logic on local Spark (skipped without pyspark / Java)."""

from __future__ import annotations

import shutil
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

pytest.importorskip("pyspark")
pytest.importorskip("delta")
if not shutil.which("java"):
    pytest.skip("no Java runtime", allow_module_level=True)

from pyspark.sql.types import StringType  # noqa: E402

from vnstock_batch.jobs.spark_io import Lake, spark_session  # noqa: E402
from vnstock_common.contracts import load_registry  # noqa: E402
from vnstock_speed.streaming.job import Context, contract_schema, process_ticks  # noqa: E402
from vnstock_speed.streaming.transform import to_silver_tick  # noqa: E402

REG = load_registry()


@pytest.fixture(scope="module")
def spark():
    s = spark_session("tests-speed", local=True)
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


def tick(eid: str, sym: str, price: float, ref: float | None = 46.85, market: str | None = "STO", sec: int = 0) -> dict:
    t = datetime(2026, 11, 30, 3, 5, sec, tzinfo=UTC)
    return {
        "event_id": eid, "msg_type": "t", "symbol": sym, "matchPrice": price, "matchQtty": 120,
        "totalVolumeTraded": 25_431, "grossTradeAmount": 1.2345, "side": "B", "time": t, "multicastReceiveTime": None,
        "ref_price": ref, "ceiling_price": None if ref is None else round(ref * 1.07, 2),
        "floor_price": None if ref is None else round(ref * 0.93, 2), "ingest_time": t,
        "trade_date": date(2026, 11, 30),
        "marketId": market,
    }  # fmt: skip


def frame(spark, rows):
    schema = contract_schema(REG.dataset("bronze.dnse_tick"), {"marketId": StringType()})
    return spark.createDataFrame(rows, schema)


def test_units_reference_and_exchange(spark):
    sectors = spark.createDataFrame([("FPT", "HOSE", "Phần mềm")], "symbol string, exchange string, sector string")
    df = frame(spark, [tick("a", "FPT", 46.9), tick("b", "SHS", 12.3, market="STX")])
    rows = {r.symbol: r for r in to_silver_tick(df, sectors).collect()}
    f = rows["FPT"]
    assert f.match_price_vnd == 46_900 and f.match_volume_shares == 1_200 and f.total_volume_shares == 254_310
    assert f.total_value_vnd == 1_234_500_000 and f.ref_price_vnd == 46_850 and f.pct_change == 0.11
    assert f.sector == "Phần mềm" and f.exchange == "HOSE"
    assert rows["SHS"].exchange == "HNX" and rows["SHS"].sector is None  # not in the sector map: exchange from marketId


class Producer:
    def __init__(self) -> None:
        self.sent = []

    def send(self, topic, key=None, value=None) -> None:
        self.sent.append((topic, key, value))

    def flush(self) -> None:
        pass


def test_batch_quarantines_bad_rows_and_merges(spark, tmp_path: Path):
    lake = Lake(spark, {"lake": {"uri": f"file://{tmp_path}"}, "serving": {"mongo": {"uri_env": "NONE"}}}, REG)
    dlq = Producer()
    ctx = Context(lake, None, dlq)
    rows = [
        tick("a", "FPT", 46.9),
        tick("a", "FPT", 46.9),  # redelivered in the same batch
        tick("b", "FPT", 60.0),  # above the ceiling (50.13) → quarantined
        tick("c", "HPG", 20.0, ref=None, market="NYSE"),  # no band to check; unknown exchange is only a warning
    ]
    res = process_ticks(frame(spark, rows), 0, ctx)
    assert res == {"batch": 0, "ticks": 2, "quarantined": 1}
    assert dlq.sent[0][0] == "ops.deadletter.v1" and dlq.sent[0][2]["payload"]["event_id"] == "b"
    process_ticks(frame(spark, [tick("a", "FPT", 46.9), tick("d", "FPT", 47.0, sec=5)]), 1, ctx)  # replayed batch
    out = sorted((r.event_id, r.match_price_vnd) for r in lake.read("silver.tick").collect())
    assert out == [("a", 46_900), ("c", 20_000), ("d", 47_000)]
