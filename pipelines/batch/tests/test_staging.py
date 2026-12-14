"""Demo/staging: snapshot ↔ restore trên lake file://, replay dời thời gian + giữ nhịp, chặn ngoài project demo."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from deltalake import DeltaTable, write_deltalake

from vnstock_batch import staging as demo
from vnstock_common.contracts import load_registry

REG = load_registry()
T0 = datetime(2026, 11, 26, 2, 15, tzinfo=UTC)  # 09:15 giờ VN


def settings_for(root: Path) -> dict:
    return {"lake": {"uri": f"file://{root}"}}


def seed_lake(root: Path) -> None:
    s = settings_for(root)
    d = date(2026, 11, 26)
    tables = {
        "gold.bars_1d": (
            {
                "symbol": ["FPT", "FPT"],
                "trade_date": [d - timedelta(days=4000), d],
                "year": [2015, 2026],
                "close_vnd": [10_000, 90_000],
            },
            ["year"],
        ),
        "silver.sector_map": ({"symbol": ["FPT"], "exchange": ["HOSE"], "sector": ["CNTT"]}, None),
        "bronze.dnse_tick": (
            {
                "event_id": ["a", "b", "c", "c"],  # "c" trùng: bronze nạp lại 2 lần
                "symbol": ["FPT"] * 4,
                "matchPrice": [90.0, 90.1, 90.2, 90.2],
                "time": [T0 - timedelta(minutes=20), T0, T0 + timedelta(seconds=10), T0 + timedelta(seconds=10)],
                "trade_date": [d] * 4,
                "_extra": ['{"marketId": "HOSE"}', None, None, None],
            },
            ["trade_date"],
        ),
        "bronze.dnse_index": (
            {
                "event_id": ["i"],
                "index_name": ["VNINDEX"],
                "valueIndexes": [1250.0],
                "transactTime": [T0 + timedelta(seconds=5)],
                "trade_date": [d],
                "_extra": ['{"fluctuationUpIssueCount": 200}'],
            },
            ["trade_date"],
        ),
    }
    for name, (cols, parts) in tables.items():
        write_deltalake(demo._uri(s, REG, name), pa.table(cols), partition_by=parts)


def test_snapshot_then_restore_round_trip(tmp_path):
    seed_lake(tmp_path / "prod")
    out = tmp_path / "snap"
    rows = demo.snapshot(settings_for(tmp_path / "prod"), REG, out, years=4, tick_date=None)
    assert rows == {"bars_1d": 1, "sector_map": 1, "ticks": 3, "index": 1}  # bars > 4 năm bị bỏ, tick trùng bị bỏ
    assert json.loads((out / "manifest.json").read_text())["tick_date"] == "2026-11-26"

    done = demo.restore(settings_for(tmp_path / "demo"), REG, out)
    assert done == {"gold.bars_1d": 1, "silver.sector_map": 1}
    bars = DeltaTable(demo._uri(settings_for(tmp_path / "demo"), REG, "gold.bars_1d"))
    assert bars.metadata().partition_columns == ["year"]
    assert not (tmp_path / "demo" / "lake" / "bronze").exists()  # tick không bao giờ vào lake demo


def test_replay_events_merge_extra_fields_and_skip_before_from_time(tmp_path):
    seed_lake(tmp_path / "prod")
    demo.snapshot(settings_for(tmp_path / "prod"), REG, tmp_path / "snap", years=4, tick_date=date(2026, 11, 26))
    events = list(demo.load_events(tmp_path / "snap", from_time="09:15"))
    assert [e.record["event_id"] for e in events] == ["b", "i", "c"]  # bỏ ATO 08:55 + bản trùng; sắp theo giờ
    assert events[1].record["fluctuationUpIssueCount"] == 200 and "_extra" not in events[1].record


def test_shift_moves_time_to_now_and_makes_event_ids_unique_per_lap():
    e = demo.Event(
        T0, "bronze.dnse_tick", {"event_id": "b", "symbol": "FPT", "time": T0, "trade_date": date(2026, 11, 26)}
    )
    start = datetime(2026, 12, 1, 3, 0, tzinfo=UTC)
    later = demo.Event(T0 + timedelta(seconds=50), e.dataset, {**e.record, "time": T0 + timedelta(seconds=50)})
    r = demo.shift(later, T0, start, speed=5, lap=2)
    assert r["time"] == (start + timedelta(seconds=10)).isoformat()
    assert r["trade_date"] == "2026-12-01" and r["event_id"] == "b~replay2"
    assert r["ingest_time"] == r["time"]


def test_paced_waits_original_gaps_divided_by_speed():
    evs = [
        demo.Event(T0 + timedelta(seconds=s), "bronze.dnse_tick", {"event_id": str(s), "symbol": "FPT", "time": T0})
        for s in (0, 10, 30)
    ]
    now = [0.0]
    waits: list[float] = []

    def sleep(sec: float) -> None:
        waits.append(round(sec, 6))
        now[0] += sec

    out = list(demo.paced(evs, speed=10, lap=0, clock=lambda: now[0], sleep=sleep))
    assert waits == [1.0, 2.0] and [k for _, k, _ in out] == ["FPT"] * 3


def test_replay_refuses_outside_staging(tmp_path):
    with pytest.raises(SystemExit, match="VNSTOCK_ENV=staging"):
        demo.replay({"env": "dev"}, REG, tmp_path, speed=1, from_time=None, loop=False)


def test_snapshot_without_ticks_explains_what_to_run(tmp_path):
    with pytest.raises(SystemExit, match="make up-de-ingest"):
        demo.busiest_tick_date(settings_for(tmp_path), REG)


def test_snapshot_files_are_plain_parquet(tmp_path):
    seed_lake(tmp_path / "prod")
    demo.snapshot(settings_for(tmp_path / "prod"), REG, tmp_path / "snap", years=4, tick_date=None)
    assert pq.read_table(tmp_path / "snap" / "ticks.parquet").num_rows == 3
