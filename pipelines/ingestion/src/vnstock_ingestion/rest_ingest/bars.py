"""DNSE OHLC bars → bronze.dnse_bars records (one record per bar, source units kept).

v1 packed up to 4 000 bars into one Kafka message; the v2 contract is one record per bar so every bar is
validated and lands as one row in the bronze Delta table.
"""

from __future__ import annotations

from datetime import UTC, datetime

from vnstock_common.market_calendar import now_vn, trade_date

# DNSE API resolution → contract resolution
RESOLUTIONS = {"1D": "1D", "1H": "1H", "1": "1m"}
API_RESOLUTION = {v: k for k, v in RESOLUTIONS.items()}


def bar_records(
    symbol: str,
    api_resolution: str,
    bars: list[dict],
    kind: str,
    asset_type: str,
    run_id: str,
    now: datetime | None = None,
) -> list[dict]:
    ingest_time = (now or datetime.now(UTC)).isoformat()
    resolution = RESOLUTIONS[api_resolution]
    out = []
    for b in bars:
        bar_time = datetime.fromtimestamp(int(b["t"]), UTC).isoformat()
        out.append(
            {
                "symbol": symbol,
                "resolution": resolution,
                "kind": kind,
                "bar_time": bar_time,
                "open": b["o"],
                "high": b["h"],
                "low": b["l"],
                "close": b["c"],
                "volume": int(b["v"]) if b.get("v") is not None else None,
                "asset_type": asset_type,
                "run_id": run_id,
                "ingest_time": ingest_time,
                "trade_date": trade_date(bar_time),
            }
        )
    return out


def finished_closes(bars: list[dict]) -> dict[str, float]:
    """``trade_date → close`` of the sessions before today (today's bar still moves)."""
    today = now_vn().date().isoformat()
    closes = {trade_date(datetime.fromtimestamp(int(b["t"]), UTC).isoformat()): b["c"] for b in bars}
    return {day: close for day, close in closes.items() if day < today}
