"""DNSE WebSocket message → bronze record (see contracts/datasets/bronze/dnse_*.yaml).

Bronze keeps the source fields and units (price in thousand VND, tick volume in lots of 10 shares, value in
billion VND). Producer-side additions only: ``event_id`` (stable SHA1 of the raw message → idempotent sinks),
``msg_type``, ISO-UTC timestamps, ``trade_date`` (VN), ``ingest_time`` and, for ticks, the day's reference /
ceiling / floor price observed from security_definition. Unit conversion and % change are silver concerns —
``unit_fields`` is kept here as the reference implementation the silver transform must match.

``time`` is always the EXCHANGE time: DNSE's multicastReceiveTime runs ~34 s behind it on every message type
(measured 30/11/2026), so it is converted and kept for reconciliation only — foreign (T="f") has no ``time`` and
gets trade date + ``transactTime``; session (T="s") uses ``sendingTime``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from vnstock_common.market_calendar import trade_date
from vnstock_ingestion.dnse_client import to_iso

TICK_TYPES = ("t", "te")
KEY_FIELD = {"bronze.dnse_index": "index_name", "bronze.dnse_session": "marketId"}  # Kafka key; default symbol
# Units verified 25/11/2026 (PRD-01 §4): tick qty = 10 shares, value = billion VND, price = thousand VND.
TICK_LOT = 10
BILLION = 1_000_000_000
PRICE_UNIT = 1_000


def event_id(msg: dict) -> str:
    """Same raw message ⇒ same id, so replays and at-least-once delivery never duplicate rows downstream."""
    return hashlib.sha1(json.dumps(msg, sort_keys=True, default=str).encode()).hexdigest()  # noqa: S324


def _with_iso_time(out: dict, field: str) -> None:
    """Normalise ``field`` to ISO-8601 UTC in place, keeping the source value as ``<field>_raw`` if it changed."""
    raw = out.get(field)
    if raw is None:
        return
    iso = to_iso(raw)
    if iso == raw:
        return
    out[f"{field}_raw"] = raw
    if iso is None:
        out.pop(field)  # a required field then fails validation → dead-letter, raw value kept in *_raw
    else:
        out[field] = iso


def exchange_time(hhmmssmmm: Any, day_iso: str | None) -> str | None:
    """'071100056' (UTC, no date — foreign.G1 transactTime) on the UTC date of ``day_iso`` → ISO UTC, or None."""
    if not (isinstance(hhmmssmmm, str) and len(hhmmssmmm) == 9 and hhmmssmmm.isdigit() and day_iso):
        return None
    try:
        day = datetime.fromisoformat(day_iso).astimezone(UTC).date()
        h, m, sec, ms = int(hhmmssmmm[:2]), int(hhmmssmmm[2:4]), int(hhmmssmmm[4:6]), int(hhmmssmmm[6:])
        return datetime(day.year, day.month, day.day, h, m, sec, ms * 1000, tzinfo=UTC).isoformat()
    except ValueError:
        return None


def to_bronze(msg: dict, dataset: str, ref: dict | None = None, now: datetime | None = None) -> tuple[str, dict]:
    """Return (kafka key, record) for ``dataset``. ``ref`` = today's secdef for the symbol (ticks only)."""
    now = now or datetime.now(UTC)
    out = {k: v for k, v in msg.items() if k != "T"}
    out["event_id"] = event_id(msg)
    out["msg_type"] = msg.get("T")
    out["ingest_time"] = now.isoformat()

    if dataset == "bronze.dnse_index":
        out["index_name"] = msg.get("indexName")
        if "transactTime" not in out and "time" in out:
            out["transactTime"] = out.pop("time")
        _with_iso_time(out, "transactTime")
        out["trade_date"] = trade_date(out.get("transactTime"))
        return str(out.get("index_name") or ""), out

    _with_iso_time(out, "multicastReceiveTime")
    if dataset == "bronze.dnse_foreign":
        if iso := exchange_time(msg.get("transactTime"), out.get("multicastReceiveTime") or now.isoformat()):
            out["time"] = iso  # missing → required field fails → dead-letter with the raw transactTime
    elif dataset == "bronze.dnse_session":
        _with_iso_time(out, "sendingTime")
        if isinstance(out.get("sendingTime"), str):
            out["time"] = out["sendingTime"]
    else:
        _with_iso_time(out, "time")
    out["trade_date"] = trade_date(out.get("time"))
    if dataset == "bronze.dnse_tick" and ref:
        out["ref_price"] = ref.get("basicPrice")
        out["ceiling_price"] = ref.get("ceilingPrice")
        out["floor_price"] = ref.get("floorPrice")
    return str(out.get(KEY_FIELD.get(dataset, "symbol")) or ""), out


def unit_fields(msg: dict[str, Any]) -> dict[str, int]:
    """Reference conversion to standard units (silver.tick). Only fields verified against the exchange."""
    if msg.get("T", msg.get("msg_type")) not in TICK_TYPES:
        return {}
    out = {}
    if msg.get("matchQtty") is not None:
        out["match_volume_shares"] = int(msg["matchQtty"]) * TICK_LOT
    if msg.get("totalVolumeTraded") is not None:
        out["total_volume_shares"] = int(msg["totalVolumeTraded"]) * TICK_LOT
    if msg.get("grossTradeAmount") is not None:
        out["total_value_vnd"] = round(float(msg["grossTradeAmount"]) * BILLION)
    if msg.get("matchPrice") is not None:
        out["match_price_vnd"] = round(float(msg["matchPrice"]) * PRICE_UNIT)
    return out
