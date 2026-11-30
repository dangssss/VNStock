"""Reference data mapping: REST secdef → bronze.dnse_refs, /market/instruments → bronze.dnse_instruments.

Producer rules written into the contracts (observed on real payloads 30/11/2026):
- secdef ``time`` is VN local time without offset → ISO UTC, original kept in ``time_raw``
- instrument ``listedDate`` is "" for indexes → null
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from vnstock_common.market_calendar import trade_date
from vnstock_ingestion.dnse_client import to_iso


def ref_record(secdef: dict, run_id: str, now: datetime | None = None) -> dict:
    rec = dict(secdef)
    rec["time_raw"] = secdef.get("time")
    rec["time"] = to_iso(secdef.get("time"))
    if rec["time"] is None:
        rec.pop("time")  # required → dead-lettered with time_raw kept
    rec["trade_date"] = trade_date(rec.get("time"))
    rec["run_id"] = run_id
    rec["ingest_time"] = (now or datetime.now(UTC)).isoformat()
    return rec


def instrument_record(raw: dict, snapshot_date: date, run_id: str, now: datetime | None = None) -> dict:
    rec = dict(raw)
    rec["listedDate"] = raw.get("listedDate") or None
    rec["snapshot_date"] = snapshot_date.isoformat()
    rec["run_id"] = run_id
    rec["ingest_time"] = (now or datetime.now(UTC)).isoformat()
    return rec
