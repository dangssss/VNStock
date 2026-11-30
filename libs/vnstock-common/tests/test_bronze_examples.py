"""Real DNSE payloads (captured 30/11/2026) mapped as the producer must, checked against bronze contracts.

Dates/times are validated with a format checker, stricter than the runtime router, so a contract that
cannot hold real data fails here before any producer code is written.
"""

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from vnstock_common.contracts import dataset_json_schema, load_registry

REG = load_registry()
INGEST = "2026-11-30T03:05:00+00:00"


def errors(dataset: str, record: dict) -> list[str]:
    schema = dataset_json_schema(REG.dataset(dataset))
    return [e.message for e in Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(record)]


def test_format_checker_is_active():
    """Without rfc3339-validator jsonschema silently skips date-time checks and these tests prove nothing."""
    fc = FormatChecker()
    assert not fc.conforms("2026-11-30 08:00:18.648", "date-time")
    assert not fc.conforms("", "date")


SECDEF_FPT = {  # GET /price/FPT/secdef?boardId=G1
    "marketId": "STO",
    "boardId": "G1",
    "isin": "VN000000FPT1",
    "symbol": "FPT",
    "productGrpId": "STO",
    "securityGroupId": "ST",
    "basicPrice": 44.6,
    "ceilingPrice": 47.7,
    "floorPrice": 41.5,
    "openInterestQuantity": None,
    "securityStatus": "NO_HALT",
    "symbolAdminStatusCode": "NRM",
    "symbolTradingMethodStatusCode": "NRM",
    "symbolTradingSanctionStatusCode": "NRM",
    "finalTradeDate": None,
    "listingDate": "2006-12-13T00:00:00Z",
    "time": "2026-11-30 08:00:18.648",
}

INSTRUMENTS = [  # GET /market/instruments
    {
        "symbol": "FPT",
        "marketId": "STO",
        "securityGroupId": "ST",
        "symbolType": "",
        "listedDate": "2006-12-13",
        "shortName": "CTCP FPT",
        "name": "CTCP FPT",
        "indexName": ["VN100", "VN30"],
    },
    {
        "symbol": "E1VFVN30",
        "marketId": "STO",
        "securityGroupId": "EF",
        "symbolType": "",
        "listedDate": "2014-10-06",
        "shortName": "Quỹ ETF DCVFMVN30",
        "name": "Quỹ ETF DCVFMVN30",
        "indexName": None,
    },
    {
        "symbol": "VNINDEX",
        "marketId": "STO",
        "securityGroupId": "",
        "symbolType": "",
        "listedDate": "",
        "shortName": "Chỉ số VNINDEX",
        "name": "Chỉ số VNINDEX",
        "indexName": None,
    },
]


def test_secdef_maps_to_bronze_refs():
    rec = {
        **SECDEF_FPT,
        "time": "2026-11-30T01:00:18.648000+00:00",  # VN local → UTC
        "time_raw": SECDEF_FPT["time"],
        "trade_date": "2026-11-30",
        "run_id": "refs-x",
        "ingest_time": INGEST,
    }
    assert errors("bronze.dnse_refs", rec) == []


def test_secdef_raw_time_is_rejected():
    rec = {**SECDEF_FPT, "trade_date": "2026-11-30", "ingest_time": INGEST}  # producer forgot to convert time
    assert errors("bronze.dnse_refs", rec)


@pytest.mark.parametrize("raw", INSTRUMENTS, ids=lambda r: r["symbol"])
def test_instruments_map_to_bronze(raw):
    rec = {**raw, "listedDate": raw["listedDate"] or None, "snapshot_date": "2026-11-30", "ingest_time": INGEST}
    assert errors("bronze.dnse_instruments", rec) == []


def test_instrument_empty_listed_date_must_be_nulled():
    rec = {**INSTRUMENTS[2], "snapshot_date": "2026-11-30", "ingest_time": INGEST}
    assert errors("bronze.dnse_instruments", rec)
