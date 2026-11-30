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


# ── DNSE Senses: corporate events + business results (read on the live pages 30/11/2026) ──────────
CRAWL = {"parser_version": "1", "run_id": "senses-x", "crawled_at": INGEST, "crawl_date": "2026-11-30"}

# /senses/co-phieu-FPT/su-kien: "27 ⏎ 11/2026 ⏎ Trả cổ tức bằng tiền mặt ⏎ … ⏎ Thực hiện: 10/12/2026"
EVENT_FPT_LIST = {
    "observation_id": "0" * 40,
    "event_key": "FPT|cash_dividend|2026-11-27",
    "symbol": "FPT",
    "type": "cash_dividend",
    "type_label": "Trả cổ tức bằng tiền mặt",
    "title": "Trả cổ tức đợt 1 năm 2026 bằng tiền 1000 đồng/CP",
    "ex_date": "2026-11-27",
    "exec_date": "2026-12-10",
    "cash_per_share": 1000.0,
    "origin": "list",
    "article_id": "35303646",
    "url": "https://www.dnse.com.vn/senses/tin-tuc/tra-co-tuc-ot-1-nam-2026-bang-tien-1000-ongcp-35303646",
    "source": "senses.events",
    **CRAWL,
}


def test_corp_event_list_item_maps_to_bronze():
    assert errors("bronze.corp_events", EVENT_FPT_LIST) == []


def test_corp_event_detail_adds_record_date_and_published_at():
    detail = {
        **EVENT_FPT_LIST,
        "origin": "detail",
        "record_date": "2026-11-30",
        "published_at": "2026-11-19T18:10:00+00:00",
    }
    assert errors("bronze.corp_events", detail) == []


def test_corp_event_upcoming_block_has_no_article():
    up = {**EVENT_FPT_LIST, "origin": "upcoming", "article_id": None, "url": None, "cash_per_share": None}
    assert errors("bronze.corp_events", up) == []


def test_corp_event_rejects_unknown_type_and_vn_dates():
    assert errors("bronze.corp_events", {**EVENT_FPT_LIST, "type": "Trả cổ tức bằng tiền mặt"})
    assert errors("bronze.corp_events", {**EVENT_FPT_LIST, "ex_date": "27/11/2026"})


RESULT_FPT_Q3 = {  # bài "BCTC Quý 3/2026 FPT - …" (35289872), đăng 10:46 03/11/2026
    "article_id": "35289872",
    "url": "https://www.dnse.com.vn/senses/tin-tuc/bctc-quy-32026-fpt-loi-nhuan-sau-thue-cong-ty-me-q32026-tang-1184-so-voi-cung-ky-dat-272312-ty-dong-35289872",
    "symbol": "FPT",
    "title": (
        "BCTC Quý 3/2026 FPT - Lợi nhuận sau thuế công ty mẹ Q3/2026 tăng 11,84% so với cùng kỳ, đạt 2.723,12 tỷ đồng."
    ),
    "period": "2026Q3",
    "published_at": "2026-11-03T03:46:00+00:00",
    "npat_parent_bn": 2723.12,
    "npat_yoy_pct": 11.84,
    "revenue_yoy_pct": -20.05,
    "ytd_revenue_bn": 40022.66,
    "ytd_revenue_yoy_pct": -19.77,
    "ytd_npat_parent_bn": 7778.08,
    "ytd_npat_yoy_pct": 13.27,
    "growth": {
        "2026Q3": {"Doanh thu thuần": -20.05, "LNST công ty mẹ": 11.84},
        "2026Q2": {"Doanh thu thuần": -17.06, "LNST công ty mẹ": 13.74},
    },
    "balance": {"current_assets": {"Tiền": 7377.0, "Hàng tồn kho": 1965.0}, "equity": {"Vốn góp": 18857.0}},
    "source": "senses.results",
    **CRAWL,
}


def test_business_result_article_maps_to_bronze():
    assert errors("bronze.business_results", RESULT_FPT_Q3) == []


def test_business_result_needs_period():
    rec = {**RESULT_FPT_Q3}
    rec.pop("period")
    assert errors("bronze.business_results", rec)


# ── DNSE WebSocket channels v2 did not subscribe in Sprint 1 (captured 30/11/2026 14:10) ──────────
FOREIGN_SHS = {  # foreign.G1 — money in VND, volume in shares (not lots / billions like ticks)
    "T": "f",
    "boardId": "G1",
    "buyTradedAmount": 1903760000,
    "buyVolume": 152300,
    "foreignInvestorTypeCode": "10",
    "foreignerBuyPossibleQuantity": 440736487,
    "foreignerOrderLimitQuantity": 355895199,
    "marketId": "STX",
    "multicastReceiveTime": {"Nanos": 31119905, "Seconds": 1796022631},
    "sellTradedAmount": 423400000,
    "sellVolume": 33900,
    "symbol": "SHS",
    "totalBuyTradedAmount": 1904472500,
    "totalBuyVolume": 152357,
    "totalSellTradedAmount": 423400000,
    "totalSellVolume": 33900,
    "tradingSessionId": "40",
    "transactTime": "071100056",
}

BAR_CLOSED_FPT = {  # ohlc_closed.1 — identical to GET /price/ohlc resolution=1 for the same minute
    "T": "bc",
    "close": 46.6,
    "high": 46.65,
    "lastUpdated": 1796022657,
    "low": 46.55,
    "open": 46.6,
    "resolution": "1",
    "symbol": "FPT",
    "time": 1796022600,
    "type": "STOCK",
    "volume": 21700,
}
WS = {"event_id": "0" * 40, "ingest_time": INGEST, "trade_date": "2026-11-30"}


def test_foreign_maps_to_bronze():
    rec = {k: v for k, v in FOREIGN_SHS.items() if k != "T"} | WS | {"msg_type": "f"}
    rec |= {"multicastReceiveTime": "2026-11-30T07:10:31.031120+00:00"}
    rec |= {"multicastReceiveTime_raw": FOREIGN_SHS["multicastReceiveTime"]}
    rec |= {"time": "2026-11-30T07:11:00.056000+00:00"}  # trade date + transactTime "071100056" (UTC)
    assert errors("bronze.dnse_foreign", rec) == []


def test_foreign_without_time_is_rejected():
    rec = {k: v for k, v in FOREIGN_SHS.items() if k != "T"} | WS | {"msg_type": "f"}
    assert errors("bronze.dnse_foreign", rec)  # producer must derive time from multicastReceiveTime


def test_closed_bar_maps_to_bronze():
    rec = {k: v for k, v in BAR_CLOSED_FPT.items() if k != "T"} | WS | {"msg_type": "bc"}
    rec |= {"resolution": "1m", "bar_time": "2026-11-30T07:10:00+00:00", "asset_type": "STOCK"}
    rec |= {"last_updated": "2026-11-30T07:10:57+00:00"}
    assert errors("bronze.dnse_ohlc_closed", rec) == []
    assert errors("bronze.dnse_ohlc_closed", rec | {"resolution": "1"})  # DNSE "1" must be normalised


EXPECTED_HPG = {  # expected_price.G1, last message of the ATC: closePrice appears, quantity × 10 = ATC bar volume
    "T": "e",
    "boardId": "G1",
    "closePrice": 20.05,
    "expectedTradePrice": 20.05,
    "expectedTradeQuantity": 193940,
    "isin": "VN000000HPG4",
    "marketId": "STO",
    "multicastReceiveTime": {"Nanos": 902766385, "Seconds": 1796024673},
    "symbol": "HPG",
    "time": {"Nanos": 967000000, "Seconds": 1796024702},
}

SESSION_STO_CLOSE = {  # session.STO.G1 at 14:45
    "T": "s",
    "boardId": "G1",
    "boardIdOriginal": "G1",
    "eventId": "AC2",
    "marketId": "STO",
    "multicastReceiveTime": {"Nanos": 165913935, "Seconds": 1796024666},
    "sendingTime": {"Nanos": 900000000, "Seconds": 1796024700},
    "tradingSessionId": "99",
    "tscProdGrpId": "STO",
}


def ws_record(raw: dict, **mapped) -> dict:
    return {k: v for k, v in raw.items() if k != "T"} | WS | {"msg_type": raw["T"]} | mapped


def test_expected_maps_to_bronze():
    rec = ws_record(
        EXPECTED_HPG,
        time="2026-11-30T07:45:02.967000+00:00",
        time_raw=EXPECTED_HPG["time"],
        multicastReceiveTime="2026-11-30T07:44:33.902766+00:00",
        multicastReceiveTime_raw=EXPECTED_HPG["multicastReceiveTime"],
    )
    assert errors("bronze.dnse_expected", rec) == []
    assert errors("bronze.dnse_expected", rec | {"time": EXPECTED_HPG["time"]})  # {Seconds, Nanos} must be converted


def test_session_maps_to_bronze():
    rec = ws_record(
        SESSION_STO_CLOSE,
        time="2026-11-30T07:45:00.900000+00:00",
        multicastReceiveTime="2026-11-30T07:44:26.165914+00:00",
        multicastReceiveTime_raw=SESSION_STO_CLOSE["multicastReceiveTime"],
    )
    assert errors("bronze.dnse_session", rec) == []
    assert errors("bronze.dnse_session", rec | {"marketId": "HOSE"})
