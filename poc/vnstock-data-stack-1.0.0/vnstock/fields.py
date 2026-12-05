"""Đọc trường "dễ tính": tên trường DNSE khác nhau giữa REST, WebSocket và các phiên bản API."""

from __future__ import annotations

REF = ("basicPrice", "referencePrice", "refPrice", "reference", "priorClosePrice", "prevClosePrice")
CEILING = ("ceilingPrice", "ceiling", "highLimitPrice", "upperLimitPrice")
FLOOR = ("floorPrice", "floor", "lowLimitPrice", "lowerLimitPrice")
EXCHANGE = ("exchange", "marketId", "market", "marketCode", "exchangeCode", "boardId", "floorCode")
INDUSTRY = ("industry", "sector", "icbName", "industryName", "sectorName")
NAME = ("companyName", "name", "fullName", "shortName", "organName", "securityName")
EXCHANGES = {"HOSE": "HOSE", "HSX": "HOSE", "STO": "HOSE", "HNX": "HNX", "STX": "HNX", "UPCOM": "UPCOM", "UPX": "UPCOM"}


def pick(row: dict | None, names) -> object | None:
    if not row:
        return None
    lower = {str(k).lower(): v for k, v in row.items()}
    for n in names:
        v = lower.get(n.lower())
        if v not in (None, ""):
            return v
    return None


def num(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def exchange(value) -> str | None:
    if value in (None, ""):
        return None
    return EXCHANGES.get(str(value).strip().upper(), str(value).strip().upper())
