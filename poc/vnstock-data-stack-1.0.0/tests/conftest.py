"""Dữ liệu giả lập đúng định dạng đầu ra của dnse-crawler (data/ohlc, instruments, secdef, index, raw/ws)."""

from __future__ import annotations

import csv
import datetime as dt
import json
import random
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import mongomock
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _compat(fn):
    """mongomock 4.3 (bản cuối) chưa biết các tham số mới (sort, hint...) mà pymongo 4.20 truyền khi bulk_write."""
    import inspect

    params = set(inspect.signature(fn).parameters)

    def wrapper(self, *args, **kwargs):
        return fn(self, *args, **{k: v for k, v in kwargs.items() if k in params})

    return wrapper


import mongomock.collection as _mc  # noqa: E402

for _name in ("add_replace", "add_update", "add_delete", "add_insert"):
    if hasattr(_mc.BulkOperationBuilder, _name):
        setattr(_mc.BulkOperationBuilder, _name, _compat(getattr(_mc.BulkOperationBuilder, _name)))
TZ = ZoneInfo("Asia/Ho_Chi_Minh")
LAST = dt.date(2025, 11, 27)
STOCKS = {
    "HPG": "STO",
    "FPT": "STO",
    "VNM": "STO",
    "SSI": "STO",
    "MWG": "STO",
    "SPK": "STO",
    "ATH": "STO",
    "SHS": "STX",
    "PVS": "STX",
    "BSR": "UPX",
    "OLD": "STO",
}
VN30 = ["HPG", "FPT", "VNM", "SSI", "MWG"]


def sessions(start: dt.date, end: dt.date) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bar(sym, day, o, h, low, c, v, res="1D"):
    t = dt.datetime.combine(day, dt.time.min, TZ)
    return {
        "symbol": sym,
        "resolution": res,
        "time": int(t.timestamp()),
        "time_local": t.isoformat(),
        "open": round(o, 2),
        "high": round(h, 2),
        "low": round(low, 2),
        "close": round(c, 2),
        "volume": int(v),
    }


@pytest.fixture
def crawl(tmp_path) -> Path:
    return make_crawl(tmp_path / "data")


def make_crawl(root: Path) -> Path:
    rnd = random.Random(42)
    days = sessions(dt.date(2025, 1, 2), LAST)
    closes = {}
    for sym in STOCKS:
        series = sessions(dt.date(2012, 3, 1), dt.date(2012, 3, 30)) + days[-30:] if sym == "OLD" else days
        price, rows = rnd.uniform(15, 80), []
        for i, d in enumerate(series):
            last = i == len(series) - 1
            prev = price
            price = price * (1 + rnd.gauss(0, 0.012))
            vol = rnd.uniform(0.8e6, 1.2e6)
            if sym == "SPK" and last:
                price, vol = prev * 1.068, 5.2e6  # KL đột biến, tăng 6,8%
            if sym == "ATH" and last:
                price = max(r["high"] for r in rows) * 1.02  # vượt đỉnh lịch sử
            rows.append(bar(sym, d, prev, max(prev, price) * 1.005, min(prev, price) * 0.995, price, vol))
        closes[sym] = rows
        write_csv(root / "ohlc" / "1D" / f"{sym}.csv", rows)
    idx, rows = 1250.0, []
    for d in days:
        p, idx = idx, idx * (1 + rnd.gauss(0, 0.008))
        rows.append(bar("VNINDEX", d, p, max(p, idx) + 2, min(p, idx) - 2, idx, 6e8))
    write_csv(root / "ohlc_index" / "1D" / "VNINDEX.csv", rows)
    write_csv(
        root / "instruments.csv",
        [{"symbol": s, "marketId": m, "companyName": f"Công ty {s}"} for s, m in STOCKS.items()],
    )
    write_csv(root / "instruments_vn30.csv", [{"symbol": s, "marketId": "STO"} for s in VN30])
    secdef = []
    for sym in ("HPG", "FPT", "VNM", "SPK", "BSR"):
        ref = (
            closes[sym][-2]["close"] if sym != "BSR" else round(closes[sym][-2]["close"] * 1.004, 2)
        )  # UPCoM: TC = giá BQ
        secdef.append(
            {
                "symbol": sym,
                "boardId": "G1",
                "basicPrice": ref,
                "ceilingPrice": round(ref * 1.07, 2),
                "floorPrice": round(ref * 0.93, 2),
            }
        )
    write_csv(root / "secdef" / f"secdef_{LAST.isoformat()}_5.csv", secdef)
    write_csv(
        root / "index" / "VNINDEX_intraday.csv",
        [
            {
                "indexName": "VNINDEX",
                "transactTime": dt.datetime.combine(LAST, dt.time(9, m), TZ).isoformat(),
                "valueIndexes": 1250 + m,
                "priorValueIndexes": 1249,
            }
            for m in range(3)
        ],
    )
    write_csv(
        root / "sectors_dnse.csv",
        [
            {"sector": "Thép", "symbol": "HPG"},
            {"sector": "Công nghệ", "symbol": "FPT"},
            {"sector": "Chứng khoán", "symbol": "SSI"},
            {"sector": "Chứng khoán", "symbol": "SHS"},
        ],
    )
    ws = root / "raw" / "ws"
    for kind, msgs in (
        (
            "tick",
            [
                (
                    "2025-11-27T02:00:01+00:00",
                    {
                        "T": "t",
                        "symbol": "HPG",
                        "matchPrice": 26.0,
                        "matchQtty": 50,
                        "totalVolumeTraded": 50,
                        "grossTradeAmount": 0.013,
                        "time": "2025-11-27T02:00:01Z",
                    },
                ),
                (
                    "2025-11-27T02:00:03+00:00",
                    {
                        "T": "t",
                        "symbol": "FPT",
                        "matchPrice": 99.0,
                        "matchQtty": 10,
                        "totalVolumeTraded": 10,
                        "grossTradeAmount": 0.0099,
                        "time": "2025-11-27T02:00:03Z",
                    },
                ),
            ],
        ),
        (
            "index",
            [
                (
                    "2025-11-27T02:00:02+00:00",
                    {
                        "T": "mi",
                        "indexName": "VNINDEX",
                        "valueIndexes": 1251.5,
                        "priorValueIndexes": 1249.0,
                        "transactTime": "2025-11-27T02:00:02Z",
                    },
                )
            ],
        ),
    ):
        path = ws / kind / f"dt={LAST.isoformat()}" / "part-c0-1.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps({"received_at": r, "data": d}) + "\n" for r, d in msgs), encoding="utf-8")
    return root


@pytest.fixture
def cfg(monkeypatch):
    for key in ("DNSE_API_KEY", "DNSE_API_SECRET", "API_KEY", "MONGO_URI", "KAFKA_BOOTSTRAP", "APP_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("API_KEY", "khoa-api")
    from vnstock import config

    return config.load()


@pytest.fixture
def db():
    return mongomock.MongoClient(tz_aware=True).market


def py_batch_views(root: Path, cfg, db) -> dict:
    """Batch views tính bằng Python thuần từ dữ liệu giả lập (cùng hàm assemble mà Spark dùng): cho test API/giao diện
    chạy được không cần Spark."""
    from vnstock.db import replace_view, upsert_many
    from vnstock.timeutil import now, parse_time, session_close, session_date
    from vnstock.views import assemble

    def bars_of(f):
        out = [
            {
                "date": session_date(parse_time(r["time"])),
                **{k: float(r[k]) for k in ("open", "high", "low", "close", "volume")},
            }
            for r in csv.DictReader(f.open(encoding="utf-8-sig"))
        ]
        return sorted(out, key=lambda b: b["date"])

    rows = []
    for f in sorted((root / "ohlc" / "1D").glob("*.csv")):
        b = bars_of(f)
        peak = [x["high"] or x["close"] for x in b]
        rows.append(
            {
                "symbol": f.stem,
                "ath": max(peak),
                "ath_date": b[peak.index(max(peak))]["date"],
                "history_from": b[0]["date"],
                "sessions": len(b),
                "high_52w": max(x["high"] for x in b[-252:]),
                "low_52w": min(x["low"] for x in b[-252:]),
                "recent": b[-30:],
                "year": b[-252:],
            }
        )
    index_rows = []
    for f in sorted((root / "ohlc_index" / "1D").glob("*.csv")):
        b = bars_of(f)
        index_rows.append(
            {
                "index": f.stem,
                "date": b[-1]["date"],
                "close": b[-1]["close"],
                "volume": b[-1]["volume"],
                "chg": b[-1]["close"] / b[-2]["close"] - 1,
            }
        )
    inst = list(csv.DictReader((root / "instruments.csv").open(encoding="utf-8-sig")))
    inst += [
        {**r, "basket": "VN30"} for r in csv.DictReader((root / "instruments_vn30.csv").open(encoding="utf-8-sig"))
    ]
    refs = [
        {**r, "date": f.stem.split("_")[1]}
        for f in (root / "secdef").glob("*.csv")
        for r in csv.DictReader(f.open(encoding="utf-8-sig"))
    ]
    sectors = list(csv.DictReader((root / "sectors_dnse.csv").open(encoding="utf-8-sig")))
    views = assemble(cfg, rows, inst, refs, sectors, index_rows)
    for name in ("batch_snapshot", "batch_stats", "batch_refs", "top_lists", "sectors", "batch_series"):
        replace_view(db[name], views[name])
    upsert_many(db.daily_summary, views["daily_summary"])
    db.batch_meta.replace_one(
        {"_id": "batch"},
        {"_id": "batch", "as_of": views["as_of"], "batch_as_of": session_close(views["as_of"]), "computed_at": now()},
        upsert=True,
    )
    return views
