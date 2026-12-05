"""Speed layer Spark Structured Streaming: nguồn file JSON (cùng cột topic, value như Kafka), ghi mongomock."""

import datetime as dt
import json
from zoneinfo import ZoneInfo

import pytest
from vnstock.spark.speed_stream import MongoSinks, start

TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def at(h, m, s=10):
    return dt.datetime(2026, 11, 30, h, m, s, tzinfo=TZ)


def tick(sym, t, price, cum_lots, gross, qty=100, ref=25.0):
    return {
        "topic": "dnse.tick",
        "value": json.dumps(
            {
                "source": "crawl",
                "received_at": t.isoformat(),
                "ref_price": ref,
                "data": {
                    "T": "t",
                    "symbol": sym,
                    "matchPrice": price,
                    "matchQtty": qty,
                    "totalVolumeTraded": cum_lots,
                    "grossTradeAmount": gross,
                    "openPrice": 25.1,
                    "time": t.isoformat(),
                },
            }
        ),
    }


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_speed_layer_nen_trang_thai_va_canh_bao(spark, tmp_path, cfg, db):
    db.batch_snapshot.insert_one(
        {"_id": "HPG", "exchange": "HOSE", "avg_vol_20": 1_000_000, "ath": 26.5, "ath_star": False, "close": 25.0}
    )
    src = tmp_path / "in"
    src.mkdir()
    rows = [
        {
            "topic": "dnse.secdef",
            "value": json.dumps(
                {
                    "received_at": at(8, 50).isoformat(),
                    "data": {
                        "symbol": "HPG",
                        "basicPrice": 25.0,
                        "ceilingPrice": 26.75,
                        "floorPrice": 23.25,
                        "time": at(8, 50).isoformat(),
                    },
                }
            ),
        }
    ]
    for m in range(21):  # 9:00 -> 9:20, mỗi phút 1.000 lô (10.000 CP)
        price = round(25.0 + m * 0.09, 2)
        rows.append(tick("HPG", at(9, m), price, 1000 * (m + 1), 0.25 * (m + 1), qty=1000))
        rows.append(
            {
                "topic": "dnse.index",
                "value": json.dumps(
                    {
                        "received_at": at(9, m).isoformat(),
                        "data": {
                            "indexName": "VNINDEX",
                            "valueIndexes": 1250 + m * 0.75,
                            "priorValueIndexes": 1250.0,
                            "fluctuationUpIssueCount": 200 + m,
                            "fluctuationDownIssueCount": 150,
                            "transactTime": at(9, m).isoformat(),
                        },
                    }
                ),
            }
        )
    write(src / "part-0.json", rows)
    raw = spark.readStream.schema("topic string, value string").json(str(src))
    sent = []
    sinks = MongoSinks(cfg, db, publish=lambda topic, a: sent.append((topic, a["_id"])))
    for q in start(raw, sinks, str(tmp_path / "ckpt"), {"availableNow": True}):
        q.awaitTermination()

    assert db.rt_bars_1m.count_documents({"symbol": "HPG"}) == 21
    b = db.rt_bars_1m.find_one({"symbol": "HPG", "minute": 5})
    assert b["c"] == pytest.approx(25.45) and b["v"] == 10_000 and b["vol_end"] == 60_000
    s = db.rt_symbols.find_one({"_id": "HPG"})
    assert s["price"] == pytest.approx(26.8) and s["ref"] == 25.0 and s["pct"] == pytest.approx(0.072)
    assert s["volume"] == 210_000 and s["value"] == pytest.approx(5.25e9) and s["date"] == "2026-11-30"
    kinds = {(a["type"], a["level"]) for a in db.alerts.find({"symbol": "HPG"})}
    assert kinds == {("ceiling", 1), ("price_up", 2), ("volume_spike", 1), ("new_ath", 1)}
    assert db.alerts.find_one({"symbol": "VNINDEX"})["type"] == "index_move"
    assert (
        db.rt_index.find_one({"_id": "VNINDEX"})["pct"] == pytest.approx(0.012)
        and db.rt_index_1m.count_documents({}) == 21
    )
    assert db.rt_refs.find_one({"_id": "HPG"})["ref"] == 25.0
    assert sorted(a for _, a in sent) == sorted(a["_id"] for a in db.alerts.find())

    write(src / "part-1.json", [tick("HPG", at(9, 21), 26.9, 22_000, 5.5)])  # chạy tiếp từ checkpoint
    before = len(sent)
    for q in start(
        spark.readStream.schema("topic string, value string").json(str(src)),
        sinks,
        str(tmp_path / "ckpt"),
        {"availableNow": True},
    ):
        q.awaitTermination()
    assert db.rt_symbols.find_one({"_id": "HPG"})["price"] == pytest.approx(26.9)
    assert len(sent) == before and db.alerts.count_documents({}) == before  # không cảnh báo trùng
