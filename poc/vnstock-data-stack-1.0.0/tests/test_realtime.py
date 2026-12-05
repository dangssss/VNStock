"""Thu thập realtime (producer-dnse), rest-ingest, WebHDFS, luật cảnh báo và alert-notifier."""

import datetime as dt
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from vnstock.producer import KafkaWriter, replay

TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def test_phat_lai_dung_thu_tu_va_gan_gia_tc(crawl):
    sent = []
    pub = SimpleNamespace(send=lambda topic, key, value: sent.append((topic, key, value)), flush=lambda: None)
    counts = replay(crawl, KafkaWriter(pub, refs=lambda: {"HPG": 25.0}, source="replay"))
    assert [s[0] for s in sent] == ["dnse.tick", "dnse.index", "dnse.tick"] and counts["dnse.tick"] == 2
    assert sent[0][1] == "HPG" and sent[0][2]["ref_price"] == 25.0 and sent[0][2]["pct_change"] == 4.0
    assert sent[1][1] == "VNINDEX" and sent[2][2].get("ref_price") is None


def test_phan_bo_stream_toan_thi_truong():
    from vnstock.producer import build_plan

    market = [f"M{i:04d}" for i in range(1519)]
    tracked = market[:30] + [f"W{i}" for i in range(14)]  # 44 mã theo dõi (một phần nằm trong market)
    channels = ["tick", "top_price", "foreign", "secdef", "expected", "ohlc_closed"]
    plans, dropped = build_plan(market, tracked, channels, ["VNINDEX", "VN30", "HNX", "HNX30", "UPCOM"], 190, 10)
    streams = [sum(len(v) for v in p.values()) for p in plans]
    assert dropped == [] and len(plans) == 10 and streams[0] + 5 <= 190 and max(streams) <= 190
    ticks = [s for p in plans for s in p.get("tick", [])]
    assert len(ticks) == len(set(ticks)) == 1519 + 14  # mỗi mã đúng 1 stream tick
    assert sorted(s for p in plans for s in p.get("foreign", [])) == sorted(tracked)
    plans, dropped = build_plan(market, tracked, channels, ["VNINDEX"], 190, 2)
    kept = {s for p in plans for s in p.get("tick", [])}
    assert set(tracked) <= kept and dropped[-1] == "tick:M1518"  # thiếu ngân sách: bỏ mã kém thanh khoản nhất


def test_thu_tu_ma_theo_thanh_khoan(db):
    from vnstock.producer import market_symbols

    db.instruments.insert_many([{"_id": s} for s in ("AAA", "BBB", "CCC", "VN30F2512")])
    db.batch_snapshot.insert_many([{"_id": "AAA", "value_1d": 1e9}, {"_id": "CCC", "value_1d": 5e10}])
    assert market_symbols(db) == ["CCC", "AAA", "BBB"]


def test_ket_noi_websocket_dang_ky_dung_danh_sach_tung_kenh(cfg, monkeypatch):
    import asyncio
    import hashlib
    import hmac

    import dnse.websocket.connection as conn_mod
    import websockets
    from vnstock.producer import run_plan_connection

    target = conn_mod if hasattr(conn_mod, "connect") else conn_mod.websockets
    real_connect = target.connect
    monkeypatch.setattr(
        target, "connect", lambda uri, *a, **k: real_connect(uri, *a, **{x: y for x, y in k.items() if x != "ssl"})
    )
    subs = {}

    async def handler(conn):
        await conn.send(json.dumps({"action": "welcome", "session_id": "s1"}))
        auth = json.loads(await conn.recv())
        ok = (
            auth["signature"]
            == hmac.new(
                b"bi-mat", f"{auth['api_key']}:{auth['timestamp']}:{auth['nonce']}".encode(), hashlib.sha256
            ).hexdigest()
        )
        await conn.send(json.dumps({"action": "auth_success" if ok else "auth_error"}))
        async for raw in conn:
            m = json.loads(raw)
            if m.get("action") == "subscribe":
                for c in m["channels"]:
                    subs[c["name"]] = c["symbols"]
                await conn.send(json.dumps({"action": "subscribed"}))
                if len(subs) == 3:
                    await conn.send(
                        json.dumps(
                            {
                                "T": "t",
                                "symbol": "HPG",
                                "matchPrice": 26.0,
                                "matchQtty": 10,
                                "totalVolumeTraded": 10,
                                "grossTradeAmount": 0.0026,
                                "time": "2025-12-01T02:00:00Z",
                            }
                        )
                    )

    sent = []
    writer = KafkaWriter(
        SimpleNamespace(send=lambda topic, key, value: sent.append((topic, key, value)), flush=lambda: None),
        refs=lambda: {"HPG": 25.0},
    )

    async def scenario():
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            ws_cfg = SimpleNamespace(
                api_key="khoa", api_secret="bi-mat", ws_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            )
            stop = asyncio.Event()
            task = asyncio.create_task(
                run_plan_connection(
                    0, ws_cfg, writer, {"tick": ["HPG", "FPT", "VNM"], "top_price": ["HPG"]}, ["VNINDEX"], stop
                )
            )
            for _ in range(50):
                await asyncio.sleep(0.1)
                if sent:
                    break
            stop.set()
            await task

    asyncio.run(scenario())
    tick_ch = next(k for k in subs if k.startswith("tick."))
    assert subs[tick_ch] == ["HPG", "FPT", "VNM"] and subs[next(k for k in subs if k.startswith("top_price."))] == [
        "HPG"
    ]
    assert "market_index.VNINDEX.json" in subs
    assert sent and sent[0][0] == "dnse.tick" and sent[0][1] == "HPG" and sent[0][2]["pct_change"] == 4.0


def test_doc_tiep_file_crawler_dang_ghi(tmp_path, db):
    from vnstock.producer import follow

    day = "2025-12-01"
    f = tmp_path / "raw" / "ws" / "tick" / f"dt={day}" / "part-c0-1.jsonl"
    f.parent.mkdir(parents=True)

    def line(sym, p):
        return (
            json.dumps(
                {
                    "received_at": "2025-12-01T02:00:00+00:00",
                    "data": {  # noqa: E731
                        "T": "t",
                        "symbol": sym,
                        "matchPrice": p,
                        "matchQtty": 1,
                        "totalVolumeTraded": 1,
                        "time": "2025-12-01T02:00:00Z",
                    },
                }
            )
            + "\n"
        )

    f.write_text(line("HPG", 26.0) + line("FPT", 99.0)[:25], encoding="utf-8")  # dòng FPT đang ghi dở

    def once():
        flags = [False, True]
        return lambda: flags.pop(0) if flags else True

    sent = []
    writer = KafkaWriter(
        SimpleNamespace(send=lambda topic, key, value: sent.append((topic, key)), flush=lambda: None), source="crawl"
    )
    follow(tmp_path, writer, db=db, stop=once(), sleep=lambda s: None, day=lambda: day)
    assert sent == [("dnse.tick", "HPG")]  # chưa gửi dòng ghi dở
    with f.open("a", encoding="utf-8") as fh:
        fh.write(line("FPT", 99.0)[25:] + line("VNM", 70.0))
    follow(tmp_path, writer, db=db, stop=once(), sleep=lambda s: None, day=lambda: day)  # như khởi động lại
    assert sent == [("dnse.tick", "HPG"), ("dnse.tick", "FPT"), ("dnse.tick", "VNM")]  # không gửi trùng HPG


def test_luat_canh_bao():
    from vnstock.alerts import index_alerts, symbol_alerts

    doc = {"symbol": "SHS", "date": "2026-11-30", "price": 11.0, "pct": 0.099, "volume": 300_000, "as_of": "t"}
    kinds = {
        (a["type"], a["level"])
        for a in symbol_alerts(
            doc, {"exchange": "HNX", "avg_vol_20": 500_000, "ath": 10.5, "ath_star": True}, minute=30
        )
    }
    assert kinds == {("ceiling", 1), ("price_up", 2), ("volume_spike", 1), ("new_ath", 1)}  # HNX: trần 10%
    hose = symbol_alerts({**doc, "pct": 0.069}, {"exchange": "HOSE"}, minute=30)
    assert ("ceiling", 1) in {(a["type"], a["level"]) for a in hose}  # HOSE: trần 7%
    calm = symbol_alerts(
        {**doc, "pct": -0.031, "volume": 300_000}, {"exchange": "HOSE", "avg_vol_20": 500_000}, minute=10
    )
    assert [(a["type"], a["level"]) for a in calm] == [("price_down", 1)]  # KL chưa xét trước phút 15
    assert (
        symbol_alerts({**doc, "pct": 0.031}, {})[0]["_id"] == "2026-11-30:SHS:price_up:1"
    )  # _id cố định: báo 1 lần/ngày
    idx = index_alerts({"index": "VNINDEX", "date": "2026-11-30", "value": 1280, "pct": -0.021, "as_of": "t"})
    assert idx[0]["type"] == "index_move" and idx[0]["level"] == 2


def test_alert_notifier_gioi_han_va_dinh_tuyen_kenh():
    from vnstock.alert_notifier import Notifier

    posts, now = [], [0.0]
    n = Notifier(
        {"stock-alerts": "https://hooks/stock", "data-ops": "https://hooks/ops"},
        post=lambda url, json, timeout: posts.append((url, json)) or SimpleNamespace(status_code=200),
        clock=lambda: now[0],
    )
    results = [
        n.handle({"symbol": f"M{i}", "type": "price_up", "title": f"M{i} tăng", "price": 10.0, "pct": 0.05})
        for i in range(25)
    ]
    assert results.count("gửi") == 20 and results.count("gộp") == 5  # tối đa 20 tin/phút/kênh
    n.handle({"type": "ops.hdfs-sink", "title": "Ghi master dataset lỗi", "channel": "data-ops"})
    assert posts[-1][0] == "https://hooks/ops" and "rotating_light" in posts[-1][1]["text"]
    now[0] = 61
    n.flush_overflow()
    assert posts[-1][0] == "https://hooks/stock" and "Thêm 5 cảnh báo" in posts[-1][1]["text"]


def test_lich_rest_ingest(cfg, monkeypatch):
    from vnstock import config
    from vnstock.rest_ingest import JsonState, Scheduler

    at = lambda h, m: dt.datetime(2026, 11, 30, h, m, tzinfo=TZ).astimezone(dt.UTC)  # noqa: E731  (thứ Hai)
    monkeypatch.setenv("DNSE_API_KEY", "k")
    monkeypatch.setenv("DNSE_API_SECRET", "s")
    keyed = config.load()
    assert Scheduler(keyed, None, JsonState("/tmp/x.json"), clock=lambda: at(7, 0)).due() == []
    assert Scheduler(keyed, None, JsonState("/tmp/x.json"), clock=lambda: at(8, 5)).due() == ["refs"]
    assert Scheduler(keyed, None, JsonState("/tmp/x.json"), clock=lambda: at(15, 6)).due() == ["refs", "close"]
    assert Scheduler(cfg, None, JsonState("/tmp/x.json"), clock=lambda: at(15, 6)).due() == []  # không có khóa


def test_webhdfs_hai_buoc_ghi_tam_roi_doi_ten():
    import http.server
    import threading
    from urllib.parse import parse_qs, urlparse

    from vnstock.lake import WebHdfsLake

    files, log = {}, []

    class H(http.server.BaseHTTPRequestHandler):
        def _reply(self, code, body=b"", headers=None):
            self.send_response(code)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

        def do_PUT(self):
            u = urlparse(self.path)
            q, path = parse_qs(u.query), u.path.replace("/webhdfs/v1", "")
            op = q["op"][0]
            log.append((op, "datanode" in q))
            data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if op == "MKDIRS":
                self._reply(200, b'{"boolean": true}')
            elif op == "CREATE" and "datanode" not in q:  # namenode chuyển hướng sang datanode
                self._reply(
                    307, headers={"Location": f"http://127.0.0.1:{self.server.server_port}{self.path}&datanode=1"}
                )
            elif op == "CREATE":
                files[path] = data
                self._reply(201)
            elif op == "RENAME":
                files[q["destination"][0]] = files.pop(path)
                self._reply(200, b'{"boolean": true}')

        def do_DELETE(self):
            self._reply(200, b'{"boolean": false}')

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    lake = WebHdfsLake(f"http://127.0.0.1:{srv.server_port}", "/lake", user="root")
    final = lake.write("master/dnse.tick/dt=2026-11-30/part-0-1-2.parquet", b"PAR1...")
    srv.shutdown()
    assert final == "/lake/master/dnse.tick/dt=2026-11-30/part-0-1-2.parquet" and files == {final: b"PAR1..."}
    assert (
        ("CREATE", False) in log and ("CREATE", True) in log and log[-1] == ("RENAME", False)
    )  # không để lại file tạm
