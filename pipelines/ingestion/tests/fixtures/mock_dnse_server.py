"""Mock DNSE WebSocket server — ONLY for testing without an API key (data is fake).

Follows the real protocol: welcome → HMAC auth check → subscribed → T-typed messages (t, q, mi, sd, f, e, s) + pings.
Shapes of f/e/s copied from payloads captured 30/11/2026 (transactTime 'HHMMSSmmm' UTC, money in VND for f).

    uv run python pipelines/ingestion/tests/fixtures/mock_dnse_server.py          # ws://localhost:8765
    VNSTOCK__DNSE__WS_URL=ws://localhost:8765 DNSE_API_KEY=test DNSE_API_SECRET=test \\
      VNSTOCK__KAFKA__BOOTSTRAP=127.0.0.1:9094 uv run python -m vnstock_ingestion.producer_dnse

Remember to clean mock data out of the topics/lake afterwards. Ported from archive/v1-poc:pipeline/dev/.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from datetime import UTC, datetime, timedelta, timezone

import websockets

from vnstock_ingestion.dnse_client import sign

KEY, SECRET = "test", "test"
PRICES = {"FPT": 130.0, "HPG": 27.0, "VCB": 62.0}
VN = timezone(timedelta(hours=7))


def now_time() -> dict:
    t = time.time()
    return {"Seconds": int(t), "Nanos": int((t % 1) * 1e9)}


async def handler(ws, interval: float = 0.5) -> None:
    await ws.send(json.dumps({"action": "welcome", "session_id": "mock-session"}))
    auth = json.loads(await ws.recv())
    expected = sign(auth.get("api_key", ""), SECRET, auth.get("timestamp", 0), auth.get("nonce", ""))
    if auth.get("signature") != expected or auth.get("api_key") != KEY:
        await ws.send(json.dumps({"action": "error", "code": "AUTH_FAILED", "message": "invalid signature"}))
        await ws.close(1008)
        return
    await ws.send(json.dumps({"action": "auth_success", "user_id": "mock"}))

    async def acks():
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("action") in ("subscribe", "unsubscribe"):
                await ws.send(
                    json.dumps({"action": msg["action"] + "d", "channels": [c["name"] for c in msg["channels"]]})
                )

    ack_task = asyncio.create_task(acks())
    today = datetime.now(VN).strftime("%Y-%m-%d 08:00:10.000")
    for s, p in PRICES.items():
        ref = {"basicPrice": p, "ceilingPrice": round(p * 1.07, 2), "floorPrice": round(p * 0.93, 2)}
        await ws.send(json.dumps({"T": "sd", "boardId": "G1", "symbol": s, "time": today, **ref}))
    sent = now_time()
    await ws.send(
        json.dumps(
            {
                "T": "s",
                "boardId": "G1",
                "boardIdOriginal": "G1",
                "eventId": "BC1",
                "marketId": "STO",
                "tradingSessionId": "30",
                "tscProdGrpId": "STO",
                "sendingTime": sent,
                "multicastReceiveTime": {"Seconds": sent["Seconds"] - 34, "Nanos": 0},
            }
        )
    )
    vol = dict.fromkeys(PRICES, 0)
    i = 0
    try:
        while True:
            for s, p in PRICES.items():
                p = round(round(p * (1 + random.gauss(0, 0.003)) / 0.05) * 0.05, 2)  # noqa: S311
                PRICES[s] = p
                q = random.randint(1, 50) * 10  # noqa: S311
                vol[s] += q
                tick = {"T": "t", "marketId": "STO", "boardId": "G1", "symbol": s, "matchPrice": p}
                tick |= {"matchQtty": q, "totalVolumeTraded": vol[s], "time": now_time()}
                await ws.send(json.dumps(tick))
                book = [{"price": round(p - 0.05 * k, 2), "qtty": 100 * k} for k in (1, 2, 3)]
                ask = [{"price": round(p + 0.05 * k, 2), "qtty": 90 * k} for k in (1, 2, 3)]
                quote = {"T": "q", "marketId": "STO", "boardId": "G1", "symbol": s, "bid": book, "offer": ask}
                await ws.send(json.dumps(quote | {"time": now_time()}))
                utc = datetime.now(UTC)
                foreign = {"T": "f", "marketId": "STO", "boardId": "G1", "symbol": s, "buyVolume": vol[s] * 3}
                foreign |= {"sellVolume": vol[s], "buyTradedAmount": int(vol[s] * 3 * p * 1000)}
                foreign |= {"sellTradedAmount": int(vol[s] * p * 1000), "tradingSessionId": "30"}
                foreign |= {"transactTime": utc.strftime("%H%M%S") + f"{utc.microsecond // 1000:03d}"}
                await ws.send(json.dumps(foreign | {"multicastReceiveTime": now_time()}))
                expected = {"T": "e", "marketId": "STO", "boardId": "G1", "symbol": s, "expectedTradePrice": p}
                expected |= {"expectedTradeQuantity": vol[s] // 10, "time": now_time()}
                await ws.send(json.dumps(expected))
            idx = {"T": "mi", "indexName": "VNINDEX", "valueIndexes": round(1250 + random.gauss(0, 2), 2)}  # noqa: S311
            idx |= {"changedRatio": 0.12, "totalVolumeTraded": 1_000_000 + i, "transactTime": int(time.time() * 1000)}
            await ws.send(json.dumps(idx))
            i += 1
            if i % 5 == 0:
                await ws.send(json.dumps({"action": "ping", "timestamp": int(time.time())}))
            await asyncio.sleep(interval)
    except websockets.ConnectionClosed:
        pass  # client went away
    finally:
        ack_task.cancel()


async def serve(port: int = 8765) -> None:
    async with websockets.serve(handler, "localhost", port):
        print(f"mock DNSE on ws://localhost:{port}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(serve())
