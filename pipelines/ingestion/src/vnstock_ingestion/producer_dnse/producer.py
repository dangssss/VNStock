"""DNSE OpenAPI WebSocket → Kafka bronze topics (dnse.tick/quote/index/foreign/expected/session.v1).

- Dynamic symbol set (watchlist ∪ baskets ∪ top lists ∪ extra), recomputed every ``refresh_seconds``; only the
  difference is (un)subscribed — no restart needed.
- Sharding: the server allows 200 streams (channel × symbol) per connection and 10 connections per user.
  Symbols are "sticky" to their connection so a changed set does not resubscribe everything.
- Per-symbol channels and DNSE type → dataset routes come from configs (``dnse.*``); topics come from the dataset
  contracts. Every record is validated by ``ContractRouter``; invalid ones go to ``ops.deadletter.v1``.
- Ticks carry the day's reference/ceiling/floor price (security_definition, REST /price/{sym}/secdef).
- Ops alerts → Slack #stock-ops: auth failure, server errors, unhandled messages, no ticks during trading hours.

Protocol per docs + official SDK, verified live 25/11/2026: the server confirms *.msgpack channels even when json
is requested; index and session channels must NOT carry "symbols". foreign/expected_price/session added 30/11/2026
(payloads captured live; ohlc_closed stays off — same bars as REST).
Ported from archive/v1-poc:pipeline/producer_dnse.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import websockets

from vnstock_common import market_calendar
from vnstock_common.kafka_io import ContractRouter
from vnstock_common.slack import ops_alert
from vnstock_ingestion.dnse_client import RestClient, decode, pick_secdef, sign
from vnstock_ingestion.producer_dnse.messages import TICK_TYPES, to_bronze
from vnstock_ingestion.producer_dnse.symbols import SymbolSource

log = logging.getLogger(__name__)
CONTROL_ACTIONS = ("subscribed", "unsubscribed", "pong", "welcome")


class AuthError(Exception):
    pass


@dataclass
class DnseConfig:
    ws_url: str
    api_key: str
    api_secret: str
    board: str = "G1"
    stream_budget: int = 190
    max_connections: int = 10
    refresh_seconds: int = 60
    no_tick_alert_seconds: int = 120
    ops_cooldown_seconds: int = 1800
    per_symbol_channels: list[str] = field(default_factory=lambda: ["tick.G1.json"])
    index_channel: str = "market_index.{index}.json"
    indexes: list[str] = field(default_factory=list)
    session_channel: str = "session.{market}.{board}.json"
    session_markets: list[str] = field(default_factory=list)
    routes: dict[str, str] = field(default_factory=dict)
    internal_types: list[str] = field(default_factory=list)

    @classmethod
    def from_settings(cls, settings: dict, api_key: str, api_secret: str) -> DnseConfig:
        d = settings["dnse"]
        keys = ("board", "stream_budget", "max_connections", "refresh_seconds", "no_tick_alert_seconds")
        keys += ("ops_cooldown_seconds", "per_symbol_channels", "index_channel", "routes", "internal_types")
        keys += ("session_channel", "session_markets")
        return cls(
            ws_url=d["ws_url"],
            api_key=api_key,
            api_secret=api_secret,
            indexes=list(settings["market"]["indexes"]),
            **{k: d[k] for k in keys if k in d},
        )

    def global_channels(self) -> list[dict]:
        """Channels that are not per symbol — subscribed on connection 0 only, WITHOUT "symbols"."""
        out = [{"name": self.index_channel.format(index=idx)} for idx in self.indexes]
        out += [{"name": self.session_channel.format(market=m, board=self.board)} for m in self.session_markets]
        return out

    def capacity(self, shard_idx: int) -> int:
        budget = self.stream_budget - (len(self.global_channels()) if shard_idx == 0 else 0)
        return max(budget // len(self.per_symbol_channels), 0)


def assign(cfg: DnseConfig, current: list[set[str]], desired: list[str]) -> tuple[list[set[str]], list[str]]:
    """Place symbols on connections keeping existing placements. Returns (layout, symbols dropped for lack of room)."""
    want = set(desired)
    shards = [set(s) & want for s in current]
    placed = set().union(*shards) if shards else set()
    dropped = []
    for sym in desired:  # priority order
        if sym in placed:
            continue
        slot = next((i for i, s in enumerate(shards) if len(s) < cfg.capacity(i)), None)
        if slot is None and len(shards) < cfg.max_connections:
            shards.append(set())
            slot = len(shards) - 1
        if slot is None:
            dropped.append(sym)
            continue
        shards[slot].add(sym)
        placed.add(sym)
    while len(shards) > 1 and not shards[-1]:  # drop empty trailing connections
        shards.pop()
    return shards, dropped


class Ops:
    """Ops alerts to #stock-ops, each key at most once per cooldown."""

    def __init__(self, cooldown: int) -> None:
        self.cooldown = cooldown
        self.last: dict[str, float] = {}

    async def alert(self, key: str, title: str, **fields: Any) -> None:
        log.warning("OPS %s: %s %s", key, title, fields)
        if time.time() - self.last.get(key, 0) < self.cooldown:
            return
        self.last[key] = time.time()
        await asyncio.to_thread(ops_alert, f"⚠️ DNSE producer: {title}", **fields)


class RefCache:
    """Reference/ceiling/floor price per symbol for today: REST /price/{sym}/secdef + security_definition channel."""

    def __init__(self, rest: RestClient | None, board: str) -> None:
        self.rest, self.board = rest, board
        self.data: dict[str, dict] = {}
        self.day: dict[str, str] = {}

    def get(self, sym: str) -> dict | None:
        return self.data.get(sym) if self.day.get(sym) == market_calendar.now_vn().date().isoformat() else None

    def put(self, sym: str, rec: dict) -> None:
        self.data[sym] = {k: rec.get(k) for k in ("basicPrice", "ceilingPrice", "floorPrice")}
        self.day[sym] = market_calendar.now_vn().date().isoformat()

    async def load(self, symbols: list[str]) -> None:
        if self.rest is None:
            return
        for sym in symbols:
            if self.get(sym):
                continue
            status, body = await asyncio.to_thread(self.rest.get, f"/price/{sym}/secdef", {"boardId": self.board})
            rec = pick_secdef(body, self.board, market_calendar.now_vn().date()) if status == 200 else None
            if rec:
                self.put(sym, rec)
            else:
                log.warning("secdef %s unavailable (HTTP %s)", sym, status)


class Shard:
    def __init__(self, idx: int, hub: Hub) -> None:
        self.idx, self.hub = idx, hub
        self.symbols: set[str] = set()
        self.subscribed: set[str] = set()
        self.ws: Any = None
        self.task: asyncio.Task | None = None

    async def sync(self) -> None:
        """Make the server-side subscription equal self.symbols (sends the full list: correct either way)."""
        if self.ws is None:
            return
        channels = self.hub.cfg.per_symbol_channels
        desired, removed = set(self.symbols), self.subscribed - self.symbols
        if removed:
            payload = [{"name": c, "symbols": sorted(removed)} for c in channels]
            await self.ws.send(json.dumps({"action": "unsubscribe", "channels": payload}))
        if desired and desired != self.subscribed:
            payload = [{"name": c, "symbols": sorted(desired)} for c in channels]
            await self.ws.send(json.dumps({"action": "subscribe", "channels": payload}))
        if desired != self.subscribed:
            added = len(desired - self.subscribed)
            log.info("shard %d: %d symbols (+%d −%d)", self.idx, len(desired), added, len(removed))
        self.subscribed = desired

    async def run(self) -> None:
        backoff = 1
        while not self.hub.stop.is_set():
            try:
                await self._session()
                backoff = 1
            except AuthError as e:
                await self.hub.ops.alert("auth", "DNSE authentication failed — stopping producer", error=e)
                self.hub.stop.set()
            except (OSError, websockets.WebSocketException, TimeoutError) as e:
                log.warning("shard %d connection lost (%s), retry in %ss", self.idx, e, backoff)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.hub.stop.wait(), backoff)
                backoff = min(backoff * 2, 60)
            finally:
                self.ws, self.subscribed = None, set()

    async def _session(self) -> None:
        cfg = self.hub.cfg
        url = f"{cfg.ws_url}/v1/stream?encoding=json"
        async with websockets.connect(url, ping_interval=25, ping_timeout=60, max_size=2**23) as ws:
            welcome = decode(await asyncio.wait_for(ws.recv(), 10))
            ts, nonce = int(time.time()), str(int(time.time() * 1_000_000))
            auth = {"action": "auth", "api_key": cfg.api_key, "timestamp": ts, "nonce": nonce}
            auth["signature"] = sign(cfg.api_key, cfg.api_secret, ts, nonce)
            await ws.send(json.dumps(auth))
            resp = decode(await asyncio.wait_for(ws.recv(), 10))
            if resp.get("action") != "auth_success":
                raise AuthError(resp.get("message") or resp)
            log.info("shard %d connected (session %s)", self.idx, welcome.get("session_id") or welcome.get("sid"))
            self.ws, self.subscribed = ws, set()
            if self.idx == 0 and cfg.global_channels():
                await ws.send(json.dumps({"action": "subscribe", "channels": cfg.global_channels()}))
            await self.sync()
            while not self.hub.stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), 1)
                except TimeoutError:
                    continue
                data = decode(raw)
                if not isinstance(data, dict):
                    await self.hub.ops.alert("non-dict", "message is not an object", sample=str(data)[:200])
                    continue
                if await self.hub.handle(self, data) == "reconnect":
                    return


class Hub:
    def __init__(self, cfg: DnseConfig, router: ContractRouter, symbols: SymbolSource, rest: RestClient | None):
        self.cfg, self.router, self.symbol_source = cfg, router, symbols
        self.stop = asyncio.Event()
        self.ops, self.refs = Ops(cfg.ops_cooldown_seconds), RefCache(rest, cfg.board)
        self.shards: list[Shard] = []
        self.last_report = time.time()
        self.last_tick = time.time()
        self.seen: set[str] = set()

    async def handle(self, shard: Shard, data: dict) -> str | None:
        action = data.get("action") or data.get("a")
        msg_type = data.get("T")
        if action == "ping":
            await shard.ws.send(json.dumps({"action": "pong"}))
        elif action == "connection_expired":
            log.info("shard %d: connection_expired (8h) → reconnect", shard.idx)
            return "reconnect"
        elif action == "error":
            await self.ops.alert(
                f"err-{data.get('code')}",
                f"server error on connection {shard.idx}",
                code=data.get("code"),
                message=data.get("message"),
            )
        elif action in CONTROL_ACTIONS:
            pass
        elif msg_type in self.cfg.internal_types:
            today = market_calendar.now_vn().date()
            if msg_type == "sd" and data.get("symbol") and pick_secdef([data], self.cfg.board, today):
                self.refs.put(data["symbol"], data)  # only today's secdef
        elif (dataset := self.cfg.routes.get(msg_type)) is not None:
            ref = self.refs.get(data.get("symbol", "")) if msg_type in TICK_TYPES else None
            key, record = to_bronze(data, dataset, ref)
            self.router.send(dataset, key, record)
            if msg_type in TICK_TYPES:
                self.last_tick = time.time()
            if msg_type not in self.seen:  # first sample of each type, to compare with the contract
                self.seen.add(msg_type)
                log.info("first %s message: %s", msg_type, str(data)[:400])
        else:
            key = str(msg_type or action or sorted(data)[:5])
            await self.ops.alert(f"unhandled-{key}", "unhandled message", type=key, sample=str(data)[:300])
        if time.time() - self.last_report > 30:
            counts = self.router.take_counts()
            if counts["sent"] or counts["rejected"]:
                log.info("kafka throughput (30s): %s", counts)
            self.last_report = time.time()
        return None

    async def refresh(self) -> None:
        """Recompute the symbol set, re-shard, (un)subscribe the difference."""
        try:
            ordered = await asyncio.to_thread(self.symbol_source.tracked)
        except Exception as e:
            await self.ops.alert("symbols", "cannot compute tracked symbols — keeping the old set", error=e)
            return
        desired = [s for s, _ in ordered]
        layout, dropped = assign(self.cfg, [sh.symbols for sh in self.shards], desired)
        if dropped:
            await self.ops.alert(
                "capacity",
                f"over capacity of {self.cfg.max_connections} connections — dropped {len(dropped)} symbols",
                dropped=",".join(dropped[:30]),
            )
        await self.refs.load(desired)
        for i, syms in enumerate(layout):
            if i >= len(self.shards):
                self.shards.append(Shard(i, self))
            sh = self.shards[i]
            sh.symbols = syms
            if sh.task is None:
                sh.task = asyncio.create_task(sh.run())
            else:
                await sh.sync()
        for sh in self.shards[len(layout) :]:  # surplus connections: unsubscribe everything, keep connection
            sh.symbols = set()
            await sh.sync()
        sources: dict[str, int] = {}
        for _, src in ordered:
            sources[src] = sources.get(src, 0) + 1
        log.info("tracking %d symbols on %d connection(s) %s", len(desired), len(layout), sources)

    async def watchdog(self) -> None:
        while not self.stop.is_set():
            await asyncio.sleep(30)
            silent = time.time() - self.last_tick
            if market_calendar.is_trading_time() and silent > self.cfg.no_tick_alert_seconds:
                last = datetime.fromtimestamp(self.last_tick).isoformat(timespec="seconds")
                await self.ops.alert(
                    "no-tick", f"no tick for > {self.cfg.no_tick_alert_seconds}s in session", last=last
                )

    async def run(self) -> None:
        await self.refresh()
        wd = asyncio.create_task(self.watchdog())
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self.stop.wait(), self.cfg.refresh_seconds)
            except TimeoutError:
                await self.refresh()
        wd.cancel()
        await asyncio.gather(*(sh.task for sh in self.shards if sh.task), return_exceptions=True)
