# ruff: noqa: E501 — Slack message templates ported verbatim from v1 (Vietnamese text)
"""Alert notifier (PRD-03 AL-21, AL-32..36) — port of archive/v1-poc:pipeline/notifier.py.

``alerts.fired.v1`` (gold.alerts_fired) → Slack by the record's ``channel`` (#stock-alerts / #stock-ops); delivery status
in Mongo ``app.alerts`` (the engine inserted the document first). ``ops.deadletter.v1`` → one #stock-ops message per
source topic per ``deadletter_window_s`` (count + first errors) — every producer dead-letters there in v2.

- AL-36 rate limit: ≥ 1/max_msgs_per_s seconds between two posts on a channel (HTTP 429 handled by vnstock_common.slack).
- AL-32 grouping: the FIRST alert of a rule (same direction) goes at once (latency ≤ 10 s, AL-35); other symbols
  matching the same rule within ``group_window_s`` are held and sent together when the window closes.
- AL-33 quiet hours (news, events, results only): not sent then, one summary when the quiet hours end.
- AL-34 digest at 15:30 on trading days: VNINDEX, top movers, watchlist, today's alerts.
- Status in app.alerts: sent (sent_at, latency_s = sent_at − event_time, AL-35) / held / quiet / quiet_sent / failed /
  dashboard_only (rule not routed to Slack, or no webhook). On restart: held/queued alerts ≤ 10 min old are sent.
Group window, quiet hours and rate come from the AlertRuleSet ``defaults`` (contracts/rules/alerts/default.yaml).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from typing import Any
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)
VN = ZoneInfo("Asia/Ho_Chi_Minh")
QUIET_TYPES = {"news_mention", "important_news", "corp_event", "business_result"}
GROUPABLE = {"pct_change", "ceiling_floor", "volume_spike", "fast_move", "foreign_net", "price_above", "price_below"}
LABEL = {"pct_change": "vượt ngưỡng ±%", "ceiling_floor": "chạm trần/sàn", "volume_spike": "KL đột biến",
         "fast_move": "biến động nhanh", "foreign_net": "khối ngoại ròng lớn", "price_above": "vượt ngưỡng giá",
         "price_below": "xuống dưới ngưỡng giá"}  # fmt: skip
VARIANT_ICON = {"up": "🔺", "down": "🔻", "ceiling": "🟣", "floor": "🔵", "fast_up": "⚡", "fast_down": "⚡",
                "buy": "🌏", "sell": "🌏", "spike": "📊", "above": "⬆️", "below": "⬇️"}  # fmt: skip
VARIANT_WORD = {"up": "tăng", "down": "giảm", "ceiling": "trần", "floor": "sàn", "fast_up": "tăng", "fast_down": "giảm",
                "buy": "mua", "sell": "bán"}  # fmt: skip
SLACK_CHANNEL = {"slack_alerts": "alerts", "slack_ops": "ops"}


@dataclass
class NotifierConfig:
    group_id: str = "alert-notifier"
    group_window_s: float = 60
    quiet_hours: str = "22:00-07:00"
    max_msgs_per_s: float = 1.0
    digest_at: str = "15:30"
    digest_latest: str = "18:00"  # started later than this → skip today's digest, no evening spam
    deadletter_window_s: float = 300
    dashboard_url: str = "http://localhost:8501"
    recover_minutes: int = 10

    @classmethod
    def from_settings(cls, settings: dict, ruleset_defaults: dict | None = None) -> NotifierConfig:
        cfg = dict(settings.get("notifier") or {})
        d = ruleset_defaults or {}
        cfg.setdefault("group_window_s", d.get("group_window_s", 60))
        cfg.setdefault("quiet_hours", d.get("quiet_hours", "22:00-07:00"))
        cfg.setdefault("max_msgs_per_s", d.get("max_msgs_per_s", 1.0))
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})


def vn(x: float | None, dec: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:,.{dec}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_vol(x: float | None) -> str:
    if not x:
        return "—"
    for div, unit in ((1e9, " tỷ"), (1e6, "tr"), (1e3, "ng")):
        if abs(x) >= div:
            return vn(x / div, 1) + unit
    return vn(x, 0)


class RateLimiter:
    """Minimum gap between two posts on the same Slack channel."""

    def __init__(
        self, interval: float, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self.interval, self.clock, self.sleep, self.last = interval, clock, sleep, {}

    def wait(self, channel: str) -> None:
        prev = self.last.get(channel)
        if prev is not None and (gap := self.interval - (self.clock() - prev)) > 0:
            self.sleep(gap)
        self.last[channel] = self.clock()


class Grouper:
    """AL-32. ``add`` → batches to send NOW; ``due`` → held batches whose window closed. A batch = list of alerts."""

    def __init__(self, window: float) -> None:
        self.window, self.open = window, {}

    @staticmethod
    def key(a: dict) -> tuple:
        return a.get("rule_id"), a.get("type"), a.get("variant")

    def add(self, a: dict, now: float) -> list[list[dict]]:
        if a.get("type") not in GROUPABLE:
            return [[a]]
        k = self.key(a)
        g = self.open.get(k)
        if g and now < g["until"]:
            g["items"].append(a)
            return []
        out = [g["items"]] if g and g["items"] else []
        self.open[k] = {"until": now + self.window, "items": []}
        return [*out, [a]]

    def due(self, now: float) -> list[list[dict]]:
        out = []
        for k in [k for k, g in self.open.items() if now >= g["until"]]:
            if items := self.open.pop(k)["items"]:
                out.append(items)
        return out


def in_quiet(now_vn: datetime, spec: str) -> bool:
    if not spec:
        return False
    a, b = (dtime.fromisoformat(x.strip()) for x in spec.split("-"))
    t = now_vn.astimezone(VN).time().replace(tzinfo=None)
    return (a <= t or t < b) if a > b else (a <= t < b)


def link(a: dict, dashboard: str) -> str | None:
    if a.get("type") in QUIET_TYPES:
        return (a.get("fields") or {}).get("Link") or None
    if a.get("type") in ("index_move", "breadth_down"):
        return dashboard
    return f"{dashboard}/symbol?s={a['symbol']}" if a.get("symbol") else None


def group_message(items: list[dict], dashboard: str) -> tuple[str, dict, str]:
    """One message for several symbols of the same rule: title + one line per symbol (≤ 10 Block Kit fields)."""
    a0 = items[0]
    v = a0.get("variant") or ""
    title = f"{VARIANT_ICON.get(v, '🔔')} {len(items)} mã {LABEL.get(a0['type'], a0['type'])}" + (
        f" ({VARIANT_WORD[v]})" if v in VARIANT_WORD else ""
    )
    fields = {}
    for a in items[:10]:
        f = a.get("fields") or {}
        move = next((x for k, x in f.items() if k.startswith("Biến động")), None)
        fields[a.get("symbol") or "?"] = " · ".join(
            x for x in (f.get("Giá"), f.get("%"), move, f.get("KL"), f.get("Lúc")) if x and x != "—"
        )
    if len(items) > 10:
        title += f" — hiện 10/{len(items)}"
    return title, fields, f"{dashboard}/alerts"


def build_quiet_summary(items: list[dict], spec: str) -> tuple[str, dict]:
    fields = {}
    for a in items[:10]:
        t = _aware(a.get("event_time"))
        who = ", ".join(a.get("symbols") or [])
        fields[f"{t.astimezone(VN):%H:%M} · {who}" if t else who] = a["title"][:200]
    more = f" — hiện 10/{len(items)}" if len(items) > 10 else ""
    return f"🌙 {len(items)} tin trong giờ im lặng ({spec}){more}", fields


def build_digest(rt: Any, app: Any, day: date) -> tuple[str, dict]:
    """AL-34 from serving_rt.rt_index / rt_symbols and app.watchlists / app.alerts."""
    start = datetime.combine(day, dtime(0), VN).astimezone(UTC)
    fields = {}
    idx = rt["rt_index"].find_one({"_id": "VNINDEX"}) or {}
    if idx.get("day") == day.isoformat():
        b = idx.get("breadth") or {}
        pct = idx.get("pct")
        fields["VNINDEX"] = (
            f"{vn(idx.get('value'))} ({'+' if (pct or 0) > 0 else ''}{vn(pct)}%) · {b.get('up') or 0}↑ {b.get('down') or 0}↓ {b.get('flat') or 0}="
        )
    rows = [
        r
        for r in rt["rt_symbols"].find({"ts": {"$gte": start}, "pct_change": {"$ne": None}})
        if (r.get("total_value_vnd") or 0) >= 1e9
    ]
    rows.sort(key=lambda r: r["pct_change"])

    def fmt(rs: list[dict]) -> str:
        return ", ".join(f"{r['_id']} {'+' if r['pct_change'] > 0 else ''}{vn(r['pct_change'], 1)}%" for r in rs) or "—"

    fields["Tăng mạnh"] = fmt(rows[::-1][:5])
    fields["Giảm mạnh"] = fmt(rows[:5])
    wl = sorted({s for w in app["watchlists"].find({}, {"symbols": 1}) for s in w.get("symbols") or []})
    if wl:
        mine = [
            r
            for r in rt["rt_symbols"].find({"_id": {"$in": wl}, "ts": {"$gte": start}})
            if r.get("pct_change") is not None
        ]
        mine.sort(key=lambda r: -abs(r["pct_change"]))
        vol = sum(r.get("total_volume_shares") or 0 for r in mine)
        fields[f"Watchlist ({len(wl)} mã)"] = fmt(mine[:8]) + (f" · KL {fmt_vol(vol)}" if mine else "")
    counts: dict[str, int] = {}
    for a in app["alerts"].find({"fired_at": {"$gte": start}}, {"code": 1}):
        counts[a.get("code")] = counts.get(a.get("code"), 0) + 1
    fields["Alert hôm nay"] = (
        " · ".join(f"{k} ×{v}" for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))) or "không có"
    )
    return f"🗓️ Tổng hợp phiên {day:%d/%m/%Y}", fields


def _aware(v: Any) -> datetime | None:
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=UTC)
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


class DeadletterDigest:
    """ops.deadletter.v1 → per source topic: count + first errors, flushed every ``window`` seconds."""

    def __init__(self, window: float) -> None:
        self.window, self.open, self.since = window, {}, None

    def add(self, d: dict, now: float) -> None:
        key = (d.get("source_topic") or "?", d.get("producer") or "?")
        g = self.open.setdefault(key, {"n": 0, "errors": []})
        g["n"] += 1
        if len(g["errors"]) < 3:
            g["errors"].append("; ".join(str(e) for e in (d.get("errors") or [])[:2])[:300])
        self.since = self.since or now

    def due(self, now: float, force: bool = False) -> list[tuple[str, dict]]:
        if not self.open or (not force and now - (self.since or now) < self.window):
            return []
        out = []
        for (topic, producer), g in sorted(self.open.items()):
            fields = {"Producer": producer, "Số bản ghi": str(g["n"])} | {
                f"Lỗi {i + 1}": e for i, e in enumerate(g["errors"])
            }
            out.append((f"🧯 {g['n']} bản ghi vào deadletter từ {topic}", fields))
        self.open, self.since = {}, None
        return out


class Notifier:
    def __init__(
        self,
        app: Any,
        rt: Any,
        cfg: NotifierConfig,
        post: Callable[..., None],
        has_webhook: Callable[[str], bool],
        clock: Callable[[], float] = time.monotonic,
        is_trading_day: Callable[[date], bool] = lambda d: d.weekday() < 5,
    ) -> None:
        self.app, self.rt, self.cfg, self.post_fn, self.has_webhook = app, rt, cfg, post, has_webhook
        self.clock, self.is_trading_day = clock, is_trading_day
        self.limiter = RateLimiter(1 / cfg.max_msgs_per_s if cfg.max_msgs_per_s else 1.0)
        self.grouper = Grouper(cfg.group_window_s)
        self.deadletters = DeadletterDigest(cfg.deadletter_window_s)
        self.last_failure_alert = float("-inf")

    def _status(self, ids: list[str], status: str, **extra: Any) -> None:
        self.app["alerts"].update_many({"_id": {"$in": ids}}, {"$set": {"status": status, **extra}})

    def _post(self, channel: str, title: str, fields: dict | None, url: str | None, note: str | None) -> bool:
        self.limiter.wait(channel)
        try:
            self.post_fn(channel, title, fields=fields, url=url, note=note)
            return True
        except Exception as e:  # Slack down / bad webhook: alerts stay on the dashboard
            log.error("Slack send failed (%s): %s", channel, e)
            if channel != "ops" and self.clock() - self.last_failure_alert > 600 and self.has_webhook("ops"):
                self.last_failure_alert = self.clock()
                try:
                    self.post_fn("ops", "⚠️ notifier không gửi được Slack", fields={"error": str(e)[:300]})
                except Exception as e2:  # noqa: BLE001
                    log.error("ops alert failed too: %s", e2)
            return False

    def channel_of(self, a: dict) -> str | None:
        for c in a.get("channel") or []:
            if (slack := SLACK_CHANNEL.get(c)) and self.has_webhook(slack):
                return slack
        return None

    def send_batch(self, items: list[dict]) -> None:
        channel = self.channel_of(items[0]) or "alerts"
        if len(items) == 1:
            a = items[0]
            fields = {k: v for k, v in (a.get("fields") or {}).items() if k != "Link"}
            ok = self._post(channel, a["title"], fields, link(a, self.cfg.dashboard_url), a.get("code"))
        else:
            title, fields, url = group_message(items, self.cfg.dashboard_url)
            ok = self._post(channel, title, fields, url, f"{items[0].get('code')} · gom {len(items)} alert (AL-32)")
        ids = [a["alert_id"] for a in items]
        if not ok:
            self._status(ids, "failed")
            return
        now = datetime.now(UTC)
        for a in items:
            ev = _aware(a.get("event_time")) or now
            self.app["alerts"].update_one(
                {"_id": a["alert_id"]},
                {
                    "$set": {
                        "status": "sent",
                        "sent_at": now,
                        "latency_s": round((now - ev).total_seconds(), 2),
                        "grouped": len(items) > 1,
                    }
                },
            )

    def handle(self, a: dict, now_vn: datetime) -> None:
        cur = self.app["alerts"].find_one({"_id": a["alert_id"]}, {"status": 1})
        if cur and cur.get("status") in ("sent", "quiet", "quiet_sent", "dashboard_only"):
            return  # redelivered after a restart
        if self.channel_of(a) is None:
            self._status([a["alert_id"]], "dashboard_only")
            return
        if a.get("type") in QUIET_TYPES and in_quiet(now_vn, self.cfg.quiet_hours):
            self._status([a["alert_id"]], "quiet")
            return
        batches = self.grouper.add(a, self.clock())
        if not batches:
            self._status([a["alert_id"]], "held")
        for b in batches:
            self.send_batch(b)

    def on_deadletter(self, d: dict) -> None:
        self.deadletters.add(d, self.clock())

    def flush_due(self, force: bool = False) -> None:
        for b in self.grouper.due(float("inf") if force else self.clock()):
            self.send_batch(b)
        for title, fields in self.deadletters.due(self.clock(), force):
            if self.has_webhook("ops"):
                self._post("ops", title, fields, None, "ops.deadletter.v1")
            else:
                log.warning("%s %s", title, fields)

    def recover(self) -> int:
        """Alerts held/queued when the process stopped → send them (grouped by rule); older ones stay on the dashboard."""
        since = datetime.now(UTC) - timedelta(minutes=self.cfg.recover_minutes)
        pending = list(self.app["alerts"].find({"status": {"$in": ["held", "queued"]}, "fired_at": {"$gte": since}}))
        groups: dict = {}
        for a in pending:
            a.setdefault("alert_id", a["_id"])
            if self.channel_of(a) is None:
                self._status([a["alert_id"]], "dashboard_only")
                continue
            groups.setdefault(Grouper.key(a) if a.get("type") in GROUPABLE else a["alert_id"], []).append(a)
        for items in groups.values():
            self.send_batch(items)
        return len(pending)

    def scheduled(self, now_vn: datetime) -> None:
        state = self.app["notifier_state"]
        today = now_vn.date()
        done = (state.find_one({"_id": "digest"}) or {}).get("day")
        t = now_vn.time().replace(tzinfo=None)
        if (
            self.is_trading_day(today)
            and dtime.fromisoformat(self.cfg.digest_at) <= t < dtime.fromisoformat(self.cfg.digest_latest)
            and done != today.isoformat()
        ):
            state.update_one(
                {"_id": "digest"}, {"$set": {"day": today.isoformat(), "at": datetime.now(UTC)}}, upsert=True
            )
            title, fields = build_digest(self.rt, self.app, today)
            if self.has_webhook("alerts"):
                self._post("alerts", title, fields, self.cfg.dashboard_url, "AL-34")
            log.info("digest %s: %s", today, fields)
        if self.cfg.quiet_hours and not in_quiet(now_vn, self.cfg.quiet_hours):
            items = list(self.app["alerts"].find({"status": "quiet"}).sort("event_time", 1))
            if items and self.has_webhook("alerts"):
                title, fields = build_quiet_summary(items, self.cfg.quiet_hours)
                if self._post("alerts", title, fields, f"{self.cfg.dashboard_url}/alerts", "AL-33"):
                    self._status([a["_id"] for a in items], "quiet_sent", sent_at=datetime.now(UTC))
