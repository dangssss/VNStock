# ruff: noqa: E501 — message templates ported verbatim from v1 (Vietnamese text), kept on one line each
"""Alert evaluation (PRD-03) — port of archive/v1-poc:pipeline/alerts.py ``Engine``. Pure: no I/O, testable.

Inputs are the v2 records: bronze ticks / foreign / index (DNSE units: price in thousand VND, tick quantity in lots of
10, foreign money in VND), silver.news_tagged, bronze.business_results, silver.corp_events.

Anti-spam (AL-30, AL-31): cooldown per (rule, symbol, direction) measured in EVENT time; the alert id is derived from
(rule, symbol, direction, cooldown window) so re-reading Kafka after a restart produces the same ids (Mongo ``_id``
rejects the duplicate). Day-cumulative numbers (foreign net, index %) fire per "level" (1×, 2×, 3× the threshold),
once per level per day — not every cooldown while the value sits above the threshold.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from vnstock_speed.alerts.rules import CODE, Rule, rules_for

VN = ZoneInfo("Asia/Ho_Chi_Minh")
TICK_LOT = 10  # bronze tick quantities are lots of 10 shares (same constant as streaming.transform)
TICK_MAX_LAG = timedelta(minutes=5)  # older ticks (backlog after a restart) do not fire price alerts
NEWS_MAX_LAG = timedelta(hours=6)
RESULT_MAX_AGE = timedelta(days=7)  # only results published within 7 days (not when history is loaded)
MIN_SESSION_FRACTION = 0.1  # AL-04: wait ~27 minutes into the session before judging volume
IMPORTANT_TOPICS = {"ket_qua_kinh_doanh": "KQKD", "co_tuc": "Cổ tức", "phat_hanh_tang_von": "Phát hành",
                    "giao_dich_noi_bo": "GD nội bộ", "xu_phat_canh_bao": "Xử phạt / cảnh báo"}  # fmt: skip
EVENT_WORD = {"cash_dividend": "GDKHQ cổ tức tiền", "stock_dividend": "GDKHQ cổ tức cổ phiếu",
              "bonus_shares": "GDKHQ thưởng cổ phiếu", "rights_issue": "GDKHQ quyền mua", "agm": "ĐHCĐ thường niên",
              "egm": "ĐHCĐ bất thường", "written_opinion": "Lấy ý kiến cổ đông (GDKHQ)"}  # fmt: skip


@dataclass
class Alert:
    alert_id: str
    rule: Rule
    symbol: str | None
    title: str
    fields: dict
    event_time: datetime
    variant: str = ""
    symbols: list = field(default_factory=list)
    severity: str | None = None  # None → the rule's

    def record(self, fired_at: datetime | None = None) -> dict:
        """gold.alerts_fired record."""
        return {
            "alert_id": self.alert_id,
            "rule_id": self.rule.id,
            "rule_name": self.rule.name,
            "type": self.rule.type,
            "code": CODE[self.rule.type],
            "symbol": self.symbol,
            "symbols": self.symbols or ([self.symbol] if self.symbol else []),
            "severity": self.severity or self.rule.severity,
            "channel": list(self.rule.channel),
            "variant": self.variant or None,
            "title": self.title,
            "fields": self.fields,
            "event_time": self.event_time.isoformat(),
            "fired_at": (fired_at or datetime.now(UTC)).isoformat(),
        }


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


def alert_id(*parts: object) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:24]  # noqa: S324


def parse_ts(v: object) -> datetime | None:
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=UTC)
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def _hhmm(ts: datetime) -> str:
    return ts.astimezone(VN).strftime("%H:%M")


def _signed(x: float, dec: int = 2) -> str:
    return ("+" if x > 0 else "") + vn(x, dec)


class Engine:
    """Holds cooldown state. ``last`` = {(rule id, symbol, direction): event time of the last alert}."""

    def __init__(self, rules=None, avg_vol=None, last=None) -> None:
        self.rules: dict[str, list[Rule]] = rules or {}
        self.avg_vol: dict[str, float] = avg_vol or {}  # gold.market_snapshot.avg_volume_20d (shares)
        self.last: dict[tuple, datetime] = last or {}
        self.levels: dict[tuple, int] = {}
        self.fired: set[str] = set()
        self.recent: dict[str, deque] = {}  # symbol → (ts, price) inside the longest fast_move window
        self.watch: set[str] = {s for s in self.rules if s != "*"}

    def set_rules(self, rules: dict[str, list[Rule]]) -> None:
        self.rules, self.watch = rules, {s for s in rules if s != "*"}

    def _fire(self, rule: Rule, sym: str, variant: str, ts: datetime, **kw) -> Alert | None:
        key = (rule.id, sym, variant)
        prev = self.last.get(key)
        if prev and (ts - prev).total_seconds() < rule.cooldown_s:
            return None
        self.last[key] = ts
        bucket = int(ts.timestamp() // rule.cooldown_s)
        return Alert(alert_id(rule.id, sym, variant, bucket), rule, sym, event_time=ts, variant=variant, **kw)

    def _fire_level(self, rule: Rule, sym: str, side: str, level: int, ts: datetime, **kw) -> Alert | None:
        if level < 1:
            return None
        day = ts.astimezone(VN).date().isoformat()
        key = (rule.id, sym, side, day)
        if level <= self.levels.get(key, 0):
            return None
        self.levels[key] = level
        return Alert(alert_id(rule.id, sym, side, day, level), rule, sym, event_time=ts, variant=side, **kw)

    def _fast_move(self, sym: str, ts: datetime, price: float, window_s: int) -> tuple[float, float]:
        """(% above the window's low, % below the window's high) — window in event time."""
        dq = self.recent.setdefault(sym, deque())
        dq.append((ts, price))
        while dq and (ts - dq[0][0]).total_seconds() > window_s:
            dq.popleft()
        lo, hi = min(p for _, p in dq), max(p for _, p in dq)
        return ((price / lo - 1) * 100 if lo else 0.0), ((price / hi - 1) * 100 if hi else 0.0)

    # ── ticks: AL-01..05 ──────────────────────────────────────────────
    def on_tick(self, t: dict, now: datetime, session_fraction: float = 1.0) -> list[Alert]:
        sym, price = t.get("symbol"), t.get("matchPrice")
        ts = parse_ts(t.get("time"))
        if not sym or price is None or ts is None or now - ts > TICK_MAX_LAG:
            return []
        ref, ceil, floor = t.get("ref_price"), t.get("ceiling_price"), t.get("floor_price")
        pct = round((price / ref - 1) * 100, 2) if ref else None
        vol = t["totalVolumeTraded"] * TICK_LOT if t.get("totalVolumeTraded") is not None else None
        rules = rules_for(self.rules, sym)
        fast_rules = [r for r in rules if r.type == "fast_move"]
        fast = self._fast_move(sym, ts, price, max(r.window_s for r in fast_rules)) if fast_rules else None
        base = {
            "Giá": vn(price),
            "%": f"{_signed(pct)}%" if pct is not None else "—",
            "KL": fmt_vol(vol),
            "Lúc": _hhmm(ts),
        }
        out = []
        for rule in rules:
            a = None
            if rule.type == "fast_move" and fast and rule.threshold and max(fast[0], -fast[1]) >= rule.threshold:
                up = fast[0] >= -fast[1]
                mv = fast[0] if up else fast[1]
                mins = rule.window_s // 60
                a = self._fire(rule, sym, "fast_up" if up else "fast_down", ts,
                               title=f"⚡ {sym} {_signed(mv, 1)}% trong {mins} phút ({vn(price)})",
                               fields={**base, f"Biến động {mins}′": f"{_signed(mv)}%"})  # fmt: skip
            elif rule.type == "pct_change" and pct is not None and rule.threshold and abs(pct) >= rule.threshold:
                up = pct > 0
                a = self._fire(rule, sym, "up" if up else "down", ts, fields=base,
                               title=f"{'🔺' if up else '🔻'} {sym} {_signed(pct, 1)}% ({vn(price)}) — "
                                     f"vượt ngưỡng ±{vn(rule.threshold, 1)}%")  # fmt: skip
            elif rule.type == "price_above" and rule.threshold is not None and price >= rule.threshold:
                a = self._fire(rule, sym, "above", ts, fields=base,
                               title=f"⬆️ {sym} {vn(price)} ≥ {vn(rule.threshold)} (ngưỡng giá)")  # fmt: skip
            elif rule.type == "price_below" and rule.threshold is not None and price <= rule.threshold:
                a = self._fire(rule, sym, "below", ts, fields=base,
                               title=f"⬇️ {sym} {vn(price)} ≤ {vn(rule.threshold)} (ngưỡng giá)")  # fmt: skip
            elif rule.type == "ceiling_floor" and ((ceil and price >= ceil) or (floor and price <= floor)):
                at_ceil = bool(ceil and price >= ceil)
                a = self._fire(rule, sym, "ceiling" if at_ceil else "floor", ts,
                               title=f"{'🟣' if at_ceil else '🔵'} {sym} chạm {'trần' if at_ceil else 'sàn'} {vn(price)}",
                               fields={**base, "Trần/Sàn": f"{vn(ceil)} / {vn(floor)}"})  # fmt: skip
            elif rule.type == "volume_spike" and vol and rule.threshold and session_fraction >= MIN_SESSION_FRACTION:
                avg = self.avg_vol.get(sym)
                ratio = vol / (avg * session_fraction) if avg else None
                if ratio and ratio >= rule.threshold:
                    a = self._fire(rule, sym, "spike", ts,
                                   title=f"📊 {sym} KL đột biến {fmt_vol(vol)} (gấp {vn(ratio, 1)} lần kỳ vọng)",
                                   fields={**base, "KL TB 20 phiên": fmt_vol(avg)})  # fmt: skip
            if a:
                out.append(a)
        return out

    # ── foreign: AL-06 ────────────────────────────────────────────────
    def on_foreign(self, f: dict, now: datetime) -> list[Alert]:
        """Net value bought by foreigners in the session = total buy − total sell (VND)."""
        sym = f.get("symbol")
        recv = parse_ts(f.get("ingest_time"))
        buy, sell = f.get("totalBuyTradedAmount"), f.get("totalSellTradedAmount")
        if not sym or recv is None or buy is None or sell is None or now - recv > TICK_MAX_LAG:
            return []
        ts = parse_ts(f.get("time")) or recv
        net, out = buy - sell, []
        for rule in rules_for(self.rules, sym):
            if rule.type != "foreign_net" or not rule.threshold:
                continue
            side = "buy" if net > 0 else "sell"
            a = self._fire_level(rule, sym, side, int(abs(net) // (rule.threshold * 1e9)), ts,
                                 title=f"🌏 {sym} khối ngoại {'mua' if net > 0 else 'bán'} ròng {vn(abs(net) / 1e9, 1)} tỷ "
                                       f"(ngưỡng {vn(rule.threshold, 0)} tỷ)",
                                 fields={"Mua": f"{vn(buy / 1e9, 1)} tỷ", "Bán": f"{vn(sell / 1e9, 1)} tỷ", "Lúc": _hhmm(ts)})  # fmt: skip
            if a:
                out.append(a)
        return out

    # ── index: AL-07 ──────────────────────────────────────────────────
    def on_index(self, m: dict, now: datetime) -> list[Alert]:
        name = m.get("index_name")
        recv = parse_ts(m.get("ingest_time"))
        pct, value = m.get("changedRatio"), m.get("valueIndexes")
        if not name or recv is None or now - recv > TICK_MAX_LAG:
            return []
        ts = parse_ts(m.get("transactTime")) or recv
        up, down, flat = (m.get(k) or 0 for k in ("fluctuationUpIssueCount", "fluctuationDownIssueCount",
                                                    "fluctuationSteadinessIssueCount"))  # fmt: skip
        total = up + down + flat
        fields = {"Điểm": vn(value), "%": f"{_signed(pct)}%" if pct is not None else "—",
                  "Tăng/giảm/đứng": f"{up}/{down}/{flat}", "Lúc": _hhmm(ts)}  # fmt: skip
        out = []
        for rule in rules_for(self.rules, name):
            a = None
            if rule.type == "index_move" and pct is not None and rule.threshold:
                a = self._fire_level(rule, name, "up" if pct > 0 else "down", int(abs(pct) // rule.threshold), recv,
                                     fields=fields, title=f"{'📈' if pct > 0 else '📉'} {name} {_signed(pct)}% ({vn(value)}) "
                                                          f"— vượt ±{vn(rule.threshold, 1)}%")  # fmt: skip
            elif rule.type == "breadth_down" and total and rule.threshold:
                ratio = down / total * 100
                a = self._fire_level(rule, name, "breadth", int(ratio >= rule.threshold), recv, fields=fields,
                                     title=f"🔻 Độ rộng {name}: {down}/{total} mã giảm ({vn(ratio, 0)}%)")  # fmt: skip
            if a:
                out.append(a)
        return out

    # ── news: AL-08/09 ────────────────────────────────────────────────
    def on_news(self, n: dict, now: datetime, received: datetime | None = None) -> list[Alert]:
        """One article → at most one alert (all watched symbols it mentions). ``received`` = Kafka record time."""
        seen = received or parse_ts(n.get("published_at"))
        if not n.get("article_id") or seen is None or now - seen > NEWS_MAX_LAG:
            return []
        syms = [s.upper() for s in n.get("symbols") or []]
        important = [IMPORTANT_TOPICS[t] for t in n.get("topics") or [] if t in IMPORTANT_TOPICS]
        ts = parse_ts(n.get("published_at")) or seen
        fields = {"Mã": ", ".join(syms[:8]) or "—", "Chủ đề": ", ".join(important) or "—",
                  "Đăng lúc": ts.astimezone(VN).strftime("%H:%M %d/%m"), "Link": n.get("url", "")}  # fmt: skip
        title = (n.get("title") or "")[:150]
        mine = [s for s in syms if any(r.type == "news_mention" for r in self.rules.get(s, []))]
        if mine:
            rule = next(r for r in self.rules[mine[0]] if r.type == "news_mention")
            return [Alert(alert_id("news", n["article_id"]), rule, mine[0], symbols=mine, event_time=seen, fields=fields,
                          severity="warning" if important else None,
                          title=f"{'📌' if important else '📰'} Tin {', '.join(mine[:3])}: {title}")]  # fmt: skip
        if important:
            for sym in syms:
                rule = next((r for r in rules_for(self.rules, sym) if r.type == "important_news"), None)
                if rule:
                    return [Alert(alert_id(rule.id, n["article_id"]), rule, sym, symbols=syms, event_time=seen,
                                  fields=fields, title=f"📌 Tin quan trọng ({', '.join(important)}): {title}")]  # fmt: skip
        return []

    # ── corporate events: AL-10 ───────────────────────────────────────
    def corp_events(self, events: list[dict], today: date, now: datetime) -> list[Alert]:
        """silver.corp_events of watched symbols: once per event when ≤ N days away (a date change → new alert)."""
        out = []
        for ev in events:
            rule = next((r for r in rules_for(self.rules, ev["symbol"]) if r.type == "corp_event"), None)
            when = ev.get("event_date")
            if not rule or not when or rule.threshold is None:
                continue
            days = (date.fromisoformat(when) - today).days
            if not 0 <= days <= rule.threshold:
                continue
            aid = alert_id("corp_event", ev["event_key"], when)
            if aid in self.fired:
                continue
            self.fired.add(aid)
            word = EVENT_WORD.get(ev["type"], "Sự kiện")
            terms = event_terms(ev)
            left = "hôm nay" if days == 0 else f"còn {days} ngày"
            out.append(Alert(aid, rule, ev["symbol"], event_time=now,
                             title=f"📅 {ev['symbol']} — {word}{(' ' + terms) if terms else ''}: {_d(when)} ({left})",
                             fields={"Sự kiện": ev.get("title") or "—", "GDKHQ": _d(ev.get("ex_date")),
                                     "ĐKCC": _d(ev.get("record_date")), "Thực hiện": _d(ev.get("exec_date"))}))  # fmt: skip
        return out

    # ── business results: BR-03 ───────────────────────────────────────
    def on_result(self, r: dict, now: datetime) -> list[Alert]:
        sym = r.get("symbol")
        rule = next((x for x in rules_for(self.rules, sym or "") if x.type == "business_result"), None)
        pub = parse_ts(r.get("published_at"))
        if not rule or not r.get("period") or (pub and now - pub > RESULT_MAX_AGE):
            return []
        aid = alert_id("result", sym, r["period"], r.get("article_id"), r.get("parser_version"))
        if aid in self.fired:
            return []
        self.fired.add(aid)
        p = r["period"]
        per = f"Q{p[5]}/{p[:4]}" if "Q" in p else f"năm {p}"
        yoy = r.get("npat_yoy_pct")
        if r.get("npat_parent_bn") is not None:
            body = f"LNST cty mẹ {vn(r['npat_parent_bn'], 0)} tỷ" + (
                f" ({_signed(yoy)}% so cùng kỳ)" if yoy is not None else ""
            )
        elif r.get("ytd_npat_parent_bn") is not None or r.get("ytd_npat_yoy_pct") is not None:
            y = r.get("ytd_npat_yoy_pct")
            body = "LNST luỹ kế " + (f"{vn(r['ytd_npat_parent_bn'], 0)} tỷ " if r.get("ytd_npat_parent_bn") else "")
            body += f"({_signed(y)}%)" if y is not None else ""
        else:
            body = (r.get("title") or "")[:120]
        sev = "warning" if (yoy or 0) <= -20 or (yoy or 0) >= 30 else None
        rev = r.get("revenue_yoy_pct")
        return [Alert(aid, rule, sym, event_time=pub or now, severity=sev, title=f"📑 KQKD {sym} {per}: {body}",
                      fields={"Doanh thu (% cùng kỳ)": f"{vn(rev)}%" if rev is not None else "—",
                              "Luỹ kế LNST": f"{vn(r['ytd_npat_parent_bn'], 0)} tỷ" if r.get("ytd_npat_parent_bn") else "—",
                              "Công bố": pub.astimezone(VN).strftime("%H:%M %d/%m") if pub else "—",
                              "Link": r.get("url") or ""})]  # fmt: skip


def _d(iso: str | None) -> str:
    return f"{iso[8:10]}/{iso[5:7]}/{iso[:4]}" if iso else "—"


def event_terms(ev: dict) -> str:
    if ev.get("cash_per_share"):
        return f"{vn(ev['cash_per_share'], 0)} đ/cp"
    if ev.get("ratio_old") and ev.get("ratio_new"):
        t = f"tỷ lệ {vn(ev['ratio_old'], 0)}:{vn(ev['ratio_new'], 0)}"
        return t + (f", giá {vn(ev['issue_price'], 0)} đ" if ev.get("issue_price") else "")
    return "(chưa rõ số tiền/tỉ lệ)" if ev.get("adjusts_price") else ""
