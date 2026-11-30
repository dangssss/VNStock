"""Notifier: v1 behaviour (archive/v1-poc:tests/test_alerts.py, T-204) on gold.alerts_fired records + deadletters."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from vnstock_common.contracts import load_registry
from vnstock_notifier.notifier import (
    DeadletterDigest,
    Grouper,
    Notifier,
    NotifierConfig,
    RateLimiter,
    build_digest,
    group_message,
    in_quiet,
)

VN = ZoneInfo("Asia/Ho_Chi_Minh")
NOW = datetime(2026, 11, 26, 3, 0, tzinfo=UTC)


def alert(
    sym, rule="contract:pct_change_5", typ="pct_change", variant="up", channel=("slack_alerts", "dashboard")
) -> dict:
    return {"alert_id": sym, "rule_id": rule, "type": typ, "variant": variant, "symbol": sym, "symbols": [sym],
            "code": "AL-02", "severity": "warning", "channel": list(channel), "title": f"🔺 {sym} +5,1%",
            "fields": {"Giá": "10", "%": "+5,1%", "Link": "https://x"}, "event_time": NOW.isoformat(),
            "fired_at": NOW.isoformat()}  # fmt: skip


def test_rate_limiter_spaces_sends():
    clock = {"t": 0.0}
    slept = []
    rl = RateLimiter(1.0, clock=lambda: clock["t"], sleep=lambda s: (slept.append(s), clock.update(t=clock["t"] + s)))
    rl.wait("alerts")
    clock["t"] += 0.3
    rl.wait("alerts")
    rl.wait("ops")
    assert slept == [0.7]


def test_grouper_first_immediate_rest_grouped():
    g = Grouper(60)
    assert g.add(alert("FPT"), 0) == [[alert("FPT")]]
    assert g.add(alert("HPG"), 10) == [] and g.add(alert("VCB"), 20) == []
    assert g.add(alert("SSI", variant="down"), 20) == [[alert("SSI", variant="down")]]  # other direction: other group
    assert g.due(30) == []
    batches = g.due(61)
    assert [[a["alert_id"] for a in b] for b in batches] == [["HPG", "VCB"]]
    news = alert("MWG", typ="news_mention", rule="contract:news_on_watchlist")
    assert g.add(news, 62) == [[news]]  # not groupable
    title, fields, _ = group_message(batches[0], "http://d")
    assert title.startswith("🔺 2 mã vượt ngưỡng ±% (tăng)") and set(fields) == {"HPG", "VCB"}


def test_quiet_hours_wraps_midnight():
    def at(h, m=0):
        return datetime(2026, 11, 26, h, m, tzinfo=VN)

    assert in_quiet(at(23), "22:00-07:00") and in_quiet(at(6, 59), "22:00-07:00")
    assert not in_quiet(at(7), "22:00-07:00") and not in_quiet(at(15, 30), "22:00-07:00")
    assert in_quiet(at(12, 30), "12:00-13:00") and not in_quiet(at(23), "")


def test_config_defaults_come_from_the_alert_contract():
    defaults = load_registry().get("AlertRuleSet", "default").spec["defaults"]
    cfg = NotifierConfig.from_settings({"notifier": {"dashboard_url": "http://app"}}, defaults)
    assert (cfg.group_window_s, cfg.quiet_hours, cfg.max_msgs_per_s) == (60, "22:00-07:00", 1)
    assert cfg.dashboard_url == "http://app"


# ── Notifier with fakes ───────────────────────────────────────────────
class Coll:
    def __init__(self, docs=None) -> None:
        self.docs = {d["_id"]: dict(d) for d in docs or []}

    def find_one(self, q, proj=None):
        return self.docs.get(q["_id"])

    def find(self, q=None, proj=None):
        q = q or {}
        out = []
        for d in self.docs.values():
            st = q.get("status")
            if isinstance(st, dict) and d.get("status") not in st["$in"]:
                continue
            if isinstance(st, str) and d.get("status") != st:
                continue
            out.append(d)
        return Cursor(out)

    def update_one(self, q, u, upsert=False):
        self.docs.setdefault(q["_id"], {"_id": q["_id"]}).update(u["$set"])

    def update_many(self, q, u):
        for i in q["_id"]["$in"]:
            self.update_one({"_id": i}, u)


class Cursor(list):
    def sort(self, *a):
        return self


def notifier(alerts=(), hooks=("alerts", "ops"), clock=None):
    posts = []
    app = {"alerts": Coll([{"_id": a["alert_id"], **a, "status": "queued"} for a in alerts]), "notifier_state": Coll(),
           "watchlists": Coll()}  # fmt: skip
    t = clock or {"t": 0.0}
    rt = {"rt_index": Coll(), "rt_symbols": Coll()}

    def post(ch, title, **kw):
        posts.append((ch, title))

    n = Notifier(app, rt, NotifierConfig(max_msgs_per_s=1000), post, lambda ch: ch in hooks, clock=lambda: t["t"])
    return n, app, posts, t


def test_first_alert_sent_others_held_then_grouped():
    a, b, c = alert("FPT"), alert("HPG"), alert("VCB")
    n, app, posts, t = notifier([a, b, c])
    for x in (a, b, c):
        n.handle(x, NOW.astimezone(VN))
    assert posts == [("alerts", "🔺 FPT +5,1%")]
    assert app["alerts"].docs["FPT"]["status"] == "sent" and app["alerts"].docs["FPT"]["latency_s"] >= 0
    assert app["alerts"].docs["HPG"]["status"] == "held"
    t["t"] = 61
    n.flush_due()
    assert posts[1] == ("alerts", "🔺 2 mã vượt ngưỡng ±% (tăng)") and app["alerts"].docs["VCB"]["grouped"] is True
    n.handle(a, NOW.astimezone(VN))  # redelivered after a restart: already sent
    assert len(posts) == 2


def test_dashboard_only_routing_and_quiet_hours():
    spike = alert("FPT", typ="volume_spike", channel=("dashboard",))
    news = alert("HPG", typ="news_mention", rule="contract:news_on_watchlist")
    n, app, posts, _ = notifier([spike, news])
    n.handle(spike, NOW.astimezone(VN))
    n.handle(news, datetime(2026, 11, 26, 23, 0, tzinfo=VN))
    assert posts == [] and app["alerts"].docs["FPT"]["status"] == "dashboard_only"
    assert app["alerts"].docs["HPG"]["status"] == "quiet"
    n.scheduled(datetime(2026, 11, 26, 7, 5, tzinfo=VN))  # quiet hours over → one summary
    assert posts[-1][1].startswith("🌙 1 tin trong giờ im lặng") and app["alerts"].docs["HPG"]["status"] == "quiet_sent"
    n2, app2, posts2, _ = notifier([alert("VCB")], hooks=())  # no webhook at all
    n2.handle(alert("VCB"), NOW.astimezone(VN))
    assert posts2 == [] and app2["alerts"].docs["VCB"]["status"] == "dashboard_only"


def test_failed_post_marks_failed_and_tells_ops():
    a = alert("FPT")
    n, app, posts, _ = notifier([a])

    def boom(ch, title, **kw):
        if ch == "alerts":
            raise RuntimeError("Slack 500")
        posts.append((ch, title))

    n.post_fn = boom
    n.handle(a, NOW.astimezone(VN))
    assert app["alerts"].docs["FPT"]["status"] == "failed" and posts == [("ops", "⚠️ notifier không gửi được Slack")]


def test_recover_sends_pending():
    a, b = alert("FPT"), alert("HPG")
    n, app, posts, _ = notifier([a, b])
    for d in app["alerts"].docs.values():
        d["fired_at"] = datetime.now(UTC)
    assert n.recover() == 2 and posts == [("alerts", "🔺 2 mã vượt ngưỡng ±% (tăng)")]


def test_deadletters_grouped_per_source_topic():
    d = DeadletterDigest(300)
    for i in range(3):
        d.add(
            {"source_topic": "dnse.tick.v1", "producer": "pipelines/ingestion/producer_dnse", "errors": [f"e{i}"]}, 10
        )
    d.add({"source_topic": "news.raw.v1", "producer": "crawler", "errors": ["missing title"]}, 20)
    assert d.due(100) == []
    out = d.due(311)
    assert [t for t, _ in out] == [
        "🧯 3 bản ghi vào deadletter từ dnse.tick.v1",
        "🧯 1 bản ghi vào deadletter từ news.raw.v1",
    ]
    assert out[0][1]["Lỗi 3"] == "e2" and d.due(1000) == []


def test_digest_from_serving_views():
    day = date(2026, 11, 26)
    ts = datetime(2026, 11, 26, 7, 0, tzinfo=UTC)
    rt = {
        "rt_index": Coll([{"_id": "VNINDEX", "day": day.isoformat(), "value": 1650.5, "pct": -1.2,
                           "breadth": {"up": 50, "down": 300, "flat": 40}}]),
        "rt_symbols": Coll([{"_id": "FPT", "pct_change": 3.2, "total_value_vnd": 5e11, "ts": ts},
                            {"_id": "HPG", "pct_change": -2.1, "total_value_vnd": 3e11, "ts": ts}]),
    }  # fmt: skip
    rt["rt_symbols"].find = lambda q=None, proj=None: [
        d for d in rt["rt_symbols"].docs.values() if not q or "_id" not in q or d["_id"] in q["_id"]["$in"]
    ]  # noqa: E501
    app = {"watchlists": Coll([{"_id": "w", "symbols": ["FPT"]}]), "alerts": Coll([{"_id": "1", "code": "AL-02"}])}
    app["alerts"].find = lambda q=None, proj=None: list(app["alerts"].docs.values())
    title, fields = build_digest(rt, app, day)
    assert title == "🗓️ Tổng hợp phiên 26/11/2026"
    assert fields["VNINDEX"].startswith("1.650,50 (-1,20%) · 50↑ 300↓")
    assert fields["Tăng mạnh"].startswith("FPT +3,2%") and fields["Giảm mạnh"].startswith("HPG -2,1%")
    assert fields["Watchlist (1 mã)"].startswith("FPT +3,2%") and fields["Alert hôm nay"] == "AL-02 ×1"


def test_digest_once_per_trading_day():
    n, app, posts, _ = notifier()
    n.scheduled(datetime(2026, 11, 26, 15, 31, tzinfo=VN))
    n.scheduled(datetime(2026, 11, 26, 15, 40, tzinfo=VN))
    n.scheduled(datetime(2026, 11, 29, 15, 31, tzinfo=VN))  # Sunday
    assert [p[1] for p in posts] == ["🗓️ Tổng hợp phiên 26/11/2026"]
    _ = timedelta
