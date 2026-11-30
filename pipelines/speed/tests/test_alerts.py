"""Alert rules + engine (port of archive/v1-poc:tests/test_alerts.py on v2 records) + service with fakes."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from vnstock_common.contracts import load_registry
from vnstock_common.kafka_io import ContractRouter
from vnstock_speed.alerts.engine import Engine
from vnstock_speed.alerts.rules import compile_rules, rules_for
from vnstock_speed.alerts.service import AlertConfig, AlertService

REG = load_registry()
RULESET = REG.get("AlertRuleSet", "default").spec
NOW = datetime(2026, 11, 26, 3, 0, tzinfo=UTC)  # 10:00 VN


def tick(sym="FPT", price=48.0, ref=45.5, at=NOW, **kw) -> dict:
    """bronze.dnse_tick: thousand VND, quantities in lots of 10."""
    ceil = kw.pop("ceiling_price", round(ref * 1.07, 2))
    floor = round(ref * 0.93, 2)
    return {"symbol": sym, "matchPrice": price, "ref_price": ref, "ceiling_price": ceil, "floor_price": floor,
            "totalVolumeTraded": 100_000, "time": at.isoformat(), **kw}  # fmt: skip


def engine(watchlists=None, custom=None, **kw) -> Engine:
    return Engine(compile_rules(RULESET, watchlists or [{"symbols": ["FPT"]}], custom or []), **kw)


def types(alerts) -> list[str]:
    return [a.rule.type for a in alerts]


# ── rules ─────────────────────────────────────────────────────────────
def test_contract_defaults_apply_to_watchlist_symbols_and_vnindex():
    rules = compile_rules(RULESET, [{"symbols": ["fpt"]}], [])
    names = {r.name for r in rules["FPT"]}
    assert {"pct_change_5", "hit_ceiling_floor", "fast_move_2_in_5m", "volume_spike_2x", "news_on_watchlist",
            "foreign_net_20bn", "corp_event_3d", "business_result"} == names  # fmt: skip
    fast = next(r for r in rules["FPT"] if r.type == "fast_move")
    assert fast.window_s == 300 and fast.cooldown_s == 900 and fast.severity == "warning"
    assert {r.name for r in rules["VNINDEX"]} == {"vnindex_move_1_5", "vnindex_breadth_70"}
    assert "ml_high_volatility" not in names  # enabled: false in the contract


def test_merge_takes_most_sensitive_threshold_and_can_disable():
    rules = compile_rules(
        RULESET,
        [{"symbols": ["FPT"], "alert_defaults": {"pct_change": 7, "news_mention": False}},
         {"symbols": ["FPT"], "overrides": {"FPT": {"pct_change_5": 3, "price_above": 50, "news_mention": False}}}],
        [],
    )  # fmt: skip
    by_type = {r.type: r for r in rules["FPT"]}
    assert by_type["pct_change"].threshold == 3 and by_type["price_above"].threshold == 50
    assert sum(r.type == "pct_change" for r in rules["FPT"]) == 1  # 2 lists → still one rule
    assert "news_mention" not in by_type  # every list turned it off


def test_disabled_watchlist_yields_no_rules():
    assert "FPT" not in compile_rules(RULESET, [{"symbols": ["FPT"], "alert_defaults": {"enabled": False}}], [])


def test_user_rules():
    custom = [
        {"_id": "r1", "type": "important_news", "symbols": None, "name": "Tin quan trọng"},
        {"_id": "r2", "type": "price_below", "symbols": ["hpg"], "threshold": 20},
        {"_id": "r3", "type": "nope"},
        {"_id": "r4", "type": "pct_change", "enabled": False},
    ]
    rules = compile_rules(RULESET, [], custom)
    assert [r.id for r in rules["*"]] == ["rule:r1"] and rules["HPG"][0].threshold == 20
    assert [r.id for r in rules_for(rules, "HPG")] == ["rule:r2", "rule:r1"]


# ── ticks ─────────────────────────────────────────────────────────────
def test_pct_change_fires_with_direction():
    e = engine()
    up = e.on_tick(tick(price=48.0), NOW)  # +5.49% vs 45.5
    assert types(up) == ["pct_change"] and up[0].title.startswith("🔺 FPT +5,5%")
    down = e.on_tick(tick(price=43.0), NOW)  # the other direction has its own cooldown
    assert [a.variant for a in down if a.rule.type == "pct_change"] == ["down"]
    assert [a for a in e.on_tick(tick(price=47.7), NOW) if a.rule.type == "pct_change"] == []


def test_cooldown_one_hour_continuous_at_most_two():
    """AC AL-30: condition true for an hour → ≤ 2 alerts (30-minute cooldown)."""
    e = engine([{"symbols": ["FPT"], "alert_defaults": {"fast_move": False}}])
    fired = []
    for m in range(60):
        t = NOW + timedelta(minutes=m)
        fired += e.on_tick(tick(at=t.isoformat() and t), t)
    assert 1 <= len(fired) <= 2


def test_deterministic_id_survives_restart():
    """AL-31: a fresh engine (state lost) re-reading the same tick gives the same id → Mongo blocks the duplicate."""
    a1 = engine().on_tick(tick(), NOW)[0]
    a2 = engine().on_tick(tick(at=NOW + timedelta(seconds=40)), NOW + timedelta(seconds=40))[0]
    assert a1.alert_id == a2.alert_id


def test_stale_tick_ignored():
    assert engine().on_tick(tick(at=NOW - timedelta(minutes=10)), NOW) == []


def test_ceiling_and_price_threshold():
    e = engine([{"symbols": ["FPT"], "alert_defaults": {"pct_change": 20}, "overrides": {"FPT": {"price_above": 49}}}])
    out = e.on_tick(tick(price=49.25, ref=46.05, ceiling_price=49.25), NOW)
    assert set(types(out)) == {"ceiling_floor", "price_above"}
    ceil = next(a for a in out if a.rule.type == "ceiling_floor")
    assert "chạm trần" in ceil.title and ceil.record()["severity"] == "critical"


def test_volume_spike_needs_session_progress():
    e = engine(avg_vol={"FPT": 400_000})  # tick total 100,000 lots = 1,000,000 shares
    assert "volume_spike" not in types(e.on_tick(tick(price=45.5), NOW, session_fraction=0.05))
    out = [a for a in e.on_tick(tick(price=45.5), NOW, session_fraction=1.0) if a.rule.type == "volume_spike"]
    assert out and "gấp 2,5 lần" in out[0].title


def test_fast_move_window_from_contract():
    e = engine([{"symbols": ["FPT"], "alert_defaults": {"pct_change": 20}}])
    assert e.on_tick(tick(price=45.0), NOW) == []
    out = e.on_tick(tick(price=46.0, at=NOW + timedelta(minutes=4)), NOW + timedelta(minutes=4))
    assert types(out) == ["fast_move"] and "+2,2% trong 5 phút" in out[0].title
    late = NOW + timedelta(minutes=12)  # the low left the 5-minute window
    assert "fast_move" not in types(e.on_tick(tick(price=46.1, at=late), late))


# ── foreign, index, news, events, results ────────────────────────────
def test_foreign_net_fires_per_level_once_a_day():
    e = engine()
    f = {"symbol": "FPT", "totalBuyTradedAmount": 45e9, "totalSellTradedAmount": 3e9, "time": NOW.isoformat(),
         "ingest_time": NOW.isoformat()}  # fmt: skip
    out = e.on_foreign(f, NOW)
    assert types(out) == ["foreign_net"] and "mua ròng 42,0 tỷ" in out[0].title  # level 2 of 20 bn
    assert e.on_foreign(f, NOW) == []  # same level again


def test_index_move_and_breadth_for_vnindex():
    e = engine([])
    m = {"index_name": "VNINDEX", "valueIndexes": 1650.0, "changedRatio": -1.6, "transactTime": NOW.isoformat(),
         "ingest_time": NOW.isoformat(), "fluctuationUpIssueCount": 50, "fluctuationDownIssueCount": 300,
         "fluctuationSteadinessIssueCount": 50}  # fmt: skip
    assert sorted(types(e.on_index(m, NOW))) == ["breadth_down", "index_move"]


def news(**kw) -> dict:
    return {"article_id": "35305638", "title": "VHM công bố kết quả kinh doanh quý III", "symbols": ["VHM", "VIC"],
            "topics": ["ket_qua_kinh_doanh"], "url": "https://x", "published_at": NOW.isoformat(), **kw}  # fmt: skip


def test_news_for_watchlist_symbols_one_alert_per_article():
    e = engine([{"symbols": ["VHM", "VIC"]}])
    out = e.on_news(news(), NOW, received=NOW)
    assert len(out) == 1 and out[0].symbols == ["VHM", "VIC"] and out[0].title.startswith("📌")
    assert out[0].record()["severity"] == "warning"  # important topic
    assert out[0].alert_id == engine([{"symbols": ["VIC"]}]).on_news(news(), NOW, received=NOW)[0].alert_id
    assert engine([{"symbols": ["VHM"]}]).on_news(news(), NOW, received=NOW - timedelta(hours=7)) == []


def test_important_news_user_rule():
    e = engine([{"symbols": ["FPT"]}], [{"_id": "r1", "type": "important_news", "symbols": None}])
    assert types(e.on_news(news(), NOW, received=NOW)) == ["important_news"]
    assert e.on_news(news(topics=["vi_mo"]), NOW, received=NOW) == []


def test_corp_event_once_within_horizon():
    e = engine([{"symbols": ["VNM"]}])
    ev = {"event_key": "VNM|cash_dividend|2026-11-28", "symbol": "VNM", "type": "cash_dividend", "title": "Cổ tức",
          "event_date": "2026-11-28", "ex_date": "2026-11-28", "cash_per_share": 2850.0,
          "adjusts_price": True}  # fmt: skip
    out = e.corp_events([ev], date(2026, 11, 26), NOW)
    assert types(out) == ["corp_event"] and "2.850 đ/cp" in out[0].title and "còn 2 ngày" in out[0].title
    assert e.corp_events([ev], date(2026, 11, 26), NOW) == []
    assert engine([{"symbols": ["VNM"]}]).corp_events([ev], date(2026, 11, 20), NOW) == []  # 8 days: too early


def test_business_result_recent_only():
    e = engine()
    r = {"symbol": "FPT", "period": "2026Q3", "npat_parent_bn": 2723.12, "npat_yoy_pct": 11.84, "article_id": "1",
         "parser_version": "1", "published_at": (NOW - timedelta(days=1)).isoformat(), "url": "u"}  # fmt: skip
    out = e.on_result(r, NOW)
    assert "KQKD FPT Q3/2026: LNST cty mẹ 2.723 tỷ (+11,84% so cùng kỳ)" in out[0].title
    assert engine().on_result({**r, "published_at": (NOW - timedelta(days=9)).isoformat()}, NOW) == []


# ── service with fakes ────────────────────────────────────────────────
class Coll:
    def __init__(self, docs=None) -> None:
        self.docs = {d["_id"]: d for d in docs or []}

    def find(self, q=None, proj=None, **kw):
        docs = list(self.docs.values())
        if q and "trade_date" in q:
            docs = [d for d in docs if d.get("trade_date") == q["trade_date"]]
        return docs

    def find_one(self, q=None, proj=None, sort=None):
        docs = sorted(self.docs.values(), key=lambda d: d.get("trade_date", ""), reverse=True)
        return docs[0] if docs else None

    def insert_one(self, doc):
        from pymongo.errors import DuplicateKeyError

        if doc["_id"] in self.docs:
            raise DuplicateKeyError("dup")
        self.docs[doc["_id"]] = doc


class Producer:
    def __init__(self) -> None:
        self.sent = []

    def send(self, topic, key=None, value=None) -> None:
        self.sent.append((topic, key, value))

    def flush(self) -> None:
        pass


def service() -> AlertService:
    app = {"watchlists": Coll([{"_id": "w", "symbols": ["FPT"]}]), "alert_rules": Coll(), "alerts": Coll()}
    batch = {"market_snapshot": Coll([{"_id": "FPT|2026-11-25", "symbol": "FPT", "trade_date": "2026-11-25",
                                       "avg_volume_20d": 400_000}]), "corp_events": Coll()}  # fmt: skip
    return AlertService(app, batch, ContractRouter(Producer(), "test", REG), RULESET, AlertConfig())


def test_service_publishes_contract_records_once():
    svc = service()
    assert svc.engine.avg_vol == {"FPT": 400_000} and "FPT" in svc.engine.watch
    alerts = svc.handle("dnse.tick.v1", tick(), None, NOW)  # 10:00 VN: 1/3 of the session done
    assert types(alerts) == ["pct_change", "volume_spike"]  # 1M shares vs 400k/day at 1/3 of the session
    assert svc.emit(alerts) == 2
    topic, key, rec = svc.router.producer.sent[0]
    assert topic == "alerts.fired.v1" and key == "FPT" and rec["rule_id"] == "contract:pct_change_5"
    assert svc.router.rejected == {}  # valid gold.alerts_fired record
    assert svc.app["alerts"].docs[rec["alert_id"]]["status"] == "queued"
    assert svc.emit(alerts) == 0  # re-read after a restart: Mongo rejects the duplicate, nothing re-published
