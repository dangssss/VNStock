"""es_sink: contract-driven mapping, daily index, primary-key ids, dead-lettering, commit order."""

from __future__ import annotations

import json
from collections import namedtuple

from vnstock_batch.sinks.es_sink import EsSink, EsSinkConfig, EsTarget, es_mapping, es_targets, setup
from vnstock_common.contracts import load_registry

REG = load_registry()
Msg = namedtuple("Msg", "topic partition offset value")
TICK = {
    "event_id": "a" * 40,
    "msg_type": "t",
    "symbol": "FPT",
    "matchPrice": 96.5,
    "matchQtty": 120,
    "time": "2026-11-30T03:05:00.123000+00:00",
    "ingest_time": "2026-11-30T03:05:34.600000+00:00",
    "trade_date": "2026-11-30",
    "isin": "VN000000FPT1",  # outside the contract: kept in _source, not indexed
}
NEWS = {
    "article_id": "35303646",
    "url": "https://www.dnse.com.vn/senses/tin-tuc/x-35303646",
    "title": "Hòa Phát lãi kỷ lục",
    "published_at": "2026-11-30T01:00:00+00:00",
    "symbols": ["HPG"],
    "topics": ["kqkd"],
    "tagger_version": "rules-2",
    "crawl_date": "2026-11-30",
}


class Producer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, dict]] = []

    def send(self, topic, key=None, value=None) -> None:
        self.sent.append((topic, key, value))

    def flush(self) -> None:
        pass


class Consumer:
    def __init__(self) -> None:
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1


def msg(topic: str, rec, offset: int = 0) -> Msg:
    return Msg(topic, 0, offset, rec if isinstance(rec, bytes) else json.dumps(rec).encode())


def test_targets_come_from_contracts():
    targets = es_targets(REG)
    assert {t: e.target for t, e in targets.items()} == {
        "dnse.tick.v1": "vnstock-tick-{trade_date}",
        "news.tagged.v1": "vnstock-news",
    }
    tick, news = targets["dnse.tick.v1"], targets["news.tagged.v1"]
    assert tick.daily and tick.index_patterns == ["vnstock-tick-*"] and tick.template_name == "vnstock-tick"
    assert not news.daily and news.index_patterns == ["vnstock-news"]


def test_mapping_follows_contract_types():
    m = es_mapping(REG.dataset("bronze.dnse_tick"))
    assert m["dynamic"] is False
    p = m["properties"]
    assert p["matchPrice"]["type"] == "double" and p["matchQtty"]["type"] == "long"
    assert p["time"]["type"] == "date" and p["symbol"]["type"] == "keyword" and "isin" not in p
    news = es_mapping(REG.dataset("silver.news_tagged"))["properties"]
    assert news["title"]["analyzer"] == "vi_fold" and news["title"]["fields"]["raw"]["type"] == "keyword"
    assert news["symbols"]["type"] == "keyword"


def test_daily_index_uses_vn_trading_day():
    t = EsTarget(REG.dataset("bronze.dnse_tick"), "dnse.tick.v1", "vnstock-tick-{trade_date}")
    assert t.index(TICK) == "vnstock-tick-2026.11.30"
    assert t.index({**TICK, "trade_date": None}) is None
    ts = EsTarget(REG.dataset("bronze.dnse_tick"), "dnse.tick.v1", "x-{time}")
    assert ts.index({"time": "2026-11-30T18:30:00+00:00"}) == "x-2026.12.01"  # 01:30 VN next day
    assert t.doc_id(TICK) == "a" * 40 and t.doc_id({}) is None


def test_template_has_ilm_only_for_daily_indices():
    targets = es_targets(REG)
    tick = targets["dnse.tick.v1"].template("vnstock-daily-30d")["template"]["settings"]
    news = targets["news.tagged.v1"].template("vnstock-daily-30d")["template"]["settings"]
    assert tick["index.lifecycle.name"] == "vnstock-daily-30d" and "index.lifecycle.name" not in news
    assert "vi_fold" in news["analysis"]["analyzer"]


def test_write_indexes_by_primary_key_and_dead_letters_bad_messages():
    calls = []

    def bulk(actions):
        calls.append(actions)
        rejected = actions[1]
        return 1, [
            {"index": {"_index": rejected["_index"], "_id": rejected["_id"], "status": 400, "error": {"type": "x"}}}
        ]

    dlq, consumer = Producer(), Consumer()
    sink = EsSink(consumer, es_targets(REG), bulk, dlq, EsSinkConfig())
    n = sink.write(
        [
            msg("dnse.tick.v1", TICK),
            msg("news.tagged.v1", NEWS),
            msg("dnse.tick.v1", b"not json"),
            msg("dnse.tick.v1", {**TICK, "event_id": None}),
        ]
    )
    assert n == 2 and consumer.commits == 1
    (actions,) = calls
    assert [(a["_index"], a["_id"]) for a in actions] == [
        ("vnstock-tick-2026.11.30", "a" * 40),
        ("vnstock-news", "35303646"),
    ]
    assert actions[0]["_source"]["isin"] == "VN000000FPT1"
    assert [(t, k, v["dataset"]) for t, k, v in dlq.sent] == [
        ("ops.deadletter.v1", "dnse.tick.v1", "bronze.dnse_tick"),
        ("ops.deadletter.v1", "dnse.tick.v1", "bronze.dnse_tick"),
        ("ops.deadletter.v1", "news.tagged.v1", "silver.news_tagged"),
    ]
    assert dlq.sent[2][2]["payload"]["title"] == "Hòa Phát lãi kỷ lục" and dlq.sent[0][2]["payload"] == "not json"


def test_connection_errors_retry_the_whole_batch(monkeypatch):
    import vnstock_common.retry as retry

    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    attempts = []

    def bulk(actions):
        attempts.append(len(actions))
        if len(attempts) < 3:
            raise ConnectionError("es down")
        return len(actions), []

    consumer = Consumer()
    assert EsSink(consumer, es_targets(REG), bulk, Producer(), EsSinkConfig()).write([msg("dnse.tick.v1", TICK)]) == 1
    assert attempts == [1, 1, 1] and consumer.commits == 1


def test_setup_puts_policy_and_templates():
    class Api:
        def __init__(self) -> None:
            self.calls = []

        def put_lifecycle(self, **kw):
            self.calls.append(("ilm", kw["name"]))

        def put_index_template(self, **kw):
            self.calls.append(("template", kw["name"], tuple(kw["index_patterns"])))

    class Es:
        ilm = indices = Api()

    cfg = EsSinkConfig.from_settings({"sinks": {"es": {"daily_retention_days": 14}}})
    setup(Es(), es_targets(REG).values(), cfg)
    assert Es.ilm.calls == [
        ("ilm", "vnstock-daily-14d"),
        ("template", "vnstock-tick", ("vnstock-tick-*",)),
        ("template", "vnstock-news", ("vnstock-news",)),
    ]
