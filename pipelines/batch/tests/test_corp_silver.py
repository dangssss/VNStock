"""Silver corp events / business results from bronze observations (real Senses shapes, 30/11/2026 crawl)."""

from __future__ import annotations

import json
from pathlib import Path

from deltalake import DeltaTable

from vnstock_batch.jobs.corp import (
    adjusted_reference,
    build_event,
    session_reference,
    silver_events,
    silver_results,
)
from vnstock_batch.jobs.corp_jobs import job_business_results, job_corp_events
from vnstock_batch.serving import to_bson
from vnstock_batch.sinks.bronze_delta import BronzeTable
from vnstock_common.contracts import load_registry
from vnstock_common.kafka_io import ContractRouter

REG = load_registry()
RUN1 = {
    "run_id": "senses-1",
    "crawled_at": "2026-11-29T11:00:00+00:00",
    "crawl_date": "2026-11-29",
    "parser_version": "1",
}
RUN2 = {
    "run_id": "senses-2",
    "crawled_at": "2026-11-30T11:00:00+00:00",
    "crawl_date": "2026-11-30",
    "parser_version": "1",
}
NULLS = dict.fromkeys(
    (
        "record_date",
        "exec_date",
        "meeting_date",
        "ratio_old",
        "ratio_new",
        "cash_per_share",
        "issue_price",
        "published_at",
    )
)


def obs(key: str, origin: str, run: dict, **kw) -> dict:
    sym, kind, day = key.split("|")
    rec = {
        **NULLS,
        "observation_id": f"{key}|{origin}|{kw.get('article_id')}|{run['run_id']}|{kw.get('title')}",
        "event_key": key,
        "symbol": sym,
        "type": kind,
        "type_label": kind,
        "title": "x",
        "ex_date": day,
        "origin": origin,
        "article_id": None,
        "url": None,
        "source": "senses.events",
        **run,
    }
    return rec | kw


VNM = "VNM|cash_dividend|2025-10-16"
VNM_1 = obs(
    VNM,
    "list",
    RUN1,
    title="Trả cổ tức đợt 1/2025 bằng tiền 2500 đồng/CP",
    cash_per_share=2500.0,
    article_id="35153800",
)
VNM_2 = obs(
    VNM, "list", RUN1, title="Trả cổ tức đợt 4/2024 bằng tiền 350 đồng/CP", cash_per_share=350.0, article_id="35140201"
)
FPT = "FPT|cash_dividend|2026-11-27"
FPT_LIST = obs(FPT, "list", RUN1, title="Trả cổ tức đợt 1 năm 2026 bằng tiền 1000 đồng/CP", cash_per_share=1000.0,
               article_id="35303646", exec_date="2026-12-10")  # fmt: skip
FPT_DETAIL = obs(FPT, "detail", RUN2, title=FPT_LIST["title"], article_id="35303646", record_date="2026-11-28",
                 exec_date="2026-12-10", published_at="2026-11-20T03:00:00+00:00")  # fmt: skip


def test_observations_are_valid_bronze():
    router = ContractRouter(Producer(), "test", REG)
    for o in (VNM_1, VNM_2, FPT_LIST, FPT_DETAIL):
        assert router.errors("bronze.corp_events", o) == [], o["observation_id"]


def test_same_day_tranches_are_added():
    (ev,) = silver_events([VNM_1, VNM_2, {**VNM_1, **RUN2}, {**VNM_2, **RUN2}])  # crawled twice: still 2 tranches
    assert ev["cash_per_share"] == 2850.0 and len(ev["tranches"]) == 2
    assert ev["title"] == "Trả cổ tức đợt 4/2024 bằng tiền 350 đồng/CP + Trả cổ tức đợt 1/2025 bằng tiền 2500 đồng/CP"
    assert ev["complete"] and ev["adjusts_price"] and not ev["conflict_terms"] and ev["history"] is None
    assert ev["article_ids"] == ["35140201", "35153800"] and ev["event_date"] == "2025-10-16"


def test_detail_page_adds_record_date_and_history_records_changes():
    corrected = {**FPT_LIST, **RUN2, "cash_per_share": 1500.0, "observation_id": "x2"}
    (ev,) = silver_events([FPT_LIST, FPT_DETAIL, corrected])
    assert ev["record_date"] == "2026-11-28" and ev["exec_date"] == "2026-12-10"
    assert ev["cash_per_share"] == 1500.0 and ev["tranches"] is None
    # record_date went null → value: a fill-in, not a change; the cash amount was corrected
    change = {"field": "cash_per_share", "old": "1000.0", "new": "1500.0"}
    assert ev["history"] == [{"at": RUN2["crawled_at"], "changes": [change]}]
    assert ev["first_seen"] == RUN1["crawled_at"] and ev["updated_at"] == RUN2["crawled_at"]


def test_terms_that_cannot_be_added_are_a_conflict():
    key = "HPG|stock_dividend|2026-06-01"
    a = obs(key, "list", RUN1, title="Cổ tức cổ phiếu tỷ lệ 100:20", ratio_old=100.0, ratio_new=20.0, article_id="1")
    b = obs(key, "list", RUN1, title="Cổ tức cổ phiếu tỷ lệ 10:1", ratio_old=10.0, ratio_new=1.0, article_id="2")
    ev = build_event([a, b])
    assert ev["conflict_terms"] and not ev["complete"] and ev["variants"] == [a["title"], b["title"]]


def test_reposted_articles_are_not_tranches_or_conflicts():
    """Real 30/11 crawl: VNM 11/11/2026 posted as 'đợt 1 năm 2026' and 'năm 2026', both 2,500; ACB AGM twice."""
    key = "VNM|cash_dividend|2026-11-11"
    a = obs(
        key,
        "list",
        RUN1,
        title="Trả cổ tức đợt 1 năm 2026 bằng tiền 2500 đồng/CP",
        cash_per_share=2500.0,
        article_id="35290496",
    )
    b = obs(
        key,
        "list",
        RUN1,
        title="Trả cổ tức năm 2026 bằng tiền 2500 đồng/CP",
        cash_per_share=2500.0,
        article_id="35299425",
    )
    ev = build_event([a, b])
    assert ev["cash_per_share"] == 2500.0 and ev["tranches"] is None and ev["complete"]
    assert ev["article_ids"] == ["35290496", "35299425"]
    agm = "ACB|agm|2025-02-28"
    m1 = obs(agm, "list", RUN1, title="Họp ĐHCĐ Thường niên năm 2025", ex_date="2025-02-28", article_id="1")
    m2 = obs(agm, "list", RUN1, title="Họp ĐHCĐ thường niên năm 2025", ex_date="2025-02-28", article_id="2")
    ev = build_event([m1, m2])
    assert not ev["conflict_terms"] and ev["complete"]


def test_meeting_without_date_uses_exec_date_and_upcoming_only_events():
    key = "SSI|agm|2026-04-20"
    up = obs(key, "upcoming", RUN1, title="Họp ĐHCĐ thường niên", ex_date=None, exec_date="2026-04-20")
    ev = build_event([up])
    assert ev["meeting_date"] == "2026-04-20" and ev["event_date"] == "2026-04-20" and not ev["adjusts_price"]


def test_reference_price_on_ex_date():
    cash = {"type": "cash_dividend", "complete": True, "cash_per_share": 1000.0}
    bonus = {"type": "bonus_shares", "complete": True, "ratio_old": 10.0, "ratio_new": 1.0}
    rights = {"type": "rights_issue", "complete": True, "ratio_old": 5.0, "ratio_new": 1.0, "issue_price": 10_000.0}
    assert adjusted_reference(cash, 46_050) == 45_050  # v1 example: FPT opening at 45,050 is flat
    assert adjusted_reference(bonus, 22_000) == 20_000
    assert adjusted_reference(rights, 22_000) == 20_000
    assert session_reference([cash, bonus], 46_050) == (round((46_050 - 1000) * 10 / 11), "adjusted_event")
    assert session_reference([{**cash, "complete": False}], 46_050) == (None, "ex_date_unknown_terms")
    assert session_reference([], 46_050) == (46_050, "prev_close")


ART = {"source": "senses.results", "url": "u", "growth": None, "balance": None, "ytd_revenue_bn": None,
       "ytd_revenue_yoy_pct": None, "ytd_npat_parent_bn": None, "ytd_npat_yoy_pct": None}  # fmt: skip


def art(aid: str, run: dict, published: str, **kw) -> dict:
    base = {"article_id": aid, "symbol": "FPT", "period": "2026Q3", "title": f"t{aid}", "published_at": published}
    return {**ART, **run, **base, "npat_parent_bn": None, "npat_yoy_pct": None, "revenue_yoy_pct": None, **kw}


def test_results_newest_value_wins_without_null_overwrite_and_growth_fills_gaps():
    growth = {"2026Q3": {"Doanh thu thuần": -20.05, "LNST công ty mẹ": 11.84}}
    first = art("1", RUN1, "2026-10-20T00:00:00+00:00", npat_parent_bn=2723.12, npat_yoy_pct=11.84, growth=growth)
    ytd = art("2", RUN2, "2026-10-21T00:00:00+00:00", ytd_npat_parent_bn=7778.15, ytd_npat_yoy_pct=13.3)
    old_parser = art("2", {**RUN2, "parser_version": "0"}, "2026-10-21T00:00:00+00:00", npat_parent_bn=1.0)
    (r,) = silver_results([ytd, first, old_parser])
    assert r["npat_parent_bn"] == 2723.12 and r["ytd_npat_parent_bn"] == 7778.15  # parser 0 of article 2 is replaced
    assert r["revenue_yoy_pct"] == -20.05 and r["period_type"] == "quarter"
    assert r["title"] == "t2" and r["article_ids"] == ["1", "2"] and r["growth"] == growth
    assert r["history"] == [{"at": RUN2["crawled_at"], "changes": [{"field": "title", "old": "t1", "new": "t2"}]}]


# ── jobs on a local lake ──────────────────────────────────────────────
class Producer:
    def send(self, *a, **kw) -> None:
        pass


def test_jobs_write_silver_from_bronze(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MONGO_URI", raising=False)
    settings = {"lake": {"uri": f"file://{tmp_path}"}, "serving": {"mongo": {"uri_env": "MONGO_URI"}}}
    lake_uri = settings["lake"]["uri"]
    ev_table = BronzeTable(
        REG.dataset("bronze.corp_events"), "corp.events.v1", f"{lake_uri}/lake/bronze/corp_events", "t"
    )
    ev_table.write([(0, i, o) for i, o in enumerate([VNM_1, VNM_2, FPT_LIST, FPT_DETAIL])], {})
    res = job_corp_events(settings, REG)
    assert res == {"observations": 4, "rows": 2, "mongo": 0}
    assert job_corp_events(settings, REG)["rows"] == 2  # rerun: merge, still 2 rows
    rows = {
        r["event_key"]: r
        for r in DeltaTable(f"{lake_uri}/lake/silver/corp_events").to_pyarrow_dataset().to_table().to_pylist()
    }
    assert len(rows) == 2 and rows[VNM]["cash_per_share"] == 2850.0 and len(rows[VNM]["tranches"]) == 2
    assert str(rows[FPT]["record_date"]) == "2026-11-28"

    res_table = BronzeTable(
        REG.dataset("bronze.business_results"), "corp.results.v1", f"{lake_uri}/lake/bronze/business_results", "t"
    )
    res_table.write([(0, 0, art("1", RUN1, "2026-10-20T00:00:00+00:00", npat_parent_bn=2723.12))], {})
    assert job_business_results(settings, REG)["rows"] == 1
    assert job_business_results({**settings, "lake": {"uri": f"file://{tmp_path}/empty"}}, REG) == {
        "observations": 0,
        "rows": 0,
    }


def test_mongo_documents():
    ds = REG.dataset("silver.corp_events")
    (ev,) = silver_events([VNM_1, VNM_2])
    doc = to_bson(ds, ev)
    assert doc["_id"] == VNM and doc["first_seen"].tzinfo is not None and doc["ex_date"] == "2025-10-16"
    assert json.dumps(doc["tranches"], ensure_ascii=False).count("đợt") == 2
