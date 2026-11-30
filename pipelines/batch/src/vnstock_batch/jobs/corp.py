"""Silver corporate events and business results (PRD-05).

Port of the merge half of archive/v1-poc:pipeline/corp_events.py.

Bronze holds every observation the crawler made (``bronze.corp_events``: one row per list item / upcoming block /
detail page per crawl; ``bronze.business_results``: one row per article and parser version). Silver is recomputed from
ALL of them (Lambda), so it is a pure function of bronze:

- ``silver.corp_events`` — one row per ``event_key`` (symbol | type | ex-date or meeting date):
  list items with the same key and identical terms are one event posted twice (Senses re-posts with other wording);
  with different terms they are tranches paid together (VNM 16/10/2025: 2,500 + 350 VND) and are added up
  (``combine_tranches``); terms that cannot be added (different ratio base, different issue price) set
  ``conflict_terms`` and the event is not ``complete``. Dates missing from the list come from detail pages / the
  "upcoming" block. ``history`` replays the crawls in order and records each change of a business field.
- ``silver.business_results`` — one row per (symbol, period): fields from the newest article win but never overwrite a
  value with null; quarter YoY growth missing from the title is taken from the article's 5-period table.

Also here (pure, used by the market job): the theoretical reference price on an ex-date (EV-07 / MD-16).
Small data (thousands of rows) ⇒ plain Python + delta-rs, no Spark.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

TERMS = ("cash_per_share", "ratio_old", "ratio_new", "issue_price")
MEETINGS = {"agm", "egm"}
ADJUSTING = {"cash_dividend", "stock_dividend", "bonus_shares", "rights_issue"}
DATES = ("ex_date", "record_date", "exec_date", "meeting_date")
ORIGIN_RANK = {"detail": 0, "list": 1, "upcoming": 2}  # which observation to trust first for a date
EVENT_FIELDS = ("type", "title", "event_date", *DATES, *TERMS, "complete", "conflict_terms")
RESULT_FIELDS = (
    "npat_parent_bn",
    "npat_yoy_pct",
    "revenue_yoy_pct",
    "ytd_revenue_bn",
    "ytd_revenue_yoy_pct",
    "ytd_npat_parent_bn",
    "ytd_npat_yoy_pct",
)
GROWTH_KEYS = {"revenue_yoy_pct": "Doanh thu thuần", "npat_yoy_pct": "LNST công ty mẹ"}


# ── events ────────────────────────────────────────────────────────────
def terms(ev: dict) -> dict:
    return {k: ev.get(k) for k in ("title", *TERMS)}


def combine_tranches(a: dict, b: dict) -> bool:
    """Add tranche ``b`` to event ``a`` (same symbol, type, ex-date). False = cannot add (caller flags conflict)."""
    kind = a["type"]
    if kind == "cash_dividend" and a.get("cash_per_share") and b.get("cash_per_share"):
        a["cash_per_share"] += b["cash_per_share"]
    elif kind in ("stock_dividend", "bonus_shares") and a.get("ratio_old") and a.get("ratio_old") == b.get("ratio_old"):
        a["ratio_new"] = (a.get("ratio_new") or 0) + (b.get("ratio_new") or 0)
    else:
        return False
    a["tranches"].append(terms(b))
    a["title"] = " + ".join(t["title"] for t in a["tranches"])
    return True


def complete(ev: dict) -> bool:
    """EV-09: enough data to compute the price adjustment (and no conflicting terms)."""
    kind = ev["type"]
    if ev.get("conflict_terms"):
        return False
    if kind == "cash_dividend":
        return bool(ev.get("ex_date") and ev.get("cash_per_share"))
    if kind in ("stock_dividend", "bonus_shares"):
        return bool(ev.get("ex_date") and ev.get("ratio_old") and ev.get("ratio_new"))
    if kind == "rights_issue":
        return bool(ev.get("ex_date") and ev.get("ratio_old") and ev.get("ratio_new") and ev.get("issue_price"))
    return True


def _newest(obs: Iterable[dict]) -> list[dict]:
    """Latest observation per article (re-crawls and newer parser versions replace older ones), by article id."""
    best: dict[str, dict] = {}
    for o in obs:
        key = o.get("article_id") or o.get("observation_id")
        rank = (o.get("parser_version") or "", o.get("crawled_at") or "")
        if key not in best or rank >= (best[key].get("parser_version") or "", best[key].get("crawled_at") or ""):
            best[key] = o
    return [best[k] for k in sorted(best)]


def build_event(obs: list[dict]) -> dict:
    """One silver event from its observations (any order)."""
    lists = _newest(o for o in obs if o["origin"] == "list")
    others = sorted(obs, key=lambda o: (ORIGIN_RANK.get(o["origin"], 9), -_ts(o.get("crawled_at"))))
    base = lists[0] if lists else others[0]
    ev = {k: base.get(k) for k in ("event_key", "symbol", "type", "title", *DATES, *TERMS)}
    ev["tranches"] = [terms(base)]
    variants = []
    seen = {tuple(base.get(k) for k in TERMS)}
    for extra in lists[1:]:
        key = tuple(extra.get(k) for k in TERMS)
        if key in seen or ev["type"] not in ADJUSTING:
            continue  # same terms = the same event published twice (Senses re-posts with another wording)
        seen.add(key)
        if not combine_tranches(ev, extra):
            variants.append(extra.get("title"))
    for d in DATES:  # list items have no record date; detail pages and the upcoming block do
        if ev.get(d) is None:
            ev[d] = next((o[d] for o in others if o.get(d)), None)
    if ev["type"] in MEETINGS and not ev.get("meeting_date"):
        ev["meeting_date"] = ev.get("exec_date")
    ev["conflict_terms"] = bool(variants)
    ev["variants"] = [base.get("title"), *variants] if variants else None
    if len(ev["tranches"]) < 2:
        ev["tranches"] = None
    ev["event_date"] = ev.get("meeting_date") if ev["type"] in MEETINGS else ev.get("ex_date")
    ev["adjusts_price"] = ev["type"] in ADJUSTING
    ev["complete"] = complete(ev)
    ev["article_ids"] = sorted({o["article_id"] for o in obs if o.get("article_id")})
    return ev


def _ts(v: Any) -> float:
    if not v:
        return 0.0
    return datetime.fromisoformat(v).timestamp() if isinstance(v, str) else v.timestamp()


def _diff(old: dict | None, new: dict, fields: Iterable[str]) -> list[dict]:
    """Changed business fields (a new null never counts as a change). old/new stored as strings (BR-02)."""
    if old is None:
        return []
    return [
        {"field": f, "old": _s(old.get(f)), "new": _s(new.get(f))}
        for f in fields
        if new.get(f) is not None and old.get(f) is not None and old.get(f) != new.get(f)
    ]


def _s(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def replay(obs: list[dict], build: Any, fields: Iterable[str]) -> dict:
    """Build the record crawl by crawl (oldest first): history of changes, first_seen, updated_at."""
    runs = sorted({o["crawled_at"] for o in obs}, key=_ts)
    state, history = None, []
    for at in runs:
        new = build([o for o in obs if _ts(o["crawled_at"]) <= _ts(at)])
        if changes := _diff(state, new, fields):
            history.append({"at": at, "changes": changes})
        state = new
    assert state is not None
    state["history"] = history or None
    state["first_seen"] = runs[0]
    state["updated_at"] = history[-1]["at"] if history else runs[0]
    return state


def silver_events(rows: Iterable[dict]) -> list[dict]:
    by_key: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_key[r["event_key"]].append(r)
    return [replay(obs, build_event, EVENT_FIELDS) for _, obs in sorted(by_key.items())]


# ── business results ──────────────────────────────────────────────────
def _json(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) else v


def build_result(arts: list[dict]) -> dict:
    """One (symbol, period) from its articles: newest non-null value of each field wins."""
    arts = sorted(_newest(arts), key=lambda a: (_ts(a.get("published_at") or a.get("crawled_at")), a["article_id"]))
    latest = arts[-1]
    out: dict[str, Any] = {k: latest.get(k) for k in ("symbol", "period", "title", "url", "published_at")}
    out["period_type"] = "quarter" if "Q" in (latest["period"] or "") else "year"
    for f in (*RESULT_FIELDS, "growth", "balance"):
        out[f] = next((_json(a[f]) for a in reversed(arts) if a.get(f) is not None), None)
    growth = (out.get("growth") or {}).get(out["period"]) or {}
    for field, label in GROWTH_KEYS.items():
        if out.get(field) is None and growth.get(label) is not None:
            out[field] = growth[label]
    out["article_ids"] = [a["article_id"] for a in arts]
    return out


def silver_results(rows: Iterable[dict]) -> list[dict]:
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("symbol") and r.get("period"):
            by_key[(r["symbol"], r["period"])].append(r)
    return [replay(arts, build_result, ("title", *RESULT_FIELDS)) for _, arts in sorted(by_key.items())]


# ── ex-date reference price (EV-07, MD-16) ───────────────────────────
def adjusted_reference(ev: dict, prev_close: float) -> float | None:
    """Theoretical reference on the ex-date, in the unit of ``prev_close`` (VND):
    cash D: P − D · stock/bonus a:b: P·a/(a+b) · rights a:b at G: (P·a + G·b)/(a+b)."""
    if not prev_close or not ev.get("complete"):
        return None
    kind, a, b = ev.get("type"), ev.get("ratio_old"), ev.get("ratio_new")
    if kind == "cash_dividend":
        return prev_close - ev["cash_per_share"]
    if kind in ("stock_dividend", "bonus_shares"):
        return prev_close * a / (a + b)
    if kind == "rights_issue":
        return (prev_close * a + ev["issue_price"] * b) / (a + b)
    return None


def session_reference(events: Iterable[dict], prev_close: float | None) -> tuple[float | None, str]:
    """Reference for a session without an official one, given the symbol's price-adjusting events that day.

    Several events the same day apply in turn (cash first). Missing terms → (None, …): do not guess a % change
    (v1: FPT paying 1,000 VND moves the reference 46,050 → 45,050; opening at 45,050 is flat, not −2.2%).
    """
    if prev_close is None:
        return None, "no_prev_close"
    todays = [e for e in events if e.get("type") in ADJUSTING]
    if not todays:
        return prev_close, "prev_close"
    ref: float | None = prev_close
    for e in sorted(todays, key=lambda e: e["type"] != "cash_dividend"):
        ref = adjusted_reference(e, ref) if ref is not None else None
        if ref is None:
            return None, "ex_date_unknown_terms"
    return round(ref, 0), "adjusted_event"


def now_iso() -> str:
    return datetime.now(UTC).isoformat()
