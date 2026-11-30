"""Pure parsing for DNSE Senses pages (no browser): ids, dates, bronze records. Tested without Playwright.

Page structure (checked 25/11/2026): <article> with <time> "HH:MM dd/mm/yyyy", <h4> title, <h5> sapo, a
"Trong bài viết này" block of /senses/co-phieu-XXX links, div.break-words = article body.
Per ADR-0009 the body text is NEVER extracted — only whether it exists (structure check).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from vnstock_common.market_calendar import VN

ARTICLE_ID = re.compile(r"/senses/tin-tuc/[^?#]*-(\d+)(?:[?#]|$)")
DATETIME = re.compile(r"(\d{1,2}):(\d{2})\s+(\d{2})/(\d{2})/(\d{4})")
STOCK = re.compile(r"[A-Z0-9]{3}")

# Runs in the page. Returns metadata + whether a body exists; never the body text (ADR-0009).
ARTICLE_JS = r"""() => {
  const a = document.querySelector('article'); if (!a) return null;
  const q = s => { const e = a.querySelector(s); return e ? e.innerText.trim() : null; };
  const body = a.querySelector('div.break-words');
  // "Trong bài viết này": every symbol link in <article> OUTSIDE the body. Long lists sit in a carousel, so do not
  // rely on the element right after the label (5/39 articles were missed that way, 25/11/2026).
  const chips = [...a.querySelectorAll('a[href*="/senses/co-phieu-"]')]
     .filter(x => !(body && body.contains(x)))
     .map(x => (x.href.match(/co-phieu-([A-Z0-9]+)/) || [])[1]).filter(Boolean);
  return {time: q('time'), title: q('h4'), sapo: q('h5'), symbols: [...new Set(chips)],
          has_body: !!(body && body.innerText.trim().length > 0)};
}"""

TOP_SEARCH_JS = r"""() => {
  // Cards are NOT /co-phieu- links. Take the SMALLEST ancestor of the heading holding ≥ 3 cards like
  // "SYM ⏎ EXCHANGE - Company", in display order (climbing too far picked symbols of other blocks, 25/11/2026).
  const h = [...document.querySelectorAll('body *')]
     .find(e => !e.children.length && e.textContent.trim() === 'Top tìm kiếm');
  if (!h) return null;
  const card = /(^|\n)([A-Z0-9]{3,10})\s*\n?\s*(HOSE|HNX|UPCOM) - /g;
  for (let box = h.parentElement, i = 0; box && i < 5; box = box.parentElement, i++) {
    const found = [...box.innerText.matchAll(card)].map(m => [m[2], m[3]]);
    if (found.length >= 3) return found;
  }
  return [];
}"""


def article_id(url: str) -> str | None:
    m = ARTICLE_ID.search(url)
    return m.group(1) if m else None


def canonical(url: str) -> str:
    return url.split("?")[0].split("#")[0]


def parse_vn_datetime(text: str | None) -> datetime | None:
    m = DATETIME.search(text or "")
    if not m:
        return None
    hh, mm, dd, mo, yy = map(int, m.groups())
    return datetime(yy, mo, dd, hh, mm, tzinfo=VN).astimezone(UTC)


def news_record(
    url: str,
    seed_symbol: str,
    extracted: dict | None,
    summary_max_chars: int = 1000,
    now: datetime | None = None,
) -> tuple[dict | None, str | None]:
    """(bronze.news_raw record, error). Required: title, publish time and an article body (structure check)."""
    if not extracted:
        return None, "no <article>"
    published = parse_vn_datetime(extracted.get("time"))
    checks = (("title", extracted.get("title")), ("time", published), ("body", extracted.get("has_body")))
    if missing := [name for name, value in checks if not value]:
        return None, "missing " + ",".join(missing)
    now = now or datetime.now(UTC)
    summary = (extracted.get("sapo") or "").strip()[:summary_max_chars] or None
    return {
        "article_id": article_id(url),
        "url": canonical(url),
        "title": extracted["title"],
        "summary": summary,
        "published_at": published.isoformat(),
        "symbols_source": list(dict.fromkeys(extracted.get("symbols") or [])),
        "seed_symbol": seed_symbol,
        "source": "senses.news",
        "crawled_at": now.isoformat(),
        "crawl_date": now.astimezone(VN).date().isoformat(),
    }, None


def parse_top_search(cards: list | None) -> list[str]:
    """[(symbol, exchange)] → stocks only (3 chars; drops derivatives/warrants like 41I1GC000), ordered, unique."""
    out: list[str] = []
    for sym, _exchange in cards or []:
        if STOCK.fullmatch(sym) and sym not in out:
            out.append(sym)
    return out


def top_search_record(symbols: list[str], now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    return {
        "list": "top_search",
        "symbols": symbols,
        "source": "senses.top_search",
        "captured_at": now.isoformat(),
        "capture_date": now.astimezone(VN).date().isoformat(),
    }
