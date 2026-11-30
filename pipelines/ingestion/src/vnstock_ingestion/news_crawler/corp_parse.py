"""Pure parsing of DNSE Senses corporate events + business results (no browser) → bronze records.

Page structure (v1 checked 26/11/2026, re-checked 30/11/2026):
- /senses/co-phieu-{SYM}/su-kien (client-rendered): "Sự kiện sắp diễn ra" block (no link, no amount):
  type · GD không hưởng quyền · Đăng ký cuối cùng · Thực hiện; then ≤ 20 <a href=/senses/tin-tuc/…-{id}> items
  "DD ⏎ MM/YYYY (= ex-date) ⏎ Type ⏎ Description (ratio, amount) ⏎ Thực hiện: …".
- event detail /senses/tin-tuc/…-{id} (<article>): "Loại sự kiện: …", "Ngày Giao dịch không hưởng quyền: …",
  "Ngày Đăng ký cuối cùng: …", "Ngày thực hiện: …".
- /senses/co-phieu-{SYM}/ket-qua-kinh-doanh: "BCTC …" articles; the article has a summary + 5-period tables.

Bronze keeps one OBSERVATION per page block. Merging observations, summing same-day tranches, the ``complete``
flag and price-adjustment factors are silver work (pipelines/batch, ported from v1 corp_events.py later).
Only extracted numbers/dates are kept — never the article text (ADR-0009).
Ported from archive/v1-poc:pipeline/corp_events.py (parsers unchanged, same regexes).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, date, datetime

from vnstock_common.market_calendar import VN
from vnstock_ingestion.news_crawler.parse import article_id, canonical, parse_vn_datetime

PARSER_VERSION = "1"  # bump when a regex changes: silver then knows which observation is newer

# ── in-page scripts ──────────────────────────────────────────────────
EVENTS_JS = r"""() => {
  const items = [...document.querySelectorAll('a[href*="/senses/tin-tuc/"]')]
     .map(a => ({href: a.href, lines: a.innerText.split('\n')}));
  const h = [...document.querySelectorAll('p,span,div')]
     .find(e => !e.children.length && e.textContent.trim() === 'Sự kiện sắp diễn ra');
  let box = h;
  for (let i = 0; i < 4 && box && !box.innerText.includes('không hưởng quyền'); i++) box = box.parentElement;
  return {items, upcoming: box && box.innerText.includes('không hưởng quyền') ? box.innerText.split('\n') : null};
}"""
RESULTS_LIST_JS = r"""() => [...document.querySelectorAll('a[href*="/senses/tin-tuc/"]')]
   .map(a => ({href: a.href, title: a.innerText.split('\n')[0].trim()})).filter(x => /BCTC/i.test(x.title))"""
# Runs in the page; the text is parsed in Python and NOT stored (ADR-0009).
DETAIL_JS = r"""() => { const a = document.querySelector('article'); if (!a) return null;
   const q = s => { const e = a.querySelector(s); return e ? e.innerText.trim() : null; };
   return {time: q('time'), title: q('h4') || q('h1') || q('h2'), text: a.innerText}; }"""

# ── events ───────────────────────────────────────────────────────────
TYPES = {  # label on the page → contract code
    "trả cổ tức bằng tiền mặt": "cash_dividend",
    "trả cổ tức bằng cổ phiếu": "stock_dividend",
    "thưởng cổ phiếu": "bonus_shares",
    "phát hành thêm": "rights_issue",
    "họp đhcđ thường niên": "agm",
    "họp đhcđ bất thường": "egm",
    "lấy ý kiến cđ bằng văn bản": "written_opinion",
}
MEETINGS = {"agm", "egm"}
PAR_VALUE = 10_000  # VN share par value (VND)
DATE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})")
RATIO = re.compile(r"tỷ lệ\s*(\d+(?:[.,]\d+)?)\s*:\s*(\d+(?:[.,]\d+)?)", re.I)
PCT = re.compile(r"tỷ lệ\s*(\d+(?:[.,]\d+)?)\s*%", re.I)
CASH = re.compile(r"(\d[\d.,]*)\s*đồng\s*/\s*(?:cp|cổ phiếu)", re.I)
PRICE = re.compile(r"giá\s*(\d[\d.,]*)\s*đồng", re.I)
EXEC = re.compile(r"thực hiện\s*:", re.I)  # "Thực hiện quyền mua…" is a description, not the date line
TERMS = ("ratio_old", "ratio_new", "cash_per_share", "issue_price")
EVENT_FIELDS = ("type", "type_label", "title", "ex_date", "record_date", "exec_date", "meeting_date", *TERMS)


def vn_date(text: str | None) -> str | None:
    m = DATE.search(text or "")
    if not m:
        return None
    d, mo, y = map(int, m.groups())
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def vn_number(s: str) -> float:
    """'2.723,12' → 2723.12 · '12500' → 12500 · '1.000' → 1000 (VN: dot = thousands separator)."""
    s = s.strip().rstrip(".,")
    if "," in s:
        return float(s.replace(".", "").replace(",", "."))
    return float(s.replace(".", ""))


def vn_money(s: str) -> float:
    """VND amounts are whole numbers: '12,800' / '12.800' / '1.000.000' are thousands separators (v1 bug TCH/SHS)."""
    s = s.strip().rstrip(".,")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        return float(re.sub(r"[.,]", "", s))
    return vn_number(s)


def type_code(label: str | None) -> str:
    return TYPES.get((label or "").strip().lower(), "other")


def parse_terms(desc: str, kind: str) -> dict:
    """Ratio / cash per share / issue price from the description (EV-09)."""
    out: dict = {}
    if m := RATIO.search(desc or ""):
        out["ratio_old"], out["ratio_new"] = vn_number(m.group(1)), vn_number(m.group(2))
    if kind == "cash_dividend":
        if c := CASH.search(desc or ""):
            out["cash_per_share"] = vn_money(c.group(1))
        elif p := PCT.search(desc or ""):
            out["cash_per_share"] = vn_number(p.group(1)) / 100 * PAR_VALUE
    if kind == "rights_issue" and (p := PRICE.search(desc or "")):
        out["issue_price"] = vn_money(p.group(1))
    if kind in ("stock_dividend", "bonus_shares") and "ratio_old" not in out and (p := PCT.search(desc or "")):
        out["ratio_old"], out["ratio_new"] = 100.0, vn_number(p.group(1))
    return out


def event_key(sym: str, kind: str, key_date: str | None, title: str = "") -> str:
    """EV-04: one event = (symbol, type, ex-date — or meeting date). Neither → hash of the title."""
    return f"{sym}|{kind}|{key_date or hashlib.sha1(title.encode()).hexdigest()[:10]}"  # noqa: S324


def _finalize(sym: str, ev: dict) -> dict:
    if ev["type"] in MEETINGS and not ev.get("meeting_date"):
        ev["meeting_date"] = ev.get("exec_date")
    ev["symbol"] = sym
    ev["event_key"] = event_key(sym, ev["type"], ev.get("ex_date") or ev.get("meeting_date"), ev.get("title", ""))
    return ev


def parse_list_item(sym: str, lines: list[str], href: str | None) -> dict | None:
    """["21", "09/2026", "Thưởng cổ phiếu", "Thưởng cổ phiếu tỷ lệ 10:1", "Thực hiện: -"] → event (origin=list)."""
    lines = [x.strip() for x in lines if x and x.strip()]
    if len(lines) < 3 or not lines[0].isdigit():
        return None
    label = lines[2]
    desc = next((x for x in lines[3:] if not EXEC.match(x)), label)
    exec_line = next((x for x in lines if EXEC.match(x)), "")
    kind = type_code(label)
    ev = {"type": kind, "type_label": label, "title": desc, "ex_date": vn_date(f"{lines[0]}/{lines[1]}")}
    ev |= {"exec_date": vn_date(exec_line), **parse_terms(desc, kind), "origin": "list"}
    if href:
        ev["url"], ev["article_id"] = canonical(href), article_id(href)
    return _finalize(sym, ev)


def parse_upcoming(sym: str, lines: list[str] | None) -> dict | None:
    """'Sự kiện sắp diễn ra' block: [label, "GD không hưởng quyền:", "27/11/2026", "Đăng ký cuối cùng:", …]."""
    lines = [x.strip() for x in lines or [] if x and x.strip() and x.strip() != "Sự kiện sắp diễn ra"]
    if not lines:
        return None
    text = " ".join(lines)

    def get(label: str) -> str | None:
        return vn_date(text.split(label, 1)[1][:16]) if label in text else None

    kind = type_code(lines[0])
    ev = {"type": kind, "type_label": lines[0], "title": lines[0], "ex_date": get("không hưởng quyền:")}
    ev |= {"record_date": get("Đăng ký cuối cùng:"), "exec_date": get("Thực hiện:"), **parse_terms(text, kind)}
    return _finalize(sym, ev | {"origin": "upcoming"})


def parse_detail(text: str) -> dict:
    """Event detail page text → ex/record/exec dates and type (only the fields found)."""
    out: dict = {}
    low = text.lower()
    labels = (
        ("ex_date", "không hưởng quyền:"),
        ("record_date", "đăng ký cuối cùng:"),
        ("exec_date", "ngày thực hiện:"),
    )
    for key, label in labels:
        if label in low:
            i = low.index(label) + len(label)
            out[key] = vn_date(text[i : i + 16])
    if m := re.search(r"Loại sự kiện:\s*([^\n]+?)(?:\s*Ngày|\n|$)", text):
        out["type"] = type_code(m.group(1))
    return {k: v for k, v in out.items() if v}


def detail_observation(list_ev: dict, detail: dict | None) -> dict | None:
    """List item + its detail page → origin=detail observation (list type kept; detail adds record date, time)."""
    if not detail or not detail.get("text"):
        return None
    d = parse_detail(detail["text"])
    published = parse_vn_datetime(detail.get("time"))
    ev = {k: v for k, v in list_ev.items() if k not in ("event_key", "symbol")}
    ev |= {k: v for k, v in d.items() if k != "type"} | {"origin": "detail"}
    ev["published_at"] = published.isoformat() if published else None
    if ev["type"] in MEETINGS:
        ev["meeting_date"] = ev.get("exec_date")
    return _finalize(list_ev["symbol"], ev)


def observation_id(rec: dict) -> str:
    """Same observed content ⇒ same id (run/crawl fields excluded), so unchanged events are not re-sent."""
    body = {k: v for k, v in rec.items() if k not in ("observation_id", "run_id", "crawled_at", "crawl_date")}
    return hashlib.sha1(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()  # noqa: S324


EVENT_RECORD = (*EVENT_FIELDS, "event_key", "symbol", "origin", "article_id", "url", "published_at")


def event_record(ev: dict, run_id: str, now: datetime | None = None) -> dict:
    """Parsed event → bronze.corp_events record (exactly the contract fields)."""
    now = now or datetime.now(UTC)
    rec = {k: ev.get(k) for k in EVENT_RECORD} | {"parser_version": PARSER_VERSION, "source": "senses.events"}
    rec["observation_id"] = observation_id(rec)
    rec |= {"run_id": run_id, "crawled_at": now.isoformat(), "crawl_date": now.astimezone(VN).date().isoformat()}
    return rec


# ── business results ─────────────────────────────────────────────────
PERIOD = re.compile(r"(?:BCTC\s+(?:Quý\s*)?|Quý\s*|Q)([1-4])\s*/\s*(\d{4})", re.I)  # "BCTC 1/2026" exists too
YEAR = re.compile(r"BCTC\s+năm\s+(\d{4})", re.I)
NPAT = re.compile(r"Lợi nhuận sau thuế công ty mẹ[^,.]*?(tăng|giảm)\s*([\d.,]+)%[^,]*?đạt\s*([\d.,]+)\s*tỷ", re.I)
NPAT_ANY = re.compile(r"(?:lợi nhuận|lãi)[^%]*?(tăng|giảm)\s*([\d.,]+)%", re.I)
NPAT_VAL = re.compile(r"(?:đạt|lãi)\s*([\d.,]+)\s*tỷ", re.I)
REV_YOY = re.compile(r"doanh thu thuần\s*(tăng|giảm)\s*([\d.,]+)%", re.I)
YTD_REV = re.compile(r"doanh thu thuần đạt\s*([\d.,]+)\s*tỷ đồng,\s*(tăng|giảm)\s*([\d.,]+)%", re.I)
YTD_NPAT = re.compile(
    r"lũy kế lợi nhuận sau thuế công ty mẹ đạt\s*([\d.,]+)\s*tỷ đồng,\s*(tăng|giảm)\s*([\d.,]+)%", re.I
)
YTD_WORDS = re.compile(r"nửa đầu năm|6 tháng|9 tháng|cả năm|lũy kế|luỹ kế", re.I)
GROWTH_ANY = re.compile(r"(tăng trưởng|tăng|giảm)\s*([\d.,]+)%", re.I)
SECTIONS = {
    "Kết quả kinh doanh": "growth",
    "Tài sản ngắn hạn": "current_assets",
    "Tài sản dài hạn": "long_term_assets",
    "Nợ phải trả": "liabilities",
    "Vốn chủ sở hữu": "equity",
}
PERIOD_HDR = re.compile(r"^(?:Q([1-4])/(\d{4})|(\d{4}))$")
RESULT_NUMBERS = (
    "npat_parent_bn",
    "npat_yoy_pct",
    "revenue_yoy_pct",
    "ytd_revenue_bn",
    "ytd_revenue_yoy_pct",
    "ytd_npat_parent_bn",
    "ytd_npat_yoy_pct",
    "growth",
    "balance",
)


def period_key(text: str) -> str | None:
    if m := PERIOD.search(text or ""):
        return f"{m.group(2)}Q{m.group(1)}"
    y = YEAR.search(text or "")
    return y.group(1) if y else None


def _signed(word: str, num: str) -> float:
    v = vn_number(num)
    return -v if word.lower() == "giảm" else v


def parse_result_title(title: str) -> dict:
    """Titles quoting YEAR-TO-DATE numbers ("… 29,27% trong nửa đầu năm, đạt 7.102,86 tỷ") → ytd_* fields."""
    out: dict = {"period": period_key(title)}
    if YTD_WORDS.search(title):
        if g := GROWTH_ANY.search(title):
            out["ytd_npat_yoy_pct"] = _signed("giảm" if g.group(1).lower() == "giảm" else "tăng", g.group(2))
        if v := NPAT_VAL.search(title):
            out["ytd_npat_parent_bn"] = vn_number(v.group(1))
        return out
    if m := NPAT.search(title):
        out["npat_yoy_pct"], out["npat_parent_bn"] = _signed(m.group(1), m.group(2)), vn_number(m.group(3))
    else:
        if a := NPAT_ANY.search(title):
            out["npat_yoy_pct"] = _signed(a.group(1), a.group(2))
        if v := NPAT_VAL.search(title):
            out["npat_parent_bn"] = vn_number(v.group(1))
    return out


def _table_number(s: str) -> float | None:
    s = s.strip()
    if s.endswith("%"):
        return float(s[:-1].replace(",", ""))  # tables use English decimals: 8.19%
    try:
        return float(s.replace(",", ""))  # 9,854 = 9,854 billion
    except ValueError:
        return None


def parse_result_tables(lines: list[str]) -> dict:
    """5-period tables: {section: {period: {item: value}}} — period like 2026Q3, value in billion VND or %."""
    lines = [x.strip() for x in lines if x and x.strip()]
    out: dict = {}
    i = 0
    while i < len(lines):
        sec = SECTIONS.get(lines[i])
        if not sec:
            i += 1
            continue
        j, periods = i + 1, []
        while j < len(lines) and not PERIOD_HDR.match(lines[j]) and j < i + 6:
            j += 1
        while j < len(lines) and (m := PERIOD_HDR.match(lines[j])):
            periods.append(f"{m.group(2)}Q{m.group(1)}" if m.group(1) else m.group(3))
            j += 1
        table: dict = {p: {} for p in periods}
        while j < len(lines) and lines[j] not in SECTIONS and periods:
            label, vals = lines[j], lines[j + 1 : j + 1 + len(periods)]
            nums = [_table_number(v) for v in vals]
            if len(vals) < len(periods) or any(n is None for n in nums):
                break
            for p, n in zip(periods, nums, strict=True):
                table[p][label] = n
            j += 1 + len(periods)
        if periods:
            out[sec] = table
        i = max(j, i + 1)
    return out


def parse_result_article(title: str, text: str) -> dict:
    """BCTC article → numbers (BR-01). Billion VND; % vs the same period last year."""
    r = parse_result_title(title)
    if m := REV_YOY.search(text):
        r["revenue_yoy_pct"] = _signed(m.group(1), m.group(2))
    if m := YTD_REV.search(text):
        r["ytd_revenue_bn"], r["ytd_revenue_yoy_pct"] = vn_number(m.group(1)), _signed(m.group(2), m.group(3))
    if m := YTD_NPAT.search(text):
        r["ytd_npat_parent_bn"], r["ytd_npat_yoy_pct"] = vn_number(m.group(1)), _signed(m.group(2), m.group(3))
    tables = parse_result_tables(text.splitlines())
    if tables.get("growth"):
        r["growth"] = tables["growth"]
        cur = tables["growth"].get(r.get("period")) or {}
        if r.get("npat_yoy_pct") is None and cur.get("LNST công ty mẹ") is not None:  # quarter % from the table
            r["npat_yoy_pct"] = cur["LNST công ty mẹ"]
        if r.get("revenue_yoy_pct") is None and cur.get("Doanh thu thuần") is not None:
            r["revenue_yoy_pct"] = cur["Doanh thu thuần"]
    bal = {k: v.get(r.get("period")) for k, v in tables.items() if k != "growth" and v.get(r.get("period"))}
    if bal:
        r["balance"] = bal
    return r


def result_record(
    sym: str, href: str, list_title: str, detail: dict | None, run_id: str, now: datetime | None = None
) -> tuple[dict | None, str | None]:
    """BCTC article → (bronze.business_results record, None) or (None, error). Text is parsed, never kept."""
    if not detail or not detail.get("text"):
        return None, "article not found"
    title = detail.get("title") or list_title
    r = parse_result_article(title, detail["text"])
    if not r.get("period"):
        return None, "no period in title"
    now = now or datetime.now(UTC)
    published = parse_vn_datetime(detail.get("time"))
    rec = {"article_id": article_id(href), "url": canonical(href), "symbol": sym, "title": title}
    rec |= {"period": r["period"], "published_at": published.isoformat() if published else None}
    rec |= {k: r.get(k) for k in RESULT_NUMBERS}
    rec |= {"parser_version": PARSER_VERSION, "source": "senses.results", "run_id": run_id}
    rec |= {"crawled_at": now.isoformat(), "crawl_date": now.astimezone(VN).date().isoformat()}
    return rec, None
