"""Symbol tagging (PRD-04 NW-07/08) and keyword topic rules (NW-09, Q6: no LLM). Pure, no I/O.

Ported unchanged from archive/v1-poc:pipeline/news_tagging.py, except that the article body is no longer stored
(ADR-0009): symbols and topics are found in title + summary (sapo) only. ``TAGGER_VERSION`` goes on every output
record — bump it whenever a rule changes so silver can tell which rows to recompute.
"""

from __future__ import annotations

import re
import unicodedata

TAGGER_VERSION = "rules-1"

# Abbreviations that are also listed tickers → only accepted with a "mã/cổ phiếu" or "(HoSE: XXX)" context.
# Intersected with the real universe at run time, so unlisted ones drop out by themselves.
COMMON_ABBREVIATIONS = {
    "VND", "USD", "EUR", "JPY", "CNY", "HCM", "CEO", "CFO", "GDP", "CPI", "PMI", "FDI", "FED", "VAT", "ETF", "IPO",
    "EPS", "ROE", "ROA", "NAV", "OTC", "ESG", "API", "APP", "VIP", "SME", "BTC", "LNG", "CNG", "BOT", "TTC", "EVN",
}  # fmt: skip
TOKEN = re.compile(r"(?<![A-Za-z0-9À-ỹ])([A-Z][A-Z0-9]{2})(?![A-Za-z0-9À-ỹ])")
CONTEXT_BEFORE = re.compile(r"(mã|cổ phiếu|cp|chứng khoán|ticker)\s*(chứng khoán\s*)?[:\-]?\s*$", re.I)
CONTEXT_AFTER = re.compile(r"^\s*\(\s*(hose|hnx|upcom)\b", re.I)
CONTEXT_EXCHANGE = re.compile(r"\((hose|hnx|upcom)\s*:\s*$", re.I)


def find_symbols(text: str, universe: set[str]) -> list[str]:
    """Listed symbols written in ``text`` (in order of appearance, no duplicates)."""
    out: list[str] = []
    ambiguous = COMMON_ABBREVIATIONS & universe
    for m in TOKEN.finditer(text or ""):
        sym = m.group(1)
        if sym not in universe or sym in out:
            continue
        if sym in ambiguous:
            before, after = text[max(0, m.start() - 25) : m.start()], text[m.end() : m.end() + 10]
            if not (CONTEXT_BEFORE.search(before) or CONTEXT_EXCHANGE.search(before) or CONTEXT_AFTER.search(after)):
                continue
        out.append(sym)
    return out


TOPICS = {
    "ket_qua_kinh_doanh": ["kết quả kinh doanh", "kqkd", "lợi nhuận", "doanh thu", "báo cáo tài chính", "bctc",
                           "lãi ròng", "lỗ ròng", "lãi sau thuế", "biên lợi nhuận", "quý i", "quý ii", "quý iii", "quý iv"],  # noqa: E501
    "co_tuc": ["cổ tức", "chia thưởng", "cổ phiếu thưởng", "tạm ứng cổ tức", "chốt quyền"],
    "dai_hoi_co_dong": ["đại hội đồng cổ đông", "đhđcđ", "đhcđ", "đại hội cổ đông", "lấy ý kiến cổ đông"],
    "phat_hanh_tang_von": ["phát hành", "tăng vốn", "chào bán", "quyền mua", "esop", "trái phiếu"],
    "giao_dich_noi_bo": ["đăng ký mua", "đăng ký bán", "cổ đông lớn", "người nội bộ", "thoái vốn", "người có liên quan",
                         "giao dịch cổ phiếu quỹ", "cổ phiếu quỹ"],
    "m_and_a": ["sáp nhập", "mua lại", "thâu tóm", "m&a", "hợp nhất"],
    "xu_phat_canh_bao": ["xử phạt", "bị phạt", "vi phạm", "diện cảnh báo", "diện kiểm soát", "đình chỉ", "hủy niêm yết",
                         "huỷ niêm yết", "hạn chế giao dịch", "khởi tố"],
    "vi_mo": ["lãi suất", "tỷ giá", "lạm phát", "gdp", "ngân hàng nhà nước", "nhnn", "fed", "chính sách tiền tệ", "cpi"],  # noqa: E501
    "thi_truong": ["vn-index", "vnindex", "phiên giao dịch", "khối ngoại", "thanh khoản", "bán ròng", "mua ròng",
                   "hnx-index", "upcom-index", "chỉ số"],
}  # fmt: skip
TITLE_WEIGHT = 3


def _norm(s: str | None) -> str:
    return unicodedata.normalize("NFC", (s or "").lower())


def classify(title: str, text: str, max_topics: int = 3) -> list[str]:
    """1–3 highest-scoring topics (title keywords weigh 3×). Nothing matches → ['khac']."""
    t, b = _norm(title), _norm(text)
    scores = {}
    for topic, kws in TOPICS.items():
        if sc := sum(TITLE_WEIGHT * t.count(k) + b.count(k) for k in kws):
            scores[topic] = sc
    if not scores:
        return ["khac"]
    ranked = sorted(scores, key=lambda k: -scores[k])
    top = scores[ranked[0]]
    return [k for k in ranked[:max_topics] if scores[k] >= max(2, top * 0.25)] or ranked[:1]


def tag(raw: dict, universe: set[str]) -> dict:
    """bronze.news_raw record → silver.news_tagged record.

    ``universe`` empty (instrument list not available yet) ⇒ Senses symbols are kept as-is and no extra symbols are
    searched for, rather than dropping everything.
    """
    src = [s for s in raw.get("symbols_source") or [] if s in universe or not universe]
    mentioned = find_symbols(f"{raw.get('title') or ''}\n{raw.get('summary') or ''}", universe)
    extra = [s for s in mentioned if s not in src]
    return {
        "article_id": raw["article_id"],
        "url": raw["url"],
        "title": raw["title"],
        "summary": raw.get("summary"),
        "published_at": raw.get("published_at"),
        "symbols": src + extra,
        "symbols_source": src,
        "symbols_mentioned": extra,
        "seed_symbol": raw.get("seed_symbol"),
        "topics": classify(raw["title"], raw.get("summary") or ""),
        "tagger_version": TAGGER_VERSION,
        "crawl_date": raw["crawl_date"],
    }
