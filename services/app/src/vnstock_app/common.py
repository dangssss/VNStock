# ruff: noqa: E501 — UI helpers, one line per formatter
"""Shared UI plumbing for every page: API access (only the Serving API, never Mongo/ES), formatting, colours, panels.

Market money from the API is in VND (``*_vnd``); prices are shown in thousand VND like every Vietnamese price board.
Colours follow docs/04-visualization-management (one constant set for all pages).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/") + "/api/v1"
API_KEY = os.getenv("API_KEY", "")
VN = ZoneInfo("Asia/Ho_Chi_Minh")
UP, DOWN, REF, CEIL, FLOOR = "#16a34a", "#dc2626", "#ca8a04", "#9333ea", "#0891b2"  # docs/04 §màu bảng giá
TOPIC_LABELS = {"ket_qua_kinh_doanh": "KQKD", "co_tuc": "Cổ tức", "dai_hoi_co_dong": "ĐHCĐ", "phat_hanh_tang_von": "Phát hành",
                "giao_dich_noi_bo": "GD nội bộ", "m_and_a": "M&A", "xu_phat_canh_bao": "Xử phạt/cảnh báo", "vi_mo": "Vĩ mô",
                "thi_truong": "Thị trường", "khac": "Khác"}  # fmt: skip
EVENT_ICON = {
    "cash_dividend": "💵",
    "stock_dividend": "📈",
    "bonus_shares": "🎁",
    "rights_issue": "🧾",
    "agm": "🏛️",
    "egm": "🏛️",
    "written_opinion": "✉️",
    "other": "📌",
}
RANGEBREAKS = [
    dict(bounds=["sat", "mon"]),
    dict(bounds=[15.1, 9], pattern="hour"),
    dict(bounds=[11.5, 13], pattern="hour"),
]


# ── API ───────────────────────────────────────────────────────────────
def _headers() -> dict:
    return {"X-API-Key": API_KEY} if API_KEY else {}


def fetch(path: str, params: tuple) -> dict:
    """One GET (tests replace this function)."""
    r = httpx.get(API + path, params=dict(params), headers=_headers(), timeout=20)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=4, show_spinner=False)
def _cached(path: str, params: tuple) -> dict:
    return fetch(path, params)


def api(path: str, **params: Any) -> dict:
    return _cached(path, tuple(sorted((k, v) for k, v in params.items() if v is not None)))


def api_send(method: str, path: str, body: Any = None) -> Any:
    """Write (POST/PATCH/PUT/DELETE), then clear the read cache so the change shows at once."""
    r = httpx.request(method, API + path, json=body, headers=_headers(), timeout=20)
    st.cache_data.clear()
    if r.status_code >= 400:
        try:
            msg = r.json().get("detail")
        except ValueError:
            msg = r.text
        raise RuntimeError(msg if isinstance(msg, str) else str(msg))
    return r.json() if r.content else None


def raw(method: str, path: str, headers: dict | None = None, **kw: Any) -> httpx.Response:
    return httpx.request(method, API + path, headers={**_headers(), **(headers or {})}, timeout=20, **kw)


# ── formatting ────────────────────────────────────────────────────────
def _na(x: Any) -> bool:
    return x is None or (isinstance(x, float) and pd.isna(x))


def vn_num(x: Any, dec: int = 2) -> str:
    if _na(x):
        return "—"
    return f"{x:,.{dec}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_price(vnd: Any) -> str:
    """VND → thousand VND, 2 decimals (price board convention)."""
    return "—" if _na(vnd) else vn_num(vnd / 1000)


def fmt_pct(x: Any) -> str:
    return "—" if _na(x) else ("+" if x > 0 else "") + vn_num(x, 2) + "%"


def fmt_vol(x: Any) -> str:
    if _na(x):
        return "—"
    for div, unit in ((1e9, " tỷ"), (1e6, " tr"), (1e3, " ng")):
        if abs(x) >= div:
            return vn_num(x / div, 1) + unit
    return vn_num(x, 0)


def fmt_bn(x: Any) -> str:
    return "—" if _na(x) else vn_num(x / 1e9, 1) + " tỷ đ"


def fmt_money(x: Any) -> str:
    if _na(x):
        return "—"
    for div, unit, dec in ((1e9, " tỷ đ", 2), (1e6, " tr đ", 2), (1e3, " nghìn đ", 0)):
        if abs(x) >= div:
            return vn_num(x / div, dec) + unit
    return vn_num(x, 0) + " đ"


def color(p: Any) -> str:
    return UP if (p or 0) > 0 else DOWN if (p or 0) < 0 else REF


def vn_date(iso: str | None) -> str:
    return f"{iso[8:10]}/{iso[5:7]}/{iso[:4]}" if iso else "—"


def parse_ts(v: str | None) -> datetime | None:
    if not v:
        return None
    t = datetime.fromisoformat(v.replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(VN)


# ── layout ────────────────────────────────────────────────────────────
def freshness(meta: dict) -> None:
    t = parse_ts(meta.get("as_of"))
    if not t:
        st.caption("Chưa có dữ liệu")
        return
    age = (datetime.now(VN) - t).total_seconds()
    msg = f"Cập nhật lúc {t:%H:%M:%S %d/%m} · phạm vi: {meta.get('scope', '')}"
    if st.session_state.get("trading") and age > 60:
        st.warning(f"⚠️ Dữ liệu cũ {int(age)} giây — {msg}")
    else:
        st.caption(msg)


def panel(title: str, fn: Callable[[], Any]) -> None:
    """ST-10: an error in one chart does not break the others."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        try:
            fn()
        except httpx.HTTPError as e:
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 503:
                st.warning("Dịch vụ dữ liệu tạm thời chưa sẵn sàng. Vui lòng thử lại sau.")
            else:
                st.error(f"Không tải được dữ liệu: {e}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Lỗi hiển thị: {type(e).__name__}: {e}")


def hbar(df: pd.DataFrame, x: str, label_fmt: Callable[[Any], str], xaxis_title: str, key: str | None = None) -> None:
    if df.empty:
        st.info("Chưa có dữ liệu.")
        return
    df = df.iloc[::-1]
    fig = go.Figure(go.Bar(x=df[x], y=df["symbol"], orientation="h", marker_color=[color(p) for p in df.get("pct", [0] * len(df))],
                           text=[label_fmt(v) for v in df[x]], textposition="auto",
                           customdata=df[["name"]].fillna("") if "name" in df else None,
                           hovertemplate="<b>%{y}</b> %{customdata[0]}<br>%{text}<extra></extra>"))  # fmt: skip
    fig.update_layout(height=34 * len(df) + 60, margin=dict(l=0, r=0, t=4, b=0), xaxis_title=xaxis_title)
    st.plotly_chart(fig, use_container_width=True, theme="streamlit", key=key)


def ranking_table(rows: list[dict], extra: dict | None = None, compact: bool = False) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("Không có mã nào thoả điều kiện.")
        return df
    cols = (
        {"symbol": "Mã", "price_vnd": "Giá", "pct": "%"}
        if compact
        else {"symbol": "Mã", "exchange": "Sàn", "price_vnd": "Giá", "pct": "%", "volume": "KL", "value_vnd": "GT"}
    )
    cols.update(extra or {})
    view = df[[c for c in cols if c in df]].rename(columns=cols)
    fmt = {"Giá": fmt_price, "%": fmt_pct, "KL": fmt_vol, "GT": fmt_bn, "Điểm": lambda v: vn_num(v, 2),
           "KL/kỳ vọng": lambda v: "—" if _na(v) else vn_num(v, 1) + "×", "% vs ATH": fmt_pct, "ATH": fmt_price,
           "Số tin": lambda v: "—" if _na(v) else str(int(v))}  # fmt: skip
    styler = view.style.format({k: v for k, v in fmt.items() if k in view}).map(
        lambda v: f"color: {color(v)}", subset=[c for c in ["%"] if c in view]
    )
    st.dataframe(styler, hide_index=True, use_container_width=True)
    return df


def news_list(items: list[dict], max_symbols: int = 8) -> None:
    if not items:
        st.info("Không có tin phù hợp.")
        return
    for n in items:
        t = parse_ts(n.get("published_at"))
        syms = n.get("symbols") or []
        chips = " ".join(f"`{x}`" for x in syms[:max_symbols]) + (
            f" +{len(syms) - max_symbols}" if len(syms) > max_symbols else ""
        )
        topics = " · ".join(TOPIC_LABELS.get(x, x) for x in n.get("topics") or [])
        st.markdown(
            f"**[{n['title']}]({n['url']})**  \n{t:%H:%M %d/%m/%Y} · {topics}  \n{chips}"
            if t
            else f"**[{n['title']}]({n['url']})**"
        )
        body = n.get("snippet") or n.get("summary")
        if body:
            st.caption(body.replace("<em>", "**").replace("</em>", "**"))
        st.divider()


@st.cache_data(ttl=600, show_spinner=False)
def universe() -> dict[str, str]:
    return {d["symbol"]: d.get("name") or "" for d in api("/symbols", limit=2000)["data"]}


def symbol_picker(label: str, default: list[str], key: str) -> list[str]:
    uni = universe()
    return st.multiselect(label, options=sorted(uni), default=[s for s in default if s in uni], key=key,
                          format_func=lambda s: f"{s} · {uni.get(s, '')[:40]}", placeholder="Gõ mã hoặc tên công ty")  # fmt: skip


def event_terms(e: dict) -> str:
    if e.get("cash_per_share"):
        return f"{vn_num(e['cash_per_share'], 0)} đ/cp"
    if e.get("ratio_old") and e.get("ratio_new"):
        return f"tỷ lệ {vn_num(e['ratio_old'], 0)}:{vn_num(e['ratio_new'], 0)}" + (
            f", giá {vn_num(e['issue_price'], 0)} đ" if e.get("issue_price") else ""
        )
    return "chưa rõ số tiền/tỉ lệ" if e.get("adjusts_price") else ""


def event_line(e: dict, show_symbol: bool = True) -> str:
    label = e.get("type_label") or e.get("type", "")
    head = f"{EVENT_ICON.get(e['type'], '📌')} " + (f"**{e['symbol']}** · " if show_symbol else "") + label
    terms = event_terms(e)
    if e["type"] in ("agm", "egm"):
        dates = f"họp {vn_date(e.get('meeting_date'))}"
    else:
        dates = f"GDKHQ {vn_date(e.get('ex_date'))} · ĐKCC {vn_date(e.get('record_date'))} · TH {vn_date(e.get('exec_date'))}"
    flag = " ⚠️ điều khoản mâu thuẫn, cần xem lại" if e.get("conflict_terms") else ""
    return f"{head}{(' — ' + terms) if terms else ''}  \n<span style='color:gray;font-size:0.85em'>{dates}{flag}</span>"
