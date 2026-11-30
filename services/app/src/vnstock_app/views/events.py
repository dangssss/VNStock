# ruff: noqa: E501
"""Lịch sự kiện doanh nghiệp — tháng / tuần / theo mã (EV-05, DB-51)."""

from __future__ import annotations

import calendar as pycal
from datetime import date, datetime, timedelta
from html import escape

import streamlit as st

from vnstock_app.common import EVENT_ICON, VN, api, event_line, panel, vn_date
from vnstock_app.views import Ctx
from vnstock_app.views.symbol import symbol_events_panel

LABELS = {"cash_dividend": "Cổ tức tiền", "stock_dividend": "Cổ tức CP", "bonus_shares": "Thưởng CP", "rights_issue": "Quyền mua",
          "agm": "ĐHCĐ", "egm": "ĐHCĐ bất thường", "written_opinion": "Lấy ý kiến CĐ"}  # fmt: skip
WEEKDAYS = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]


def month_grid(start: date, by: dict, today: date) -> str:
    cells = []
    for week in pycal.Calendar().monthdatescalendar(start.year, start.month):
        row = []
        for d in week:
            evs = by.get(d.isoformat(), [])
            chips = "".join(
                f"<div title='{escape(e.get('title') or '')}' style='font-size:0.75em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis'>{EVENT_ICON.get(e['type'], '📌')} {e['symbol']}</div>"
                for e in evs[:4]
            )
            more = f"<div style='font-size:0.7em;color:gray'>+{len(evs) - 4}</div>" if len(evs) > 4 else ""
            style = ("opacity:0.35;" if d.month != start.month else "") + (
                "outline:2px solid #ca8a04;" if d == today else ""
            )
            row.append(
                f"<td style='vertical-align:top;width:14%;height:84px;padding:4px;border:1px solid rgba(128,128,128,.25);{style}'><div style='font-weight:600;font-size:0.8em'>{d.day}</div>{chips}{more}</td>"
            )
        cells.append("<tr>" + "".join(row) + "</tr>")
    head = "".join(
        f"<th style='font-size:0.8em;padding:4px'>{x}</th>" for x in ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
    )
    return (
        f"<table style='width:100%;border-collapse:collapse;table-layout:fixed'><tr>{head}</tr>{''.join(cells)}</table>"
    )


def render(ctx: Ctx) -> None:
    st.header("Lịch sự kiện doanh nghiệp")
    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
    view = c1.radio("Xem theo", ["Tháng", "Tuần", "Theo mã"], horizontal=True)
    scope = c2.selectbox(
        "Phạm vi",
        ["all", "watchlist", "tracked"],
        format_func={"tracked": "Mã có realtime", "watchlist": "Watchlist", "all": "Tất cả đã thu thập"}.get,
    )
    types = c3.multiselect("Loại", list(LABELS), format_func=LABELS.get, placeholder="Tất cả")
    today = datetime.now(VN).date()
    if view == "Theo mã":
        sym = c4.text_input("Mã", value=st.session_state.get("symbol", "FPT")).strip().upper()
        panel(f"Sự kiện {sym}", lambda: symbol_events_panel(sym))
        return
    if view == "Tháng":
        start = c4.date_input("Tháng", value=today.replace(day=1), format="DD/MM/YYYY").replace(day=1)
        end = start.replace(day=pycal.monthrange(start.year, start.month)[1])
    else:
        wk = c4.date_input("Tuần chứa ngày", value=today, format="DD/MM/YYYY")
        start = wk - timedelta(days=wk.weekday())
        end = start + timedelta(days=6)

    def body() -> None:
        j = api("/corp-events", start=start.isoformat(), end=end.isoformat(), scope=scope, types=",".join(types))
        m, items = j["meta"], j["data"]
        st.caption(
            f"{m['count']} sự kiện · {vn_date(m['start'])} – {vn_date(m['end'])} · ngày = GDKHQ (quyền) hoặc ngày họp (ĐHCĐ)"
        )
        by: dict = {}
        for e in items:
            by.setdefault(e["event_date"], []).append(e)
        if view == "Tháng":
            st.markdown(month_grid(start, by, today), unsafe_allow_html=True)
            st.markdown("")
        if not by:
            st.info("Không có sự kiện trong khoảng này (crawler chỉ quét mã đang theo dõi; lịch thêm dần mỗi ngày).")
            return
        for d in sorted(by):
            dd = date.fromisoformat(d)
            st.markdown(f"**{WEEKDAYS[dd.weekday()]} {vn_date(d)}**" + (" · hôm nay" if dd == today else ""))
            for e in by[d]:
                st.markdown(event_line(e), unsafe_allow_html=True)

    panel("Lịch", body)
