# ruff: noqa: E501
"""Tin tức — theo mã / danh mục / chủ đề, tìm có hoặc không dấu (DB-50)."""

from __future__ import annotations

import streamlit as st

from vnstock_app.common import TOPIC_LABELS, api, news_list, panel
from vnstock_app.views import Ctx


def render(ctx: Ctx) -> None:
    st.header("Tin tức")
    c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
    mode = c1.radio(
        "Phạm vi", ["Tất cả", "Tin danh mục", "Theo mã"], horizontal=True, help="Tin danh mục = các mã đang có realtime"
    )
    syms = c2.text_input("Mã (cách nhau dấu phẩy)", value="FPT") if mode == "Theo mã" else ""
    topic = c3.selectbox("Chủ đề", ["", *TOPIC_LABELS], format_func=lambda x: "Tất cả" if not x else TOPIC_LABELS[x])
    days = c4.number_input("Số ngày", 1, 90, 7)
    q = st.text_input("Tìm kiếm (có hoặc không dấu)", placeholder="vd: hoa phat co tuc")

    def body() -> None:
        s = ",".join(api("/tracked")["data"]) if mode == "Tin danh mục" else syms
        if mode == "Tin danh mục" and not s:
            st.info("Chưa có mã nào đang được theo dõi realtime.")
            return
        j = api("/news", symbols=s, topic=topic, q=q, days=int(days), limit=40)
        st.caption(
            f"{j['meta']['total']} tin · nguồn {j['meta']['source']} · tìm trong tiêu đề + tóm tắt (không lưu toàn văn — ADR-0009)"
        )
        news_list(j["data"])

    panel("Danh sách tin", body)
