# ruff: noqa: E501
"""Mã cổ phiếu — giá, diễn biến trong khung, nến ngày 1 năm, tin, sự kiện, KQKD (DB-40..44)."""

from __future__ import annotations

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vnstock_app.common import (
    DOWN,
    RANGEBREAKS,
    REF,
    UP,
    api,
    color,
    event_line,
    fmt_bn,
    fmt_pct,
    fmt_price,
    fmt_vol,
    news_list,
    panel,
    vn_num,
)
from vnstock_app.views import Ctx


def symbol_events_panel(sym: str) -> None:
    d = api(f"/symbols/{sym}/events", limit=8)["data"]
    if not d["upcoming"] and not d["past"]:
        st.info("Chưa có sự kiện (crawler quét mã đang theo dõi 1 lần/ngày sau 18:00).")
        return
    if d["upcoming"]:
        st.markdown("**Sắp diễn ra**")
        for e in d["upcoming"]:
            st.markdown(event_line(e, False), unsafe_allow_html=True)
    st.markdown("**Gần đây**")
    for e in d["past"][:6]:
        st.markdown(event_line(e, False), unsafe_allow_html=True)


def symbol_results_panel(sym: str) -> None:
    items = api(f"/symbols/{sym}/results", limit=8)["data"]
    if not items:
        st.info("Chưa có KQKD (crawler quét mã đang theo dõi 1 lần/ngày).")
        return
    rows = []
    for r in items:
        p = r.get("period") or ""
        rows.append({"Kỳ": f"Q{p[5]}/{p[:4]}" if "Q" in p else p, "LNST cty mẹ (tỷ)": vn_num(r.get("npat_parent_bn"), 0),
                     "% LNST": fmt_pct(r.get("npat_yoy_pct")), "% Doanh thu": fmt_pct(r.get("revenue_yoy_pct")),
                     "LNST luỹ kế (tỷ)": vn_num(r.get("ytd_npat_parent_bn"), 0), "% luỹ kế": fmt_pct(r.get("ytd_npat_yoy_pct")),
                     "Sửa đổi": len(r.get("history") or []), "Bài": r.get("url")})  # fmt: skip
    df = pd.DataFrame(rows)
    styler = df.style.map(
        lambda v: f"color: {UP if str(v).startswith('+') else DOWN if str(v).startswith('-') else '#6b7280'}",
        subset=["% LNST", "% Doanh thu", "% luỹ kế"],
    )
    st.dataframe(styler, hide_index=True, use_container_width=True,
                 column_config={"Bài": st.column_config.LinkColumn("Bài", display_text="mở"), "Sửa đổi": st.column_config.NumberColumn(help="Số lần số liệu thay đổi (BR-02)")})  # fmt: skip
    st.caption("Nguồn: bài BCTC trên DNSE Senses · % so với cùng kỳ")


def render(ctx: Ctx) -> None:
    st.header("Mã cổ phiếu")
    sym = st.text_input("Mã", value=st.query_params.get("s") or st.session_state.get("symbol", "FPT")).strip().upper()
    if not sym:
        return
    st.session_state["symbol"] = sym

    @st.fragment(run_every=ctx.refresh)
    def body() -> None:
        try:
            d = api(f"/symbols/{sym}")["data"]
        except httpx.HTTPStatusError:
            st.error(f"Không có dữ liệu cho mã {sym}")
            return
        st.subheader(f"{d['symbol']} · {d.get('name') or ''}")
        a, b, c, e = st.columns(4)
        a.metric("Giá (nghìn đ)", fmt_price(d.get("price_vnd")), fmt_pct(d.get("pct")))
        b.metric("Khối lượng", fmt_vol(d.get("volume")), f"GT {fmt_bn(d.get('value_vnd'))}", delta_color="off")
        c.metric(
            "ATH",
            fmt_price(d.get("ath_vnd")),
            f"{fmt_pct(d.get('pct_from_ath'))} · {d.get('ath_date') or ''}",
            delta_color="off",
        )
        e.metric("Sàn · Ngành", d.get("exchange") or "—", d.get("sector") or "", delta_color="off")
        st.caption(("🟢 Realtime" if d.get("realtime") else "⚪ Ngoài danh sách realtime — số liệu batch")
                   + f" · TC {fmt_price(d.get('ref_price_vnd'))} · trần {fmt_price(d.get('ceiling_price_vnd'))} · sàn {fmt_price(d.get('floor_price_vnd'))}")  # fmt: skip

        def intraday() -> None:
            s = pd.DataFrame(api(f"/symbols/{sym}/series", window=ctx.window)["data"])
            if s.empty:
                st.info("Chưa có dữ liệu trong khung này (khung 1h/24h cần tick realtime).")
                return
            s["t"] = pd.to_datetime(s["t"], utc=True, format="ISO8601").dt.tz_convert("Asia/Ho_Chi_Minh")
            fig = go.Figure(go.Scatter(x=s["t"], y=s["c"] / 1000, mode="lines", line_color=color(d.get("pct"))))
            if d.get("ref_price_vnd"):
                fig.add_hline(y=d["ref_price_vnd"] / 1000, line_dash="dot", line_color=REF, annotation_text="TC")
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="nghìn đ")
            fig.update_xaxes(rangebreaks=RANGEBREAKS)
            st.plotly_chart(fig, use_container_width=True, theme="streamlit")

        def candles() -> None:
            s = pd.DataFrame(api(f"/symbols/{sym}/series", resolution="1D")["data"])
            if s.empty:
                st.info("Chưa có lịch sử.")
                return
            s["t"] = pd.to_datetime(s["t"], utc=True, format="ISO8601").dt.tz_convert("Asia/Ho_Chi_Minh")
            s = s[s["t"] >= s["t"].max() - pd.Timedelta(days=365)]
            fig = go.Figure(go.Candlestick(x=s["t"], open=s["o"] / 1000, high=s["h"] / 1000, low=s["l"] / 1000, close=s["c"] / 1000,
                                           increasing_line_color=UP, decreasing_line_color=DOWN))  # fmt: skip
            fig.update_layout(
                height=340, margin=dict(l=0, r=0, t=10, b=0), xaxis_rangeslider_visible=False, yaxis_title="nghìn đ"
            )
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
            st.plotly_chart(fig, use_container_width=True, theme="streamlit")
            st.caption("Nến ngày 1 năm, giá điều chỉnh DNSE.")

        panel(f"Diễn biến giá ({ctx.window})", intraday)
        panel("Nến ngày (1 năm)", candles)
        panel(f"Tin tức về {sym} (7 ngày)", lambda: news_list(api("/news", symbols=sym, days=7, limit=10)["data"]))

    body()
    c1, c2 = st.columns([2, 3])
    with c1:
        panel(f"Sự kiện {sym}", lambda: symbol_events_panel(sym))
    with c2:
        panel(f"Kết quả kinh doanh {sym}", lambda: symbol_results_panel(sym))
