# ruff: noqa: E501
"""Thị trường — chỉ số, độ rộng, top tăng/giảm/KL, xu hướng (DB-10..14)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vnstock_app.common import RANGEBREAKS, api, fmt_bn, fmt_pct, fmt_vol, freshness, hbar, panel, ranking_table, vn_num
from vnstock_app.views import Ctx


def trending_table(ctx: Ctx, n: int) -> None:
    j = api("/rankings/trending", window=ctx.window, exchange=ctx.exchange, limit=n)
    ranking_table(j["data"], {"score": "Điểm", "volume_ratio": "KL/kỳ vọng", "news_count": "Số tin"})
    st.caption(
        "Điểm = " + j["meta"].get("formula", "") + ". KL/kỳ vọng = KL trong khung ÷ KL TB 20 phiên cùng thời lượng."
    )


def render(ctx: Ctx) -> None:
    st.header("Thị trường")

    @st.fragment(run_every=ctx.refresh)
    def body() -> None:
        ins = api("/market/insight", window=ctx.window)
        freshness(ins["meta"])

        def indexes() -> None:
            idx = ins["data"]["indexes"]
            for c, i in zip(st.columns(len(idx) or 1), idx, strict=False):
                c.metric(i["index"], vn_num(i["value"]), fmt_pct(i["pct_window"]))
            fig = go.Figure()
            for i in idx:
                if i["index"] in ("VNINDEX", "VN30") and i["series"]:
                    s = pd.DataFrame(i["series"], columns=["t", "v"])
                    fig.add_scatter(x=pd.to_datetime(s["t"], format="ISO8601"), y=s["v"], mode="lines", name=i["index"])
            fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
            fig.update_xaxes(rangebreaks=RANGEBREAKS)
            st.plotly_chart(fig, use_container_width=True, theme="streamlit")
            t = ins["data"]["totals"]
            a, b, c, d = st.columns(4)
            a.metric("Tăng / Giảm / Đứng", f"{t['advancers']} / {t['decliners']} / {t['unchanged']}")
            b.metric("KL khớp lệnh", fmt_vol(t["volume_shares"]), help="Khớp lệnh lô chẵn, không gồm thoả thuận")
            c.metric("GT khớp lệnh", fmt_bn(t["value_vnd"]))
            d.metric(
                "Mã đột biến KL", t.get("volume_spike_count", 0), help="KL ≥ 2× KL TB 20 phiên (metrics/market.yaml)"
            )

        panel("Market insight — chỉ số, độ rộng", indexes)

        def ranked(kind: str, x: str, fmt, title: str) -> None:  # noqa: ANN001
            rows = api(f"/rankings/{kind}", window=ctx.window, exchange=ctx.exchange)["data"]
            hbar(pd.DataFrame(rows), x, fmt, title, key=f"hbar_{kind}")  # same data in two charts must not clash

        c1, c2, c3 = st.columns(3)
        with c1:
            panel("Top tăng", lambda: ranked("gainers", "pct", fmt_pct, "% thay đổi"))
        with c2:
            panel("Top giảm", lambda: ranked("losers", "pct", fmt_pct, "% thay đổi"))
        with c3:
            panel("KL lớn nhất", lambda: ranked("volume", "volume", fmt_vol, "Khối lượng (CP)"))
        panel("Top xu hướng", lambda: trending_table(ctx, 10))

    body()
