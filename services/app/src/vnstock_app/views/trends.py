# ruff: noqa: E501
"""Xu hướng — điểm xu hướng (CH-02), so với ATH (CH-06), ngành (CH-07)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from vnstock_app.common import DOWN, UP, api, fmt_pct, fmt_price, freshness, panel
from vnstock_app.views import Ctx
from vnstock_app.views.market import trending_table


def render(ctx: Ctx) -> None:
    st.header("Xu hướng")

    @st.fragment(run_every=ctx.refresh)
    def body() -> None:
        freshness(api("/rankings/trending", window=ctx.window, limit=1)["meta"])
        panel("Top xu hướng", lambda: trending_table(ctx, 15))

        def ath() -> None:
            df = pd.DataFrame(api("/rankings/ath", window=ctx.window, exchange=ctx.exchange, limit=20)["data"])
            if df.empty:
                st.info("Chưa có dữ liệu ATH.")
                return
            r = df.iloc[::-1]
            fig = go.Figure(go.Bar(x=r["pct_from_ath"], y=r["symbol"], orientation="h", marker_color=[UP if v >= 0 else DOWN for v in r["pct_from_ath"]],
                                   text=[f"{fmt_pct(p)} · ATH {fmt_price(a)} ({d})" for p, a, d in zip(r["pct_from_ath"], r["ath_vnd"], r["ath_date"], strict=True)],
                                   textposition="auto"))  # fmt: skip
            fig.update_layout(height=26 * len(df) + 60, margin=dict(l=0, r=0, t=4, b=0), xaxis_title="% so với ATH")
            st.plotly_chart(fig, use_container_width=True, theme="streamlit")
            new = df[df["new_ath_in_window"]]
            if not new.empty:
                st.success("Lập đỉnh mới: " + ", ".join(new["symbol"]))
            st.caption("ATH = giá cao nhất (đã điều chỉnh DNSE, lịch sử từ 2000). Mã gần đỉnh nhất.")

        panel("Giá so với đỉnh lịch sử (ATH)", ath)

        def cats() -> None:
            df = pd.DataFrame(api("/categories/trending", window=ctx.window, exchange=ctx.exchange)["data"])
            if df.empty:
                st.info("Chưa có dữ liệu ngành.")
                return
            df = df.dropna(subset=["pct"])
            df = df[df["value_vnd"] > 0]
            fig = px.treemap(df, path=["category"], values="value_vnd", color="pct", color_continuous_scale=[DOWN, "#fde68a", UP],
                             color_continuous_midpoint=0, custom_data=["pct", "advancers", "decliners", "symbols"])  # fmt: skip
            fig.update_traces(texttemplate="<b>%{label}</b><br>%{customdata[0]:+.2f}%",
                              hovertemplate="<b>%{label}</b><br>%{customdata[0]:+.2f}% · tăng %{customdata[1]} / giảm %{customdata[2]} / %{customdata[3]} mã<extra></extra>")  # fmt: skip
            fig.update_layout(height=420, margin=dict(l=0, r=0, t=4, b=0))
            st.plotly_chart(fig, use_container_width=True, theme="streamlit")
            st.caption(
                "Kích thước = giá trị giao dịch, màu = % bình quân gia quyền theo GT. Phân ngành theo bảng giá DNSE."
            )

        panel("Ngành nổi bật", cats)

    body()
