# ruff: noqa: E501
"""Nổi bật — KL đột biến, biến động mạnh, sát/vượt đỉnh (DB-20..24)."""

from __future__ import annotations

import streamlit as st

from vnstock_app.common import api, freshness, panel, ranking_table
from vnstock_app.views import Ctx


def render(ctx: Ctx) -> None:
    st.header("Nổi bật")

    @st.fragment(run_every=ctx.refresh)
    def body() -> None:
        j = api("/highlights", window=ctx.window)
        freshness(j["meta"])
        rules, d = j["meta"]["rules"], j["data"]
        c1, c2, c3 = st.columns(3)
        with c1:
            panel(
                "Khối lượng đột biến",
                lambda: (
                    ranking_table(d["volume_spikes"], {"volume": "KL", "volume_ratio": "KL/kỳ vọng"}, compact=True),
                    st.caption(rules["volume_spike"]),
                ),
            )
        with c2:
            panel(
                "Biến động mạnh",
                lambda: (
                    ranking_table(d["big_moves"], {"exchange": "Sàn", "value_vnd": "GT"}, compact=True),
                    st.caption(rules["big_move"]),
                ),
            )
        with c3:
            panel(
                "Sát / vượt đỉnh lịch sử",
                lambda: (
                    ranking_table(d["near_ath"], {"pct_from_ath": "% vs ATH", "ath_date": "Ngày ATH"}, compact=True),
                    st.caption(rules["near_ath"]),
                ),
            )

    body()
