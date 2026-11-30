# ruff: noqa: E501
"""Danh mục đầu tư — lãi/lỗ (PF-05, DB-32), vị thế, nhập/xuất CSV (PF-06). Giá vốn: nghìn đ/cp."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from vnstock_app.common import api, api_send, color, fmt_money, fmt_pct, freshness, raw, universe, vn_num
from vnstock_app.views import Ctx


def render(ctx: Ctx) -> None:
    st.header("Danh mục đầu tư")
    st.caption(
        "Giá & giá vốn: nghìn đ/cp · Lãi/lỗ theo giá hiện tại (realtime nếu có, không thì batch). Chưa điều chỉnh giá vốn theo cổ tức cổ phiếu."
    )
    lists = api("/portfolios")["data"]
    names = {p["id"]: p["name"] for p in lists}
    c1, c2 = st.columns([3, 2])
    with c2.popover("➕ Tạo danh mục", use_container_width=True), st.form("pf_new", clear_on_submit=True):
        name = st.text_input("Tên", placeholder="vd: Tài khoản chính")
        if st.form_submit_button("Tạo") and name:
            try:
                st.session_state["pf"] = api_send("POST", "/portfolios", {"name": name})["data"]["id"]
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))
    if not lists:
        st.info("Chưa có danh mục. Tạo một danh mục rồi nhập vị thế (bảng hoặc file CSV).")
        return
    ids = list(names)
    cur = st.session_state.get("pf") if st.session_state.get("pf") in names else ids[0]
    pid = c1.selectbox("Danh mục", ids, index=ids.index(cur), format_func=names.get)
    st.session_state["pf"] = pid
    port = next(p for p in lists if p["id"] == pid)
    t_val, t_edit, t_csv = st.tabs(["Lãi/lỗ", "Vị thế", "Nhập/xuất CSV"])

    with t_val:

        @st.fragment(run_every=ctx.refresh)
        def val() -> None:
            j = api(f"/portfolios/{pid}/valuation")
            freshness(j["meta"])
            t = j["meta"]["totals"]
            if not j["data"]:
                st.info("Danh mục chưa có vị thế.")
                return
            a, b, c, d = st.columns(4)
            a.metric("Giá trị thị trường", fmt_money(t["value_vnd"]))
            b.metric("Giá vốn", fmt_money(t["cost_vnd"]))
            c.metric("Lãi/lỗ", fmt_money(t["pnl_vnd"]), fmt_pct(t["pnl_pct"]))
            d.metric("Lãi/lỗ trong ngày", fmt_money(t["day_pnl_vnd"]), fmt_pct(t["day_pct"]))
            df = pd.DataFrame(j["data"])
            cols = {
                "symbol": "Mã",
                "qty": "SL",
                "avg_cost": "Giá vốn",
                "price": "Giá",
                "day_pct": "% ngày",
                "value_vnd": "Giá trị",
                "pnl_vnd": "Lãi/lỗ",
                "pnl_pct": "% lãi/lỗ",
                "weight_pct": "Tỉ trọng",
            }
            view = df[list(cols)].rename(columns=cols)
            styler = view.style.format({"SL": lambda v: vn_num(v, 0), "Giá vốn": vn_num, "Giá": vn_num, "% ngày": fmt_pct, "Giá trị": fmt_money, "Lãi/lỗ": fmt_money,
                                        "% lãi/lỗ": fmt_pct, "Tỉ trọng": lambda v: vn_num(v, 1) + "%"}, na_rep="—").map(lambda v: f"color: {color(v)}", subset=["% ngày", "Lãi/lỗ", "% lãi/lỗ"])  # fmt: skip
            left, right = st.columns([3, 2])
            left.dataframe(styler, hide_index=True, use_container_width=True)
            fig = px.pie(df, names="symbol", values="value_vnd", hole=0.5)
            fig.update_traces(textinfo="label+percent", hovertemplate="%{label}: %{value:,.0f} đ<extra></extra>")
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
            right.plotly_chart(fig, use_container_width=True, theme="streamlit")
            if t.get("unpriced"):
                st.warning(f"Chưa có giá cho: {', '.join(t['unpriced'])} — đang tính theo giá vốn")

        val()

    with t_edit:
        uni = universe()
        grid = pd.DataFrame(port["positions"] or [], columns=["symbol", "qty", "avg_cost", "note"])
        edited = st.data_editor(grid, num_rows="dynamic", hide_index=True, use_container_width=True, key=f"pf_grid_{pid}",
                                column_config={"symbol": st.column_config.SelectboxColumn("Mã", options=sorted(uni), required=True),
                                               "qty": st.column_config.NumberColumn("Số lượng", min_value=1, step=100, format="%d", required=True),
                                               "avg_cost": st.column_config.NumberColumn("Giá vốn (nghìn đ)", min_value=0.01, step=0.05, format="%.2f", required=True),
                                               "note": st.column_config.TextColumn("Ghi chú")})  # fmt: skip
        a, b, _ = st.columns([1, 1, 3])
        if a.button("Lưu vị thế", type="primary", key=f"pf_save_{pid}"):
            rows = [{"symbol": r["symbol"], "qty": int(r["qty"]), "avg_cost": float(r["avg_cost"]), "note": r["note"] if isinstance(r["note"], str) and r["note"] else None}
                    for _, r in edited.dropna(subset=["symbol", "qty", "avg_cost"]).iterrows()]  # fmt: skip
            try:
                api_send("PATCH", f"/portfolios/{pid}", {"positions": rows})
                st.success(f"Đã lưu {len(rows)} vị thế (mã trùng được gộp theo giá vốn bình quân)")
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))
        if b.button("🗑️ Xoá danh mục", key=f"pf_del_{pid}"):
            st.session_state["pf_confirm_del"] = pid
        if st.session_state.get("pf_confirm_del") == pid:
            st.warning(f"Xoá hẳn danh mục '{port['name']}'? Không hoàn tác được.")
            if st.button("Xác nhận xoá", type="primary", key=f"pf_del_ok_{pid}"):
                api_send("DELETE", f"/portfolios/{pid}")
                st.session_state.pop("pf_confirm_del", None)
                st.session_state.pop("pf", None)
                st.rerun()

    with t_csv:
        st.markdown("**Xuất**")
        r = raw("GET", f"/portfolios/{pid}/export")
        st.download_button(
            "⬇️ Tải CSV",
            r.content if r.status_code == 200 else b"",
            file_name=f"{port['name']}.csv",
            mime="text/csv",
            disabled=r.status_code != 200,
        )
        st.markdown(
            "**Nhập** — cột `symbol/Mã`, `qty/Số lượng`, `avg_cost/Giá vốn` (nghìn đ; nhập theo đồng như 45150 sẽ tự đổi), `note` tuỳ chọn; phân cách `,` hoặc `;`"
        )
        up = st.file_uploader("File CSV", type=["csv", "txt"], key=f"pf_up_{pid}")
        mode = st.radio(
            "Cách nhập",
            ["replace", "merge"],
            horizontal=True,
            format_func={"replace": "Thay toàn bộ", "merge": "Gộp vào vị thế hiện có"}.get,
            key=f"pf_mode_{pid}",
        )
        if up is not None:
            text = up.getvalue().decode("utf-8-sig", errors="replace")
            chk = raw(
                "POST",
                f"/portfolios/{pid}/import",
                params={"mode": mode, "dry_run": "true"},
                content=text.encode(),
                headers={"Content-Type": "text/csv"},
            )
            if chk.status_code == 422:
                det = chk.json().get("detail")
                st.error(
                    "File có lỗi, chưa nhập gì:\n\n"
                    + "\n".join(f"- {e}" for e in (det.get("errors") if isinstance(det, dict) else [str(det)]))
                )
            elif chk.status_code >= 400:
                st.error(f"Lỗi {chk.status_code}: {chk.text[:200]}")
            else:
                preview = chk.json()["data"]["positions"]
                st.dataframe(pd.DataFrame(preview), hide_index=True, use_container_width=True)
                if st.button(f"Xác nhận nhập {len(preview)} vị thế", type="primary", key=f"pf_imp_{pid}"):
                    ok = raw(
                        "POST",
                        f"/portfolios/{pid}/import",
                        params={"mode": mode},
                        content=text.encode(),
                        headers={"Content-Type": "text/csv"},
                    )
                    st.cache_data.clear()
                    if ok.status_code == 200:
                        st.success("Đã nhập")
                        st.rerun()
                    st.error(ok.text[:200])
