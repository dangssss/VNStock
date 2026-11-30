# ruff: noqa: E501
"""Watchlist — bảng giá (DB-30), mã trong list, cấu hình cảnh báo theo contract (PF-01..04)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from vnstock_app.common import (
    CEIL,
    FLOOR,
    api,
    api_send,
    color,
    fmt_bn,
    fmt_pct,
    fmt_price,
    fmt_vol,
    freshness,
    symbol_picker,
    vn_num,
)
from vnstock_app.views import Ctx

OVERRIDE_FIELDS = {
    "pct_change": "±% so với TC (AL-02)",
    "volume_spike": "KL ≥ N× kỳ vọng (AL-04)",
    "price_above": "Giá ≥ nghìn đ (AL-01)",
    "price_below": "Giá ≤ nghìn đ (AL-01)",
}


def effective(defaults: list[dict], cfg: dict) -> dict:
    """Contract default per rule type, overridden by the watchlist's own value (false = off)."""
    out: dict = {"enabled": cfg.get("enabled", True), "cooldown_min": cfg.get("cooldown_min")}
    for r in defaults:
        v = cfg.get(r["name"], cfg.get(r["type"]))
        out[r["type"]] = (r.get("threshold") if r.get("threshold") is not None else True) if v is None else v
        out.setdefault("_window_" + r["type"], r.get("window"))
    return out


def price_style(row: pd.Series) -> list[str]:
    def c() -> str:
        if row.get("at_ceiling"):
            return f"color: {CEIL}"
        if row.get("at_floor"):
            return f"color: {FLOOR}"
        return f"color: {color(row.get('%'))}"

    return [c() if k in ("Giá", "%") else "" for k in row.index]


def render(ctx: Ctx) -> None:
    st.header("Watchlist")
    j = api("/watchlists")
    lists, defaults = j["data"], j["meta"].get("defaults") or []
    names = {w["id"]: w["name"] for w in lists}
    c1, c2 = st.columns([3, 2])
    with c2.popover("➕ Tạo watchlist", use_container_width=True), st.form("wl_new", clear_on_submit=True):
        name = st.text_input("Tên", placeholder="vd: Đang nắm giữ")
        syms = symbol_picker("Mã", [], "wl_new_syms")
        if st.form_submit_button("Tạo") and name:
            try:
                st.session_state["wl"] = api_send("POST", "/watchlists", {"name": name, "symbols": syms})["data"]["id"]
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))
    if not lists:
        st.info("Chưa có watchlist. Tạo một list để theo dõi giá và nhận cảnh báo Slack.")
        return
    ids = list(names)
    cur = st.session_state.get("wl") if st.session_state.get("wl") in names else ids[0]
    wid = c1.selectbox("Danh sách", ids, index=ids.index(cur), format_func=names.get)
    st.session_state["wl"] = wid
    wl = next(w for w in lists if w["id"] == wid)
    t_board, t_syms, t_alert = st.tabs(["Bảng giá", "Mã trong list", "Cấu hình cảnh báo"])

    with t_board:
        min_bn = st.number_input(
            "GT khớp tối thiểu (tỷ đ)", 0.0, 1000.0, 0.0, 0.5, help="DB-13: ẩn mã thanh khoản thấp"
        )

        @st.fragment(run_every=ctx.refresh)
        def board() -> None:
            b = api(f"/watchlists/{wid}/board", min_value=min_bn * 1e9)
            freshness(b["meta"])
            df = pd.DataFrame(b["data"])
            if df.empty:
                st.info("List chưa có mã nào (hoặc mọi mã bị ẩn do GT tối thiểu).")
                return
            cols = {"symbol": "Mã", "name": "Tên", "price_vnd": "Giá", "pct": "%", "volume": "KL", "value_vnd": "GT", "ref_price_vnd": "TC",
                    "ceiling_price_vnd": "Trần", "floor_price_vnd": "Sàn", "source": "Nguồn"}  # fmt: skip
            view = df[[c for c in cols if c in df]].rename(columns=cols)
            view["at_ceiling"], view["at_floor"] = df["at_ceiling"], df["at_floor"]
            styler = view.style.apply(price_style, axis=1).format(
                {
                    "Giá": fmt_price,
                    "%": fmt_pct,
                    "KL": fmt_vol,
                    "GT": fmt_bn,
                    "TC": fmt_price,
                    "Trần": fmt_price,
                    "Sàn": fmt_price,
                },
                na_rep="—",
            )
            st.dataframe(
                styler,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "at_ceiling": None,
                    "at_floor": None,
                    "Tên": st.column_config.TextColumn(width="medium"),
                },
            )
            if b["meta"].get("hidden_by_min_value"):
                st.caption(f"Ẩn {b['meta']['hidden_by_min_value']} mã có GT < {vn_num(min_bn, 1)} tỷ")

        board()

    with t_syms:
        with st.form(f"wl_syms_{wid}"):
            syms = symbol_picker("Mã", wl["symbols"], f"wl_syms_pick_{wid}")
            new_name = st.text_input("Đổi tên", value=wl["name"])
            if st.form_submit_button("Lưu", type="primary"):
                try:
                    api_send("PATCH", f"/watchlists/{wid}", {"name": new_name, "symbols": syms})
                    st.success("Đã lưu — feed realtime + cảnh báo áp dụng trong ≤ 1 phút (PF-01)")
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))
        if st.button("🗑️ Xoá watchlist", key=f"del_{wid}"):
            st.session_state["confirm_del"] = wid
        if st.session_state.get("confirm_del") == wid:
            st.warning(f"Xoá hẳn '{wl['name']}'? Không hoàn tác được.")
            if st.button("Xác nhận xoá", type="primary", key=f"del_ok_{wid}"):
                api_send("DELETE", f"/watchlists/{wid}")
                st.session_state.pop("confirm_del", None)
                st.session_state.pop("wl", None)
                st.rerun()

    with t_alert:
        eff = effective(defaults, wl.get("alert_defaults") or {})
        with st.form(f"wl_alert_{wid}"):
            st.markdown("**Mặc định cho cả list** (PF-04) — mặc định lấy từ `contracts/rules/alerts/default.yaml`")
            a, b, c = st.columns(3)
            enabled = a.toggle("Bật cảnh báo", value=bool(eff["enabled"]))
            pct = a.number_input("±% so với tham chiếu (AL-02)", 0.1, 30.0, float(eff.get("pct_change") or 5), 0.5)
            fnet = a.number_input(
                "Khối ngoại ròng mỗi bậc (tỷ đ, AL-06)", 1.0, 10000.0, float(eff.get("foreign_net") or 20), 5.0
            )
            vol = b.number_input(
                "KL đột biến ≥ N× kỳ vọng (AL-04)", 1.0, 50.0, float(eff.get("volume_spike") or 2), 0.5
            )
            fast = b.number_input(
                f"Biến động nhanh ±% trong {eff.get('_window_fast_move') or 'PT5M'} (AL-05)",
                0.1,
                30.0,
                float(eff.get("fast_move") or 2),
                0.5,
            )
            evd = b.number_input(
                "Báo trước GDKHQ/ĐHCĐ (ngày, AL-10; 0 = tắt)",
                0,
                30,
                int(eff.get("corp_event") or 0) if eff.get("corp_event") is not False else 0,
            )
            cd = c.number_input("Cooldown (phút, AL-30; 0 = theo luật)", 0, 1440, int(eff.get("cooldown_min") or 0))
            cf = c.toggle("Chạm trần / sàn (AL-03)", value=eff.get("ceiling_floor") is not False)
            news = c.toggle("Tin mới về mã (AL-08)", value=eff.get("news_mention") is not False)
            res = c.toggle("KQKD mới (BR-03)", value=eff.get("business_result") is not False)
            st.markdown("**Ghi đè theo mã** — để trống = dùng mặc định")
            ov = wl.get("overrides") or {}
            grid = pd.DataFrame(
                [{"Mã": s, **{lbl: ov.get(s, {}).get(k) for k, lbl in OVERRIDE_FIELDS.items()}} for s in wl["symbols"]],
                columns=["Mã", *OVERRIDE_FIELDS.values()],
            )
            edited = st.data_editor(grid, hide_index=True, use_container_width=True, disabled=["Mã"], key=f"ov_{wid}",
                                    column_config={lbl: st.column_config.NumberColumn(min_value=0.0, step=0.1) for lbl in OVERRIDE_FIELDS.values()})  # fmt: skip
            if st.form_submit_button("Lưu cấu hình", type="primary"):
                overrides = {}
                for _, r in edited.iterrows():
                    o = {k: float(r[lbl]) for k, lbl in OVERRIDE_FIELDS.items() if pd.notna(r[lbl]) and r[lbl] > 0}
                    if o:
                        overrides[r["Mã"]] = o
                cfg = {"enabled": enabled, "pct_change": pct, "volume_spike": vol, "fast_move": fast, "foreign_net": fnet,
                       "corp_event": int(evd) if evd else False, "ceiling_floor": cf, "news_mention": news, "business_result": res}  # fmt: skip
                if cd:
                    cfg["cooldown_min"] = int(cd)
                try:
                    api_send("PATCH", f"/watchlists/{wid}", {"alert_defaults": cfg, "overrides": overrides})
                    st.success("Đã lưu — alert engine nạp lại luật trong ≤ 30 giây")
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))
