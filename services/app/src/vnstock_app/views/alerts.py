# ruff: noqa: E501
"""Cảnh báo — đã bắn (AL-20, độ trễ AL-35) + luật tự đặt."""

from __future__ import annotations

import streamlit as st

from vnstock_app.common import api, api_send, panel, parse_ts, symbol_picker, vn_num
from vnstock_app.views import Ctx

SEVERITY_ICON = {"warning": "🟠", "info": "🔵", "critical": "🔴"}
STATUS = {"sent": "✅ Slack", "failed": "❌ Slack lỗi", "queued": "⏳ chờ gửi", "held": "⏳ đang gom", "quiet": "🌙 giờ im lặng",
          "quiet_sent": "🌙 đã gửi tóm tắt", "dashboard_only": "🖥️ chỉ dashboard"}  # fmt: skip
RULE_TYPES = {"important_news": "Tin quan trọng (AL-09)", "index_move": "Chỉ số ±% (AL-07)", "breadth_down": "Độ rộng: % mã giảm (AL-07)",
              "fast_move": "Biến động nhanh ±% (AL-05)", "foreign_net": "Khối ngoại ròng, tỷ đ (AL-06)", "pct_change": "±% (AL-02)",
              "volume_spike": "KL đột biến (AL-04)", "ceiling_floor": "Chạm trần/sàn (AL-03)", "price_above": "Giá ≥ nghìn đ (AL-01)",
              "price_below": "Giá ≤ nghìn đ (AL-01)"}  # fmt: skip


def render(ctx: Ctx) -> None:
    st.header("Cảnh báo")
    c1, c2 = st.columns([1, 3])
    hours = c1.selectbox(
        "Trong", [1, 6, 24, 72, 168], index=2, format_func=lambda h: f"{h} giờ" if h < 24 else f"{h // 24} ngày"
    )
    sym = c2.text_input("Lọc theo mã", "").strip().upper()

    @st.fragment(run_every=ctx.refresh)
    def feed() -> None:
        j = api("/alerts", hours=hours, symbol=sym, limit=200)
        m = j["meta"]
        st.caption(
            f"{m['count']} cảnh báo"
            + (
                f" · độ trễ gửi Slack p95 {vn_num(m['latency_p95_s'], 1)} s (n={m['latency_n']}, AL-35 ≤ 10 s)"
                if m.get("latency_p95_s") is not None
                else ""
            )
        )
        if not j["data"]:
            st.info("Chưa có cảnh báo nào trong khoảng này.")
        for a in j["data"]:
            t = parse_ts(a.get("fired_at"))
            with st.container(border=True):
                st.markdown(f"{SEVERITY_ICON.get(a.get('severity'), '⚪')} **{a['title']}**")
                link = (a.get("fields") or {}).get("Link")
                st.caption(
                    f"{a.get('code') or ''} · {a.get('rule_name') or a.get('rule_id')} · {t:%H:%M:%S %d/%m} · {STATUS.get(a.get('status'), a.get('status') or '')}"
                    + (f" · [mở bài]({link})" if link else "")
                )

    panel("Đã bắn", feed)
    st.subheader("Luật tự đặt")
    st.caption(
        "Ngoài luật mặc định (contracts/rules/alerts) và cấu hình theo watchlist. Phạm vi để trống = mọi mã nhận được."
    )
    for r in api("/alert-rules")["data"]:
        a, b, c = st.columns([4, 1, 1])
        a.markdown(f"**{r['name']}** · {RULE_TYPES.get(r['type'], r['type'])}" + (f" ≥ {vn_num(r['threshold'], 1)}" if r.get("threshold") else "")
                   + f" · {', '.join(r['symbols']) if r.get('symbols') else 'mọi mã'} · cooldown {r['cooldown_min']}′")  # fmt: skip
        on = b.toggle("Bật", value=r["enabled"], key=f"rule_on_{r['id']}")
        if on != r["enabled"]:
            api_send(
                "PUT",
                f"/alert-rules/{r['id']}",
                {**{k: r[k] for k in ("name", "type", "symbols", "threshold", "cooldown_min")}, "enabled": on},
            )
            st.rerun()
        if c.button("Xoá", key=f"rule_del_{r['id']}"):
            api_send("DELETE", f"/alert-rules/{r['id']}")
            st.rerun()
    with st.expander("➕ Thêm luật"), st.form("rule_new", clear_on_submit=True):
        name = st.text_input("Tên luật", placeholder="vd: Tin quan trọng toàn thị trường")
        typ = st.selectbox("Loại", list(RULE_TYPES), format_func=RULE_TYPES.get)
        syms = symbol_picker("Phạm vi (để trống = mọi mã; luật chỉ số mặc định VNINDEX)", [], "rule_syms")
        a, b = st.columns(2)
        th = a.number_input("Ngưỡng (%, N×, tỷ đ hoặc giá nghìn đ)", 0.0, 100000.0, 0.0, 0.5)
        cd = b.number_input("Cooldown (phút)", 1, 1440, 30)
        if st.form_submit_button("Thêm", type="primary") and name:
            try:
                api_send(
                    "POST",
                    "/alert-rules",
                    {
                        "name": name,
                        "type": typ,
                        "symbols": syms or None,
                        "threshold": th or None,
                        "cooldown_min": int(cd),
                    },
                )
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))
