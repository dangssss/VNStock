# ruff: noqa: E501 — HTML snippets kept on one line
"""Streamlit entry point — ``streamlit run services/app/src/vnstock_app/streamlit_app.py``.

Port of archive/v1-poc:app/ui/streamlit_app.py, one module per page in ``views/``. The app talks to the Serving API
only (``API_BASE_URL`` + ``X-API-Key``), never to Mongo/ES. Env: API_BASE_URL, API_KEY, APP_PASSWORD (shared demo
password; 5 wrong attempts lock the login for 5 minutes across sessions).
"""

from __future__ import annotations

import hmac
import os
import time
from datetime import datetime, timedelta

import streamlit as st

from vnstock_app.common import VN, api, api_send, parse_ts
from vnstock_app.views import Ctx, alerts, events, highlights, market, news, portfolio, symbol, trends, watchlist

APP_PASSWORD = os.getenv("APP_PASSWORD", "")
LOGIN_MAX_FAILS, LOGIN_LOCK_S = 5, 300

st.set_page_config(page_title="VNStock", page_icon="📈", layout="wide")


@st.cache_resource
def _login_guard() -> dict:
    return {"fails": 0, "locked_until": 0.0}


def login() -> None:
    """NF-32 demo login: lock after repeated failures (counted across sessions — a new browser is a new session)."""
    g = _login_guard()
    st.title("📈 VNStock")
    st.caption("Bản demo nội bộ, dữ liệu DNSE. Không phải khuyến nghị đầu tư.")
    with st.form("login"):
        pw = st.text_input("Mật khẩu", type="password")
        ok = st.form_submit_button("Vào")
    wait = g["locked_until"] - time.time()
    if wait > 0:
        st.error(f"Nhập sai quá nhiều lần. Thử lại sau {int(wait // 60)} phút {int(wait % 60)} giây.")
    elif ok and pw:
        if hmac.compare_digest(pw.encode(), APP_PASSWORD.encode()):
            g["fails"] = 0
            st.session_state["authed"] = True
            st.rerun()
        g["fails"] += 1
        if g["fails"] >= LOGIN_MAX_FAILS:
            g["fails"], g["locked_until"] = 0, time.time() + LOGIN_LOCK_S
        time.sleep(1)
        st.error("Sai mật khẩu")
    st.stop()


def sidebar() -> Ctx:
    with st.sidebar:
        st.title("📈 VNStock")
        window = st.radio("Khung thời gian", ["1h", "24h", "7d"], index=1, horizontal=True,
                          help="1h = 60 phút giao dịch gần nhất · 24h = phiên gần nhất · 7d = 7 ngày lịch")  # fmt: skip
        exchange = st.selectbox(
            "Sàn", ["ALL", "HOSE", "HNX", "UPCOM"], format_func=lambda x: "Tất cả" if x == "ALL" else x
        )
        if window == "1h":
            st.info("Khung 1h chỉ gồm các mã có realtime (giới hạn kênh DNSE).")
        try:
            h = api("/health")
            st.session_state["trading"] = h.get("trading_time")
            now = datetime.now(VN)
            ages = {k: int((now - t).total_seconds()) for k, v in h["layers"].items() if (t := parse_ts(v))}
            st.caption(("🟢 Trong giờ giao dịch" if h.get("trading_time") else "⚪ Ngoài giờ giao dịch")
                       + "".join(f" · {k} {v} s" for k, v in ages.items() if k in ("batch", "speed")))  # fmt: skip
            if h["status"] != "ok":
                st.warning(f"API: {h['status']}")
        except Exception:  # noqa: BLE001
            st.session_state["trading"] = False
            st.error("Không kết nối được API")
        auto = st.toggle("Tự làm mới", value=bool(st.session_state.get("trading")), help="5 giây/lần (ST-04)")
    return Ctx(window=window, exchange=exchange, refresh=timedelta(seconds=5) if auto else None)


def bell(alerts_page: st.Page) -> None:
    @st.fragment(run_every=timedelta(seconds=15))
    def _bell() -> None:
        """AL-20: unread count, the 10 latest alerts, a toast for each new one."""
        try:
            d = api("/alerts/unread")["data"]
        except Exception:  # noqa: BLE001
            return
        n, latest = d["unread"], d["latest"]
        newest = latest[0]["id"] if latest else None
        prev = st.session_state.get("bell_newest")
        if prev and newest and newest != prev:
            for a in latest:
                if a["id"] == prev:
                    break
                st.toast(a["title"], icon="🔔")
        st.session_state["bell_newest"] = newest
        with st.popover(f"🔔 {n} cảnh báo mới" if n else "🔔 Không có cảnh báo mới", use_container_width=True):
            if not latest:
                st.caption("Chưa có cảnh báo nào.")
            for a in latest:
                t = parse_ts(a.get("fired_at"))
                st.markdown(f"{'**🆕**' if a['unread'] else ''} {a['title']}  \n<span style='color:gray;font-size:0.8em'>{a.get('code') or ''} · {t:%H:%M %d/%m}</span>",
                            unsafe_allow_html=True)  # fmt: skip
            c1, c2 = st.columns(2)
            if n and c1.button("Đánh dấu đã đọc", key="bell_seen"):
                api_send("POST", "/alerts/seen")
                st.rerun(scope="fragment")
            c2.page_link(alerts_page, label="Xem tất cả", icon="📋")

    with st.sidebar:
        _bell()


def main() -> None:
    if APP_PASSWORD and not st.session_state.get("authed"):
        login()
    ctx = sidebar()

    def page(module, title: str, icon: str, path: str | None = None, default: bool = False) -> st.Page:  # noqa: ANN001
        def run() -> None:
            module.render(ctx)

        run.__name__ = f"page_{module.__name__.rsplit('.', 1)[-1]}"
        return st.Page(run, title=title, icon=icon, url_path=path, default=default)

    alerts_page = page(alerts, "Cảnh báo", "🔔", "alerts")
    nav = st.navigation([
        page(market, "Thị trường", "📊", default=True), page(trends, "Xu hướng", "🔥", "trends"),
        page(highlights, "Nổi bật", "⚡", "highlights"), page(symbol, "Mã cổ phiếu", "🔎", "symbol"),
        page(news, "Tin tức", "📰", "news"), page(watchlist, "Watchlist", "⭐", "watchlist"),
        page(portfolio, "Danh mục", "💼", "portfolio"), page(events, "Sự kiện", "📅", "events"), alerts_page,
    ])  # fmt: skip
    bell(alerts_page)
    nav.run()
    st.divider()
    st.caption("Dữ liệu: DNSE OpenAPI & bảng giá DNSE. **Không phải khuyến nghị đầu tư.** Chỉ dùng demo nội bộ.")


main()
