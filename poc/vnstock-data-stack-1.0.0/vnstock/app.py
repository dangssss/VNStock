"""vnstock-app (Streamlit, cổng 8501): Thị trường · Xu hướng · Nổi bật · Mã cổ phiếu.

Đọc dữ liệu qua ds-api (HTTP + X-API-Key), tự làm mới theo UI_REFRESH_SECONDS (mặc định 30 s),
màu theo bảng giá Việt Nam. Không phải khuyến nghị đầu tư.
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

API = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
KEY = os.environ.get("API_KEY", "")
PASSWORD = os.environ.get("APP_PASSWORD", "")
REFRESH_S = max(5, int(os.environ.get("UI_REFRESH_SECONDS", "30")))
REFRESH = f"{REFRESH_S}s"
UP, DOWN, REF, CEIL, FLOOR = "#0ea84a", "#e5342f", "#e0a800", "#b04dd8", "#1f9fe0"  # tăng, giảm, tham chiếu, trần, sàn
NAMES = {
    "gainers": "Tăng mạnh",
    "losers": "Giảm mạnh",
    "volume": "KL lớn nhất",
    "trending": "Trending",
    "ath": "Gần đỉnh lịch sử",
}

st.set_page_config(page_title="VNStock", page_icon="📈", layout="wide")


def api(path: str, **params):
    r = requests.get(
        f"{API}{path}",
        params={k: v for k, v in params.items() if v is not None},
        headers={"X-API-Key": KEY},
        timeout=15,
    )
    r.raise_for_status()
    return r.json()


def pct(x) -> str:
    return "—" if x is None else f"{x * 100:+.2f}%"


def color(x) -> str:
    return REF if not x else UP if x > 0 else DOWN


def billions(x) -> str:
    return "—" if x is None else f"{x / 1e9:,.1f} tỷ"


def vn_times(values):
    """API trả thời gian UTC (MongoDB lưu UTC): đổi sang giờ Việt Nam trước khi hiển thị."""
    return pd.to_datetime(pd.Series(values), utc=True).dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)


def vn_time(value) -> str:
    return "—" if not value else vn_times([value]).iloc[0].strftime("%d/%m/%Y %H:%M:%S")


def meta_line(m: dict) -> None:
    st.caption(
        f"Dữ liệu tới {vn_time(m.get('as_of'))} · batch phiên {m.get('batch_date') or '—'} · "
        f"speed {vn_time(m.get('speed_as_of')) if m.get('speed_as_of') else 'chưa có'} (giờ VN) · "
        "Không phải khuyến nghị đầu tư"
    )


if PASSWORD and not st.session_state.get("auth"):
    st.title("VNStock")
    pwd = st.text_input("Mật khẩu", type="password")
    if st.button("Đăng nhập"):
        if pwd == PASSWORD:
            st.session_state["auth"] = True
            st.rerun()
        st.error("Sai mật khẩu")
    st.stop()

st.sidebar.title("📈 VNStock")
page = st.sidebar.radio("Trang", ["Thị trường", "Xu hướng", "Nổi bật", "Mã cổ phiếu", "Cảnh báo", "Dự báo", "Tin tức"])
window = st.sidebar.radio("Khung thời gian", ["1h", "24h", "7d"], index=1, horizontal=True)
exchange = st.sidebar.selectbox("Sàn", ["Tất cả", "HOSE", "HNX", "UPCOM"])
ex = None if exchange == "Tất cả" else exchange
st.sidebar.caption(
    "1h = 60 phút giao dịch (chỉ mã realtime) · 24h = phiên gần nhất · 7d = 7 ngày lịch. "
    f"Tự làm mới mỗi {REFRESH_S} giây.\n\n**Không phải khuyến nghị đầu tư.**"
)


def ranking_bar(items: list, title: str, field: str = "chg"):
    if not items:
        st.info(f"{title}: chưa có dữ liệu cho khung {window}.")
        return
    df = pd.DataFrame(items).head(15).iloc[::-1]
    values = df[field] * 100 if field == "chg" else df[field]
    colors = [color(c) for c in df["chg"]] if "chg" in df else UP
    fig = go.Figure(
        go.Bar(
            x=values,
            y=df["symbol"],
            orientation="h",
            marker_color=colors,
            text=[pct(c) for c in df["chg"]] if field == "chg" else None,
        )
    )
    fig.update_layout(
        title=title,
        height=420,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="% thay đổi" if field == "chg" else "Khối lượng (CP)",
    )
    st.plotly_chart(fig, width="stretch")


@st.fragment(run_every=REFRESH)
def market_page():
    d = api("/market/insight")
    cols = st.columns(max(len(d["indexes"]), 1))
    for c, ix in zip(cols, d["indexes"], strict=False):
        c.metric(ix["index"], f"{ix['value']:,.2f}" if ix.get("value") else "—", pct(ix.get("pct")))
    left, right = st.columns(2)
    b = d["breadth"]
    fig = go.Figure(
        go.Bar(
            x=[b.get("advances", 0), b.get("unchanged", 0), b.get("declines", 0)],
            y=["Tăng", "Đứng giá", "Giảm"],
            orientation="h",
            marker_color=[UP, REF, DOWN],
            text=[b.get("advances"), b.get("unchanged"), b.get("declines")],
        )
    )
    fig.update_layout(title="Độ rộng thị trường", height=300, margin=dict(l=10, r=10, t=40, b=10))
    left.plotly_chart(fig, width="stretch")
    exs = d.get("exchanges") or {}
    if exs:
        fig = px.pie(
            names=list(exs),
            values=[v.get("value", 0) / 1e9 for v in exs.values()],
            hole=0.5,
            title=f"Giá trị khớp lệnh theo sàn (tỷ đồng) · tổng {billions(d.get('value'))}",
        )
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
        right.plotly_chart(fig, width="stretch")
    lines = [ix for ix in d["indexes"] if ix.get("m1")]
    if lines:
        fig = go.Figure(
            [
                go.Scatter(x=vn_times([p["t"] for p in ix["m1"]]), y=[p["v"] for p in ix["m1"]], name=ix["index"])
                for ix in lines
            ]
        )
        fig.update_layout(
            title="Diễn biến chỉ số 60 phút giao dịch gần nhất", height=320, margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig, width="stretch")
    meta_line(d["meta"])


@st.fragment(run_every=REFRESH)
def trend_page():
    tabs = st.tabs([NAMES[k] for k in NAMES])
    meta = {}
    for tab, kind in zip(tabs, NAMES, strict=False):
        with tab:
            data = api(f"/rankings/{kind}", window=window, exchange=ex, limit=15)
            meta = data["meta"]
            ranking_bar(data["items"], f"{NAMES[kind]} · {window}", "volume" if kind == "volume" else "chg")
    sectors = api("/categories/trending", window="7d" if window == "7d" else "24h")["sectors"]
    sec = [s for s in sectors if s.get("value")]
    if sec:
        fig = px.treemap(
            names=[s["sector"] for s in sec],
            parents=[""] * len(sec),
            values=[s["value"] for s in sec],
            color=[(s["pct"] or 0) * 100 for s in sec],
            color_continuous_scale=[DOWN, "#f2f2f2", UP],
            color_continuous_midpoint=0,
            title="Ngành: % bình quân gia quyền theo giá trị giao dịch",
        )
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Chưa có phân ngành: chạy fetch_sectors_dnse.py để tạo data/sectors_dnse.csv.")
    meta_line(meta)


@st.fragment(run_every=REFRESH)
def highlight_page():
    d = api("/highlights", limit=20)
    for title, key in (
        ("KL đột biến (≥ 2 lần KL TB 20 phiên)", "volume_spikes"),
        ("Biến động mạnh (≥ 3%)", "big_moves"),
        ("Sát hoặc vượt đỉnh lịch sử", "near_ath"),
    ):
        st.subheader(title)
        rows = d.get(key) or []
        if rows:
            df = pd.DataFrame(rows)[
                ["symbol", "exchange", "close", "chg", "vol_ratio", "pct_from_ath", "value", "source"]
            ]
            df["chg"], df["pct_from_ath"] = df["chg"].map(pct), df["pct_from_ath"].map(pct)
            df["value"] = df["value"].map(billions)
            df["vol_ratio"] = df["vol_ratio"].map(lambda v: "—" if v is None or pd.isna(v) else f"{v:.1f}×")
            st.dataframe(
                df.rename(
                    columns={
                        "symbol": "Mã",
                        "exchange": "Sàn",
                        "close": "Giá",
                        "chg": "% TC",
                        "vol_ratio": "KL/TB20",
                        "pct_from_ath": "So với ATH",
                        "value": "GT",
                        "source": "Nguồn",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("Không có mã nào.")
    meta_line(d["meta"])


def stock_page():
    syms = api("/symbols", limit=2000)["symbols"]
    if not syms:
        st.warning("Chưa có dữ liệu: ds-jobs cần nạp dữ liệu crawl trước.")
        return
    sym = st.selectbox("Mã cổ phiếu", syms, index=syms.index("HPG") if "HPG" in syms else 0)

    @st.fragment(run_every=REFRESH)
    def detail():
        d = api(f"/symbols/{sym}")
        q, s = d["quote"], d["stats"]
        c = st.columns(6)
        c[0].metric(f"{sym} · {d.get('exchange') or ''}", f"{q.get('close') or 0:,.2f}", pct(q.get("chg_1d")))
        c[1].metric("Tham chiếu", f"{q.get('ref') or 0:,.2f}")
        c[2].metric("KL phiên", f"{(q.get('volume_1d') or 0):,.0f}")
        c[3].metric("GT phiên", billions(q.get("value_1d")))
        c[4].metric(
            "Đỉnh lịch sử" + (" *" if s.get("ath_star") else ""),
            f"{s.get('ath') or 0:,.2f}",
            pct(s.get("pct_from_ath")),
        )
        c[5].metric("KL TB 20 phiên", f"{(s.get('avg_vol_20') or 0):,.0f}")
        rt = d.get("realtime") or {}
        if rt.get("m1"):
            fig = go.Figure(
                go.Scatter(
                    x=vn_times([p["t"] for p in rt["m1"]]),
                    y=[p["c"] for p in rt["m1"]],
                    line_color=color(q.get("chg_1d")),
                )
            )
            if q.get("ref"):
                fig.add_hline(y=q["ref"], line_dash="dot", line_color=REF)
            fig.update_layout(
                title="Diễn biến trong phiên (60 phút giao dịch gần nhất)",
                height=300,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig, width="stretch")
        meta_line(d["meta"])

    detail()
    series = api(f"/symbols/{sym}/series", days=365)["daily"]
    df = pd.DataFrame(series)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(
        go.Candlestick(
            x=df["date"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            increasing_line_color=UP,
            decreasing_line_color=DOWN,
            name=sym,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["volume"],
            marker_color=[UP if c >= o else DOWN for o, c in zip(df["open"], df["close"], strict=False)],
            name="KL",
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        title=f"{sym} · nến ngày 1 năm (giá điều chỉnh)",
        height=560,
        xaxis_rangeslider_visible=False,
        showlegend=False,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, width="stretch")


TYPES = {
    "price_up": "Tăng mạnh",
    "price_down": "Giảm mạnh",
    "ceiling": "Chạm trần",
    "floor": "Chạm sàn",
    "volume_spike": "KL đột biến",
    "new_ath": "Vượt đỉnh",
    "index_move": "Chỉ số",
}


@st.fragment(run_every=REFRESH)
def alert_page():
    rows = api("/alerts", limit=200)["alerts"]
    if not rows:
        st.info(
            "Chưa có cảnh báo trong phiên. Speed layer phát hiện: biến động 3%/5%, chạm trần/sàn, "
            "KL đột biến so với cùng thời điểm, vượt đỉnh lịch sử, chỉ số biến động 1%/2%."
        )
        return
    df = pd.DataFrame(rows)
    df["Lúc"] = vn_times(df["at"]).dt.strftime("%H:%M:%S %d/%m")
    df["Loại"] = df["type"].map(lambda t: TYPES.get(t, t))
    df["% TC"] = df["pct"].map(pct)
    st.metric("Số cảnh báo", len(df))
    st.dataframe(
        df[["Lúc", "symbol", "Loại", "title", "price", "% TC"]].rename(
            columns={"symbol": "Mã", "title": "Nội dung", "price": "Giá"}
        ),
        hide_index=True,
        width="stretch",
    )


def prediction_page():
    d = api("/predictions", limit=20)
    if not d["top"]:
        st.info("Chưa có dự báo: chạy ml-prediction trên máy (python -m vnstock.ml.predict) để đẩy dự báo vào Kafka.")
        return
    st.caption(
        f"Mô hình {d.get('model_version')} · dữ liệu tới {d.get('as_of')} · "
        "biến động = độ lệch chuẩn lợi suất ngày, 5 phiên tới"
    )
    df = pd.DataFrame(d["top"]).iloc[::-1]
    fig = go.Figure(go.Bar(x=df["pred_vol"] * 100, y=df["symbol"], orientation="h", marker_color=CEIL))
    fig.update_layout(
        title="Top mã có biến động dự báo cao nhất (%/ngày)", height=520, margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(fig, width="stretch")
    if d["sectors"]:
        sec = pd.DataFrame(d["sectors"])
        sec["pred_vol"] = (sec["pred_vol"] * 100).round(2)
        st.dataframe(
            sec.rename(columns={"sector": "Ngành", "pred_vol": "Biến động dự báo (%/ngày)", "symbols": "Số mã"}),
            hide_index=True,
            width="stretch",
        )


st.title(page)
if page == "Thị trường":
    market_page()
elif page == "Xu hướng":
    trend_page()
elif page == "Nổi bật":
    highlight_page()
elif page == "Mã cổ phiếu":
    stock_page()
elif page == "Cảnh báo":
    alert_page()
elif page == "Dự báo":
    prediction_page()
else:
    st.info("Tin tức theo mã, danh mục và chủ đề thuộc đợt 2 (crawler DNSE Senses, news-processor, Elasticsearch).")
