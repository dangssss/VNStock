"""Streamlit entry point — ``streamlit run services/app/src/vnstock_app/streamlit_app.py``.

Rule: the app talks to the Serving API only (``API_BASE_URL`` + ``X-API-Key``), never to Mongo/ES.
Pages are ported from ``archive/v1-poc:app/ui/streamlit_app.py`` (see MIGRATION.md and
docs/04-visualization-management/dashboard-catalog.md).
"""

import os

import httpx
import streamlit as st

API = os.getenv("API_BASE_URL", "http://api:8000")

st.set_page_config(page_title="VNStock", page_icon="📈", layout="wide")
st.title("VNStock")
st.caption("Thông tin tham khảo, không phải khuyến nghị đầu tư.")

try:
    health = httpx.get(f"{API}/api/v1/health", timeout=3).json()
    st.success(f"API: {health['status']}")
except httpx.HTTPError as exc:
    st.error(f"Không kết nối được API ({API}): {exc}")
