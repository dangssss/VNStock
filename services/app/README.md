# vnstock-app

Streamlit app cho end-user — chỉ gọi Serving API, không đọc DB trực tiếp.

**Owner:** `data-analysis` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_app`

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_app.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-app pytest services/app
```

## Chạy

```bash
API_BASE_URL=http://localhost:8000 API_KEY=dev streamlit run services/app/src/vnstock_app/streamlit_app.py   # compose: app (:8501)
uv run pytest services/app        # 9 trang + file vào render với API giả (streamlit.testing AppTest)
```

| Trang (`views/`) | API |
|---|---|
| `market` Thị trường | market/insight, rankings/gainers · losers · volume · trending |
| `trends` Xu hướng | rankings/trending, rankings/ath, categories/trending |
| `highlights` Nổi bật | highlights |
| `symbol` Mã cổ phiếu | symbols/{s}, symbols/{s}/series (khung + 1D), news, symbols/{s}/events · results |
| `news` Tin tức | news, tracked |
| `watchlist` | watchlists (+board, PATCH cấu hình cảnh báo theo luật contract) |
| `portfolio` Danh mục | portfolios (+valuation, export, import) |
| `events` Sự kiện | corp-events (tháng / tuần / theo mã) |
| `alerts` Cảnh báo | alerts, alert-rules; chuông ở sidebar: alerts/unread, alerts/seen |

- Giá từ API là VND, hiển thị nghìn đồng; màu theo `docs/04-visualization-management` (hằng số trong `common.py`).
- `APP_PASSWORD` bật đăng nhập demo (sai 5 lần → khoá 5 phút, tính chung mọi phiên).
