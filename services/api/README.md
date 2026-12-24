# vnstock-api

Serving API (FastAPI) — ghép batch view + realtime view theo contracts/api/openapi.yaml.

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_api`

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_api.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-api pytest services/api
```

## Chạy

```bash
API_KEY=dev MONGO_URI=mongodb://… uvicorn vnstock_api.main:app --port 8000      # compose: api
curl -H 'X-API-Key: dev' localhost:8000/api/v1/rankings/gainers?window=24h
```

| Router | Endpoint | Đọc |
|---|---|---|
| `market` | health (public), market/insight, rankings/{kind}, categories/trending, highlights, top-lists, tracked, symbols, symbols/{s}, symbols/{s}/series, predictions | `serving_batch.market_snapshot`/`sectors`/`bars_1d`/`predictions`, `serving_rt.rt_symbols`/`rt_index`/`tick`, ES `vnstock-news` (số tin cho xu hướng) |
| `content` | news, corp-events, symbols/{s}/events, symbols/{s}/results | ES `vnstock-news`, `serving_batch.corp_events`/`business_results` |
| `user` | watchlists (+symbols, board), alert-rules, alerts (+unread, seen), portfolios (+valuation, export, import) | Mongo `app` |

- **LA-01**: mỗi mã lấy view speed nếu thuộc phiên hiện tại và mới hơn lần tính batch (hoặc batch chưa có phiên).
- Khung: 24h = phiên gần nhất; 7d = % so với đóng cửa 7 phiên trước (`pct_change_7d`), KL cộng từ `bars_1d`;
  1h = chỉ mã có realtime, gốc = tick cuối trước 60 phút giao dịch.
- `news`: index `vnstock-news` chưa có (sink tạo khi có bài đầu tiên) → trả danh sách rỗng; ES không kết nối được
  → `503` (timeout 5 s, không retry), dashboard hiện cảnh báo thay vì lỗi.
- `serving.elasticsearch.enabled: false` (staging, không bật profile `search`): API không gọi ES — `health` vẫn `ok`
  với `layers.news = null`, `news` trả `503` ngay, `rankings/trending` tính không có số tin.
- `predictions` (OpenAPI 1.2.0, `gold.price_predictions` 1.1.0): không truyền `model_alias` thì trả bản phát hành
  (champion, hoặc fallback khi champion lỗi) của ngày phát hành mới nhất, mỗi mã một dòng; `model_alias=challenger` trả
  bản chấm bóng. Field: `score` (%/năm), `sigma_1d`, `baseline_score`, `score_rank`, `feature_date`…
- Ngưỡng watchlist dùng tên/loại luật của `contracts/rules/alerts/default.yaml` (engine đọc trực tiếp).
- `uv run pytest services/api` — mongomock + ES giả; test bắt buộc mọi path có trong OpenAPI.
