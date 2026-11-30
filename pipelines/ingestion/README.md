# vnstock-ingestion

Ingestion layer — collectors đẩy dữ liệu nguồn vào Kafka (bronze topics).

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_ingestion`

## Module

| Module | Làm gì | Output (contract) | Port từ `archive/v1-poc` |
|---|---|---|---|
| `producer_dnse` | DNSE WebSocket → dnse.tick.v1 / dnse.quote.v1 / dnse.index.v1 | bronze.dnse_tick, bronze.dnse_quote, bronze.dnse_index | `pipeline/producer_dnse.py, dnse_common.py, symbols.py, market_calendar.py` |
| `rest_ingest` | DNSE REST → dnse.bars.v1 (snapshot 6', lịch sử, backfill) | bronze.dnse_bars | `pipeline/jobs.py, dnse_rest.py` |
| `news_crawler` | DNSE Senses (Playwright) → news.raw.v1 | bronze.news_raw | `pipeline/crawler.py, corp_events.py` |
| `sector_loader` | Bảng giá DNSE → silver.sector_map (job tuần) | silver.sector_map | `pipeline/tools/fetch_sectors_dnse.py, data/sectors_dnse.csv` |

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_ingestion.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-ingestion pytest pipelines/ingestion
```
