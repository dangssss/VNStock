# vnstock-batch

Batch layer — sinks vào lake, enrichment, Spark jobs tính lại view, data quality.

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_batch`

## Module

| Module | Làm gì | Output (contract) | Port từ `archive/v1-poc` |
|---|---|---|---|
| `sinks` | Kafka → HDFS bronze (Delta) và → Elasticsearch | bronze.* (Delta), ES dnse-*/news | `pipeline/sink_hdfs.py, webhdfs.py, consumer_es.py` |
| `enrichment` | news.raw.v1 → gắn mã + chủ đề → news.tagged.v1 | silver.news_tagged | `pipeline/news_processor.py, news_tagging.py` |
| `jobs` | Spark batch jobs: bars, market, stats, volatility, compact | gold.bars_1d, gold.market_snapshot, gold.sector_volatility | `batch/views.py, pipeline/analytics.py` |
| `quality` | Runner đọc contracts/rules/quality/*.yaml, chạy check trên DataFrame | báo cáo DQ → Mongo serving_batch.dq_runs + #stock-ops | `(mới)` |

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_batch.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-batch pytest pipelines/batch
```
