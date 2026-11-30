# vnstock-batch

Batch layer — sinks vào lake, enrichment, Spark jobs tính lại view, data quality.

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_batch`

## Module

| Module | Làm gì | Output (contract) | Port từ `archive/v1-poc` |
|---|---|---|---|
| `sinks` | Kafka → HDFS bronze (Delta) ☑ `hdfs` và → Elasticsearch ☑ `es` | bronze.* (Delta), ES dnse-*/news | `pipeline/sink_hdfs.py, webhdfs.py, consumer_es.py` |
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

## `sinks hdfs` — Kafka → bronze Delta

```bash
python -m vnstock_batch.sinks tables     # topic → bảng Delta (đọc từ contracts/topics.yaml: consumers có hdfs_sink)
python -m vnstock_batch.sinks hdfs       # service (compose: hdfs-sink)
VNSTOCK__LAKE__URI=file:///tmp/lake python -m vnstock_batch.sinks hdfs   # ghi ra đĩa thay vì HDFS
```

- Ghi bằng `deltalake` (delta-rs, nói chuyện thẳng với namenode/datanode, không cần JVM); Spark đọc lại bằng delta-spark.
- Cột = schema contract + `_extra` (JSON: trường ngoài contract, giá trị không đổi được kiểu) — bronze không bỏ dữ liệu.
- Gom lô: ghi khi đủ `sinks.hdfs.flush_records` bản ghi hoặc bản ghi cũ nhất chờ `flush_seconds` giây; 1 commit Delta/bảng/lần.
- Mỗi commit lưu offset Kafka cuối từng partition (Delta `SetTransaction`); khởi động lại → đọc tiếp sau offset đó, bỏ
  message đã có ⇒ mỗi message vào bronze đúng 1 lần dù sink chết trước khi commit Kafka.
- HDFS lỗi → thử lại với backoff, không commit gì (Kafka giữ 7 ngày). Trạng thái mỗi bảng: Mongo `ops.lake_sink`.

## `sinks es` — Kafka → Elasticsearch

- Topic có `pipelines/batch/sinks/es_sink` trong `consumers` → index = `serving[system=elasticsearch].target` của dataset
  (hiện: `dnse.tick.v1` → `vnstock-tick-{trade_date}`, `news.tagged.v1` → `vnstock-news`).
- Mapping sinh từ schema contract (`dynamic: false`: trường ngoài contract vẫn nằm trong `_source` nhưng không index);
  trường `search: text` dùng analyzer `vi_fold` (tìm có/không dấu, `đ` → `d`) + `.raw` keyword.
- `{cột ngày}` trong target ⇒ 1 index/ngày theo ngày VN, ILM xoá sau `sinks.es.daily_retention_days` (30).
- `_id` = primary key ⇒ gửi lại không tạo bản trùng. ES từ chối bản ghi → `ops.deadletter.v1`; mất kết nối → thử lại cả lô.

## `enrichment` — gắn mã + chủ đề cho tin

```bash
python -m vnstock_batch.enrichment                       # service (compose: news-processor)
python -m vnstock_batch.enrichment retag --since 2026-11-01   # đổi luật → bump TAGGER_VERSION rồi chạy lại từ bronze
```

- `news.raw.v1` → `tagging.tag` (luật v1: mã Senses + mã viết trong tiêu đề/sapo, chủ đề theo từ khoá) → `news.tagged.v1`
  (qua `ContractRouter`) và merge vào `silver.news_tagged` (Delta, khoá `article_id`) — gắn lại 1 bài chỉ sửa 1 dòng.
- Tập mã niêm yết: bản chụp mới nhất của `bronze.dnse_instruments` (cổ phiếu HOSE/HNX/UPCoM), đọc lại mỗi giờ; lake lỗi →
  giữ tập cũ. Chưa có instruments → giữ nguyên mã Senses, không tìm thêm.
- Bản ghi không dùng được → `ops.deadletter.v1`.
