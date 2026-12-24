# vnstock-batch

Batch layer — sinks vào lake, enrichment, Spark jobs tính lại view, data quality.

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_batch`

## Module

| Module | Làm gì | Output (contract) |
|---|---|---|
| `sinks` | Kafka → HDFS bronze (Delta) ☑ `hdfs` và → Elasticsearch ☑ `es` | bronze.* (Delta), ES dnse-*/news |
| `enrichment` | news.raw.v1 → gắn mã + chủ đề → news.tagged.v1 | silver.news_tagged |
| `jobs` | Spark batch jobs: sectors, bars, market, volatility, compact, reconcile | gold.bars_1d, gold.market_snapshot, gold.sector_volatility; đối soát → serving_batch.dq_runs |
| `quality` | Runner đọc contracts/rules/quality/*.yaml, chạy check trên DataFrame | báo cáo DQ → Mongo serving_batch.dq_runs + #stock-ops |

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

## `jobs` — Spark batch views

```bash
python -m vnstock_batch.jobs bars --local              # laptop: Spark local + Delta từ pip, lake theo settings
spark-submit --master spark://spark-master:7077 \
  /opt/venv/lib/python3.12/site-packages/vnstock_batch/jobs/__main__.py market --day 2026-11-30   # như Airflow
uv sync --all-packages --extra spark && uv run pytest pipelines/batch/tests/test_jobs_spark.py      # test Spark (CI bỏ qua)
```

| Job | Đọc | Ghi | Phục vụ |
|---|---|---|---|
| `sectors` | `bronze.dnse_sectors` + `bronze.dnse_instruments` (bản chụp mới nhất) | `silver.sector_map` (overwrite) | Mongo `serving_batch.sectors` |
| `bars` | `bronze.dnse_bars` 1D cổ phiếu + `silver.sector_map` | `gold.bars_1d` (merge `symbol, trade_date`) | Parquet `/lake/exports/gold/bars_1d`; Mongo `serving_batch.bars_1d` (10 ngày gần nhất + cả lịch sử của mã mới hoặc mã vừa đổi thang giá) |
| `market` | `gold.bars_1d` + `bronze.dnse_refs` của ngày | `gold.market_snapshot` (thay partition ngày) | Mongo `serving_batch.market_snapshot` |
| `volatility` | `gold.bars_1d` | `gold.sector_volatility` (overwrite) | Parquet `/lake/exports/gold/sector_volatility` |
| `compact` | mọi bảng Delta trong contract | OPTIMIZE + VACUUM 7 ngày | — |
| `reconcile` | `silver.tick` (speed) + `gold.bars_1d` (batch) của `--day` (mặc định: ngày mới nhất trong gold) | — | Mongo `serving_batch.dq_runs` (`reconcile.speed_vs_batch`) + #stock-ops |
| `corp_events` *(Python)* | `bronze.corp_events` (mọi quan sát) | `silver.corp_events` (merge `event_key`) | Mongo `serving_batch.corp_events` |
| `business_results` *(Python)* | `bronze.business_results` | `silver.business_results` (merge `symbol, period`) | Mongo `serving_batch.business_results` |

- `spark_io.Lake`: đọc/ghi theo tên dataset; mọi lần ghi `conform` đúng cột + kiểu contract và theo `storage.write_mode`.
- View = hàm của toàn bộ bronze (tính lại, không cộng dồn); nến: bản ingest sau cùng thắng (DNSE điều chỉnh giá sau GDKHQ).
- `volume_ratio` trong phiên chia theo phần phiên đã trôi qua (9:00–11:30, 13:00–14:45).
- Tham chiếu của `market`: giá TC chính thức → ngày GDKHQ: giá lý thuyết từ `silver.corp_events` (thiếu điều khoản ⇒ không tính %)
  → giá đóng phiên trước.
- `reconcile` = kiểm chứng Lambda: mỗi mã có ở cả hai bên, so tick cuối với nến ngày. Lệch giá đóng cửa > `price_tol_pct`
  (0,5 %) hoặc KL > `volume_tol_pct` (5 %) = 1 mã lệch; tỉ lệ mã lệch > `alert_ratio` (5 %) → #stock-ops. Chỉ quan sát,
  không bao giờ làm task fail. Ngưỡng: `configs/env/base.yaml → batch.reconcile`; Airflow chạy sau `quality` trong
  `vnstock_quality_daily`.
- Job *(Python)* chạy không cần Spark: `python -m vnstock_batch.jobs corp_events` (image `vnstock/batch`).

## `quality` — data quality theo contract

- Luật ở `contracts/rules/quality/*.yaml`; runner Spark (`quality/runner.py`): `not_null`, `unique`, `regex`, `range`,
  `accepted_values`, `expression` (theo dòng, hoặc `scope: daily` = điều kiện gộp theo ngày), `row_count`, `freshness`
  (`only_during` theo giờ VN).
- `run_on: write`: `Lake.write` chạy trước khi ghi — check `error` lỗi ⇒ `QualityError`, **không ghi gì**, bản cũ giữ nguyên
  (vd. `gold.bars_1d` có high < close). Check `warn` chỉ ghi log.
- `run_on: schedule|both`: `spark-submit …/vnstock_batch/quality/__main__.py [DATASET …]` → Mongo `serving_batch.dq_runs`
  + Slack #stock-ops khi lỗi; exit 1 nếu ruleset `on_failure: block` có check `error` lỗi.
