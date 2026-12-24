# pipelines/orchestration — Airflow DAGs

**Owner:** `data-engineering` (DE-lake) · Airflow 3 standalone, profile `orchestration` →
http://localhost:${AIRFLOW_PORT} (mặc định 8088; đăng nhập `AIRFLOW_ADMIN_USER` / `AIRFLOW_ADMIN_PASSWORD` trong `.env`)

Airflow điều phối việc **có điểm kết thúc** của cả 4 lớp, và **giám sát** việc chạy liên tục:

| Lớp | Airflow chạy | Compose chạy (Airflow chỉ giám sát) |
|---|---|---|
| Ingestion | REST DNSE: `instruments`, `refs`, `backfill`, snapshot trong phiên + chốt phiên, `history`; `sector_loader` | `producer-dnse` (WebSocket), `news-crawler` |
| Batch | `bars`, `market`, `volatility`, `corp_events`, `business_results`, `sectors`, `compact`, quality, đối soát | `hdfs-sink`, `es-sink`, `news-processor` |
| Speed | `vnstock_speed_health` (độ tươi serving_rt + lag Kafka) | `spark-streaming`, `alert-engine`, `notifier` |
| Serving | `vnstock_ml_daily` (predict → monitor), `vnstock_ml_training` (challenger hằng tuần) | `api`, `app`; dọn dữ liệu: TTL Mongo `serving_rt.tick`, ILM Elasticsearch |

Vận hành (bật DAG, đọc lưới, chạy lại run fail): [runbook Airflow](../../docs/runbook/airflow.md).

## Quy ước

- 1 file = 1 DAG, tên `vnstock_<layer>_<tần suất>.py`, `dag_id` trùng tên file.
- **Lịch không hard-code**: đọc `configs/env/*.yaml → batch.schedules`. Đổi lịch = PR sửa config.
- **Ngày nghỉ lễ**: task đầu `is_trading_day` (lịch DNSE `/market/working-dates`, không có thì T2–T6) thoát mã 99
  → task bị *skipped* và cả run dừng. `in_session` (`--time`) chỉ cho chạy trong giờ khớp lệnh.
- **Nối DAG bằng dữ liệu, không bằng giờ**: task ghi gold khai báo `outlets=[ASSETS[...]]`; DAG sau đặt
  `schedule=[ASSETS[...]]` (quality, ML chạy ngay khi `vnstock_batch_daily` ghi xong).
- DAG chỉ điều phối (DockerOperator chạy image `vnstock/spark`, `vnstock/batch`, `vnstock/ingestion`, `vnstock/ml`,
  `vnstock/speed` trên network `vnstock_default`), **không** chứa logic xử lý — logic nằm trong `pipelines/*` để test được.
- Mọi task Spark và ML vào pool `spark` (1 slot, tạo khi Airflow khởi động): không bao giờ 2 job nặng cùng lúc trên VM 8 GB.
- **DAG kích bằng asset không có `data_interval_end`** (Airflow 3), nên không dùng được `VN_TODAY`. Dùng `ASSET_DAY` và
  khai `user_defined_macros={"run_day": run_day}`: ra ngày của run đã ghi asset.
- **Task ML dùng chung volume `<project>_ml-state`** gắn vào `/opt/vnstock/data` (manifest của predict cho monitor đọc).
- Task fail → #stock-ops (`on_failure_callback`, cần `SLACK_WEBHOOK_OPS`). Riêng `vnstock_speed_health` tự gửi có cooldown.
- `owner` trong `default_args` = role chịu trách nhiệm khi DAG fail.
- DAG mới được Airflow tạo ở trạng thái **pause**: thêm DAG thì nhớ bật trên máy chủ (runbook §1).

## DAG

| DAG | Lịch | Việc |
|---|---|---|
| `vnstock_ingestion_daily` | `ingestion_daily` 08:01 T2–T6 | `is_trading_day` → `instruments` → `refs` (~2 h), `backfill` (conf `{"symbols": [...]}`) |
| `vnstock_batch_intraday` | `market_snapshot` mỗi 6 phút 9–14h | `in_session` → `snapshot` → chờ `hdfs_sink` flush → `bars --since hôm nay` → `market --day hôm nay` |
| `vnstock_batch_daily` | `bars_daily` 15:10 T2–T6 | `is_trading_day` → `close_snapshot` (kéo lại lịch sử mã DNSE vừa đổi thang giá sau GDKHQ) → chờ flush; `corp_events`, `business_results` → `bars` → `market`, `volatility` (asset gold); `history` |
| `vnstock_quality_daily` | asset `market_snapshot` + `sector_volatility` | `quality` (luật `run_on: schedule/both`) → `reconcile` (silver.tick ↔ gold.bars_1d) → `serving_batch.dq_runs` |
| `vnstock_ml_daily` | asset `bars_1d` | `is_trading_day` → `ml_features` (DQ gate + Spark, image `vnstock/spark` → `gold.ml_features`, T080) → `predict` (@champion, fallback naive, chấm bóng @challenger) → `monitor` (5 lớp, #stock-ops) |
| `vnstock_ml_training` | `ml_training` 03:00 CN | `ml_features` (dựng lại bảng, không kiểm độ tươi) → `train_challenger`: mốc → LightGBM → `@challenger`; không bao giờ promote (ADR-0013 mục 11) |
| `vnstock_speed_health` | `speed_health` mỗi 5 phút 9–14h | `in_session` → `vnstock_speed.health` (ngưỡng: `speed.health`) |
| `vnstock_sectors_weekly` | `sectors_weekly` 07:00 T2 | `sector_loader` (crawler) → chờ flush → `sectors` |
| `vnstock_lake_maintenance` | `compact_lake` 02:00 T7 | OPTIMIZE + VACUUM mọi bảng Delta |

`rest-ingest` (vòng lặp cũ) chỉ bật bằng profile `rest-loop` khi **không** chạy Airflow (role `de-ingest`), nếu không
DNSE bị gọi 2 lần và quota OHLC/secdef cạn gấp đôi.

## Kiểm tra

```bash
uv run pytest pipelines/orchestration   # không cần Airflow: key lịch, job, module; nạp mọi DAG bằng Airflow giả lập
make airflow-check                      # trong container: DagBag không lỗi import, pool tồn tại
```

Task dựng bằng `dags/vnstock_common_tasks.py`: `spark_job`, `batch_job`, `quality`, `ingestion_job`, `rest_ingest`,
`ml_job`, `speed_job`, `trading_day_gate`, `wait_for_hdfs_sink`. Network/tag image qua `VNSTOCK_DOCKER_NETWORK`,
`VNSTOCK_IMAGE_TAG`; `MONGO_URI`, Slack, DNSE được chuyển từ container Airflow sang task.
