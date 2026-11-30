# pipelines/orchestration — Airflow DAGs

**Owner:** `data-engineering` (DE-lake) · Airflow 3 standalone, profile `orchestration` → http://localhost:8088

- 1 file = 1 DAG, tên `vnstock_<layer>_<tần suất>.py`, `dag_id` trùng tên file.
- **Lịch không hard-code**: đọc `configs/env/*.yaml → batch.schedules`. Đổi lịch = PR sửa config.
- DAG chỉ điều phối (DockerOperator chạy image `vnstock/spark`, `vnstock/batch`… trên network `vnstock_default`),
  **không** chứa logic xử lý dữ liệu —
  logic nằm trong `pipelines/batch`, `pipelines/ml` để test được bằng pytest.
- Dataset gold phải có luật `contracts/rules/quality` (`run_on: write` chạy trong job; luật định kỳ ở `vnstock_quality_daily`).
- `owner` trong `default_args` = role chịu trách nhiệm khi DAG fail (nhận cảnh báo #stock-ops).

| DAG | Lịch (`batch.schedules.*`) | Việc |
|---|---|---|
| `vnstock_batch_daily` | `bars_daily` 15:30 T2–T6 | `corp_events`, `business_results` (Python) → `bars` → `market`, `volatility` |
| `vnstock_batch_intraday` | `market_snapshot` mỗi 6 phút trong phiên | `bars --since hôm nay` → `market --day hôm nay` |
| `vnstock_sectors_weekly` | `sectors_weekly` 07:00 T2 | `sector_loader` (crawler) → chờ `hdfs_sink` flush → `sectors` |
| `vnstock_quality_daily` | `quality_daily` 16:45 T2–T6 | luật `run_on: schedule/both` → `serving_batch.dq_runs` |
| `vnstock_lake_maintenance` | `compact_lake` 02:00 T7 | OPTIMIZE + VACUUM mọi bảng Delta |
| `vnstock_ml_daily` *(DS thêm)* | `ml.prediction.schedule` | features → predict (@champion) → ml.predictions.v1 |

- Task dựng bằng `dags/vnstock_common_tasks.py`: `spark_job` (image `vnstock/spark`, `spark-submit` lên `spark-master`),
  `batch_job` (image `vnstock/batch`, job Python không JVM), `quality`, `ingestion_job`. Network/tag image qua biến
  `VNSTOCK_DOCKER_NETWORK`, `VNSTOCK_IMAGE_TAG`; `MONGO_URI`, Slack, DNSE được chuyển từ container Airflow sang task.
- Chất lượng gold kiểm **ngay trong lần ghi** (`run_on: write`, task fail và giữ bản cũ); DAG quality chạy luật định kỳ.
