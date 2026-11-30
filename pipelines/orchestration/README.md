# pipelines/orchestration — Airflow DAGs

**Owner:** `data-engineering` (DE-lake) · Airflow 3 standalone, profile `orchestration` → http://localhost:8088

- 1 file = 1 DAG, tên `vnstock_<layer>_<tần suất>.py`, `dag_id` trùng tên file.
- **Lịch không hard-code**: đọc `configs/env/*.yaml → batch.schedules`. Đổi lịch = PR sửa config.
- DAG chỉ điều phối (DockerOperator chạy image `vnstock/spark`, `vnstock/batch`… trên network `vnstock_default`),
  **không** chứa logic xử lý dữ liệu —
  logic nằm trong `pipelines/batch`, `pipelines/ml` để test được bằng pytest.
- Task nào ghi dataset gold phải có task `quality_*` phía sau (chạy `contracts/rules/quality`).
- `owner` trong `default_args` = role chịu trách nhiệm khi DAG fail (nhận cảnh báo #stock-ops).

| DAG | Lịch (config key) | Việc |
|---|---|---|
| `vnstock_batch_daily` | `batch.schedules.bars_daily` | bars_1d → market_snapshot, sector_volatility → quality |
| `vnstock_ml_daily` *(DS thêm)* | `ml.prediction.schedule` | features → predict (@champion) → ml.predictions.v1 |
| `vnstock_lake_maintenance` *(DE thêm)* | `batch.schedules.compact_lake` | Delta `OPTIMIZE` + `VACUUM` |
