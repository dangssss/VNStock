# 2026-12-07 — Ngày đầu Airflow điều phối 4 lớp trên `make up-all`

**Loại:** quan sát · **Máy:** laptop dev chạy `make up-all` (toàn bộ stack) · **Commit:** `36c836f`

## Đã thấy

Quan sát trên UI Airflow lúc khoảng 16:50, chưa đọc log từng task:
- `vnstock_batch_daily`: run lúc 12:00 (chạy tay) failed, có một run khác đang chạy.
- `vnstock_lake_maintenance`: run gần nhất failed.
- `vnstock_speed_health`: có 6 run failed trong ngày.
- `vnstock_batch_intraday`: đang pause. DAG mới được Airflow tạo ở trạng thái pause, nên không tự chạy theo lịch.
- Trước khi nới timeout, các task `refs`, `bars`, `compact` bị scheduler coi là zombie và giết giữa chừng khi máy tải cao
  (ghi trong commit `36c836f`).

Ngoài Airflow:
- Spark Streaming UI chưa mở được từ host vì compose chưa publish cổng 4040.
- Trên laptop này cổng mặc định 8088 (Airflow) và 9870 (HDFS) bị chiếm, nên phải chạy bằng `AIRFLOW_PORT=8089` và `HDFS_UI_PORT=9871`.
- Lúc 16:58 (sau giờ giao dịch) tab Structured Streaming có `speed_tick` và `speed_index` RUNNING, Avg Input/Process = NaN.

## Đã đổi

- `infra/compose/pipelines.yml`: `spark-streaming` publish `127.0.0.1:${SPARK_STREAMING_UI_PORT:-4040}:4040`;
  thêm `SPARK_STREAMING_UI_PORT` vào `.env.example`.
- `orchestration.yml`: nới heartbeat, JWT và execution-API timeout (commit `36c836f`).
- Tài liệu: [runbook Airflow](../runbook/airflow.md) (bật 8 DAG, đọc lưới, chạy lại run fail) và các dòng mới trong
  [troubleshooting](../runbook/troubleshooting.md#airflow).

## Còn mở

- Nguyên nhân các run failed của `vnstock_batch_daily`, `vnstock_lake_maintenance` và `vnstock_speed_health`: cần đọc log
  task rồi ghi kết luận vào một mục log mới.
