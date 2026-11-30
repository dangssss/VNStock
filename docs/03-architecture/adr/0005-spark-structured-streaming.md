# ADR-0005: Spark Structured Streaming cho speed layer

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
v1 speed layer là Python thuần (`speed_layer.py`) đọc Kafka, tính view mỗi 5 s; logic khác với Spark batch → hai kết quả có thể lệch.

## Quyết định
Speed layer dùng **Spark 4.2 Structured Streaming** đọc `dnse.tick.v1`, ghi `silver.tick` (Delta, MERGE theo `event_id`) và view realtime vào Mongo `serving_rt`. Transform viết thành hàm DataFrame dùng chung với batch.

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| Spark Structured Streaming (chọn) | Cùng API với batch, checkpoint, exactly-once vào Delta | Nặng hơn Python thuần; micro-batch ≥ 1 s |
| Python consumer (v1) | Nhẹ, đơn giản | Hai đường code; không checkpoint chuẩn |
| Flink | Độ trễ thấp nhất | Thêm một hệ sinh thái nữa |

## Hệ quả
Trên laptop có thể chạy trigger 10 s (configs/env/dev.yaml). Alert engine chạy như foreachBatch trong cùng job.
