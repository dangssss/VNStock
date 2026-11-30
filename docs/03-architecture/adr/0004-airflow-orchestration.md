# ADR-0004: Apache Airflow 3 thay scheduler tự viết

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
v1 dùng `batch/scheduler.py` (vòng lặp + sleep) để gọi spark-submit; không có retry có cấu hình, lịch sử chạy, backfill hay UI.

## Quyết định
Dùng **Airflow 3.4** chế độ `standalone` (LocalExecutor, metadata Postgres) cho dev/team server. DAG chỉ điều phối (DockerOperator chạy image dự án), lịch đọc từ `configs/env/*.yaml`.

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| Airflow (chọn) | Đúng HLD, phổ biến, UI/retry/backfill | ~1–1,5 GB RAM |
| Dagster | Asset-based, hợp contract | Không có trong HLD, team chưa quen |
| Giữ scheduler tự viết | Nhẹ | Không backfill, không quan sát |

## Hệ quả
Chỉ bật trong profile `orchestration` để laptop DA/DS không phải chạy.
