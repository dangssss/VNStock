# ADR-0002: Delta Lake trên HDFS, tổ chức bronze/silver/gold

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
v1 ghi Parquet thô vào `/lake/master`, compact bằng job tự viết, không có schema enforcement; đổi logic view phải ghi đè, không có lịch sử. Môn học yêu cầu Hadoop/HDFS.

## Quyết định
Giữ HDFS, dùng **Delta Lake 4.4** (delta-spark) làm table format cho mọi bảng lake; tổ chức medallion bronze/silver/gold; đường dẫn và schema khai báo trong `contracts/datasets`.

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| HDFS + Delta (chọn) | ACID, MERGE chống trùng, schema enforcement, time travel, OPTIMIZE/VACUUM; giữ đúng HLD | Jar Delta phải khớp version Spark |
| MinIO + Iceberg | Nhẹ RAM, DuckDB đọc trực tiếp | Lệch HLD/môn học; thêm catalog service |
| HDFS + Parquet thô (v1) | Đơn giản | Không ACID, tự viết compact, khó backfill |

## Hệ quả
DA/DS đọc qua Parquet exports (DuckDB) thay vì Delta trên HDFS. Spark image phải đóng gói jar Delta (infra/docker/spark.Dockerfile).
