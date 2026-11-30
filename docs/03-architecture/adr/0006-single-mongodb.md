# ADR-0006: Một MongoDB, ba database (serving_rt, serving_batch, app)

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
HLD v2 vẽ 2 instance Mongo (mongo-rt, mongo-batch). Đo tải 27/11: RAM Docker đỉnh 7,1/7,75 GB.

## Quyết định
Chạy **một** instance Mongo, tách logic thành 3 database: `serving_rt` (TTL), `serving_batch` (tính lại được), `app` (dữ liệu người dùng — chỉ DB này backup). Có thể tách instance khi lên server lớn mà không đổi code (chỉ đổi URI).

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| 1 instance, 3 DB (chọn) | Tiết kiệm ~0,5 GB RAM, một chỗ backup | Batch ghi nặng có thể ảnh hưởng rt — chấp nhận ở quy mô hiện tại |
| 2 instance như HLD | Cô lập tải | Tốn RAM, thêm vận hành |

## Hệ quả
Cập nhật sơ đồ HLD ở lần sửa tiếp theo (ghi chú: 2 instance logic).
