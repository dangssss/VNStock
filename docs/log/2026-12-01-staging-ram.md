# 2026-12-01 — RAM staging khi phát lại phiên

**Máy:** VM Docker 8 GB. **Đo bằng:** `make stg-mem` khi tick-replay đang chạy ×5. **Liên quan:** PR #38 (khi đó còn gọi là
project `vnstock-demo`; ADR-0012 đổi tên thành `vnstock-staging`).

Tổng khoảng **2,9 GB**. Phần lớn nằm ở spark-streaming (1,17 GB), Kafka (490 MB) và MLflow có đăng nhập (400 MB).
tick-replay dùng 170 MB; các service còn lại mỗi cái dưới 170 MB. Khi một stack khác (~3,4 GB) chạy song song, VM vẫn
còn trống khoảng 1,9 GB.

| Bước | Thời gian | Ghi chú |
|---|---|---|
| `stg-snapshot` | ~25 s | 930k nến, 256k tick (đã khử trùng), 16k index, ~32 MB |
| `stg-init` | ~2 phút | train 4 năm ~20 s, predict 279 mã |
| `stg-up` | ~3 phút | streaming cần ~1 phút để JVM khởi động trước batch đầu tiên |

Ban đầu tick-replay chiếm 848 MB và bị OOM, vì đọc cả file vào bộ nhớ. Sau khi khử trùng và sắp xếp ngay trong
snapshot, rồi đọc file theo lô khi phát lại, nó còn 283 MB. Limit hiện đặt 512 MB.
