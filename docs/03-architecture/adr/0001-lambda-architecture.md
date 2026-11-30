# ADR-0001: Giữ kiến trúc Lambda (batch + speed + serving)

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
Hệ thống cần cả độ trễ thấp (giá ≤ 3 s) lẫn kết quả tính lại chính xác từ lịch sử (xếp hạng, nến ngày, feature ML). PoC v1 (archive/v1-poc) đã chạy Lambda trên Docker Compose từ 25/11/2026 với dữ liệu thật.

## Quyết định
Giữ Lambda như HLD v2. Lake (bronze) là nguồn sự thật bất biến; mọi view tính lại được. Serving API ghép batch view + realtime view, trả kèm `layer` để biết giá trị đến từ lớp nào.

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| Lambda | Đúng mục tiêu học Big Data; batch sửa sai cho speed | Hai đường code → giảm bằng cách dùng chung transform (ADR-0005) |
| Kappa (chỉ streaming) | Một đường code | Tính lại lịch sử phải replay Kafka (retention 7 ngày) → không đủ |

## Hệ quả
Phải giữ logic speed và batch nhất quán → transform dùng chung trong `pipelines/*` + test so sánh kết quả hai lớp.
