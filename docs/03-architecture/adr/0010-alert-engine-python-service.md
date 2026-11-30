# ADR-0010: Engine cảnh báo là service Python đọc Kafka, không chạy trong foreachBatch của Spark

- **Trạng thái:** accepted — sửa phần "Hệ quả" của ADR-0005
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering / data-analysis

## Bối cảnh
ADR-0005 dự kiến chạy alert engine như `foreachBatch` trong job Spark Structured Streaming. Khi port engine v1
(PRD-03) thì thấy engine có **trạng thái dài hạn**: cooldown theo (luật, mã, chiều), cửa sổ biến động nhanh theo mã,
bậc giá trị luỹ kế trong ngày (khối ngoại, chỉ số), luật đọc lại 30 giây/lần từ Mongo `app` (sửa trên UI có hiệu lực
≤ 1 phút). Nó đọc 5 topic khác nhau (tick, khối ngoại, chỉ số, tin, KQKD) và quét lịch sự kiện.

## Quyết định
Engine là service Python (`pipelines/speed/alerts`, consumer group `alert-engine`), logic thuần port từ v1, đầu vào là
các topic `.v1` (đơn vị chuẩn hoá ngay trong engine theo `unit_fields`). Luật mặc định lấy từ
`contracts/rules/alerts/default.yaml`; ngưỡng riêng của watchlist và luật tự đặt ở Mongo `app`. Kết quả → topic
`alerts.fired.v1` (dataset `gold.alerts_fired`) + Mongo `app.alerts` (`_id` = `alert_id`, chống trùng khi đọc lại).

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| Service Python (chọn) | Trạng thái trong bộ nhớ, độ trễ < 1 s, test thuần, giữ nguyên hành vi v1 | Một tiến trình nữa (nhẹ, ~60 MB) |
| `foreachBatch` trong job streaming | Cùng app Spark | Trạng thái phải giữ ở driver giữa micro-batch, độ trễ ≥ trigger (5–10 s), 5 luồng → 5 query |
| `mapGroupsWithState` | Trạng thái chuẩn của Spark | Phức tạp, khó test, không hợp với luật đọc lại từ Mongo |

## Hệ quả
`silver.tick` và view realtime vẫn do Spark tính (ADR-0005). Engine tự chuẩn đơn vị từ bronze tick (cùng hằng số với
`to_silver_tick`); thay đổi đơn vị phải sửa cả hai — test so khớp hai bên.
