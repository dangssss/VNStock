# 2026-11-30 — Hành vi API DNSE

Quan sát khi chạy `rest_ingest` và `producer_dnse`. Cấu hình liên quan nằm trong `configs/env/base.yaml → dnse.*, rest_ingest.*`.

- **Nến 1D trong phiên** (11:05): API 1D chưa trả nến của ngày đang giao dịch, trong khi 1H và 1m đã có. Chưa kiểm
  sau 15:05; cần xác nhận snapshot chốt phiên có nến của hôm nay.

Hai quan sát dưới đây có từ khi viết producer và không ghi ngày. Producer đã thiết kế theo chúng (xem `pipelines/ingestion/README.md`):
- **`multicastReceiveTime` chậm khoảng 34 giây**, vì vậy trường `time` của tick luôn lấy giờ sàn.
- **Giá dự kiến** chỉ có trong ATO và ATC.
