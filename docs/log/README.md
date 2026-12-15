# Log: số đo, quan sát, sự cố

Nhật ký có ngày, mới nhất ở trên. Mỗi mục là một file `YYYY-MM-DD-<chủ-đề>.md` ghi lại *đã thấy gì, đo thế nào,
trên máy nào* và đã dẫn tới thay đổi gì (link PR).

Quy tắc:
- **Chỉ thêm, không sửa** (trừ lỗi chính tả). Số liệu cũ sai thì viết mục mới và link tới mục cũ.
- Guide và runbook chỉ dẫn con số kết luận, rồi link về đây; không chép bảng đo sang đó.
- Cách sửa một lỗi để dùng lại thì viết vào [troubleshooting](../runbook/troubleshooting.md). Log giữ diễn biến và số đo.

| Ngày | Loại | Mục |
|---|---|---|
| 2026-12-15 | Số đo | [Walk-forward, thước đo, mốc naive/EWMA/HAR/GARCH, sanity (M3: T050–T055)](2026-12-15-ml-walk-forward-baselines.md) |
| 2026-12-15 | Số đo | [Lưới phiên, nhãn, 19 feature v1 + test point-in-time (M2: T040–T043)](2026-12-15-ml-features-labels.md) |
| 2026-12-15 | Số đo | [DQ gate khối ML trên bản kéo DNSE (M1: T030–T034)](2026-12-15-ml-dq-gate.md) |
| 2026-12-13 | Quan sát | [MLflow local + quy ước tag bắt buộc cho run (T006)](2026-12-13-mlflow-local.md) |
| 2026-12-11 | Số đo | [EDA khối ML: chất lượng dữ liệu, biến động, bộ feature v1, xử lý phiên trống, kiểm định H4–H5](2026-12-11-ml-eda.md) |
| 2026-12-07 | Quan sát | [Ngày đầu Airflow điều phối 4 lớp trên `make up-all`](2026-12-07-airflow-first-day.md) |
| 2026-12-01 | Số đo | [RAM staging khi phát lại phiên](2026-12-01-staging-ram.md) |
| 2026-12-01 | Số đo | [RAM từng preset theo role](2026-12-01-ram-presets.md) |
| 2026-12-01 | Sự cố | [VM Docker 8 GB hết RAM khi chạy cả stack](2026-12-01-oom-full-stack.md) |
| 2026-11-30 | Quan sát | [Hành vi API DNSE](2026-11-30-dnse-observations.md) |
| 2026-11-27 | Số đo | Đỉnh tải ingest: 293 msg/s lúc 13:00 (44 mã), ~0,6 GB dữ liệu/phiên. Đo bằng `infra/scripts/load/`; xem [problem framing §6](../01-problem-framing/README.md#6-ràng-buộc--giả-định) |
