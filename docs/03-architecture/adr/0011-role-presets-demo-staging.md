# ADR-0011: Preset theo role cho VM 8 GB, demo/staging là project riêng, MLflow SQLite + champion qua PR

- **Trạng thái:** accepted (bổ sung ADR-0007, ADR-0008) · tên `demo` → `staging` theo ADR-0012
- **Ngày:** 2026-12-01
- **Người đề xuất / duyệt:** data-engineering / cả team

## Bối cảnh
- Toàn stack cần ~9 GB, trong khi laptop thành viên có VM Docker ~7,7 GB và thường chạy song song một project khác.
  Khi hết RAM, kernel kill container lớn nhất: Elasticsearch restart 658 lần trong một buổi tối, Kafka timeout.
- ADR-0008 đặt MLflow trên Postgres. Trên laptop, cấu hình này kéo thêm Postgres (~150 MB). MLflow 3.18 mặc định
  chạy 4 worker web + 4 tiến trình job (~850 MB), nên vượt giới hạn.
- Cần demo cho người ngoài: 1 server, 3 người (Client, DS, DE) trên 3 thiết bị. Demo không được làm bẩn dữ liệu
  thật, không lộ secret dev, và phải chạy được cả ngoài giờ giao dịch.

## Quyết định
1. **Preset theo role** (`make up-<role>`): profile `bus`, `store`, `lake`, `speed`, … và mọi service có
   `deploy.resources.limits.memory`; CI kiểm bằng `make check-compose`. Laptop chạy Spark local trong container,
   còn Spark standalone thuộc profile `spark-cluster` (team server).
2. **MLflow:** backend SQLite trên volume ở laptop/demo, Postgres trên team server (`MLFLOW_BACKEND_URI`); chạy
   1 worker, tắt job server-side. Bật basic-auth khi đặt `MLFLOW_ADMIN_PASSWORD`.
3. **Champion:** `ml-train` chỉ tự gán `@champion` khi registry chưa có champion. Muốn đổi champion đang có thì
   mở PR, rồi chạy `--promote` (giữ nguyên quy trình ADR-0008).
4. **Demo/staging = Compose project riêng `vnstock-demo`:** volume riêng, secret `.env.demo` (đè lên `.env` qua
   `VNSTOCK_ENV_OVERLAY`), dữ liệu là snapshot (`make demo-snapshot`), phiên tick được phát lại (`tick-replay`, chỉ
   chạy khi `VNSTOCK_DEMO=1`). Ra ngoài máy qua Cloudflare named tunnel + Access theo hostname, không mở cổng.

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| Preset theo role + project demo riêng (chọn) | Vừa 8 GB, demo không đụng dữ liệu thật, secret tách | Thêm `make demo-*`, snapshot phải làm mới định kỳ |
| Một stack, chỉ hạ heap | Đơn giản | Vẫn OOM khi nạp lớn; demo dùng chung dữ liệu và secret dev |
| Demo trên cloud VM | Không phụ thuộc laptop | Tốn phí, phải đưa dữ liệu ra ngoài |
| Quick tunnel cho mọi UI | Không cần tên miền | Link công khai; MLflow/SSH không có lớp đăng nhập ngoài |

## Hệ quả
- `docker compose up` trần không bật gì; mọi hướng dẫn đi qua Makefile.
- Hai project dùng chung cổng host nên không chạy cùng lúc (Makefile tự dừng project kia).
- Đổi mật khẩu admin MLflow demo phải `make demo-reset`, vì mật khẩu chỉ áp dụng khi tạo `basic_auth.db`.
- Runbook: [runbook demo](../../runbook/staging-demo.md) (đổi tên theo ADR-0012); RAM: [log](../../log/2026-12-01-ram-presets.md).
