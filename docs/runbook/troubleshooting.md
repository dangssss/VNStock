# Runbook: sự cố thường gặp

Tra theo triệu chứng. Khi gặp lỗi mới đã có cách sửa, thêm một dòng vào đây; nếu có số đo hay diễn biến thì ghi thêm vào [log](../log/).

## Docker và RAM

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| Container thoát `137`, ES khởi động lại liên tục, Kafka/Mongo timeout | VM Docker hết RAM, kernel kill container lớn nhất | `make mem` để xem ai chiếm RAM. Dùng preset nhỏ hơn ([theo role](../guide/dev-roles.md)), dừng bớt stack khác. Trước lần nạp lớn: `make load-mode` |
| Job Spark bị kill khi đang có stack chạy | Job cần thêm ~2 GB | Dừng ES/Kibana/streaming hoặc dùng `make load-mode` rồi chạy lại job |
| Namenode khởi động lại liên tục, không có mạng, sau khi dừng stack bằng `docker stop` | Container giữ network cũ đã bị xoá | `docker compose --profile lake up -d --force-recreate namenode datanode` |
| Cổng đã bị chiếm khi `make up-<role>` hoặc `make stg-up` | Project kia (`vnstock` / `vnstock-staging`) còn chạy | Các lệnh `make` tự dừng project kia; nếu bật bằng tay thì chạy `make stop-main` hoặc `make stop-stg` |

## Kafka và dữ liệu

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| Producer/consumer báo topic không tồn tại | Kafka tắt auto-create topic | `make topics` (staging: `make stg-up` tự chạy) |
| Bản ghi biến mất khỏi luồng | Không khớp contract, đã vào dead-letter | Xem topic `ops.deadletter.v1` (trường `error`) |
| Nến 1D của hôm nay chưa có trong phiên | API 1D của DNSE chưa trả nến ngày đang giao dịch ([log](../log/2026-11-30-dnse-observations.md)) | Đợi snapshot chốt phiên sau 15:05 |

## Staging và MLflow

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| MLflow trả 403 khi vào qua `mlflow.<domain>` | Hostname lạ chưa được cho phép | Đặt `MLFLOW_ALLOWED_HOSTS=mlflow.<domain>` trong `.env.staging` (`make stg-tunnel` in ra giá trị) rồi `make stg-up` |
| `make stg-tunnel` báo tunnel chưa kết nối | Token sai, hết hạn, hoặc mạng chặn kết nối ra 443 | Chép lại token của tunnel `vnstock` vào `CLOUDFLARE_TUNNEL_TOKEN`; xem `make stg-logs S=tunnel-named` |
| `make stg-tunnel` báo chưa có hostname nào | Tunnel chưa có route | Thêm Public hostname trên dashboard ([truy cập](staging-access.md) bước 1.2) |
| Hostname báo lỗi 502 hoặc 1033 | Connector không chạy (1033), hoặc staging chưa bật / service sai (502) | `make stg-up` rồi `make stg-tunnel`; service phải là `http://app:8501`, `http://mlflow:5000` |
| Mở hostname không hỏi đăng nhập Access | Chưa có Access application cho hostname đó | Tạo ngay ([truy cập](staging-access.md) bước 1.3); trong lúc chờ thì `make stg-tunnel-off` |
| MLflow lỗi khi bật đăng nhập | Thiếu khoá CSRF | Đặt `MLFLOW_SECRET_KEY` (chuỗi ngẫu nhiên) trong `.env.staging` |
| Đổi `MLFLOW_ADMIN_PASSWORD` không có tác dụng | Mật khẩu chỉ được ghi khi tạo volume MLflow lần đầu | `make stg-reset` rồi `make stg-init` |
| Container staging vẫn dùng secret của `.env` | Thiếu overlay | `.env.staging` phải có `VNSTOCK_ENV_OVERLAY=.env.staging` |
| `make stg-*` dừng với "Thiếu …" hoặc "còn change-me" | Thiếu `.env.staging`, snapshot hoặc bản dump Mongo | Làm theo đúng lệnh in ra ([runbook demo](staging-demo.md) bước 1–2) |
| `make stg-*` cảnh báo "đang ở nhánh …" | Đang chạy staging ngoài worktree nhánh `staging` | `cd ../<repo>-staging`, hoặc `make stg-worktree` |
| Streamlit báo khoá đăng nhập | Sai `APP_PASSWORD` 5 lần | Đợi 5 phút |
