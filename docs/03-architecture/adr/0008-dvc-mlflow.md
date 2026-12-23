# ADR-0008: DVC remote dùng chung + MLflow Model Registry

- **Trạng thái:** accepted
- **Ngày:** 2026-11-30
- **Người đề xuất / duyệt:** data-engineering (lead) / cả team

## Bối cảnh
HLD v2 vẽ DVC với local cache — dữ liệu không chia sẻ được giữa các máy; model chưa có quy trình lên production.

## Quyết định
DVC dùng **remote chung** (MinIO, service `minio` profile `dvc`, `make data-store`; 23/12/2026 chọn MinIO thay Google Drive) cho dataset huấn luyện/bản mẫu. MLflow server (Postgres + artifact store) trong profile `ml`; model đăng ký tên `vnstock-volatility`, ml-prediction luôn nạp `models:/vnstock-volatility@champion`. Đổi alias champion phải qua PR có link run + metric so sánh.

## Phương án đã cân nhắc
| Phương án | Ưu | Nhược |
|---|---|---|
| DVC + MLflow (chọn) | Đúng HLD, tái lập được, tách code/data/model | Thêm bước dvc push/pull |
| Chỉ Git LFS | Đơn giản | Không pipeline dữ liệu, giới hạn dung lượng |
| Weights & Biases | UI đẹp | SaaS, dữ liệu ra ngoài |

## Hệ quả
Lead tạo remote và chia quyền; xem data/README.md.
