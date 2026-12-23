# Vai trò & quyền sở hữu

Team 5–6 người, mỗi người **owner** 1–2 module (chịu trách nhiệm cuối: review, sửa khi fail, tài liệu) và là
**backup** cho 1 module khác (để không ai là điểm lỗi duy nhất). Điền tên + GitHub username, rồi cập nhật `.github/CODEOWNERS`.

## 1. Phân vai đề xuất (6 người)

| Mã | Role | Thành viên | GitHub | Owner | Backup |
|---|---|---|---|---|---|
| DE-1 | Data Engineer — **platform & ingestion (tech lead)** | _…_ | @… | `infra/`, `libs/`, `pipelines/ingestion`, `contracts/sources`, `contracts/topics.yaml`, CI | DE-2 |
| DE-2 | Data Engineer — **lake & batch** | _…_ | @… | `pipelines/batch`, `pipelines/orchestration`, `contracts/datasets/{bronze,silver}`, quality rules | DE-3 |
| DE-3 | Data Engineer — **speed & serving** | _…_ | @… | `pipelines/speed`, `services/api`, `services/notifier`, `contracts/api` | DE-1 |
| DA-1 | Data Analyst — **metrics & dashboards** | _…_ | @… | `contracts/metrics`, `contracts/datasets/gold` (phần DA), `contracts/rules/alerts`, `services/app`, `docs/04-*` | DS-1 |
| DS-1 | Data Scientist — **features & training** | _…_ | @… | `pipelines/ml/{features,train}`, `contracts/metrics/risk.yaml`, `notebooks/ds` | DS-2 |
| DS-2 | Data Scientist — **prediction & MLOps** | _…_ | @… | `pipelines/ml/predict`, MLflow registry, DVC remote, `gold.price_predictions` | DA-1 |

Team 5 người: gộp DS-1 + DS-2, DS kiêm backup DA.

## 2. RACI theo hoạt động

R = làm · A = chịu trách nhiệm cuối · C = được hỏi ý kiến · I = được thông báo

| Hoạt động | DE | DA | DS | Lead |
|---|---|---|---|---|
| Thêm nguồn dữ liệu mới (Source + bronze) | R/A | I | C | C |
| Dataset silver/gold mới | R/A | C (gold) | C (gold) | I |
| Định nghĩa / đổi metric | C | R/A | C | I |
| Luật cảnh báo mặc định | C | R/A | C (ml_signal) | I |
| Endpoint API mới | R/A | C | C | I |
| Trang dashboard | C | R/A | I | I |
| Feature / train / đánh giá model | C | I | R/A | I |
| Đổi alias `@champion` | C | C | R/A | I |
| Version image, compose, CI | R/A | I | I | C |
| ADR mới | R | C | C | A |
| Release (tag `vX.Y.Z`) | R | C | C | A |

## 3. Bàn giao giữa các role (interface)

| Từ → Đến | Giao gì | Ở đâu | Cam kết |
|---|---|---|---|
| DE → DA | Bảng gold + Parquet export | `contracts/datasets/gold/*`, `/lake/exports` | Độ tươi theo `sla.freshness`, DQ pass |
| DE → DS | Bảng gold + bản mẫu DVC | idem + `data/` | Schema không đổi MAJOR mà không báo trước 1 sprint |
| DA → DE | Định nghĩa metric | `contracts/metrics/*` | Biểu thức Spark SQL chạy được trên dataset |
| DA → DE | Spec dashboard → endpoint | `dashboard-catalog.md` + issue | Spec trước khi DE làm API |
| DS → DE/DA | Predictions | `gold.price_predictions`, `gold.sector_predictions`, `ml.predictions.v1` | Chỉ từ model `@champion`, mỗi ngày 16:30 |
| DS → DA | Diễn giải model | model card trong PR đổi champion | Metric, giới hạn, ngày train |
| DE → mọi role | Môi trường chạy | `make up-<role>` | Chạy được trên laptop 8 GB |
