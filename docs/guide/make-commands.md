# Lệnh `make` — bảng tra cho team

Mọi việc chạy qua `make` ở gốc repo. `make help` in danh sách đầy đủ, lấy trực tiếp từ `Makefile`. Bảng dưới đây xếp các
lệnh theo tình huống và ghi rõ ai dùng.

**Ký hiệu:** ⚠ = có tác dụng phụ cần biết trước khi chạy · 🔒 = chỉ chạy trên máy hoặc nhánh được ghi.

## 1. Mười lệnh dùng hằng ngày

| Lệnh | Làm gì |
|---|---|
| `make setup` | Lần đầu: cài Python 3.12, workspace, pre-commit; tạo `.env` từ `.env.example` |
| `make up-<role>` | Bật đúng phần của role mình (bảng §2); tự dừng các service vnstock khác |
| `make mem` | RAM của VM Docker và từng container vnstock |
| `make ps` | Trạng thái container |
| `make logs S=<service>` | Theo dõi log một service, ví dụ `make logs S=api` |
| `make format` | Tự sửa lint và format |
| `make check` | Lint + validate contract + test, giống hệt CI. **Chạy trước mỗi lần push** |
| `make data-pull` | Kéo dữ liệu DVC về máy |
| `make down` | Dừng và gỡ container vnstock (giữ volume) |
| `make help` | Mọi lệnh |

## 2. Bật stack theo role (dev, laptop 8 GB)

| Role | Lệnh | Kèm theo | RAM |
|---|---|---|---|
| DA | `make up-da` | lần đầu: `make data-pull && make seed-da` | ~0,6 GB |
| DA làm dashboard | `make up-da-kibana` | `make kibana` (data view + dashboard) | ~2,4 GB |
| DS | `make up-ds` | `make data-pull` | ~0,4 GB |
| DE ingestion | `make up-de-ingest` | `make topics` | ~2,3 GB |
| DE batch | `make up-de-lake` | `make topics`, rồi `make spark-job J=…` | ~1,4 GB (+2 GB/job) |
| DE kiểm DAG | `make up-de-airflow` | `make airflow-check` | ~2,5 GB |
| DE realtime | `make up-de-speed` | `make topics` | ~1,9 GB |
| Nạp dữ liệu lớn | `make load-mode` | | ~1,4 GB |
| 🔒 Prod | `make up-all` | chỉ máy chủ ≥ 12 GB ([runbook prod](../runbook/prod.md)) | ~9 GB |

Chi tiết từng preset: [chạy theo role](dev-roles.md). `make roles` in role → profile.

## 3. Bảng đầy đủ

### Thiết lập và chất lượng code — mọi người

| Lệnh | Làm gì | Ghi chú |
|---|---|---|
| `make setup` | Cài môi trường, pre-commit, nbstripout; tạo `.env` | Một lần sau khi clone |
| `make lint` | Ruff lint + kiểm format | Không sửa file |
| `make format` | Tự sửa lint và format | |
| `make test` | Unit test toàn workspace | Bỏ qua test `integration` |
| `make contracts` | Validate `contracts/` (schema + tham chiếu chéo) | |
| `make catalog` | Sinh lại `docs/02-data-layer/data-catalog.md` | Chạy sau khi sửa contract, commit kèm |
| `make check` | `lint` + `contracts` + `test` | Giống CI |
| `make check-compose` | Mọi service có giới hạn RAM và profile | CI chạy lệnh này |

### Docker trên máy dev — mọi người

| Lệnh | Làm gì | Ghi chú |
|---|---|---|
| `make up-<role>` | Bật preset của role | ⚠ dừng service vnstock ngoài role và dừng staging |
| `make up-core` | Chỉ Kafka + Mongo | |
| `make up PROFILES="…"` | Bật thêm profile, ví dụ `make up PROFILES="ml search"` | Không dừng gì |
| `make load-mode` | Preset nạp dữ liệu lớn (dừng ES, Kibana, streaming, serving) | Dùng trước `rest_ingest history` |
| `make roles` | In role → profile | |
| `make ps` · `make logs S=…` | Trạng thái, log một service | |
| `make mem` | RAM VM Docker + từng container | |
| `make build [S=…]` | Build lại image (tất cả, hoặc một service) | |
| `make down` | Dừng và gỡ container vnstock | Giữ volume |

### Job và dữ liệu — DE, DS, DA

| Lệnh | Làm gì | Ai |
|---|---|---|
| `make topics` | Tạo Kafka topic theo `contracts/topics.yaml` | DE, sau lần đầu bật Kafka |
| `make spark-job J=<job> [ARGS="…"]` | Job Spark một lần (local mode), ví dụ `J=bars ARGS="--since 2000-01-01"` | DE (cần thêm ~2 GB) |
| `make batch-job J=<job>` | Job Python không cần JVM, ví dụ `J=corp_events` | DE |
| `make job J=<service>` | Service chạy một lần, ví dụ `J=sector-loader` (`ml-features`: job Spark ghi `gold.ml_features`, chạy trước `ml-train`/`ml-predict`; `ml-train`: mốc M3 trên máy DS, đổi code thì `make build S=ml-train` trước; `ml-predict`, `ml-monitor`: chấm và theo dõi, prod chạy qua Airflow) | DE, DS |
| `make data-store` | Bật MinIO (remote DVC, profile `dvc`) và tạo bucket `vnstock-dvc`; console :9011 | 🔒 máy chủ prod (laptop trỏ tới đó, [data/README](../../data/README.md)); hoặc thử DVC một mình |
| `make data-pull` | Kéo dữ liệu DVC về máy (từ MinIO) | DA, DS |
| `make data-push` | Đẩy dữ liệu đã `dvc add` lên remote chung | Người cập nhật dữ liệu |
| `make ml-crawl` | Kéo nến 1D cổ phiếu + chỉ số từ DNSE REST (~15 phút, cần `DNSE_API_KEY`), xuất `data/interim/dnse_bars_1d_{stock,index}.parquet` cho nguồn `dnse_crawl` | DS, khi chưa có bản kéo trên DVC |
| `make seed-da` | Nạp bản dump Mongo (`data/seed`) vào Mongo local | DA · ⚠ ghi đè collection trùng tên |
| `make mongo-dump` | Dump `serving_batch` và `app` ra `data/seed` | 🔒 máy có dữ liệu thật (prod) |
| `make airflow-check` | Nạp mọi DAG trong container Airflow: lỗi import, `dag_id`, pool `spark` | DE, sau khi sửa DAG |
| `make airflow-password` | In mật khẩu admin Airflow tự sinh (chỉ khi `.env` không đặt `AIRFLOW_ADMIN_PASSWORD`) | DE |

### Vận hành prod — 🔒 máy chủ chung

| Lệnh | Làm gì |
|---|---|
| `make build` → `make up-all` | Build mọi image, bật toàn bộ stack |
| `make init` | Tạo topic Kafka (lần đầu) |
| `make kibana` | Data view + dashboard Kibana |
| `make smoke` | Kiểm nhanh: API health + xếp hạng |
| `make airflow-check` | DagBag không lỗi, pool `spark` có; rồi bật 9 DAG ([runbook Airflow](../runbook/airflow.md)) |

Thứ tự đầy đủ: [runbook prod](../runbook/prod.md).

### Staging (demo đồ án) — người chuẩn bị demo

Chạy trong worktree `../<repo>-staging`, trừ các lệnh ghi "thư mục dev". Thứ tự đầy đủ: [runbook demo](../runbook/staging-demo.md).

| Lệnh | Làm gì | Ghi chú |
|---|---|---|
| `make stg-release [TAG=demo-YYYYMMDD]` | Đưa nhánh `staging` lên `origin/main` bỏ `STG_EXCLUDE` (`docs notebooks poc`) bằng một commit release fast-forward, có thể gắn tag | 🔒 thư mục dev · ⚠ đẩy nhánh lên GitHub |
| `make stg-worktree` | Tạo worktree `../<repo>-staging` | 🔒 thư mục dev, một lần |
| `make stg-snapshot` | Chụp dữ liệu lake → `data/staging` | 🔒 thư mục dev (project `vnstock` có lake) |
| `make stg-init` | Nạp Mongo + lake staging (train + predict bỏ tới M5, ADR-0013) | Lần đầu, ~1 phút |
| `make stg-up` | Bật staging + phát lại phiên đã chụp | ⚠ dừng project `vnstock` (dev) |
| `make stg-lake` | HDFS staging sẵn sàng: chờ namenode rời safe mode, tự restart datanode nếu 30 s chưa có datanode nào | `stg-up` tự gọi |
| `make stg-tunnel` | Mở đường vào qua Cloudflare tunnel, in hostname đang mở | ⚠ mở truy cập từ Internet (qua Access) |
| `make stg-tunnel-off` | Đóng đường vào | Sau buổi demo |
| `make stg-quick` | Quick tunnel khi chưa có tên miền: in link `*.trycloudflare.com` cho Streamlit và MLflow | ⚠ link công khai, không có Access; đổi mỗi lần bật lại |
| `make stg-quick-off` | Tắt quick tunnel | Sau buổi demo |
| `make stg-ps` · `make stg-logs S=…` · `make stg-mem` | Trạng thái, log, RAM của staging | |
| `make stg-down` | Dừng staging, giữ volume | `stg-up` lần sau không cần `stg-init` |
| `make stg-reset` | Xoá volume staging (Mongo, HDFS, MLflow) | ⚠ mất dữ liệu staging, phải `stg-init` lại |

`stg-check`, `stop-main` và `stop-stg` là lệnh nội bộ, các lệnh khác tự gọi. Không cần chạy tay.

## 4. Biến truyền vào lệnh

| Biến | Dùng với | Ví dụ |
|---|---|---|
| `S` | `logs`, `build`, `stg-logs` | `make logs S=spark-streaming` |
| `J` | `job`, `spark-job`, `batch-job` | `make spark-job J=market` |
| `ARGS` | `spark-job`, `batch-job`, `stg-snapshot` | `make stg-snapshot ARGS="--tick-date 2026-11-26"` |
| `PROFILES` | `up` | `make up PROFILES="lake ml"` |
| `TAG` | `stg-release` | `make stg-release TAG=demo-20261202` |

Lỗi khi chạy lệnh: [troubleshooting](../runbook/troubleshooting.md).
