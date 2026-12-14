# Runbook: demo đồ án trên staging

Một máy chủ (laptop có Docker) chạy project `vnstock-staging` từ nhánh `staging`. Ba người dùng ba thiết bị riêng:
client dùng Streamlit, DS dùng MLflow và DE vào bằng SSH. Một phiên đã chụp được phát lại như đang diễn ra, nên demo được
cả ngoài giờ giao dịch. Dữ liệu dev (lake, Mongo, MLflow) không bị đụng tới.

Khái niệm môi trường và nhánh: [guide môi trường](../guide/environments.md). Cách cho 3 người vào máy: [runbook truy cập](staging-access.md).

## Checklist trước buổi demo

| Khi nào | Việc | Ở đâu |
|---|---|---|
| 1 lần | Bước 1–2: snapshot dữ liệu, `.env.staging` | thư mục dev |
| 1 lần | Route hostname + Access cho 3 email trên Cloudflare, bật SSH | [truy cập](staging-access.md) |
| Ngày trước | Bước 0: `make stg-release`, rồi bước 3 chạy thử trọn kịch bản | worktree |
| 30 phút trước | `make stg-up`, `make stg-tunnel`, `make stg-ps`; mở thử 2 hostname bằng 4G | worktree |
| Dự phòng | Ảnh chụp màn hình từng bước của kịch bản | |

## 0. Đưa code lên staging (thư mục dev)

```bash
make stg-release [TAG=demo-YYYYMMDD]   # staging = origin/main (fast-forward)
make stg-worktree                       # lần đầu: tạo ../<repo>-staging
```

## 1. Chuẩn bị dữ liệu (một lần, thư mục dev, nơi project `vnstock` có lake)

```bash
make up-de-lake          # hoặc preset bất kỳ có lake + store
make stg-snapshot        # gold.bars_1d 4 năm + silver.sector_map + 1 phiên tick/index → data/staging (~32 MB, ~25 s)
make mongo-dump          # serving_batch + app → data/seed
```

`stg-snapshot` tự chọn phiên có nhiều tick nhất. Muốn chọn phiên khác: `make stg-snapshot ARGS="--tick-date 2026-11-26"`.
Muốn chia sẻ bản chụp: `dvc add data/staging data/seed` rồi `make data-push`.

## 2. Secret

```bash
cp .env.staging.example .env.staging   # đổi mọi change-me, không dùng lại mật khẩu dev
```

## 3. Bật staging (trong worktree `../<repo>-staging`)

```bash
make stg-init       # lần đầu (~1 phút): nạp Mongo + lake staging. Train + predict trở lại ở M5 (ADR-0013)
make stg-up         # Kafka + topic, streaming, cảnh báo, API, Streamlit, MLflow, tick-replay (~3 phút)
make stg-tunnel     # mở app.<domain>, mlflow.<domain>, ssh.<domain> qua Cloudflare tunnel (runbook truy cập)
make stg-ps && make stg-mem
```

Kết quả mong đợi:
- Mọi container ở trạng thái `running` hoặc `healthy`.
- Tổng RAM khoảng 2,9 GB.
- Trang Thị trường trên Streamlit nhảy số sau khoảng 1 phút, vì streaming cần thời gian khởi động JVM.

`tick-replay` phát lại từ `REPLAY_FROM` (mặc định 09:15) với tốc độ `REPLAY_SPEED` (mặc định ×5, cả phiên mất khoảng 1 giờ),
rồi lặp lại. Thời gian được dời về *bây giờ*. Replay chỉ chạy khi `VNSTOCK_ENV=staging`, nên tick giả không vào lake dev/prod.

Trong lúc demo **không** chạy job Spark (cần thêm ~2 GB) và không chạy `make up-<role>` (lệnh này dừng staging).

## 4. Kịch bản 15 phút

| Phút | Ai | Làm gì | Điểm nhấn |
|---|---|---|---|
| 0–2 | Người dẫn | Sơ đồ 1 server, 3 role ([truy cập](staging-access.md)) | Lambda: speed + batch + serving |
| 2–6 | DE | `ssh mac-demo` (qua `ssh.<domain>`) → `make stg-ps`, `make stg-mem`, `make stg-logs S=tick-replay`, `make stg-logs S=spark-streaming` | Tick → Kafka → streaming từng micro-batch; mọi container có giới hạn RAM |
| 6–10 | Client | Đăng nhập, xem Thị trường, mã FPT, thêm watchlist, tạo cảnh báo giá sát giá hiện tại | Số liệu cập nhật vài giây một lần; cảnh báo bật trong app |
| 10–13 | DS | MLflow: experiment `vnstock-volatility`, quy ước tên run và 4 tag bắt buộc (`pipelines/ml/README.md`). So sánh model và `@champion` có lại khi khối ML xong M3–M5 (ADR-0013) | Lineage: `data_version`, `feature_set_version`, `git_commit`, `fold` |
| 13–15 | DE (tuỳ chọn) | `docker kill vnstock-staging-alert-engine-1` → `make stg-ps` | Tự khởi động lại (`restart: unless-stopped`) |

Nếu đường vào từ xa lỗi giữa buổi: demo tại chỗ bằng `localhost:8501` và `localhost:5000` trên máy chủ, hoặc dùng ảnh chụp dự phòng.
Lỗi khác: [troubleshooting](troubleshooting.md).

## 5. Sau buổi demo

```bash
make stg-tunnel-off      # đóng đường vào Cloudflare
make stg-down            # dừng, giữ volume (lần sau không cần stg-init)
make stg-reset           # (tuỳ chọn) xoá volume staging: Mongo/HDFS/MLflow
```

Sau đó gỡ quyền truy cập theo [runbook truy cập](staging-access.md#3-thu-hồi-sau-buổi-demo).
