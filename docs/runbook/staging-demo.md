# Runbook: demo đồ án trên staging

Một máy chủ (laptop có Docker) chạy project `vnstock-staging` từ nhánh `staging`. Ba người dùng ba thiết bị riêng:
client dùng Streamlit, DS dùng MLflow và DE vào bằng SSH. Một phiên đã chụp được phát lại như đang diễn ra, nên demo được
cả ngoài giờ giao dịch. Dữ liệu dev (lake, Mongo, MLflow) không bị đụng tới.

Khái niệm môi trường và nhánh: [guide môi trường](../guide/environments.md). Cách cho 3 người vào máy: [runbook truy cập](staging-access.md).

**Đường vào hiện tại (15/12/2026): quick tunnel.** Team chưa có tên miền trên Cloudflare, nên demo dùng `make stg-quick`
(link `*.trycloudflare.com` công khai cho Streamlit và MLflow, [truy cập §2b](staging-access.md#2b-chưa-có-tên-miền-quick-tunnel)).
Tunnel `vnstock` có Access (`make stg-tunnel`) chưa có route nên đang tắt; các bước có `<domain>` bên dưới chỉ áp dụng
khi đã có tên miền.

## Checklist trước buổi demo

| Khi nào | Việc | Ở đâu |
|---|---|---|
| 1 lần | Bước 1–2: snapshot dữ liệu, `.env.staging` | thư mục dev |
| 1 lần | `MLFLOW_ALLOWED_HOSTS=*.trycloudflare.com` trong `.env.staging` (quick tunnel) | [truy cập §2b](staging-access.md#2b-chưa-có-tên-miền-quick-tunnel) |
| 1 lần (khi có tên miền) | Route hostname + Access cho 3 email trên Cloudflare, bật SSH | [truy cập](staging-access.md) |
| Ngày trước | Bước 0: `make stg-release` rồi `make stg-up` (build lại image), rồi chạy thử trọn kịch bản bước 4 | thư mục dev → worktree |
| Ngày trước | Thử đăng nhập cả 3 role bằng secret trong `.env.staging` (bước 2) | worktree |
| 30 phút trước | `make stg-up`, `make stg-quick`, `make stg-ps`; kiểm tra streaming (bước 3); mở thử 2 link bằng 4G rồi gửi riêng cho từng người | worktree |
| Ngay sau demo | `make stg-quick-off`, kiểm tra link cũ trả 530 (bước 5) | worktree |
| Dự phòng | Ảnh chụp màn hình từng bước của kịch bản | |

## 0. Đưa code lên staging (thư mục dev)

```bash
make stg-release [TAG=demo-YYYYMMDD]   # staging = origin/main bỏ docs, notebooks, poc (fast-forward), worktree tự pull
make stg-worktree                       # lần đầu: tạo ../<repo>-staging
```

- Staging chỉ nhận code đã vào `main`. `main` cần một review được duyệt, nên sửa tài liệu hay code cho buổi demo phải
  merge PR trước rồi mới `stg-release`.
- Sau `stg-release`, chạy lại `make stg-up` trong worktree nếu có đổi code hoặc Dockerfile. Chỉ đổi tài liệu thì không cần.
- Worktree staging không có `docs/`, `notebooks/`, `poc/`: mở runbook này từ thư mục dev hoặc GitHub.

## 1. Chuẩn bị dữ liệu (một lần, thư mục dev, nơi project `vnstock` có lake)

```bash
make up-de-lake          # hoặc preset bất kỳ có lake + store
make stg-snapshot        # gold.bars_1d 4 năm + silver.sector_map + 1 phiên tick/index → data/staging (~32 MB, ~25 s)
make mongo-dump          # serving_batch + app → data/seed
```

`stg-snapshot` tự chọn phiên có nhiều tick nhất. Muốn chọn phiên khác: `make stg-snapshot ARGS="--tick-date 2026-11-26"`.
Muốn chia sẻ bản chụp: `dvc add data/staging data/seed` rồi `make data-push` (cần MinIO: máy chủ, hoặc `make data-store`; `make stg-up` dừng MinIO local vì nó thuộc project `vnstock`).

## 2. Secret

```bash
cp .env.staging.example .env.staging   # đổi mọi change-me, không dùng lại mật khẩu dev
```

Staging đọc `.env` rồi `.env.staging`, nên giá trị trong `.env.staging` **đè** `.env`. Mật khẩu đăng nhập của staging vì
vậy khác bản dev:

| Đăng nhập | Lấy ở |
|---|---|
| Streamlit (client) | `APP_PASSWORD` trong `.env.staging` (không phải trong `.env`) |
| MLflow (DS) | `MLFLOW_ADMIN_USER` / `MLFLOW_ADMIN_PASSWORD` trong `.env.staging` |

Xem nhanh trên máy chủ: `grep -E '^(APP_PASSWORD|MLFLOW_ADMIN_USER|MLFLOW_ADMIN_PASSWORD)=' .env.staging`.

## 3. Bật staging (trong worktree `../<repo>-staging`)

```bash
make stg-init       # lần đầu (~1 phút): nạp Mongo + lake staging. Train + predict trở lại ở M5 (ADR-0013)
make stg-up         # Kafka + topic, streaming, cảnh báo, API, Streamlit, MLflow, tick-replay
                    # ~3 phút khi image có sẵn; 10–20 phút khi phải build lại (sau stg-release có đổi code)
make stg-quick      # in 2 link *.trycloudflare.com (Streamlit, MLflow) — CÔNG KHAI, không có Access
                    # (khi có tên miền: make stg-tunnel → app.<domain>, mlflow.<domain>, ssh.<domain> qua Access)
make stg-ps && make stg-mem
```

Kết quả mong đợi:
- 11 container ở trạng thái `running` hoặc `healthy`, thêm `tunnel-quick-app` và `tunnel-quick-mlflow` sau `stg-quick`.
- Link Streamlit trả trang đăng nhập; link MLflow hỏi user/mật khẩu (401). Link mới cần vài giây để có DNS; máy vừa mở
  thử quá sớm có thể báo "không tìm thấy địa chỉ" thêm 1–2 phút — thử bằng 4G hoặc đợi.
- Link đổi mỗi lần tunnel khởi động lại (kể cả khi máy hoặc Docker khởi động lại): chạy lại `make stg-quick` và gửi lại link.
- Tổng RAM khoảng 2,6–2,9 GB.
- Trang Thị trường trên Streamlit nhảy số sau khoảng 1 phút, vì streaming cần thời gian khởi động JVM.

Kiểm tra streaming sau khi bật:

```bash
docker inspect -f '{{.RestartCount}}' vnstock-staging-spark-streaming-1   # con số phải đứng yên
make stg-logs S=spark-streaming                                            # có dòng "speed layer running"
```

Ngay sau `stg-up`, `spark-streaming` có thể khởi động lại 1–3 lần với `SafeModeException`: namenode vừa được tạo lại
và còn ở safe mode vài chục giây. Bình thường, miễn là sau đó có "speed layer running" và số lần restart không tăng nữa.

RAM: VM Docker có 8–12 GB dùng chung với mọi project trên máy. Trước buổi demo chạy `docker compose ls` và dừng project
không liên quan (ví dụ một cụm Hadoop khác của môn học), vì chúng chiếm phần RAM dự phòng của staging.

Nếu container staging biến mất (ai đó chạy `docker compose down`) mà volume còn (`docker volume ls | grep
vnstock-staging`), chỉ cần `make stg-up`, không cần `stg-init`.

`tick-replay` phát lại từ `REPLAY_FROM` (mặc định 09:15) với tốc độ `REPLAY_SPEED` (mặc định ×5, cả phiên mất khoảng 1 giờ),
rồi lặp lại. Thời gian được dời về *bây giờ*. Replay chỉ chạy khi `VNSTOCK_ENV=staging`, nên tick giả không vào lake dev/prod.

Trong lúc demo **không** chạy job Spark (cần thêm ~2 GB) và không chạy `make up-<role>` (lệnh này dừng staging).

## 4. Kịch bản 15 phút

| Phút | Ai | Làm gì | Điểm nhấn |
|---|---|---|---|
| 0–2 | Người dẫn | Sơ đồ 1 server, 3 role ([truy cập](staging-access.md)) | Lambda: speed + batch + serving |
| 2–6 | DE | Tại máy chủ hoặc chia sẻ màn hình (quick tunnel không có SSH; khi có tên miền: `ssh mac-demo` qua `ssh.<domain>`) → `make stg-ps`, `make stg-mem`, `make stg-logs S=tick-replay`, `make stg-logs S=spark-streaming` | Tick → Kafka → streaming từng micro-batch; mọi container có giới hạn RAM |
| 6–10 | Client | Đăng nhập (`APP_PASSWORD` của `.env.staging`), xem Thị trường, mã FPT, thêm watchlist, tạo cảnh báo giá sát giá hiện tại | Số liệu cập nhật vài giây một lần; cảnh báo bật trong app |
| 10–13 | DS | MLflow: experiment `vnstock-volatility` → Models → `@champion`. Nói rõ đây là baseline của code ML cũ (xem ghi chú dưới), rồi trình bày hướng dựng lại: quy ước tên run và 4 tag bắt buộc (`pipelines/ml/README.md`), lộ trình M0–M6 (ADR-0013) | Baseline có version + alias; lineage mới: `data_version`, `feature_set_version`, `git_commit`, `fold` |
| 13–15 | DE (tuỳ chọn) | `docker kill vnstock-staging-alert-engine-1` → `make stg-ps` | Tự khởi động lại (`restart: unless-stopped`) |

**Ghi chú phần DS.** Khối ML dựng lại xong ở `main` (#65, #67: train, predict, monitor, hai DAG), nhưng mọi số đo tới 24/12
là trên máy DS với bản kéo DNSE. Chừng nào staging chưa build lại image `vnstock/ml`, `vnstock/spark` và chưa train thì MLflow
staging còn giữ những gì `stg-init` cũ đã tạo trước #48: run `naive-vol20` và `hgb` (metric `mae`, `fold_mae`, tag cũ
`data_version`, `git_commit`, `model`, `target`) và model `vnstock-volatility@champion`. Đừng `make stg-reset` trước buổi
demo: volume MLflow mới sẽ trống và không còn gì để cho xem. Trang dự báo trên Streamlit cũng chỉ có số
mới sau khi job predict chạy trên staging.

Nếu đường vào từ xa lỗi giữa buổi: demo tại chỗ bằng `localhost:8501` và `localhost:5000` trên máy chủ, hoặc dùng ảnh chụp dự phòng.
Lỗi khác: [troubleshooting](troubleshooting.md).

## 5. Sau buổi demo

```bash
make stg-quick-off       # đóng link công khai ngay khi demo xong (tunnel có Access: make stg-tunnel-off)
make stg-down            # dừng, giữ volume (lần sau không cần stg-init)
make stg-reset           # (tuỳ chọn) xoá volume staging: Mongo/HDFS/MLflow — ⚠ mất luôn run MLflow cũ, staging chưa tạo lại được
```

Kiểm tra link cũ đã chết: mở lại link Streamlit/MLflow, Cloudflare phải trả **530** (không còn tunnel). Bật lại
`make stg-quick` sẽ ra link **mới**; link cũ không sống lại.

`stg-quick-off` chỉ đóng đường vào từ ngoài, staging vẫn chạy trên máy (`localhost:8501`, `localhost:5000`). `stg-down`
dừng hẳn và cũng dừng mọi tunnel.

Sau đó thu hồi quyền theo [runbook truy cập](staging-access.md#3-thu-hồi-sau-buổi-demo).
