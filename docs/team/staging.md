# Staging: demo đồ án — 1 server, 3 người, 3 thiết bị

Môi trường **staging** chạy code của nhánh `staging` (worktree riêng `../<repo>-staging`) trên **một máy chủ**
(laptop có Docker), dưới dạng Compose project `vnstock-staging`: volume riêng, secret riêng (`.env.staging`,
`VNSTOCK_ENV=staging`), image riêng (`vnstock/*:staging`), nạp sẵn snapshot dữ liệu thật. Tick của một phiên đã
chụp được phát lại như đang diễn ra, nên demo được cả ngoài giờ giao dịch. Dữ liệu của project `vnstock` (lake,
Mongo, MLflow dev) không bị đụng tới.

Đường vào mặc định là **Tailscale**: không cần tên miền, chỉ máy trong tailnet nhìn thấy máy chủ. Nếu sau này có
tên miền trên Cloudflare thì dùng phương án B (mục 2B).

| Người | Thiết bị | Vào bằng (Tailscale) | Đăng nhập | Xem gì |
|---|---|---|---|---|
| Client | điện thoại / laptop | `https://<máy-chủ>.<tailnet>.ts.net` | tài khoản Tailscale + `APP_PASSWORD` | Thị trường, mã, watchlist, cảnh báo |
| DS | laptop 2 | `https://<máy-chủ>.<tailnet>.ts.net:5000` | tài khoản Tailscale + MLflow (`MLFLOW_ADMIN_USER`/`PASSWORD`) | Run `naive-vol20` và `hgb`, MAE từng fold, registry `@champion` |
| DE | laptop 3 | `ssh <user-demo>@<máy-chủ>` | tài khoản Tailscale + SSH key | `make stg-ps`, `make stg-mem`, `make stg-logs S=…` |

```
 Client ─┐  DS ─┐  DE ─┐     tailnet (WireGuard, mã hoá đầu-cuối; máy chủ được *share* cho từng người)
         ▼      ▼      ▼
       :443   :5000   :22  ──► tailscale serve (proxy → 127.0.0.1) ──► app:8501 · mlflow:5000 · Remote Login
   Máy chủ: kafka · mongo · hdfs · spark-streaming (local) · alert-engine · notifier · api · app · mlflow · tick-replay
```

RAM đo trên VM Docker 8 GB: xem mục 5. Khi demo, chỉ chạy project `vnstock-staging`. `make stg-*` tự dừng project
`vnstock` (dev), và `make up-<role>` tự dừng staging.

## 0. Nhánh và worktree

```bash
make stg-release [TAG=demo-YYYYMMDD]   # (máy dev) đưa nhánh staging lên đúng origin/main — fast-forward, có thể gắn tag
make stg-worktree                       # (máy dev, 1 lần) ../<repo>-staging = worktree nhánh staging
```

Worktree dùng chung `.env`, `.env.staging`, `data/staging`, `data/seed` với thư mục dev (symlink), nên chỉ có một
bản secret và một bản snapshot. Không commit trong worktree staging: mọi thay đổi đi qua PR vào `main` rồi
`make stg-release`.

## 1. Chuẩn bị dữ liệu (một lần, ở thư mục dev — nơi project `vnstock` có lake)

```bash
make up-de-lake          # hoặc bất kỳ preset nào có lake + store
make stg-snapshot        # gold.bars_1d 4 năm + silver.sector_map + 1 phiên tick/index → data/staging (~32 MB)
make mongo-dump          # serving_batch + app → data/seed (bản phục vụ cho API/Streamlit)
```

`stg-snapshot` tự chọn phiên có nhiều tick nhất. Muốn chọn phiên khác:
`make stg-snapshot ARGS="--tick-date 2026-11-26"`. Muốn chia sẻ bản chụp: `dvc add data/staging data/seed` rồi
`make data-push`.

## 2. Secret và đường vào

```bash
cp .env.staging.example .env.staging   # đổi mọi change-me — KHÔNG dùng lại mật khẩu dev
```

### 2A. Tailscale (mặc định — chưa có tên miền)

Phần cài đặt và đăng nhập là việc của chủ máy và từng người tham gia (cần tài khoản riêng và quyền admin).

1. **Máy chủ:** cài [Tailscale](https://tailscale.com/download), đăng nhập. Trong admin console → DNS: bật
   *MagicDNS* và *HTTPS Certificates* (để có `https://<máy-chủ>.<tailnet>.ts.net`).
2. **Ba người tham gia:** mỗi người cài Tailscale và đăng nhập bằng tài khoản của mình. Chủ máy vào admin console
   → Machines → máy chủ → *Share…* rồi gửi lời mời cho từng email. Người nhận chỉ thấy đúng máy chủ, không thấy
   các máy khác trong tailnet.
3. **Cho MLflow nhận hostname tailnet:** trong `.env.staging` đặt `MLFLOW_ALLOWED_HOSTS=<máy-chủ>.<tailnet>.ts.net:*`
   (`make stg-tailscale` in ra đúng giá trị). Không đặt thì MLflow trả 403 với Host lạ.
4. **SSH cho DE:** bật macOS *System Settings → General → Sharing → Remote Login*, chỉ cho một user demo, và thêm
   public key của DE vào `~/.ssh/authorized_keys` của user đó. DE vào bằng `ssh <user-demo>@<máy-chủ>`.
5. Sau `make stg-up`, chạy `make stg-tailscale`. Lệnh này proxy Streamlit (:443) và MLflow (:5000) từ
   `127.0.0.1` vào tailnet; cổng Docker vẫn chỉ bind localhost. Sau buổi demo chạy `make stg-tailscale-off`.

Client không cài được Tailscale (ví dụ máy công ty): dùng `make stg-share` để có link `*.trycloudflare.com`.
Link này công khai và chỉ có `APP_PASSWORD` bảo vệ, chỉ trỏ tới Streamlit. Không mở MLflow bằng quick tunnel.

### 2B. Cloudflare named tunnel + Access (khi có tên miền)

1. Zero Trust → Networks → Tunnels → *Create a tunnel* (cloudflared), rồi chép token vào `CLOUDFLARE_TUNNEL_TOKEN`.
2. Trong tunnel đó, thêm các **Public hostname**:

   | Hostname | Service |
   |---|---|
   | `app.<domain>` | `http://app:8501` |
   | `mlflow.<domain>` | `http://mlflow:5000` (đặt `MLFLOW_ALLOWED_HOSTS=mlflow.<domain>`) |
   | `ssh.<domain>` | `ssh://host.docker.internal:22` |

3. Vào Zero Trust → Access → Applications, tạo cho mỗi hostname một policy *Allow* đúng email người dùng,
   đăng nhập bằng One-time PIN.
4. SSH cho DE: Remote Login như ở 2A. Trên máy DE thêm vào `~/.ssh/config`:
   `Host mac-demo` / `HostName ssh.<domain>` / `ProxyCommand cloudflared access ssh --hostname %h`.
5. Sau `make stg-up`, chạy `make stg-tunnel`.

## 3. Bật staging (trong worktree `../<repo>-staging`)

```bash
make stg-init       # lần đầu (~2 phút): nạp Mongo + lake staging, train + predict → MLflow staging có run và @champion
make stg-up         # Kafka + topic, streaming, cảnh báo, API, Streamlit, MLflow, tick-replay (~3 phút)
make stg-tailscale  # 2A (hoặc make stg-tunnel nếu dùng 2B)
make stg-ps && make stg-mem
```

`tick-replay` phát lại phiên đã chụp từ `REPLAY_FROM` (mặc định 09:15) với tốc độ `REPLAY_SPEED`
(mặc định ×5, nghĩa là cả phiên mất khoảng 1 giờ), rồi lặp lại. `time` và `trade_date` được dời về *bây giờ*,
`event_id` thêm hậu tố `~replay<lượt>`. Replay chỉ chạy khi `VNSTOCK_ENV=staging`, nên tick giả không vào lake
dev/prod.

## 4. Kịch bản 15 phút

| Phút | Ai | Làm gì | Điểm nhấn |
|---|---|---|---|
| 0–2 | Người dẫn | Sơ đồ trên: 1 server, 3 role, mỗi role một đường vào | Lambda: speed + batch + serving |
| 2–6 | DE | `ssh <user-demo>@<máy-chủ>` → `make stg-ps`, `make stg-mem`, `make stg-logs S=tick-replay`, `make stg-logs S=spark-streaming` | Tick → Kafka → streaming từng micro-batch; mọi container có giới hạn RAM |
| 6–10 | Client | Đăng nhập, xem Thị trường, mã FPT, thêm watchlist, tạo cảnh báo giá sát giá hiện tại | Số liệu cập nhật vài giây một lần; cảnh báo bật trong app |
| 10–13 | DS | MLflow: experiment `vnstock-volatility` → so sánh `naive-vol20` và `hgb` (`mae`, `fold_mae` theo fold) → Models → `@champion` | Walk-forward, baseline, model có version, tag `data_version` |
| 13–15 | DE (tuỳ chọn) | `docker kill vnstock-staging-alert-engine-1` → `make stg-ps` | Tự khởi động lại (`restart: unless-stopped`) |

**Nếu có sự cố:** chuẩn bị sẵn ảnh chụp màn hình của từng bước. Nếu tunnel lỗi, demo tại chỗ bằng
`localhost:8501` và `localhost:5000` trên máy chủ.

## 5. RAM (VM Docker 8 GB, đo 1/12/2026)

`make stg-mem`. Khi đang phát lại ×5, tổng **~2,9 GB**. Phần lớn là spark-streaming (1,17 GB), Kafka (490 MB) và
MLflow có đăng nhập (400 MB); tick-replay 170 MB, các service còn lại dưới 170 MB mỗi cái. Chạy song song với
một stack khác ~3,4 GB, VM vẫn còn trống ~1,9 GB.

| Bước | Thời gian | Ghi chú |
|---|---|---|
| `stg-snapshot` | ~25 s | 930k nến, 256k tick (đã khử trùng), 16k index, ~32 MB |
| `stg-init` | ~2 phút | train 4 năm ~20 s, predict 279 mã |
| `stg-up` | ~3 phút | streaming cần ~1 phút để JVM khởi động trước batch đầu |

Không chạy job Spark trong lúc demo, vì job cần thêm khoảng 2 GB.

## 6. Dọn dẹp

```bash
make stg-down       # dừng, giữ volume (stg-up lần sau không cần init)
make stg-reset      # xoá volume project staging (Mongo/HDFS/MLflow staging)
```

Sau buổi demo: `make stg-tailscale-off`, gỡ *Share* máy chủ cho người ngoài team, tắt *Remote Login* (phương án B:
xoá Access policy hoặc tắt tunnel). Đổi các mật khẩu trong `.env.staging` nếu đã chia sẻ chúng.
