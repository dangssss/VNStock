# Demo / staging: 1 server, 3 người, 3 thiết bị

Môi trường staging chạy trên **một máy chủ** (laptop có Docker), dưới dạng Compose project riêng `vnstock-demo`.
Project này có volume riêng và secret riêng (`.env.demo`), nạp sẵn snapshot dữ liệu thật. Tick của một phiên đã
chụp được phát lại như đang diễn ra, nên demo được cả ngoài giờ giao dịch. Dữ liệu của project `vnstock` (lake,
Mongo, MLflow dev) không bị đụng tới.

| Người | Thiết bị | Vào bằng | Đăng nhập | Xem gì |
|---|---|---|---|---|
| Client | điện thoại / laptop | `https://app.<domain>` | Cloudflare Access + `APP_PASSWORD` | Thị trường, mã, watchlist, cảnh báo, dự báo (API) |
| DS | laptop 2 | `https://mlflow.<domain>` | Cloudflare Access + MLflow (`MLFLOW_ADMIN_USER`/`PASSWORD`) | Run `naive-vol20` và `hgb`, MAE từng fold, registry `@champion` |
| DE | laptop 3 | `ssh mac-demo` (qua tunnel) | Cloudflare Access + SSH key | `make demo-ps`, `make demo-mem`, `make demo-logs S=…` |

```
 Client ─┐  DS ─┐  DE ─┐        Cloudflare (Access: OTP qua email, theo hostname)
         ▼      ▼      ▼
   app.<d>  mlflow.<d>  ssh.<d> ──► cloudflared (tunnel-named, chỉ kết nối ra) ──► app:8501 · mlflow:5000 · host:22
   Máy chủ: kafka · mongo · hdfs · spark-streaming (local) · alert-engine · notifier · api · app · mlflow · tick-replay
```

RAM đo trên VM Docker 8 GB: xem mục 5. Khi demo, chỉ chạy project `vnstock-demo`. `make demo-*` tự dừng stack
`vnstock`, và `make up-<role>` tự dừng project demo.

## 1. Chuẩn bị dữ liệu (một lần, trên máy có lake)

```bash
make up-de-lake          # hoặc bất kỳ preset nào có lake + store
make demo-snapshot       # gold.bars_1d 4 năm + silver.sector_map + 1 phiên tick/index → data/demo (~55 MB)
make mongo-dump          # serving_batch + app → data/seed (bản phục vụ cho API/Streamlit)
```

`demo-snapshot` tự chọn phiên có nhiều tick nhất. Muốn chọn phiên khác:
`make demo-snapshot ARGS="--tick-date 2026-11-26"`. Muốn chia sẻ bản chụp: `dvc add data/demo data/seed` rồi
`make data-push`.

## 2. Secret và tunnel

```bash
cp .env.demo.example .env.demo     # đổi mọi change-me — KHÔNG dùng lại mật khẩu dev
```

**Có tên miền trên Cloudflare (khuyến nghị):**

1. Zero Trust → Networks → Tunnels → *Create a tunnel* (cloudflared), rồi chép token vào `CLOUDFLARE_TUNNEL_TOKEN`.
2. Trong tunnel đó, thêm các **Public hostname**:

   | Hostname | Service |
   |---|---|
   | `app.<domain>` | `http://app:8501` |
   | `mlflow.<domain>` | `http://mlflow:5000` (đặt `MLFLOW_ALLOWED_HOSTS=mlflow.<domain>`) |
   | `ssh.<domain>` | `ssh://host.docker.internal:22` |

3. Vào Zero Trust → Access → Applications, tạo cho mỗi hostname một policy *Allow* đúng email người dùng
   (client / DS / DE), đăng nhập bằng One-time PIN.
4. **SSH cho DE:** bật macOS *System Settings → General → Sharing → Remote Login*, chỉ cho một user demo, và
   thêm public key của DE vào `~/.ssh/authorized_keys`. Trên máy DE:

   ```
   # ~/.ssh/config
   Host mac-demo
     HostName ssh.<domain>
     User <user-demo>
     ProxyCommand cloudflared access ssh --hostname %h
   ```

**Chưa có tên miền:** `make demo-share` tạo link `*.trycloudflare.com` cho riêng Streamlit (công khai, chỉ có
`APP_PASSWORD` bảo vệ). DS và DE vào qua mạng riêng Tailscale. Cổng vẫn bind `127.0.0.1`; dùng
`tailscale serve` để proxy từ localhost vào tailnet:

```bash
tailscale serve --bg --https=5000 http://127.0.0.1:5000   # DS: https://<máy-chủ>.<tailnet>.ts.net:5000
tailscale serve status                                    # sau demo: tailscale serve reset
```

DE dùng `ssh <user-demo>@<máy-chủ>` qua tailnet (Remote Login bật như bước 4). Không mở MLflow bằng quick tunnel.

## 3. Bật demo

```bash
make demo-init      # lần đầu (~2 phút): nạp Mongo + lake demo, train + predict → MLflow demo có run và @champion
make demo-up        # Kafka + topic, streaming, cảnh báo, API, Streamlit, MLflow, tick-replay (~3 phút)
make demo-tunnel    # hoặc make demo-share
make demo-ps && make demo-mem
```

`tick-replay` phát lại phiên đã chụp từ `DEMO_REPLAY_FROM` (mặc định 09:15) với tốc độ `DEMO_REPLAY_SPEED`
(mặc định ×5, nghĩa là cả phiên mất khoảng 1 giờ), rồi lặp lại. `time` và `trade_date` được dời về *bây giờ*,
`event_id` thêm hậu tố `~demo<lượt>`. Replay chỉ chạy khi `VNSTOCK_DEMO=1`, tức là chỉ trong project demo, nên
tick giả không vào lake thật.

## 4. Kịch bản 15 phút

| Phút | Ai | Làm gì | Điểm nhấn |
|---|---|---|---|
| 0–2 | Người dẫn | Sơ đồ trên: 1 server, 3 role, mỗi role một đường vào | Lambda: speed + batch + serving |
| 2–6 | DE | `ssh mac-demo` → `make demo-ps`, `make demo-mem`, `make demo-logs S=tick-replay`, `make demo-logs S=spark-streaming` | Tick → Kafka → streaming từng micro-batch; mọi container có giới hạn RAM |
| 6–10 | Client | Đăng nhập, xem Thị trường, mã FPT, thêm watchlist, tạo cảnh báo giá sát giá hiện tại | Số liệu cập nhật vài giây một lần; cảnh báo bật trong app |
| 10–13 | DS | MLflow: experiment `vnstock-volatility` → so sánh `naive-vol20` và `hgb` (`mae`, `fold_mae` theo fold) → Models → `@champion` | Walk-forward, baseline, model có version, tag `data_version` |
| 13–15 | DE (tuỳ chọn) | `docker kill vnstock-demo-alert-engine-1` → `make demo-ps` | Tự khởi động lại (`restart: unless-stopped`) |

**Nếu có sự cố:** chuẩn bị sẵn ảnh chụp màn hình của từng bước. Nếu tunnel lỗi, demo tại chỗ bằng
`localhost:8501` và `localhost:5000`.

## 5. RAM (VM Docker 8 GB, đo 1/12/2026)

`make demo-mem`. Khi đang phát lại ×5, tổng **~2,9 GB**. Phần lớn là spark-streaming (1,17 GB), Kafka (490 MB) và
MLflow có đăng nhập (400 MB); tick-replay 170 MB, các service còn lại dưới 170 MB mỗi cái. Chạy song song với
một stack khác ~3,4 GB, VM vẫn còn trống ~1,9 GB.

| Bước | Thời gian | Ghi chú |
|---|---|---|
| `demo-snapshot` | ~25 s | 930k nến, 256k tick (đã khử trùng), 16k index, ~32 MB |
| `demo-init` | ~2 phút | train 4 năm ~20 s, predict 279 mã |
| `demo-up` | ~3 phút | streaming cần ~1 phút để JVM khởi động trước batch đầu |

Không chạy job Spark trong lúc demo, vì job cần thêm khoảng 2 GB.

## 6. Dọn dẹp

```bash
make demo-down      # dừng, giữ volume (demo-up lần sau không cần init)
make demo-reset     # xoá volume project demo (Mongo/HDFS/MLflow demo)
```

Sau buổi demo: tắt *Remote Login*, xoá Access policy hoặc tắt tunnel trên dashboard, và đổi các mật khẩu trong
`.env.demo` nếu đã chia sẻ chúng.
