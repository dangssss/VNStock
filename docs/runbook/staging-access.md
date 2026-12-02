# Runbook: cho 3 người vào máy demo

Mọi cổng Docker chỉ bind `127.0.0.1`. Đường vào từ thiết bị khác đi qua **Tailscale** (mặc định, không cần tên miền).
Nếu sau này có tên miền trên Cloudflare, dùng phương án B.

| Người | Vào bằng (Tailscale) | Đăng nhập | Xem gì |
|---|---|---|---|
| Client | `https://<máy-chủ>.<tailnet>.ts.net` | tài khoản Tailscale + `APP_PASSWORD` | Thị trường, mã, watchlist, cảnh báo |
| DS | `https://<máy-chủ>.<tailnet>.ts.net:5000` | tài khoản Tailscale + `MLFLOW_ADMIN_USER`/`PASSWORD` | Run, MAE từng fold, registry `@champion` |
| DE | `ssh <user-demo>@<máy-chủ>` | tài khoản Tailscale + SSH key | `make stg-ps`, `stg-mem`, `stg-logs S=…` |

```
 Client ─┐  DS ─┐  DE ─┐     tailnet (WireGuard, mã hoá đầu-cuối; máy chủ được *share* cho từng người)
         ▼      ▼      ▼
       :443   :5000   :22  ──► tailscale serve (proxy → 127.0.0.1) ──► app:8501 · mlflow:5000 · Remote Login
```

## A. Tailscale (mặc định)

Cài đặt và đăng nhập là việc của chủ máy và từng người tham gia, vì cần tài khoản riêng và quyền admin.

1. **Máy chủ:**
   - Cài [Tailscale](https://tailscale.com/download) rồi đăng nhập.
   - Trong admin console, mục DNS, bật *MagicDNS* và *HTTPS Certificates*. Có hai mục này thì mới có địa chỉ `https://<máy-chủ>.<tailnet>.ts.net`.
2. **Ba người tham gia:**
   - Mỗi người cài Tailscale và đăng nhập bằng tài khoản của mình.
   - Chủ máy vào admin console → Machines → máy chủ → *Share…* rồi mời từng email.
   - Người được mời chỉ thấy đúng máy chủ, không thấy các máy khác trong tailnet.
3. **MLflow nhận hostname tailnet:** trong `.env.staging` đặt `MLFLOW_ALLOWED_HOSTS=<máy-chủ>.<tailnet>.ts.net:*`.
   `make stg-tailscale` in ra đúng giá trị này. Nếu không đặt, MLflow trả 403.
4. **SSH cho DE:**
   - Trên máy chủ bật macOS *System Settings → General → Sharing → Remote Login*, chỉ cho phép một user demo.
   - Thêm public key của DE vào `~/.ssh/authorized_keys` của user đó.
5. Sau `make stg-up`, chạy `make stg-tailscale`. Lệnh này proxy Streamlit (:443) và MLflow (:5000) vào tailnet.

**Client không cài được Tailscale** (ví dụ dùng máy công ty): chạy `make stg-share` để lấy link `*.trycloudflare.com`.
Link này công khai, chỉ có `APP_PASSWORD` bảo vệ và chỉ trỏ tới Streamlit. Không mở MLflow bằng quick tunnel.

## B. Cloudflare named tunnel + Access (khi có tên miền)

1. Vào Zero Trust → Networks → Tunnels → *Create a tunnel* (cloudflared), rồi chép token vào `CLOUDFLARE_TUNNEL_TOKEN`.
2. Thêm các **Public hostname** vào tunnel:

   | Hostname | Service |
   |---|---|
   | `app.<domain>` | `http://app:8501` |
   | `mlflow.<domain>` | `http://mlflow:5000` (đặt `MLFLOW_ALLOWED_HOSTS=mlflow.<domain>`) |
   | `ssh.<domain>` | `ssh://host.docker.internal:22` |

3. Vào Zero Trust → Access → Applications. Mỗi hostname có một policy *Allow* đúng email người dùng, đăng nhập bằng One-time PIN.
4. SSH cho DE:
   - Bật Remote Login như ở mục A.
   - Trên máy DE, thêm vào `~/.ssh/config`: `Host mac-demo` / `HostName ssh.<domain>` / `ProxyCommand cloudflared access ssh --hostname %h`.
5. Sau `make stg-up`, chạy `make stg-tunnel`.

## Thu hồi sau buổi demo

1. Chạy `make stg-tailscale-off`. Nếu dùng phương án B: xoá Access policy hoặc tắt tunnel.
2. Gỡ *Share* máy chủ cho người ngoài team.
3. Tắt *Remote Login*.
4. Đổi mật khẩu trong `.env.staging` nếu đã chia sẻ chúng. Riêng `MLFLOW_ADMIN_PASSWORD` chỉ có hiệu lực sau `make stg-reset`.
