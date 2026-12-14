# Runbook: cho 3 người vào máy demo

Mọi cổng Docker chỉ bind `127.0.0.1`. Đường vào từ thiết bị khác đi qua **Cloudflare tunnel `vnstock`**:

- Container `tunnel-named` (cloudflared) chỉ kết nối **ra** Cloudflare qua cổng 443. Máy chủ không mở cổng nào, và cũng không
  cần IP tĩnh hay cấu hình router.
- Mỗi hostname được bảo vệ bằng **Cloudflare Access**: chỉ email có trong danh sách mới qua được, đăng nhập bằng mã OTP
  gửi về email.
- Người xem chỉ cần trình duyệt. Riêng DE cần thêm `cloudflared` nếu SSH bằng terminal.

| Người | Vào bằng | Đăng nhập | Xem gì |
|---|---|---|---|
| Client | `https://app.<domain>` | Access (OTP email) + `APP_PASSWORD` của `.env.staging` | Thị trường, mã, watchlist, cảnh báo |
| DS | `https://mlflow.<domain>` | Access (OTP email) + `MLFLOW_ADMIN_USER`/`PASSWORD` của `.env.staging` | Run baseline cũ, registry `@champion`; quy ước run mới (ADR-0013) |
| DE | `ssh mac-demo` (qua `ssh.<domain>`) | Access (OTP email) + SSH key | `make stg-ps`, `stg-mem`, `stg-logs S=…` |

```
 Client ─┐  DS ─┐  DE ─┐        Internet (HTTPS)
         ▼      ▼      ▼
  app.<domain>  mlflow.<domain>  ssh.<domain>   ── Cloudflare Access: chỉ email được mời (OTP)
         └──────────┬───────────────┘
            Cloudflare tunnel `vnstock`  (connector chỉ kết nối ra, không mở cổng)
                    ▼
  Máy chủ: tunnel-named ──► app:8501 · mlflow:5000 · host.docker.internal:22 (Remote Login)
```

## 1. Cấu hình một lần trên dashboard Zero Trust

Tunnel `vnstock` (ID `0b6ad807-80ce-41a1-b319-e335a9cc5949`) đã được tạo. Tunnel chạy bằng token, nên các route và
policy nằm trên dashboard, không nằm trong repo. Cần một tên miền đã thêm vào Cloudflare (ghi là `<domain>`).

1. **Token:** vào Networks → Tunnels → `vnstock`, chép chuỗi sau `--token` vào `CLOUDFLARE_TUNNEL_TOKEN` trong `.env.staging`.
   Token là bí mật: ai có token đều chạy được connector của tunnel. Không commit, không gửi qua chat.
2. **Route hostname:** trong tunnel `vnstock`, mục *Public hostname* (dashboard mới gọi là *Published application routes*),
   thêm ba route. Service là tên container trong network của project staging, không phải `localhost`:

   | Hostname | Service |
   |---|---|
   | `app.<domain>` | `http://app:8501` |
   | `mlflow.<domain>` | `http://mlflow:5000` |
   | `ssh.<domain>` | `ssh://host.docker.internal:22` |

3. **Access:** vào Access → Applications → *Add an application* → *Self-hosted*. Tạo một application cho mỗi hostname ở
   bước 2 (hoặc một application gồm cả ba). Policy là *Allow* với *Emails* = đúng email của 3 người, cách đăng nhập
   *One-time PIN*. Thiếu bước này thì hostname mở công khai cho bất kỳ ai.
4. **MLflow nhận hostname:** trong `.env.staging` đặt `MLFLOW_ALLOWED_HOSTS=mlflow.<domain>`. Không đặt thì MLflow trả 403.
5. **SSH cho DE:**
   - Trên máy chủ bật macOS *System Settings → General → Sharing → Remote Login*, chỉ cho phép một user demo.
   - Thêm public key của DE vào `~/.ssh/authorized_keys` của user đó.
   - Trên máy DE, cài [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
     rồi thêm vào `~/.ssh/config`:

     ```
     Host mac-demo
       HostName ssh.<domain>
       User <user-demo>
       ProxyCommand cloudflared access ssh --hostname %h
     ```

## 2. Mở và đóng đường vào (trong worktree staging)

```bash
make stg-up        # bật staging trước, vì tunnel trỏ tới app và mlflow
make stg-tunnel    # bật connector; in trạng thái kết nối và các hostname đang mở
make stg-tunnel-off   # sau buổi demo: dừng connector, các hostname báo lỗi cho tới lần stg-tunnel sau
```

`make stg-tunnel` đọc cấu hình mà Cloudflare gửi về connector. Lệnh in từng hostname kèm service, và nhắc đặt
`MLFLOW_ALLOWED_HOSTS` nếu thiếu. Nếu báo "chưa có hostname nào" thì làm lại bước 1.2.

Kiểm tra từ một máy ngoài mạng (ví dụ điện thoại dùng 4G):
- Mở `https://app.<domain>`: phải hiện trang đăng nhập Cloudflare Access trước, rồi tới trang đăng nhập Streamlit.
- Mở `https://mlflow.<domain>`: sau bước Access, MLflow hỏi user và mật khẩu.

## 2b. Chưa có tên miền: quick tunnel

Khi chưa có tên miền trên Cloudflare, dùng **quick tunnel** thay cho bước 1–2. Không cần tài khoản hay token: mỗi service
có một link ngẫu nhiên `https://<…>.trycloudflare.com`.

```bash
make stg-up        # staging chạy trước
make stg-quick     # in link cho Streamlit và MLflow
make stg-quick-off # sau buổi demo
```

Lần đầu, đặt `MLFLOW_ALLOWED_HOSTS=*.trycloudflare.com` trong `.env.staging` rồi `make stg-up`, không thì MLflow trả 403.

So với tunnel có tên miền:

| | Tunnel `vnstock` (bước 1–2) | Quick tunnel |
|---|---|---|
| Ai vào được | Chỉ 3 email trong Access (OTP) | **Bất kỳ ai có link** |
| Lớp bảo vệ còn lại | Access + mật khẩu app/MLflow | Chỉ `APP_PASSWORD` và đăng nhập MLflow — mật khẩu phải mạnh, không dùng lại |
| Link | Cố định | Đổi mỗi lần container khởi động lại (kể cả khi máy khởi động lại) |
| SSH cho DE | `ssh.<domain>` | Không có: DE demo tại máy chủ hoặc chia sẻ màn hình |
| Giới hạn | Theo gói Cloudflare | Không có SLA, giới hạn số request đồng thời — đủ cho 3 người |

Gửi link riêng cho từng người trong buổi demo, không đăng nơi công khai, và tắt ngay sau khi xong.

## 3. Thu hồi sau buổi demo

**Quick tunnel (đường vào hiện tại):**

1. `make stg-quick-off`, rồi mở lại 2 link cũ: phải trả 530. Link không bật lại được, nên ai giữ link cũng không vào được nữa.
2. Nếu link đã lọt ra ngoài nhóm (chat công khai, ảnh chụp màn hình), đổi `APP_PASSWORD` trong `.env.staging` rồi
   `make stg-up` (tạo lại container `app`). Mật khẩu MLflow: đổi trong MLflow (admin, API `users/update-password`) thay
   vì `make stg-reset`, vì reset xoá luôn run MLflow cũ dùng cho phần DS.

**Tunnel `vnstock` có Access (khi có tên miền):**

1. Chạy `make stg-tunnel-off`. `make stg-down` cũng dừng mọi tunnel.
2. Gỡ email người ngoài team khỏi policy Access.
3. Tắt *Remote Login* trên máy chủ.
4. Đổi mật khẩu trong `.env.staging` nếu đã chia sẻ chúng. Riêng `MLFLOW_ADMIN_PASSWORD` chỉ có hiệu lực sau `make stg-reset`.
5. Nếu token tunnel bị lộ, đổi token của tunnel `vnstock` trên dashboard (hoặc xoá tunnel và tạo lại với cùng các route),
   rồi cập nhật `.env.staging`.
