# vnstock-notifier

Alert Notifier — alerts.fired.v1 / ops.deadletter.v1 → Slack (#stock-alerts, #stock-ops), digest 15:30.

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_notifier`

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_notifier.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-notifier pytest services/notifier
```

## Chạy

```bash
python -m vnstock_notifier            # compose: notifier — cần MONGO_URI; SLACK_WEBHOOK_ALERTS / _OPS (thiếu = chỉ dashboard)
python -m vnstock_notifier digest     # in bản tổng hợp hôm nay, không gửi
```

| Vào | Xử lý | Ra |
|---|---|---|
| `alerts.fired.v1` | kênh theo `channel` của luật (`slack_alerts`/`slack_ops`; chỉ `dashboard` → không gửi); AL-32 gửi ngay alert đầu của 1 luật+chiều, gom các mã sau trong `group_window_s`; AL-33 tin/sự kiện/KQKD trong giờ im lặng → 1 bản tóm tắt khi hết giờ; AL-36 ≤ `max_msgs_per_s` | Slack; `app.alerts.status` = sent (+`sent_at`, `latency_s`) / held / quiet / quiet_sent / failed / dashboard_only |
| `ops.deadletter.v1` | gom theo topic nguồn mỗi `deadletter_window_s` (số bản ghi + 3 lỗi đầu) | #stock-ops |
| lịch | 15:30 ngày GD: tổng hợp phiên (VNINDEX, top tăng/giảm, watchlist, alert hôm nay) | #stock-alerts |

`group_window_s`, `quiet_hours`, `max_msgs_per_s` lấy từ `defaults` của `contracts/rules/alerts/default.yaml`
(ghi đè được ở `configs/env/*.yaml → notifier`).
