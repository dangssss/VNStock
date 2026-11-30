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
