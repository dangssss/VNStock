# vnstock-speed

Speed layer — Spark Structured Streaming: tick → silver.tick + realtime view + alerts.

**Owner:** `data-engineering` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_speed`

## Module

| Module | Làm gì | Output (contract) | Port từ `archive/v1-poc` |
|---|---|---|---|
| `streaming` | Spark Structured Streaming: dnse.tick.v1 → silver.tick (Delta) + Mongo serving_rt.* | silver.tick | `pipeline/speed_layer.py, consumer_mongo.py` |
| `alerts` | Đánh giá AlertRuleSet trên luồng tick/news/prediction → alerts.fired.v1 | alerts.fired.v1 (topic) | `pipeline/alert_engine.py, alerts.py` |

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_speed.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-speed pytest pipelines/speed
```
