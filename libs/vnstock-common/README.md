# vnstock-common

Thư viện dùng chung cho mọi package trong `pipelines/` và `services/`. **Owner:** data-engineering.

| Module | Dùng để |
|---|---|
| `vnstock_common.contracts` | Nạp + kiểm toàn bộ `contracts/`, sinh JSON Schema cho 1 dataset, kiểm 1 bản ghi (`record_errors`) |
| `vnstock_common.settings` | Nạp `configs/env/base.yaml` ← `configs/env/$VNSTOCK_ENV.yaml` ← biến `VNSTOCK__A__B=...` |
| `vnstock_common.kafka_io` | `ContractRouter`: validate bản ghi theo dataset contract rồi gửi đúng topic, lỗi → `ops.deadletter.v1` |
| `vnstock_common.market_calendar` | Ngày/giờ giao dịch VN (`is_trading_time`, `trade_date`), fetcher ngày làm việc gắn từ ngoài |
| `vnstock_common.retry` | `until_ok`: thử lại khi kho dữ liệu tạm mất kết nối |
| `vnstock_common.slack` | Gửi Slack webhook (`send`, `ops_alert` không bao giờ raise) |
| `vnstock_common.logs` | `setup_logging(settings)`: log JSON 1 dòng hoặc console |

Thêm vào đây khi ≥ 2 package cần cùng một đoạn code (Kafka producer/consumer chuẩn, logger JSON,
Spark session có Delta, lịch phiên giao dịch…). Không đặt logic nghiệp vụ của riêng 1 layer ở đây.

```bash
uv run --package vnstock-common pytest libs/vnstock-common
```
