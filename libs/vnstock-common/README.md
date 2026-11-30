# vnstock-common

Thư viện dùng chung cho mọi package trong `pipelines/` và `services/`. **Owner:** data-engineering.

| Module | Dùng để |
|---|---|
| `vnstock_common.contracts` | Nạp + kiểm toàn bộ `contracts/`, sinh JSON Schema cho 1 dataset, kiểm 1 bản ghi (`record_errors`) |
| `vnstock_common.settings` | Nạp `configs/env/base.yaml` ← `configs/env/$VNSTOCK_ENV.yaml` ← biến `VNSTOCK__A__B=...` |

Thêm vào đây khi ≥ 2 package cần cùng một đoạn code (Kafka producer/consumer chuẩn, logger JSON,
Spark session có Delta, lịch phiên giao dịch…). Không đặt logic nghiệp vụ của riêng 1 layer ở đây.

```bash
uv run --package vnstock-common pytest libs/vnstock-common
```
