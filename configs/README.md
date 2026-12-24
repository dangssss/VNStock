# configs/ — cấu hình runtime (CHẠY thế nào)

Khác với `contracts/` (dữ liệu **là gì**, ai sở hữu, ai dùng), `configs/` chứa tham số **vận hành**:
địa chỉ dịch vụ, lịch chạy, cấu hình Spark, logging. Không chứa secret.

```
configs/
├── env/
│   ├── base.yaml     # mặc định cho mọi môi trường
│   ├── dev.yaml      # laptop thành viên (make up-<role>, .env)
│   ├── staging.yaml  # bản demo (nhánh staging, make stg-*, .env.staging)
│   └── prod.yaml     # máy chủ chung của team (make up-all)
├── ml/ml_exchange_history_approx.csv   # sàn của từng mã theo ngày, cho cổng kiểm của khối ML
├── spark/spark-defaults.conf   # mount vào Spark master/worker/submit
└── logging.yaml
```

Thứ tự ưu tiên (sau ghi đè trước): `base.yaml` → `<VNSTOCK_ENV>.yaml` → biến `VNSTOCK__<A>__<B>`.

```python
from vnstock_common.settings import load_settings

cfg = load_settings()  # VNSTOCK_ENV mặc định = dev
cfg["kafka"]["bootstrap"], cfg["batch"]["schedules"]["bars_daily"]
```

| Loại giá trị | Đặt ở đâu |
|---|---|
| Mật khẩu, API key, webhook | `.env` (không commit) |
| Cổng host, image tag | `.env.example` → `.env` |
| Địa chỉ nội bộ, lịch, tham số job | `configs/env/*.yaml` |
| Schema, SLA, owner, metric, luật | `contracts/` |

Thêm môi trường mới = thêm `env/<tên>.yaml` (test `test_repo_settings_load_for_every_env` sẽ tự kiểm).
