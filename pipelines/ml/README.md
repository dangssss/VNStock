# vnstock-ml

Khối ML đang được dựng lại từ đầu (nhánh `feat/ml-rebuild`). Code cũ (features/train/predict) đã bỏ; xem lịch sử Git
ở commit `719f2f1` nếu cần tra lại.

**Owner:** `data-science` · **Package:** `vnstock_ml`

Giữ nguyên `pyproject.toml` và `src/vnstock_ml/__init__.py` để uv workspace vẫn resolve được trong lúc dựng lại.

## Contract của khối ML (#57, ADR-0013 mục 3, 7–10)

Đã khai trong `contracts/`, code sẽ đọc/ghi theo đúng các file này (xem [data catalog](../../docs/02-data-layer/data-catalog.md)):

| Contract | Phiên bản | Vai trò | Task ghi |
|---|---|---|---|
| `gold.ml_features` | 1.0.0 | Feature store offline, một dòng/(mã, phiên, `feature_set_version`); train và predict cùng đọc | T080 (`vnstock_ml.features`) |
| `gold.price_predictions` | 1.1.0 | Bản `champion`/`fallback` + chấm bóng `challenger`; `score` = %/năm, thêm `sigma_1d`, `baseline_score`, lineage | T081 (`vnstock_ml.predict`) |
| `gold.ml_monitoring` | 1.0.0 | Monitoring 5 lớp, dạng dài (một chỉ số/dòng), đẩy lên Kibana | T082 (`vnstock_ml.monitor`) |
| Luật `ml_band_breach` | alerts 1.2.0 | Cảnh báo giá vượt `2 · sigma_1d`; đang `enabled: false` | T085 (alert engine) |
| `/api/v1/predictions` | OpenAPI 1.2.0 | Tham số `model_alias`; mặc định trả bản phát hành của ngày mới nhất | DE |

Quality rule: `contracts/rules/quality/gold_ml_features.yaml`, `gold_price_predictions.yaml`.

## Quy ước MLflow (task T006, ADR-0013 mục 4, 6, 8)

Code: [`vnstock_ml.tracking`](src/vnstock_ml/tracking/conventions.py). Test: `uv run pytest pipelines/ml/tests`.

| Thứ | Giá trị | Lấy từ |
|---|---|---|
| Experiment | `vnstock-volatility` | `ml.experiment` trong `configs/env/base.yaml` |
| Model trong Registry | `vnstock-volatility` | `ml.registry.volatility_model` |
| Alias | `@challenger` → `@champion` → `@previous` | ADR-0013 mục 6 |
| Tên run cha / con | `<model>-<feature_set_version>` / `…-fold<k>`, vd `lgbm-v1`, `lgbm-v1-fold3` | `run_name()` |

**4 tag bắt buộc trên mọi run** (cha và con). `validate_tags()` từ chối run thiếu tag hoặc sai định dạng ngay lúc ghi,
không đợi tới validation gate:

| Tag | Định dạng | Ý nghĩa |
|---|---|---|
| `data_version` | `sha256:<64 hex>` (file Parquet) hoặc `delta:<schema>.<bảng>@v<n>` (bảng Delta) | dữ liệu train/chấm (T033) |
| `feature_set_version` | `v1`, `v2`… tuỳ chọn `-<8 hex>` | bộ feature (T040) |
| `git_commit` | SHA 40 ký tự, thêm `-dirty` nếu có thay đổi chưa commit | code; trong container lấy biến `GIT_COMMIT` |
| `fold` | `all` (run cha) hoặc `0`…`folds−1` (run con, `ml.training.folds` = 6) | cửa sổ walk-forward |

Vì sao bắt buộc: mỗi dự báo phải lần ngược được model version → run → dữ liệu + bộ feature + code. Đây là yêu cầu
lineage của notebook MLOps tham chiếu (§20 tracking/registry, §32 prediction log) và là điều kiện của validation gate
trong ADR-0013. Truy vấn luôn theo tag (`tags.feature_set_version = 'v1'`), không theo tên run.

### Chạy MLflow trên máy DS

Cách chuẩn là `make up-ds` (profile `ml`, container MLflow 3.18, backend SQLite, xem `infra/compose/ml.yml`). Khi không
bật Docker, chạy thẳng từ venv với cùng backend SQLite; thư mục `mlruns/` đã nằm trong `.gitignore`:

```powershell
.venv\Scripts\mlflow.exe server --backend-store-uri sqlite:///mlruns/mlflow.db --artifacts-destination mlruns/artifacts --serve-artifacts --host 127.0.0.1 --port 5000 --workers 1
```

UI ở http://127.0.0.1:5000. Kết quả chạy thử ghi ở [log 13/12/2026](../../docs/log/2026-12-13-mlflow-local.md).
