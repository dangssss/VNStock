# vnstock-ml

ML — feature, train (MLflow tracking + registry), batch prediction → ml.predictions.v1.

**Owner:** `data-science` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_ml`

## Module

| Module | Làm gì | Output (contract) | Port từ `archive/v1-poc` |
|---|---|---|---|
| `features` | Feature từ gold.bars_1d, gold.sector_volatility (đọc Parquet export) | feature tables (DVC) | `(mới)` |
| `train` | ml-trainer: train + log MLflow, đăng ký model, gán alias @champion khi đạt tiêu chí | MLflow model vnstock-volatility | `(mới)` |
| `predict` | ml-prediction: nạp models:/vnstock-volatility@champion → score → ml.predictions.v1 | gold.price_predictions | `(mới)` |

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_ml.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-ml pytest pipelines/ml
```
