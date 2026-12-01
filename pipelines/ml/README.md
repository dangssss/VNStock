# vnstock-ml

ML — feature, train (MLflow tracking + registry), batch prediction → ml.predictions.v1.

**Owner:** `data-science` (xem `.github/CODEOWNERS`) · **Package:** `vnstock_ml`

## Module

| Module | Làm gì | Output (contract) |
|---|---|---|
| `features` | Biến động 5/20/60 phiên, đà giá 5/20, biên độ, khối lượng tương đối, thanh khoản từ `gold.bars_1d` (Delta qua delta-rs, hoặc `--parquet`). Nhãn = biến động thực hiện `horizon_days` phiên tới. | Parquet (`--out`, rồi `dvc add`) |
| `train` | Walk-forward 6 × 21 phiên (khoảng trống = horizon), baseline naive `vol_20` so với `HistGradientBoostingRegressor`; log 2 run lên MLflow, đăng ký `vnstock-volatility` (tag `candidate` khi thắng naive và champion cũ); tự gán `@champion` chỉ khi chưa có, đổi champion qua PR rồi `--promote` | MLflow model `vnstock-volatility` |
| `predict` | Nạp `models:/vnstock-volatility@champion` → score ngày giao dịch cuối | `gold.price_predictions` (Delta) + `serving_batch.predictions` + `ml.predictions.v1` |

```bash
make job J=ml-train        # cần profile ml (MLflow) + lake (HDFS có gold.bars_1d)
docker compose --profile all --profile jobs run --rm ml-train python -m vnstock_ml.train --promote   # sau khi PR đổi champion được duyệt
make job J=ml-predict      # → GET /api/v1/predictions
uv run python -m vnstock_ml.train --parquet data/ml/bars_1d.parquet --no-register   # thử trên máy DS
```

Tham số: `configs/env/base.yaml → ml.training` (years, folds, fold_days, min_value_vnd).
Mỗi run gắn tag `data_version` (`delta:<uri>@v<N>` hoặc `parquet:<sha256>`) và `git_commit`.

## Quy ước

- Đọc/ghi dữ liệu **chỉ** theo dataset/topic đã khai báo trong `contracts/`. Cần thứ mới → PR contract trước.
- Cấu hình qua `vnstock_common.settings.load_settings()`, secret qua biến môi trường — không hard-code.
- Mỗi module có `__main__.py` để chạy `python -m vnstock_ml.<module>`; Docker service trỏ đúng lệnh này.
- Test đơn vị ở `tests/`, test cần Docker đánh dấu `@pytest.mark.integration`.

```bash
uv run --package vnstock-ml pytest pipelines/ml
```
