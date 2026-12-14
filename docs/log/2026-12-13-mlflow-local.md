# 2026-12-13 — MLflow local + quy ước tag (task T006)

**Loại:** Quan sát · **Máy:** laptop DS (Windows 11), MLflow 3.18.0 chạy từ `.venv`, backend SQLite
(`mlruns/mlflow.db`), Docker Desktop tắt · **Code:** `pipelines/ml/src/vnstock_ml/tracking/`, commit nền `8107aa3`

## Làm gì

1. Viết `vnstock_ml.tracking.conventions`: tên experiment/model đọc từ `configs/env/base.yaml`, tên run, 4 tag bắt buộc
   (`data_version`, `feature_set_version`, `git_commit`, `fold`) và hàm `validate_tags()` kiểm định dạng.
2. Test `pipelines/ml/tests/test_tracking_conventions.py`: **20 passed** (9,1 s). Có một test ghi walk-forward giả
   (1 run cha + 2 fold) vào tracking store SQLite tạm, rồi tìm lại theo tag và kiểm từng run.
3. Chạy server local, ghi một run thử giống cấu trúc walk-forward thật: run cha `smoke-v1` (fold = `all`) + 6 run con
   `smoke-v1-fold0…5` (6 = `ml.training.folds`). Không có metric, chỉ để kiểm tag.

## Kết quả

| Mục | Giá trị |
|---|---|
| Experiment | `vnstock-volatility` (id 1) |
| Run cha | `00662c92c33b46c881c951776a4cd2d2`, 6 run con |
| `data_version` | `sha256:f1b50df1…87250066` = SHA-256 của `data/interim/dnse_bars_1d_stock.parquet` (file dùng cho EDA) |
| `feature_set_version` | `v1` |
| `git_commit` | `8107aa3af5142fd86d9046551b377b8e7965c9a9` |
| Tìm theo tag `run_kind = 'smoke'` | 7 run, cả 7 qua `validate_tags()` |

![Run thử trên MLflow UI](2026-12-13-mlflow-local/mlflow-run-thu.jpg)

## Ghi chú

- Log server có lỗi 500 ở `/ajax-api/3.0/mlflow/assistant/config` (circular import trong `mlflow.server.auth` khi không
  bật đăng nhập). Đó là tính năng Assistant (GenAI) của UI MLflow 3, khối ML không dùng; tracking và registry không
  bị ảnh hưởng.
- Ảnh UI là bằng chứng DoD của T006 ("một run thử có đủ tag"). Run thử nằm trong `mlruns/` trên máy, không lên Git.
- Việc tiếp theo dùng quy ước này: T033 (`data_version` từ snapshot), T040 (`feature_set_version`), T054 (ghi run
  walk-forward thật).
