# vnstock-ml

Khối ML đang được dựng lại từ đầu (nhánh `feat/ml-rebuild`). Code cũ (features/train/predict) đã bỏ; xem lịch sử Git
ở commit `719f2f1` nếu cần tra lại.

**Owner:** `data-science` · **Package:** `vnstock_ml`

Giữ nguyên `pyproject.toml` và `src/vnstock_ml/__init__.py` để uv workspace vẫn resolve được trong lúc dựng lại.

## Dữ liệu và DQ gate (M1: T030–T034, ADR-0013 mục 2)

Train và predict lấy nến ngày qua đúng một hàm:

```python
from vnstock_ml.config import load_config
from vnstock_ml.data import load_checked_bars

cfg = load_config()  # mục ml: của configs/env (+ VNSTOCK__ML__...)
out = load_checked_bars(cfg, asof=run_date)  # asof=None: bỏ kiểm độ tươi (train trên bản kéo cũ)
out.bars, out.calendar, out.report, out.snapshot.data_version
```

| Module | Việc |
|---|---|
| `config.py` | đọc và kiểm mục `ml:`; seed tập trung (`rng(cfg, stream)`) |
| `data/sources.py` | `DeltaSource` (gold trên lake), `ParquetSource` (file export gold), `DnseCrawlSource` (bản kéo trên máy DS, nghìn đồng → đồng) |
| `data/quality.py` | luật làm sạch + 6 chiều DQ; lỗi mức `error` thì raise `DQGateError` |
| `data/calendar.py` | lịch phiên (DNSE working dates hoặc suy từ dữ liệu), `check_freshness` |
| `data/snapshot.py` | `data_version` (`sha256:…` hoặc `delta:gold.bars_1d@v<n>`), snapshot tốt gần nhất |

Môi trường `dev` (máy DS) mặc định đọc bản kéo (`ml.data.source: dnse_crawl` trong `configs/env/dev.yaml`). Lý do: lake
còn nối giá chưa điều chỉnh với giá đã điều chỉnh (ADR-0013 Bối cảnh). `staging`/`prod` giữ `delta` của `base.yaml`. Đổi
nguồn tạm thời bằng biến `VNSTOCK__ML__DATA__SOURCE`. Số đo khi chạy gate trên bản kéo 10/12/2026:
[log 15/12/2026](../../docs/log/2026-12-15-ml-dq-gate.md).

## Lưới phiên, nhãn, feature (M2: T040–T043, ADR-0013 mục 3)

```python
from vnstock_ml.features import add_universe, build_features, build_grid, feature_set_version
from vnstock_ml.labels import make_labels

grid = build_grid(out.bars, out.calendar)  # mã × phiên, không ffill
grid = add_universe(grid, cfg.universe.min_value_vnd, cfg.universe.min_traded_ratio, cfg.universe.min_history)
X = build_features(grid, cfg.label_floor)  # 19 feature v1, chỉ dùng dữ liệu ≤ t
y = make_labels(grid, cfg.horizon_days, cfg.label_floor)  # RV 5 phiên tới, bảng riêng
feature_set_version()  # tag MLflow, vd. v1-01f8bd04
```

Nhãn không nằm trong bảng feature, mà nối theo `(symbol, sess)` lúc train. Các test `tests/unit/test_labels.py` (C01,
C18) và `tests/unit/test_pit.py` (C02) chặn rò rỉ. Số đo trên bản kéo:
[log 15/12/2026](../../docs/log/2026-12-15-ml-features-labels.md).

## Walk-forward, thước đo, mốc (M3: T050–T055, ADR-0013 mục 1, 4, 5)

Từ venv, ghi vào MLflow chạy ngoài Docker (mục [Chạy MLflow trên máy DS](#chạy-mlflow-trên-máy-ds)):

```powershell
$env:VNSTOCK__ML__TRACKING_URI = "http://127.0.0.1:5000"
.venv\Scripts\python.exe -m vnstock_ml.train baselines --garch-top 50 --sanity   # bảng ra data/processed/ml_baselines/
```

Bằng container (job `ml-train` của `infra/compose/ml.yml`, ghi vào container `mlflow` của `make up-ds`):

```bash
make up-ds                 # MLflow
make build S=ml-train      # mỗi lần đổi code: image mang GIT_COMMIT của lần build (tag git_commit của run)
make job J=ml-train        # baselines --garch-top 50 --sanity; đọc/ghi ./data qua volume
```

- Job cần `data/interim` có bản kéo nến, bảng sàn gần đúng và snapshot của DQ gate.
- Đo ngày 15/12/2026: chạy 266 s, RAM đỉnh 3,06 GiB (anon), nên trần của job là 4g.
- Kết quả trùng bản chạy từ venv: bảng HAR và naive lệch ≤ 1e-13; tham số GARCH lệch ≤ 5e-5, nên bảng top 50 trùng ở
  4 chữ số.
- Chi tiết: log M3, mục 10.

| Module | Việc |
|---|---|
| `modeling/split.py` | `walk_forward`: 6 fold validation + 6 fold chấm × 21 phiên, train 1.000 phiên, gap 5; `rolling_window` cho mô hình fit lại mỗi phiên. Chung một luật: phiên s train cho dự báo tại t ⇔ s + 5 < t |
| `modeling/metrics.py` | QLIKE (= ½ Gamma deviance), MAE, MSE, RMSE, Spearman theo ngày, precision@top 10 %, skill, Diebold–Mariano (HLN) |
| `modeling/baselines.py` | naive `cc20`, EWMA, bản hiệu chỉnh `*_cal`; HAR-log / HAR mức fit lại mỗi phiên, gộp hoặc từng mã, OLS hoặc WLS (FGLS) |
| `modeling/garch.py` | GARCH(1,1), GJR trên top 50 mã (`arch`), fit một lần mỗi fold rồi lọc qua từng phiên |
| `modeling/sanity.py` | xáo nhãn (C09), xáo theo ngày, bỏ gap |
| `modeling/har_model.py` | HAR dạng `mlflow.pyfunc` (có signature) |
| `tracking/mlflow_io.py` | `log_walk_forward`: run cha + run con mỗi fold, kiểm tag lineage trước khi mở run, version thư viện |
| `train.py` | điểm vào `baselines`: chọn HAR trên fold validation, chấm mọi mô hình trên cùng tập ô, ghi MLflow |

Mốc của KPI là `naive_cal` (naive nhân hằng số tối ưu QLIKE fit trên cửa sổ train), cùng cách EDA chấm khi đặt ngưỡng
10 %. Test: `test_split.py` (C03), `test_metrics.py` (C04), `test_baselines.py` (C12), `tests/model/test_garch_sanity.py`
(C10), `test_mlflow_io.py` (T054). Số đo: [log 15/12/2026](../../docs/log/2026-12-15-ml-walk-forward-baselines.md).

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
| `git_commit` | SHA 40 ký tự, thêm `-dirty` nếu có thay đổi chưa commit | code; trong container lấy biến `GIT_COMMIT` ghi sẵn trong image lúc build |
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
