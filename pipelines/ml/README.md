# vnstock-ml

Dự báo biến động 5 phiên tới của từng mã, rồi gộp theo ngành. Thiết kế: [ADR-0013](../../docs/03-architecture/adr/0013-ml-block-mlops-lifecycle.md). Khối này được dựng lại từ
đầu; code cũ (features/train/predict) ở commit `719f2f1` nếu cần tra lại.

**Owner:** `data-science` · **Package:** `vnstock_ml`

## Cấu trúc package

| Gói / module | Việc | Chạy khi nào |
|---|---|---|
| `features/job.py`, `predict.py`, `monitor.py` | ba job hằng ngày: ghi bảng feature, chấm điểm, đo lại | DAG `vnstock_ml_daily` |
| `train.py` | điểm vào của mọi bước train: `python -m vnstock_ml.train <bước>`; mỗi bước là một `Stage` khai ở module của nó | tay, hoặc DAG `vnstock_ml_training` |
| `training/` | bước train chạy thật: panel → mốc → LightGBM → cổng duyệt → registry; train tuần (`challenger`) | |
| `evaluation/` | kiểm định và báo cáo trên dự báo đã ghi (T063–T067), không fit lại để chọn | tay |
| `experiments/` | thí nghiệm một lần để ra quyết định: tinh chỉnh (T061), ablation (T062), Spark GBT (T068) | tay |
| `data/`, `features/`, `labels.py` | nến → DQ gate → snapshot; lưới phiên, universe, 19 feature (pandas và Spark), đọc và ghi bảng; nhãn | |
| `modeling/` | phép tính: mốc, HAR, GARCH, LightGBM, fold, thước đo, kiểm định | |
| `serving/`, `monitoring/` | chấm, kiểm điểm, gộp theo ngành, bản ghi, sink; PSI, chấm trên nhãn trễ, cảnh báo | |
| `governance/`, `tracking/` | cổng G1–G8 và model card; quy ước MLflow, ghi run, registry | |
| `config.py`, `artifacts.py`, `cli.py`, `contract_rules.py`, `lake.py` | phần dùng chung: cấu hình, thư mục kết quả, dòng lệnh, luật contract bằng pandas, URI trên lake | |

Luật phụ thuộc (`tests/unit/test_architecture.py` kiểm bằng import):

- không có vòng lặp import; `config` không import gì trong package;
- `modeling/` chỉ biết `config` và tên feature: không đọc nguồn nến, không ghi MLflow, không ghi sink;
- job hằng ngày không kéo theo `training/`, `evaluation/`, `experiments/`, `governance/`.

Thêm một thứ mới thì sửa ở đâu:

| Muốn thêm | Làm |
|---|---|
| một bước train hoặc kiểm định | module có `STAGE = Stage(...)`, rồi thêm một dòng vào `STAGES` của `train.py` |
| một loại mô hình phục vụ | lớp theo giao diện `ServedModel` (`modeling/served.py`), thêm cách dựng cửa sổ tham chiếu trong `monitoring/reference.py`; `predict.py` không phải sửa |
| một mô hình qua cổng duyệt | lớp con của `ModelEvidence` (`governance/evidence.py`): báo cáo bắt buộc, số của cổng, câu chữ từng mục card |
| một luật chất lượng của contract | khai trong `contracts/rules/quality/`; biểu thức SQL mới thì thêm bản pandas vào `EXPRESSIONS` |
| so sánh thuật toán, thống kê, biểu đồ | notebook trong `notebooks/ds/`, không đưa vào package |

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
| `config.py` | đọc và kiểm mục `ml:` |
| `data/gate.py` | `load_checked_bars`: nguồn → DQ gate → snapshot; gate trượt thì raise `DQGateError` |
| `data/sources.py` | `DeltaSource` (gold trên lake), `ParquetSource` (file export gold), `DnseCrawlSource` (bản kéo trên máy DS, nghìn đồng → đồng) |
| `data/quality.py` | `clean_bars`: luật làm sạch + 6 chiều DQ, mỗi luật một bước |
| `data/returns.py` | lợi suất giữa hai nến có khớp, phân loại ca vượt biên độ (nến sai, đoạn sai hệ số, ngày lệch, bước nhảy) |
| `data/price_limits.py` | biên độ theo sàn và theo ngày, sàn của mã tại từng ngày |
| `data/calendar.py` | lịch phiên suy từ dữ liệu, `check_freshness` |
| `data/snapshot.py` | `data_version` (`sha256:…` hoặc `delta:gold.bars_1d@v<n>`), snapshot tốt gần nhất |

Môi trường `dev` (máy DS) mặc định đọc bản kéo (`ml.data.source: dnse_crawl` trong `configs/env/dev.yaml`), vì mọi số của
báo cáo gắn với bản đó. `staging`/`prod` giữ `delta` của `base.yaml`. Đổi nguồn tạm thời bằng biến
`VNSTOCK__ML__DATA__SOURCE`. Số đo khi chạy gate trên bản kéo 10/12/2026:
[log 15/12/2026](../../docs/log/2026-12-15-ml-dq-gate.md); lần đầu chạy cả khối trên lake (HDFS, MongoDB):
[log 24/12/2026](../../docs/log/2026-12-24-ml-first-lake-run.md).

Tên sàn của nguồn được đưa về `HOSE`, `HNX`, `UPCoM` ngay khi đọc (`data/schema.py`; lake ghi `UPCOM`). Gặp tên lạ thì dừng.
Mã chưa có sàn (vừa niêm yết, bảng ngành chưa có) mang nhãn `HOSE|HNX|UPCoM`: lợi suất đạt biên độ của một sàn bất kỳ là đủ.

**Sàn tại từng ngày** lấy từ `configs/ml/ml_exchange_history_approx.csv` (mã, sàn, từ ngày, đến ngày; image nào cũng có). Bảng do
notebook EDA 06 suy ra từ biên độ, cộng 299 mã HNX chuyển sang HOSE: phiên cuối trên HNX 23/12/2026, nghỉ 24 và 25/12, giao dịch trên
HOSE từ 28/12. Ngày sau đoạn cuối của bảng thì dùng sàn hiện tại. Có đợt chuyển sàn mới thì thêm dòng vào bảng, nếu không cổng kiểm xét
lịch sử của mã theo biên độ sai: [log](../../docs/log/2026-12-24-ml-hnx-to-hose.md).

Cảnh báo của cổng kiểm (không chặn) hiện trong log của job, ví dụ `last_session_exchanges` khi cả một sàn không có nến ở phiên cuối.

## Lưới phiên, nhãn, feature (M2: T040–T043, ADR-0013 mục 3)

```python
from vnstock_ml.features import add_universe, build_features, build_grid, feature_set_version
from vnstock_ml.labels import make_labels

grid = build_grid(out.bars, out.calendar)  # mã × phiên, không ffill
grid = add_universe(grid, cfg.universe.min_value_vnd, cfg.universe.min_traded_ratio, cfg.universe.min_history)
X = build_features(grid, cfg.label_floor)  # 19 feature v1, chỉ dùng dữ liệu ≤ t
y = make_labels(grid, cfg.horizon_days, cfg.label_floor)  # RV 5 phiên tới, bảng riêng
feature_set_version()  # tag MLflow, vd. v1-4c9e186d
```

Nhãn không nằm trong bảng feature, mà nối theo `(symbol, sess)` lúc train. Các test `tests/unit/test_labels.py` (C01,
C18) và `tests/unit/test_pit.py` (C02) chặn rò rỉ. Số đo trên bản kéo:
[log 15/12/2026](../../docs/log/2026-12-15-ml-features-labels.md).

## Bảng `gold.ml_features` (T080, ADR-0013 mục 3)

Train, predict và monitor đọc cùng một bảng feature do job Spark ghi, thay vì mỗi nơi tự tính:

```powershell
make job J=ml-features                      # image vnstock/spark: DQ gate → Spark Window → Delta (dev: data/processed/ml_features)
docker compose run --rm ml-features python -m vnstock_ml.features.job self-check   # Spark so với pandas trên nến giả
.venv\Scripts\python.exe -m vnstock_ml.features.job parity                         # C11: bảng so với pandas, mọi ô
```

| Module | Việc |
|---|---|
| `features/spark.py` | lưới phiên, universe, 19 feature bằng `Window.partitionBy(symbol).orderBy(sess)`; cùng công thức, cùng `PARAMS` với `v1.py` |
| `features/job.py` | dòng lệnh: `build`, `self-check`, `parity` |
| `features/build.py` | gate → Parquet tạm → Spark → luật contract → ghi đè partition `feature_set_version` |
| `features/parity.py`, `features/selfcheck.py` | C11: so bảng với bản pandas trên dữ liệu thật, và trên nến giả có đủ ca biên |
| `features/rules.py` | bộ luật `gold_ml_features` chấm bằng pandas (predict, monitor) |
| `features/store.py` | đọc bảng (delta-rs), dựng lại lịch phiên và nhãn từ `r1`, `is_traded`, `label_excluded`; `ml.features.source: compute` thì tính bằng pandas |

- Train bỏ các dòng `after_last_bar` (mã nghỉ ở cuối dữ liệu); predict, monitor giữ để mã nghỉ đúng phiên cuối vẫn được chấm.
- Ablation (`lgbm-ablation`) vẫn tính bằng pandas vì cần các cột của lưới không có trong bảng.
- Bản pandas tính tổng trượt theo thứ tự như Spark, độ lệch chuẩn Bollinger từ Σx, Σx², và đưa tổng log-lợi suất
  \|x\| < 1e-12 về 0. Mã bộ feature đổi `v1-01f8bd04` → `v1-4c9e186d`. Số đo và phép so:
  [log 22/12/2026](../../docs/log/2026-12-22-ml-features-spark-t080.md).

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

- Job cần `data/interim` có bản kéo nến và snapshot của DQ gate. Bản kéo nến: `make data-pull`, hoặc
  kéo lại từ DNSE bằng `make ml-crawl` (crawler REST + `python -m vnstock_ml.data.crawl_export`, ~15 phút); kéo lại
  thì giá đã điều chỉnh và `data_version` đổi, nên `dvc add` + `make data-push` ngay sau đó.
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
| `training/panel.py` | `build_panel`: feature + nhãn + fold của từng ô, lineage của lần train |
| `training/baselines.py` | bước `baselines`: chọn HAR trên fold validation, chấm mọi mô hình trên cùng tập ô, ghi MLflow |
| `training/scorecard.py` | bảng điểm chung của mọi bước: ô chấm, thước đo gộp và theo fold, skill, DM |

Mốc của KPI là `naive_cal` (naive nhân hằng số tối ưu QLIKE fit trên cửa sổ train), cùng cách EDA chấm khi đặt ngưỡng
10 %. Test: `test_split.py` (C03), `test_metrics.py` (C04), `test_baselines.py` (C12), `tests/model/test_garch_sanity.py`
(C10), `test_mlflow_io.py` (T054). Số đo: [log 15/12/2026](../../docs/log/2026-12-15-ml-walk-forward-baselines.md).

## LightGBM (M4: T060, ADR-0013 mục 1, 4, 5)

Chạy sau `baselines`, vì stage này đọc dự báo của các mốc để chấm trên cùng tập ô:

```powershell
.venv\Scripts\python.exe -m vnstock_ml.train lgbm   # bảng ra data/processed/ml_lgbm/, MLflow model "lgbm"
```

- `baselines` ghi thêm `predictions.meta.json` cạnh `predictions.parquet`, gồm `data_version`, `feature_set_version` và
  biến thể HAR đã chọn. `lgbm` dừng nếu `data_version` hoặc bộ feature khác lần chạy hiện tại.
- Mô hình: `objective="gamma"` trên y² (½ deviance = QLIKE), 19 feature v1, `ex_code` là biến danh mục. Fit một lần mỗi
  fold; dự báo σ̂ = √(dự báo phương sai), có sàn như nhãn.
- Early stopping trên 126 phiên cuối cửa sổ train. Phần fit kết thúc trước đoạn đó H phiên (luật `s + H < t`). Sau đó
  fit lại trên cả cửa sổ với số cây tốt nhất (`ml.lgbm.refit_full`).
- Tái lập (C08): `seed` = `ml.seed`, `deterministic`, `force_col_wise`. `ml.lgbm.num_threads` chỉ đổi tốc độ (1, 4 và 8
  luồng cho dự báo trùng tuyệt đối), đặt 4 để job không chiếm hết CPU.
- Cấu hình nằm ở `configs/env/base.yaml`, khối `ml.lgbm`. Ghi đè được bằng biến môi trường, ví dụ
  `VNSTOCK__ML__LGBM__REFIT_FULL=false`.

| Module | Việc |
|---|---|
| `modeling/lgbm.py` | `lgbm_forecast`: fit + chấm từng fold, early stopping có gap, bảng thông tin fold (số cây, QLIKE đoạn dừng sớm) |
| `modeling/lgbm_model.py` | LightGBM dạng `mlflow.pyfunc`; Booster lưu dạng chuỗi, đầu ra σ̂ như `HarModel` |
| `training/lgbm.py` | bước `lgbm`: chấm cùng ô với mốc, skill và DM so với HAR đã chọn (H7), ghi MLflow |
| `training/predictions.py` | đọc dự báo đã ghi của `baselines` và `lgbm`, kiểm meta khớp dữ liệu, bộ feature, HAR |
| `modeling/tuning.py`, `experiments/tuning.py` | T061: rút cấu hình (`lhs_configs`), chạy trên fold validation (`tune_lgbm`), luật chọn (`select_config`); bước `lgbm-tune` |

Test: `test_lgbm.py` (gap của early stopping, point-in-time, C08, metric dừng sớm = QLIKE, pyfunc, chặn dự báo mốc lệch
dữ liệu). Số đo: [log T060](../../docs/log/2026-12-15-ml-lightgbm-t060.md).

### Tinh chỉnh tham số cây (T061)

```powershell
.venv\Scripts\python.exe -m vnstock_ml.train lgbm-tune   # bảng ra data/processed/ml_lgbm_tune/, MLflow run_kind=tuning
```

- Chỉ chạy 6 fold validation; fold chấm không fit, không chấm (ADR-0013 mục 4).
- 30 cấu hình (`ml.lgbm_tuning`): cấu hình 0 là `ml.lgbm` đang dùng, 29 cấu hình còn lại rút kiểu Latin hypercube rời rạc
  trên lưới của `num_leaves`, `min_data_in_leaf`, `learning_rate`, `feature_fraction`.
- Luật chọn (giống luật chọn HAR): QLIKE gộp trên ô validation nhỏ nhất, bằng nhau thì giữ bản đang dùng.
- Đầu ra: `tuning_val.csv` (một dòng mỗi cấu hình), `tuning_val_by_fold.csv`, `tuning_folds.csv` (số cây mỗi fold),
  `selected.json`. Stage không tự sửa cấu hình: đưa cấu hình chọn vào `ml.lgbm` bằng tay, rồi chạy `train lgbm`.
- MLflow: run cha `lgbm-<feature_set_version>-tune` + một run con mỗi cấu hình (tag `config`), QLIKE từng fold ở metric
  `qlike_fold` (step = fold). Chọn các run con rồi bấm Compare để so.

Test: `test_tuning.py` (rút cấu hình tái lập và phủ đều, không đọc fold chấm, cấu hình 0 trùng T060, luật chọn),
`test_mlflow_io.py::test_run_tinh_chinh`. Số đo: [log T061](../../docs/log/2026-12-16-ml-lgbm-tuning-t061.md).

### Ablation theo nhóm feature (T062)

```powershell
.venv\Scripts\python.exe -m vnstock_ml.train lgbm-ablation --role val    # luật đổi bộ feature → decision.json
.venv\Scripts\python.exe -m vnstock_ml.train lgbm-ablation --role test   # chấm 21 bộ một lần, chỉ để báo cáo
```

- 21 bộ feature, mỗi bộ một run, cùng cấu hình `ml.lgbm` và cùng ô chấm:
  - chuỗi thêm dần nhóm: lag HAR → biến động khác → thanh khoản → chiều giá → trần/sàn (= v1) → thị trường → sự kiện;
  - 16 thay đổi so với v1: thêm/bỏ một nhóm, thêm một feature ứng viên, bỏ `pk5`, `ex_code`, `ret20` + `dist_ma20`.
- Feature ứng viên ở `features/candidates.py`, chỉ tính khi `build_panel(cfg, candidates=True)`:
  - nhóm thị trường (trung bình đều trên universe tại t), sự kiện có lịch (mùa BCTC, đáo hạn VN30F);
  - `gk20`, `ovn`, `log_price`, `traded20`, `zero20`, `bb_width`.
- Luật (ghi trước khi chạy, log T062 mục 1): giữ v1, trừ khi một thay đổi có QLIKE validation thấp hơn **và** p DM một
  phía qua Holm–Bonferroni 5 % trên họ 16 thay đổi.
- `--role test` dừng nếu chưa có `decision.json`, hoặc nếu dữ liệu, cấu hình LightGBM hay định nghĩa bộ khác lúc quyết
  định. Stage không tự đổi bộ feature của mô hình chính.
- Đầu ra ở `data/processed/ml_ablation/`: `ablation_<vai>.csv` (một dòng mỗi bộ), `_steps` (chuỗi thêm dần, so với bước
  trước), `_hypotheses` (H11–H13), `_by_fold`, `_folds`, `predictions_<vai>.parquet`; vai val thêm `ablation_val_rule.csv`
  và `decision.json`.
- MLflow: run cha `lgbm-<feature_set_version>-ablation-<vai>` (`run_kind=ablation`) + một run con mỗi bộ (tag
  `feature_set`, `kind`, `feature_set_version` của chính bộ đó).

| Module | Việc |
|---|---|
| `features/candidates.py` | feature ứng viên ngoài v1 (point-in-time, C02) |
| `modeling/ablation.py` | định nghĩa 21 bộ (`ablation_sets`), Holm (`holm`), luật nhận (`decide`), bộ gộp (`combine`), chạy (`run_sets`) |
| `experiments/ablation.py` | bước `lgbm-ablation`: bảng, giả thuyết H11–H13, `decision.json` |

Test: `test_candidates.py` (C02, lịch đáo hạn, nhóm thị trường), `test_ablation.py` (định nghĩa bộ, Holm khớp
statsmodels, luật nhận, chạy từng vai, chặn chấm khi chưa chốt), `test_mlflow_io.py::test_run_ablation`. Số đo:
[log T062](../../docs/log/2026-12-16-ml-ablation-t062.md); bộ feature hiện tại: [log chạy lại 24/12](../../docs/log/2026-12-24-ml-ablation-rerun.md).

### Kiểm định thống kê (T063)

```powershell
.venv\Scripts\python.exe -m vnstock_ml.train inference   # bảng ra data/processed/ml_inference/, MLflow run_kind=inference
```

- Không fit mô hình nào: đọc dự báo đã chấm của `baselines` và `lgbm`, kiểm hai file meta khớp `data_version`, bộ feature
  và HAR, kiểm nhãn trùng, rồi chấm trên cùng tập ô. `train lgbm` ghi `predictions_lgbm.meta.json` (dữ liệu, bộ feature,
  tham số LightGBM) cho bước này.
- Phép kiểm trên mỗi vai (kết luận đọc trên phần chấm):
  - DM trên QLIKE theo phiên cho các cặp của H6, H7;
  - DM từng mã (mã có ≥ 63 phiên): tỉ lệ thắng / thua có ý nghĩa, như bảng 10 của Kılıç (2025);
  - khoảng tin cậy 95 % của skill: stationary bootstrap trên phiên, khối theo Politis–White (sàn H), 10.000 lần, kèm độ
    nhạy với khối 5 / 10 / 21;
  - Model Confidence Set 90 % (`arch.bootstrap.MCS`) trên cả 7 mô hình và trên 6 mốc.
- MLflow: một run mỗi vai `lgbm-<feature_set_version>-inference-<vai>` (`log_report`), mọi bảng làm artifact.

| Module | Việc |
|---|---|
| `modeling/inference.py` | `daily_sums`, `skill_ci`, `per_stock_dm`, `model_confidence_set`, `block_length` |
| `evaluation/inference.py` | bước `inference`; các bước kiểm định khác cùng gói, chung cách ghi run (`evaluation/report.py`) |

Test: `test_inference.py` (C13: DM khớp statsmodels HAC kernel đều và Bartlett; bootstrap đúng skill gộp; DM từng mã; MCS;
stage đầu-cuối; chặn meta lệch), `test_mlflow_io.py::test_run_bao_cao_kiem_dinh`. Số đo:
[log T063](../../docs/log/2026-12-17-ml-inference-t063.md).

### Độ ổn định (T064)

```powershell
.venv\Scripts\python.exe -m vnstock_ml.train stability   # bảng ra data/processed/ml_stability/
```

- Skill QLIKE (kèm khoảng tin cậy bootstrap) của LightGBM so với `naive_cal` và HAR-log, tính riêng trong từng nhóm:
  - fold;
  - sàn tại ngày t;
  - tercile ADV20 cắt trong từng phiên;
  - chế độ biến động thị trường biết tại t (`mkt_cc20`, 1/3 số phiên cao nhất).
- **Cửa sổ stress:** khối 126 phiên có `mkt_cc20` trung bình cao nhất trong quá khứ, chọn theo luật trong log. Mốc và
  LightGBM được fit lại với cấu hình đã chốt, không chọn lại gì.
- Luật H8 viết trước khi chạy (log T064 mục 1.6). MLflow: `run_kind=stability`, một run mỗi vai.

| Module | Việc |
|---|---|
| `modeling/stability.py` | `liquidity_tercile`, `vol_regime`, `group_table`, `stress_window` |

Hình skill theo nhóm: [notebook hình của báo cáo](../../notebooks/ds/20261223-dang-m6-01-report-figures.ipynb). Test: `test_stability.py`. Số đo: [log T064](../../docs/log/2026-12-17-ml-stability-t064.md).

### Hiệu chuẩn (T065)

```powershell
.venv\Scripts\python.exe -m vnstock_ml.train calibration   # bảng ra data/processed/ml_calibration/
```

- Hồi quy Mincer–Zarnowitz **trên phương sai** cho LightGBM và 6 mốc, cùng tập ô như T063:
  - MZ-OLS `y² = a + b·σ̂²` (dạng của kế hoạch);
  - MZ-GLS `y²/σ̂² = a/σ̂² + b` (Patton & Sheppard 2009), ít bị vài ô biến động rất cao chi phối.
- Sai số chuẩn Driscoll–Kraay: cộng điểm số theo phiên rồi Newey–West, trễ 5; độ nhạy trễ 10 và 21. Khoảng tin cậy
  t(T − 1), Wald `a = 0, b = 1` F(2, T − 1), với T là số phiên.
- Bảng decile mean(y²)/mean(σ̂²) trên validation, phần chấm và cửa sổ stress của T064.
- Không fit mô hình nào (khoảng 10 giây). Luật H9 viết trước khi chạy (log T065 mục 1.6). MLflow:
  `run_kind=calibration`, một run mỗi vai.

| Module | Việc |
|---|---|
| `modeling/calibration.py` | `mz`, `decile_table`, `session_codes` |

Hình hiệu chuẩn: [notebook hình của báo cáo](../../notebooks/ds/20261223-dang-m6-01-report-figures.ipynb). Test: `test_calibration.py`. Số đo: [log T065](../../docs/log/2026-12-17-ml-calibration-t065.md).

### Năng lực xếp hạng (T066)

```powershell
.venv\Scripts\python.exe -m vnstock_ml.train ranking   # bảng ra data/processed/ml_ranking/
```

- Câu Q3 là bài toán xếp hạng cắt ngang. Trong mỗi phiên tính:
  - Spearman giữa σ̂ và y;
  - precision@top 10 % (k = ⌈0,1·n⌉, mức ngẫu nhiên k/n; bằng nhau thì xếp theo mã nên không phụ thuộc thứ tự dòng).
- Lấy trung bình theo phiên, khoảng tin cậy bằng stationary bootstrap trên phiên (khối 5).
- So sánh cặp (LightGBM so với HAR, EWMA, naive…): hiệu trung bình + DM một phía trên −thước đo.
- Thêm Spearman **trong từng sàn**, để kiểm Spearman gộp có phải chỉ nhờ chênh lệch mức biến động giữa các sàn không.
- Validation, phần chấm và cửa sổ stress của T064. Sàn tại t lấy từ panel, nên stage này dựng lại panel.
- Luật H10 viết trước khi chạy (log T066 mục 1.6). MLflow: `run_kind=ranking`, một run mỗi vai.

| Module | Việc |
|---|---|
| `modeling/ranking.py` | `daily_ranks`, `mean_ci`, `paired` |

Test: `test_ranking.py`. Số đo: [log T066](../../docs/log/2026-12-17-ml-ranking-t066.md).

### Giải thích mô hình: permutation importance (T067)

```powershell
.venv\Scripts\python.exe -m vnstock_ml.train importance   # bảng ra data/processed/ml_importance/
```

- Fit lại LightGBM cho 6 fold chấm với cấu hình đã chốt, giữ Booster. Dự báo phải trùng tuyệt đối với
  `predictions_lgbm.parquet`, không thì dừng. Kiểm hai lần: dự báo do `lgbm_forecast` trả về, và hàm dự báo dùng khi
  xáo (chạy trên dữ liệu chưa xáo, theo từng fold).
- Trên ô chấm của từng fold: importance của feature j = QLIKE sau khi xáo j / QLIKE gốc − 1, lặp 10 hoán vị.
- Xáo thêm **theo nhóm** (cùng một hoán vị dòng cho mọi cột trong nhóm). Lý do: các feature biến động quá khứ tương
  quan mạnh với nhau, nên con số xáo từng feature không được đọc một mình.
- Độ ổn định thứ hạng giữa 6 fold: Kendall W, Spearman giữa các cặp fold, số fold mỗi feature nằm trong top 5. Tiêu chí
  "top feature ổn định" viết trước khi chạy (log T067 mục 1.6).
- Đối chiếu với phép bỏ rồi fit lại của T062 (đọc `ml_ablation/ablation_test.csv`). Gain của LightGBM chỉ báo kèm.
- MLflow: `run_kind=importance`, một run vai `test`.

| Module | Việc |
|---|---|
| `modeling/importance.py` | `permutation_importance`, `kendall_w`, `rank_stability` |

Hình importance: [notebook hình của báo cáo](../../notebooks/ds/20261223-dang-m6-01-report-figures.ipynb). Test: `test_importance.py`. Số đo: [log T067](../../docs/log/2026-12-17-ml-importance-t067.md); bộ feature hiện tại: [log chạy lại 24/12](../../docs/log/2026-12-24-ml-ablation-rerun.md).

### Spark ML GBT so với LightGBM (T068)

Spark 4.2 cần Java 17 nên job Spark chạy trong image `vnstock/spark` (ADR-0013), không chạy trên venv Windows. Image cài
thêm phần lõi `vnstock-ml` (numpy, pandas) vì `pyspark.ml` cần numpy.

```powershell
docker build -f infra/docker/spark.Dockerfile -t vnstock/spark:dev .
.venv\Scripts\python.exe -m vnstock_ml.train spark-prepare        # panel.parquet + job.json → data/processed/ml_spark/
$repo = (Get-Location).Path
$mounts = @("-v", "${repo}:/work:ro", "-v", "${repo}\data\processed\ml_spark:/work/data/processed/ml_spark", "-w", "/work", "-e", "PYTHONPATH=/work/pipelines/ml/src")
docker run --rm --cpus 4 --memory 4g @mounts vnstock/spark:dev python -m vnstock_ml.modeling.spark_gbt --self-check
docker run --rm --cpus 4 --memory 4g @mounts vnstock/spark:dev python -m vnstock_ml.modeling.spark_gbt data/processed/ml_spark/job.json
docker run --rm --cpus 4 --memory 4g @mounts --entrypoint python vnstock/ml:dev -m vnstock_ml.modeling.bench lgbm data/processed/ml_spark/job.json
.venv\Scripts\python.exe -m vnstock_ml.train spark-compare        # bảng so sánh + run MLflow model=spark_gbt
```

- **Mô hình:** `Imputer` (median) → `OneHotEncoder(ex_code)` → `VectorAssembler` → `GBTRegressor`, loss squared trên
  `ln y²`.
  - Phương sai dự báo là `c · exp(m)`, với `c = mean(y²/exp(m))` trên đoạn early stopping (smearing Duan 1983, cũng là
    hằng số làm QLIKE nhỏ nhất).
  - Tham số dịch từ `ml.lgbm` và nằm ở `ml.spark_gbt`.
- **Early stopping:** dùng cơ chế của Spark (`validationIndicatorCol`) trên đúng đoạn của LightGBM, rồi fit lại trên cả
  cửa sổ.
- **Job Spark chạy lại được:** chạy lại thì bỏ qua fold đã có đầu ra. `--fold val0` chỉ chạy một fold, `--force` chạy
  lại cả fold đã xong.
- **Cùng điều kiện đo:** LightGBM chạy trong container `vnstock/ml` trên cùng panel, cùng `--cpus 4 --memory 4g`.
  - `spark-compare` dừng nếu dự báo của nó lệch T060 quá 1e−6 tương đối.
  - Bảng tài nguyên ghi thời gian, số cây, RSS đỉnh (`VmHWM`) và `memory.peak` của cgroup.

| Module | Việc |
|---|---|
| `modeling/spark_gbt.py` | pipeline Spark, early stopping, smearing, fit lại, `--self-check` |
| `modeling/bench.py` | RSS đỉnh từ `/proc`, `memory.peak`; runner LightGBM trong container |
| `experiments/spark_gbt.py` | bước `spark-prepare`, `spark-compare` |

Test: `test_spark_gbt.py`. Phần Spark bỏ qua khi máy không có pyspark và Java 17; trong image thì chạy bằng
`--self-check`. Số đo: [log T068](../../docs/log/2026-12-20-ml-spark-gbt-t068.md).

### Vì sao LightGBM: so với hồi quy, XGBoost, Random Forest, LSTM (T069)

Đo trong notebook [`20261223-dang-m4-02-model-comparison.ipynb`](../../notebooks/ds/20261223-dang-m4-02-model-comparison.ipynb), không có code nào trong package này. Bốn mô
hình đối chứng dùng đúng 19 feature v1, cùng fold, cùng ngân sách dò tham số trên validation, chấm trên tập ô của T060–T068.

| Phần test (31.950 ô) | QLIKE | Skill so với HAR-log | Giây fit mỗi fold |
|---|---|---|---|
| HAR-log (3 feature) | 0,6295 | 0 | – |
| Hồi quy tuyến tính 19 feature | 0,5973 | 5,1 % | 0,8 |
| LSTM | 0,5836 | 7,3 % | 78 (GPU) |
| **LightGBM** | 0,5833 | 7,3 % | 4,2 |
| XGBoost | 0,5825 | 7,5 % | 8,5 |
| Random Forest | 0,5805 | 7,8 % | 36 |

- **Bốn mô hình phi tuyến ngang nhau** (không cặp nào với LightGBM có p < 0,05). MCS 90 % chỉ loại HAR. LightGBM được giữ vì
  rẻ nhất trong nhóm này và cho dự báo trùng từng bit ở mọi số luồng CPU, không phải vì chính xác hơn.
- **Khoảng 70 % phần thắng HAR đến từ feature.** Lợi thế của LightGBM so với hồi quy 19 feature là 2,3 % [−0,1; 5,2], chưa
  có ý nghĩa trên toàn universe.

Số đo và hình: [log T069](../../docs/log/2026-12-23-ml-alternatives-t069.md).

### Cổng duyệt và model card (T071)

```powershell
$env:VNSTOCK__ML__TRACKING_URI = "http://127.0.0.1:5000"
.venv\Scripts\python.exe -m vnstock_ml.train governance               # LightGBM; card + kết quả ra data/processed/ml_governance/
.venv\Scripts\python.exe -m vnstock_ml.train governance --model har   # HAR-log, chế độ champion đầu tiên (T072)
```

Muốn chép card làm bản mẫu trong log thì thêm `--sample docs/log/<ngày>-<chủ-đề>/model-card-<model>.md`. Mặc định
không chép, để chạy lại cổng không đè bản mẫu của task trước.

- Gom số từ bảng T060–T067, tìm run ứng viên và run báo cáo trong MLflow, đọc registry, sinh model card 19 mục
  (notebook MLOps §52), rồi chạy cổng G1–G8 (ADR-0013 mục 5). Cổng **không promote**: cho qua nghĩa là đủ điều kiện
  mở PR promote.
- Một luật trượt là từ chối. Ngưỡng nằm trong `ml.governance` (KPI 10 % so với `naive_cal`, α 0,05, fold tệ nhất ≥ 0).
  Bảng luật và căn cứ: log T071 mục 1.3.
- File trên đĩa phải trùng bảng mà run được dẫn đã ghi làm artifact (G2, rủi ro K10). Card in cột đối chiếu này trong
  bảng "Nguồn số liệu".
- `run_kind=governance`, một run vai `test`: tag `gate_decision`, `gate_failed`, `candidate_run_id`; card và JSON là
  artifact.
- Chế độ "champion đầu tiên" (G5, G6, G8 không áp dụng) chỉ dành cho HAR-log (`--model har`, T072). Stage không mở chế
  độ này cho `lgbm`. HAR-log dùng bộ báo cáo riêng: T052 cộng T063, T065, T066 (log T072 mục 1.4).

| Module | Việc |
|---|---|
| `governance/policy.py` | `evaluate`: luật G1–G8, hàm thuần, không đọc file hay MLflow |
| `governance/model_card.py` | 19 mục, `render`, `missing_sections`, câu chữ cố định từ ADR-0013 |
| `governance/evidence.py` | khung gom bằng chứng `ModelEvidence`: file bắt buộc, `find_run`, `registry_state`, đối chiếu file với run (`tables_mismatch`) |
| `governance/evidence_lgbm.py` | LightGBM: số từ bảng T060–T067, câu chữ từng mục card |
| `governance/evidence_har.py` | HAR-log: số từ bảng T052, hệ số của lần fit cuối đọc từ model đã log |
| `governance/sections.py` | mục card dùng chung: nhãn, lấy mẫu, tiền xử lý, hiệu năng |
| `training/governance.py` | bước `governance`: gom bằng chứng → card → cổng → run MLflow |

Test: `test_governance_policy.py`, `test_model_card.py`, `test_governance_evidence.py`. Kết quả và bản mẫu card:
[log T071](../../docs/log/2026-12-20-ml-governance-t071.md), [log T072](../../docs/log/2026-12-20-ml-registry-t072.md); lần LightGBM qua đủ 8 luật: [log 24/12](../../docs/log/2026-12-24-ml-ablation-rerun.md).

### Registry: đăng ký, promote, rollback (T072)

```powershell
$env:VNSTOCK__ML__TRACKING_URI = "http://127.0.0.1:5000"
.venv\Scripts\python.exe -m vnstock_ml.train registry show                    # bảng version, alias, bản ghi duyệt
.venv\Scripts\python.exe -m vnstock_ml.train registry register --run <run ứng viên>
.venv\Scripts\python.exe -m vnstock_ml.train registry promote --version <v> --gate-run <run cổng> --approval "<URL PR>"
.venv\Scripts\python.exe -m vnstock_ml.train registry rollback --reason "<lý do>"
.venv\Scripts\python.exe -m vnstock_ml.train registry retire-stale --reason "<lý do>"   # sau khi đổi bộ feature
```

- `register`: version mới trỏ tới model đã log của run (`models:/m-…`), không copy, không train lại. Version mới nhận
  `@challenger` và `status = candidate`. Challenger cũ không giữ alias nào khác thì thành `retired`.
- `promote`: chỉ chạy khi cổng của đúng run và đúng model cho qua, registry chưa đổi từ lúc chạy cổng và có bản ghi
  duyệt. Champion cũ thành `@previous`; `@previous` cũ thành `retired`.
- `rollback`: `@champion` quay về `@previous`, bản bị hạ thành `retired` kèm lý do. Không train lại, không thêm run.
  Chưa có `@previous` (champion đầu tiên) thì từ chối: predict dùng fallback naive `vol_20` (ADR-0013 mục 7).
- `retire-stale` (T080): mọi version có `feature_set_version` khác bộ hiện tại thành `retired` và mất alias. Từ lúc đổi
  bộ feature, predict đã loại các version này (`check_fsv`), nên lệnh không làm mất bản đang chấm. Registry về trạng thái
  chưa có champion, nên HAR-log đi lại cổng ở chế độ champion đầu tiên. Version không bị xoá; artifact và bản ghi
  duyệt cũ còn nguyên.
- `ml.registry.strict_promote`: `true` ở registry dùng chung (`--approval` phải là URL PR GitHub, run cổng phải trên
  commit sạch); `false` ở dev (ghi chú tự do, run cổng được `-dirty`).
- Bản ghi duyệt nằm trên tag của version: `approval`, `gate_run_id`, `gate_git_commit`, `promoted_at`, `demoted_at`,
  `retired_at`, `retired_reason`, `restored_at`, `restored_reason`. Thứ tự ghi được chọn để lệnh bị ngắt giữa chừng
  không làm mất champion.

| Module | Việc |
|---|---|
| `tracking/registry.py` | `view`, `load_model`, `register`, `load_gate`, `promote`, `rollback`, `retire_stale`, `format_view` |
| `training/registry.py`, `training/challenger.py` | bước `registry` (các lệnh trên), bước `challenger` (train tuần) |

Test: `test_registry.py`; một test chạy MLflow thật (sqlite tạm) qua CLI và kiểm rollback không thêm run. Trạng thái
registry dev và ảnh alias: [log T072](../../docs/log/2026-12-20-ml-registry-t072.md).

## Batch prediction (M5: T081, ADR-0013 mục 7–8)

```powershell
$env:VNSTOCK__ML__TRACKING_URI = "http://127.0.0.1:5000"
.venv\Scripts\python.exe -m vnstock_ml.predict                     # prediction_date = phiên cuối của dữ liệu
.venv\Scripts\python.exe -m vnstock_ml.predict --no-challenger     # không chấm bóng @challenger
.venv\Scripts\python.exe -m vnstock_ml.predict --no-registry       # phát hành thẳng fallback naive
```

Trong stack: DAG `vnstock_ml_daily` (mục [DAG](#dag-m5-t083-adr-0013-mục-7-9-11)); chạy tay ở dev: `make job J=ml-predict`.
Giới hạn 2g theo số đo.

- **Luồng:**
  1. Đọc registry một lần, ghim version của `@champion` / `@challenger`.
  2. Đọc nến `ml.prediction.lookback_days` ngày (kéo dài nếu HAR cần) và chấm DQ gate. Gate fail thì thoát mã 1, không
     ghi gì.
  3. Dựng lưới, universe, feature bằng đúng hàm của train.
  4. Kiểm DQ feature ngày cuối, chấm champion, kiểm điểm số. Hỏng ở bước nào cũng phát hành fallback `naive_cc20`.
  5. Chấm bóng challenger.
  6. Gộp bản phát hành theo ngành.
  7. Kiểm bản ghi của hai bảng theo contract `gold.price_predictions` 1.1.0 và `gold.sector_predictions` 1.0.0.
  8. Ghi các sink, rồi ghi `manifest.json`.
- **Champion HAR** được fit lại mỗi phiên bằng `har_forecast` (cửa sổ kết thúc t − H − 1), giống walk-forward.
  **LightGBM** dùng booster đã lưu.
- **Kiểm điểm số:**
  - `feature_set_version` khớp;
  - miền `score` [1,58; 400] %/năm, đọc từ luật của contract;
  - độ phủ ≥ 0,99;
  - trung vị σ̂/naive lệch không quá 2 lần, so với 1 (`median_level`) và so với 20 phiên trước (`median_shift`).
- **Theo ngành** (`serving/sectors.py`): `score` và `baseline_score` của ngành là trung bình đều của các mã trong bản phát
  hành (champion hoặc fallback, không lấy challenger).
  - Chỉ ngành có từ 5 mã được chấm; ngưỡng đọc từ luật `enough_members`.
  - Bảng ngành đọc từ `ml.prediction.sector_map` (trống = `silver.sector_map` trên lake). Không đọc được thì cảnh báo, không
    có dòng ngành nào, còn dự báo theo mã vẫn ra bình thường.
  - Dùng để xếp hạng ngành theo `score`. Dấu của `score − baseline_score` không báo được tăng hay giảm, ở cả hai bảng
    ([log](../../docs/log/2026-12-24-ml-sector-forecast.md) mục 2.3).
- **Sink** (`ml.prediction.sinks`): mỗi lần chạy thay trọn các dòng của ngày đó, ở cả hai bảng.
  - staging/prod: `delta` (`/lake/gold/price_predictions`, `/lake/gold/sector_predictions`, delta-rs) và `mongo`
    (`serving_batch.predictions`, `serving_batch.sector_predictions`);
  - dev: `parquet` (`predictions.parquet`, `sectors.parquet` trong `data/processed/ml_predictions/prediction_date=…/`).
- **`manifest.json`** (cùng thư mục Parquet): dữ liệu, version đã ghim, kết quả từng phép kiểm, lý do fallback, hệ số
  HAR, kết quả luật contract, số ngành và số mã không có ngành.

| Module | Việc |
|---|---|
| `predict.py` | CLI, `predict`, `run`, `publish` |
| `modeling/served.py` | `ServedModel`: giao diện chung của `HarModel` và `LgbmModel` (cột cần, độ dài lịch sử, cách chấm) |
| `serving/scoring.py` | `resolve` (alias → model), `score`, `evaluate`, fallback `naive_sigma` |
| `serving/checks.py` | từng phép kiểm trước khi phát hành: bộ feature, miền điểm, độ phủ, trung vị |
| `serving/records.py` | `Batch.records`, `schema_errors`, `rule_results`, ngưỡng đọc từ contract |
| `serving/sectors.py` | `load_sector_map`, `sector_records` |
| `serving/sinks.py` | `write_delta`, `write_mongo`, `write_parquet_file` |

Test: `test_predict.py` (C15: thiếu model hoặc model hỏng → fallback), `test_sectors.py`. Số đo, cửa sổ đọc so với toàn bộ dữ
liệu, bộ nhớ: [log T081](../../docs/log/2026-12-21-ml-predict-t081.md). Cách gộp theo ngành, chất lượng và giới hạn:
[log 24/12](../../docs/log/2026-12-24-ml-sector-forecast.md), notebook
[M5-01](../../notebooks/ds/20261224-dang-m5-01-sector-forecast.ipynb).

## Monitor (M5: T082, ADR-0013 mục 9)

```powershell
$env:VNSTOCK__ML__TRACKING_URI = "http://127.0.0.1:5000"
.venv\Scripts\python.exe -m vnstock_ml.monitor --asof 2026-12-10            # đo prediction_date mới nhất trong log
.venv\Scripts\python.exe -m vnstock_ml.monitor --date 2026-12-09 --no-notify # đo lại một ngày, không gửi Slack
.venv\Scripts\python.exe -m vnstock_ml.predict --feature-date 2026-11-05     # chấm bù một phiên (manifest: backfill)
```

Trong stack: DAG `vnstock_ml_daily`, sau `predict`; chạy tay ở dev: `make job J=ml-monitor`. Giới hạn 2g theo số đo.

- **Luồng:**
  1. Đọc prediction log `gold.price_predictions` tới ngày cần đo (Delta nếu predict ghi Delta, không thì Parquet).
  2. Nạp đúng version đã phát hành ngày đó.
  3. Đọc nến ít nhất `ml.prediction.lookback_days` như predict, dựng feature và nhãn bằng hàm của train.
  4. Tính 5 lớp, kiểm bản ghi theo contract `gold.ml_monitoring`, ghi sink, báo #stock-ops.
- **5 lớp** (dạng dài, ~65 dòng/ngày):
  - **Hệ thống:** `published_fallback`, `alias_rejected`, `sector_rows` (từ `manifest.json` của predict; `watch` khi không có
    dòng ngành nào), `task_seconds`.
  - **Chất lượng dữ liệu:** `missing_share` từng feature; `rule_violations` từng luật của `gold_ml_features`;
    `freshness_sessions` (cần `--asof`).
  - **Drift:** `psi` của 19 feature và `score`.
    - Tham chiếu là cửa sổ train của bản phát hành: HAR là cửa sổ fit của phiên đó; LightGBM là 250 phiên cuối tới
      `fit_session`; fallback là naive trên 250 phiên.
    - Ngưỡng 0,1 / 0,25 của `ml.governance.monitoring`.
  - **Hiệu năng trên nhãn trễ:** `qlike_20`, `mae_20`, `calib_ratio_20` của champion, challenger, fallback, naive.
    Thêm `skill_20` của champion và `skill_vs_champion_20` của challenger. Chưa đủ 20 phiên có nhãn thì `unknown`.
  - **Nghiệp vụ:** `n_scored`; `n_ml_signal` (chờ T085).
- **Luật cảnh báo** (`performance / ml_alert`):
  - cảnh báo khi `skill_20` < 0, hoặc PSI `score` > 0,25 và `skill_20` < 0,10;
  - drift một mình không bao giờ cảnh báo;
  - Slack (`ml.monitor.notify`, tắt ở dev) gửi `ml_alert` và các dòng alert của lớp hệ thống, chất lượng dữ liệu,
    nghiệp vụ.
- **Sink** (`ml.monitor.sinks`): `delta` (`/lake/gold/ml_monitoring`, merge theo khoá) ở staging/prod; `parquet` ở dev
  (`data/processed/ml_monitoring/run_date=…/`).

| Module | Việc |
|---|---|
| `monitor.py` | CLI, `monitor`, `run`, `publish`, `notify` |
| `monitoring/inputs.py` | prediction log, manifest của predict, bản phát hành của một ngày |
| `monitoring/reference.py` | cửa sổ tham chiếu của PSI theo loại mô hình |
| `monitoring/layers.py` | lớp drift, chất lượng dữ liệu, hệ thống, nghiệp vụ |
| `monitoring/live_eval.py` | lớp hiệu năng trên nhãn trễ: `attach_labels`, `performance`, `ml_alert` |
| `monitoring/psi.py` | `psi` (ô ngoài cùng mở, ô NaN, biến rời rạc) |
| `monitoring/report.py` | `Metric`, `grade`, `to_records` |

Test: `test_monitor.py` (C16: PSI đúng). Thiết kế, ngưỡng, số đo:
[log T082](../../docs/log/2026-12-21-ml-monitor-t082.md).

## DAG (M5: T083, ADR-0013 mục 7, 9, 11)

| DAG | Lịch | Lệnh |
|---|---|---|
| `vnstock_ml_daily` | asset `bars_1d` | `vnstock_ml.predict --asof <ngày>` → `vnstock_ml.monitor --asof <ngày>` |
| `vnstock_ml_training` | 03:00 Chủ nhật (`batch.schedules.ml_training`) | `vnstock_ml.train challenger` |

- **`train challenger`** chạy mốc (không GARCH, không ghi MLflow) → LightGBM walk-forward → đăng ký `@challenger`.
  Không đụng `@champion`: promote vẫn là `train governance` → PR → `train registry promote`.
- **Giữ challenger đủ thời gian chấm bóng:** bản hiện tại chưa đủ `ml.registry.challenger_hold_days` (21) ngày, hoặc lần
  train mới trùng dữ liệu, feature và commit, thì chỉ ghi run. Lý do nằm ở tag `challenger_decision` của run. Muốn thay
  sớm thì đăng ký tay: `train registry register --run <id>`.
- **Ngày truyền vào task** là ngày của run `vnstock_batch_daily` đã ghi nến, nên chạy bù sáng hôm sau vẫn đúng phiên.
- **Bộ feature** do task `ml_features` (job Spark, T080) ghi vào `gold.ml_features` trước `predict` và trước
  `train_challenger`; predict, monitor, train chỉ đọc bảng. Đọc theo lô nhỏ, nên predict và monitor giữ được trần 2 GB
  (anon đỉnh 1.278 và 1.282 MiB, [log T080](../../docs/log/2026-12-22-ml-features-spark-t080.md) mục 2.10).

Test: `pipelines/orchestration/tests/test_ml_dags.py`, `test_registry.py`. Thiết kế, số đo:
[log T083](../../docs/log/2026-12-21-ml-dags-t083.md).

## Dựng lại số của báo cáo từ bản clone sạch (M6: T093)

```bash
uv sync --all-packages --frozen
# 1. nến của bản kéo 10/12/2026 (data_version sha256:f1b50df1…) → data/interim/dnse_bars_1d_stock.parquet
# 2. bảng feature bằng Spark → data/processed/ml_features
make build S=ml-features && make job J=ml-features
# 3. mốc, HAR-log, LightGBM; MLflow ghi vào file SQLite riêng
VNSTOCK__ML__TRACKING_URI=sqlite:///mlruns/tai_lap.db uv run python -m vnstock_ml.train challenger --work data/processed/tai_lap
```

- Đúng số khi bước 3 ra QLIKE test 0,629524 (`har`) và 0,583339 (`lgbm`) trong `data/processed/tai_lap/lgbm/lgbm_test.csv`.
  Lần dựng lại ngày 24/12/2026 trùng tuyệt đối ở mọi ô: [log](../../docs/log/2026-12-24-ml-reproduce-t093.md).
- Train trong image `vnstock/ml` (Linux) ra cùng bảng điểm tới 6 chữ số; dự báo lệch tương đối tối đa 1,3e-13. Thử với file SQLite thay cho
  server MLflow thì phải gắn một thư mục ghi được vào `/opt/vnstock/mlruns`, vì user của image không có quyền ghi ở đó.
- Bảng sàn theo ngày có sẵn trong `configs/ml/`. Trên bản nến này nó cho kết quả cổng kiểm trùng tuyệt đối với bảng do notebook
  EDA 06 sinh ra, là bảng dùng trong lần dựng lại nói trên ([log](../../docs/log/2026-12-24-ml-hnx-to-hose.md) mục 4).
- Bảng GARCH/GJR (50 mã) và phép xáo nhãn: thêm `train baselines --garch-top 50 --sanity --out <thư mục>`, cũng trùng tuyệt đối.
- Không bỏ bước 2. Tính feature bằng pandas (`VNSTOCK__ML__FEATURES__SOURCE=compute`) thì HAR-log vẫn trùng tới 3e-14, còn
  LightGBM chênh 4e-4 QLIKE, vì cây nhạy với sai khác ở bit cuối của đầu vào.
- DVC đang giữ bản kéo 23/12/2026 (`make data-pull`), không phải bản của báo cáo. Train trên bản đó thì khoảng test dời 9 phiên
  và ra khoảng 0,6258 / 0,5772; thứ tự mô hình không đổi. Bản 10/12 hỏi chủ khối ML, kiểm bằng `data_version` ở trên.

## Contract của khối ML (#57, ADR-0013 mục 3, 7–10)

Đã khai trong `contracts/`, code đọc/ghi theo đúng các file này (xem [data catalog](../../docs/02-data-layer/data-catalog.md)):

| Contract | Phiên bản | Vai trò | Task ghi |
|---|---|---|---|
| `gold.ml_features` | 1.1.0 | Feature store offline, một dòng/(mã, phiên, `feature_set_version`); train và predict cùng đọc | T080 (`vnstock_ml.features`) |
| `gold.price_predictions` | 1.1.0 | Bản `champion`/`fallback` + chấm bóng `challenger`; `score` = %/năm, thêm `sigma_1d`, `baseline_score`, lineage | T081 (`vnstock_ml.predict`) |
| `gold.sector_predictions` | 1.0.0 | Dự báo theo ngành: trung bình bản phát hành của các mã, một dòng/(ngành, ngày) | T081 (`vnstock_ml.predict`) |
| `gold.ml_monitoring` | 1.0.0 | Monitoring 5 lớp, dạng dài (một chỉ số/dòng), đẩy lên Kibana | T082 (`vnstock_ml.monitor`) |
| Luật `ml_band_breach` | alerts 1.2.0 | Cảnh báo giá vượt `2 · sigma_1d`; đang `enabled: false` | T085 (alert engine) |
| `/api/v1/predictions` | OpenAPI 1.2.0 | Tham số `model_alias`; mặc định trả bản phát hành của ngày mới nhất | DE |

Quality rule: `contracts/rules/quality/gold_ml_features.yaml`, `gold_price_predictions.yaml`, `gold_sector_predictions.yaml`.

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
