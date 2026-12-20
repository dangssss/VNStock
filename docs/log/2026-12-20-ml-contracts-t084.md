# Contract của khối ML: `gold.ml_features`, `gold.ml_monitoring`, `gold.price_predictions` 1.1.0 (M5: T084)

- **Ngày:** 20/12/2026
- **Kế hoạch:** T084 (Must, M5): mở sớm PR contract, chờ nhóm duyệt. Phụ thuộc T040.
- **Căn cứ:**
  - ADR-0003 (contract trước, code sau).
  - ADR-0013, phần Hệ quả: contract đi PR riêng, cần consumer duyệt. Gồm:
    - thêm `gold.ml_features`, `gold.ml_monitoring`;
    - `gold.price_predictions` 1.1.0;
    - đổi luật `ml_high_volatility` thành luật vượt dải `k · sigma_1d`.
  - ADR-0013 các mục 3 (feature store offline), 7 (batch scoring, fallback), 8 (lineage), 9 (monitoring), 10 (cảnh báo
    vượt dải).
  - `docs/team/working-agreement.md`:
    - PR đổi `contracts/` cần mọi role trong `consumers` duyệt;
    - mỗi PR không quá khoảng 400 dòng;
    - nhánh `contract/…`, commit loại `contract`.
  - [Log kiểm kê nối luồng chung](2026-12-17-ml-integration-gap.md) mục 5: T084 là bước 1 sau M4.
- **Mục đích:**
  - Chốt giao diện dữ liệu giữa khối ML và các role khác trước khi viết T080 (job Spark feature), T081 (predict),
    T082 (monitor).
  - PR contract cần thời gian duyệt, nên mở trước.

## 1. Thiết kế (ghi trước khi viết YAML)

### 1.1 Phạm vi

| File | Thay đổi | Version | Ai duyệt |
|---|---|---|---|
| `datasets/gold/ml_features.yaml` | mới | 1.0.0, `draft` | owner DS, CODEOWNERS |
| `rules/quality/gold_ml_features.yaml` | mới | 1.0.0 | owner DS |
| `datasets/gold/ml_monitoring.yaml` | mới | 1.0.0, `draft` | owner DS, consumer DE |
| `datasets/gold/price_predictions.yaml` | 7 field tuỳ chọn, `write_mode: merge`, upstream, làm rõ đơn vị `score` | 1.0.0 → 1.1.0 | owner DS, consumer DE, DA |
| `rules/quality/gold_price_predictions.yaml` | mới | 1.0.0 | owner DS |
| `rules/alerts/default.yaml` | `ml_high_volatility` → `ml_band_breach` (k = 2, vẫn tắt) | 1.1.0 → 1.2.0 | owner DA, consumer DE |
| `api/openapi.yaml` | `Prediction` thêm field tuỳ chọn; `/predictions` thêm tham số `model_alias` | 1.1.0 → 1.2.0 | DE-3, DA |
| `docs/02-data-layer/data-catalog.md` | sinh lại bằng `make catalog` | | |

**Ngoài phạm vi:**

- **Code chưa nằm trong PR này.** Gồm: job Spark của T080, `predict` của T081, `monitor` của T082, xử lý `ml_signal` trong
  alert engine của T085 (DE-3), và lọc `model_alias` trong API (DE-3).
- **Đưa nến chỉ số vào gold** là việc của DE (ADR-0013 phần Hệ quả).
- **`topics.yaml` không đổi.** Field mới đều tuỳ chọn, nên `ml.predictions.v1` vẫn tương thích, không cần topic `.v2`.

### 1.2 `gold.ml_features`

- **Hạt dữ liệu:** một dòng cho mỗi (mã, phiên) trên lưới phiên, tức lịch giao dịch × mã, từ phiên đầu của mã.
  - Ngày cả thị trường nghỉ không có dòng. Không `reindex` về lịch ngày liên tục rồi `ffill` (ADR-0013 mục 3).
  - Phiên mã không khớp lệnh vẫn có dòng: `r1` = 0, `range1` và `rel_tick` để trống, như lưới của `features/v1.py`.
  - Lịch sử hiện có khoảng 4,17 triệu dòng: HOSE 1.231.113, HNX 966.727, UPCoM 1.971.570 (đếm lúc chạy T068).
- **Cột:**
  - khoá `symbol`, `trade_date`, `feature_set_version`;
  - `in_universe`;
  - 19 feature đúng tên và thứ tự của `FEATURES_V1`;
  - `computed_at`.
- **Không đưa vào bảng:**
  - `sess`: số thứ tự phiên, tính lại được từ lịch giao dịch. Nếu lưu, nó sẽ đổi khi lịch được nối dài về trước.
  - Nhãn `y`: ADR-0013 mục 3 tách nhãn khỏi bảng feature, để không đọc nhầm tương lai.
- **Khoá chính** `[symbol, trade_date, feature_set_version]`. Partition theo `feature_set_version`. `write_mode: merge`.
  - Hai phiên bản feature cùng tồn tại được, khi so v1 với v2. Train chỉ đọc một partition.
  - Chạy lại một ngày không làm trùng dòng.
  - Không partition theo ngày: contract `gold.sector_volatility` ghi lại rằng partition theo ngày làm ra hàng nghìn file
    nhỏ.
- **Cột bắt buộc:** chỉ khoá, `in_universe`, `computed_at`. Feature được để trống, mỗi cột ghi lý do trong mô tả.
- **Đơn vị:** giữ như code.
  - Các cột biến động (`cc*`, `ewma`, `pk*`) là σ của log-lợi suất ngày, dạng tỉ lệ, không năm hoá.
  - Lý do: mô hình được train trên đúng thang này.
- **Upstream:** `gold.bars_1d`.
  - Sàn tại ngày t tạm lấy từ bảng gần đúng `ml_exchange_history_approx` (ADR-0013 mục 2), chờ bảng lịch sử sàn của DE.
  - Ghi chú vào mô tả của `ex_code`.
- **SLA:** freshness `P1D`, so với lịch giao dịch.

**Luật DQ** (`gold_ml_features`, chạy lúc ghi). Lỗi thì chặn ghi; predict thấy feature cũ thì chạy fallback (ADR-0013 mục 7).

Bằng chứng lấy từ panel T068 (399.068 dòng universe, `data_version` `sha256:f1b50df1…`, `panel_nan.csv`):

| Luật | Loại | Mức | Bằng chứng |
|---|---|---|---|
| khoá duy nhất | `unique` | error | |
| khoá và `in_universe` không trống | `not_null` | error | |
| dòng universe phải có 10 feature lõi (`cc5`, `cc20`, `cc60`, `ewma`, `vol_ratio`, `r1`, `ret5`, `ret20`, `vol_surp`, `log_adv`) | `expression` | error | 0 NaN ở 10 cột này trên 399.068 dòng universe. NaN chỉ có ở 9 cột kia, tối đa 0,055 % trừ `hit_*` |
| cột biến động, `range1`, `abs_pctb`, `rel_tick` ≥ 0 | `range` | error | đúng theo định nghĩa (căn, trị tuyệt đối, tỉ số dương); min quan sát = 0 |
| `hit_up`, `hit_dn` ∈ {0, 1} | `accepted_values` | error | |
| `ex_code` ∈ {0, 1, 2} hoặc trống | `accepted_values` | error | |
| `hit_up` trống khi và chỉ khi `ex_code` là UPCoM hoặc trống | `expression` | error | trên panel: tỉ lệ trống 0 % ở HOSE, HNX; 100 % ở UPCoM và ở mã không rõ sàn (log T068 mục 1.7) |
| mỗi phiên có ít nhất 150 mã universe | `row_count` | warn | 1.257 phiên của panel: nhỏ nhất 210, trung vị 309, lớn nhất 517 mã. Ngưỡng 150 thấp hơn mức nhỏ nhất từng thấy khoảng 30 % |
| phiên mới nhất không cũ hơn 1 phiên so với lịch | `freshness` | error | ADR-0013 mục 2: so với lịch giao dịch, không so với ngày lớn nhất trong dữ liệu |

### 1.3 `gold.ml_monitoring`

- **Dạng dài:** mỗi dòng là (ngày chạy, lớp, chỉ số, đối tượng).
  - Thêm chỉ số mới không đổi schema, nên không phải sửa contract.
- **Lớp:** theo 5 lớp của ADR-0013 mục 9: `system`, `data_quality`, `drift`, `performance`, `business`.
- **Đối tượng:** tên feature, `score`, alias model (`champion`, `challenger`, `fallback`, `naive`), task, hoặc `all`.
- **Ngưỡng và trạng thái:** mỗi dòng ghi `threshold_watch`, `threshold_alert` và `status` ∈ {ok, watch, alert, unknown}.
  - Với PSI, hai ngưỡng lấy từ `ml.governance.monitoring` (0,1 và 0,25), đúng giá trị model card đang in.
  - `status` là trạng thái thô của từng chỉ số. Luật "chỉ cảnh báo khi drift đi kèm hiệu năng xấu" thuộc logic của
    monitor (T082), không nằm trong contract.
- **Khoá** `[run_date, layer, metric, subject]`. `write_mode: merge`, không partition.
  - Ước khoảng 60 dòng mỗi ngày: 20 PSI, khoảng 20 chỉ số DQ, 6 chỉ số hiệu năng, vài chỉ số hệ thống và nghiệp vụ.
- **Phục vụ:** Elasticsearch index `vnstock-ml-monitoring`, để vẽ trên Kibana (ADR-0013 mục 9).
- **Consumer:** DE, vì ES sink và kênh `#stock-ops` thuộc DE.

### 1.4 `gold.price_predictions` 1.1.0

**Field mới** (đều tuỳ chọn, theo ADR-0013 mục 7–8):

| Field | Kiểu | Nghĩa |
|---|---|---|
| `model_alias` | string | `champion`, `challenger` (chấm bóng) hoặc `fallback` |
| `sigma_1d` | double | σ̂ ngày mà mô hình dự báo cho H phiên tới. Luật vượt dải dùng cột này |
| `baseline_score` | double, % | `cc20 × √252 × 100` tại `feature_date`. Đây là mốc naive của M3, cùng cách tính với fallback |
| `score_rank` | double, 0–1 | phân vị của `score` trong cùng ngày và cùng alias |
| `feature_date` | date | phiên của feature dùng để chấm, ≤ `prediction_date` |
| `feature_set_version` | string | phiên bản feature |
| `run_id` | string | MLflow run của model. Trống khi dùng fallback |

**Field cũ và chỗ khác:**

- **`score` khi `target` = volatility:** `σ̂ × √252 × 100` (%/năm), cùng hệ số năm hoá với metric `volatility_20d`.
  - Mô tả cũ ("giá trị dự báo / xác suất") không ghi đơn vị.
  - **Đây là làm rõ, không phải đổi nghĩa.** Bằng chứng:
    - Chưa có producer: `pipelines/ml/predict` chưa có.
    - Chưa có bản ghi: API trả ghi chú "chưa có dự báo (pipelines/ml chưa publish)".
    - Luật duy nhất đọc `score` (`ml_high_volatility`, ngưỡng 0,8) đang tắt và được thay ở PR này.
  - Vì vậy xếp MINOR. PR vẫn xin DE, DA duyệt như với một thay đổi lớn.
- **`baseline_score` dùng `cc20`, không dùng metric `volatility_20d`.**
  - `volatility_20d` là `stddev_samp` trên 20 dòng nến. Nó trừ trung bình, và bỏ qua phiên mã không khớp lệnh.
  - `cc20` là RMS của 20 phiên trên lưới phiên, trung bình 0, giống cách tính nhãn và đúng là dự báo naive mà model được
    so.
  - Mô tả cột ghi rõ khác biệt này.
- **`write_mode: append` → `merge`** (ADR-0013 phần Hệ quả): chạy lại predict cùng ngày không làm trùng dòng.
- **Khoá chính giữ nguyên** `[symbol, prediction_date, model_version]`.
  - Champion và challenger khác version.
  - Fallback ghi `model_version = fallback`.
  - Không đổi khoá nên không phải thay đổi lớn.
- **Upstream:** `[gold.ml_features]`. Predict và fallback cùng đọc bảng feature (ADR-0013 mục 3, 7).

**Luật DQ** (`gold_price_predictions`, chạy lúc ghi). Lỗi thì producer chấm lại bằng fallback.

| Luật | Mức | Bằng chứng |
|---|---|---|
| khoá duy nhất; cột bắt buộc không trống | error | |
| `score` trong [1,58; 400] %/năm | error | Cận dưới = sàn nhãn 0,001 × √252 × 100. Cận trên 400 % ứng với σ̂ ngày 0,25, trên mức nhãn lớn nhất của panel (0,2214, tức 351 %). σ̂ của LightGBM trên 69.381 ô nằm trong 9,3–108,3 % |
| `score` = `sigma_1d × √252 × 100` (sai số tương đối 1e−6) khi có `sigma_1d` | error | hai cột phải cùng một dự báo |
| `model_alias` ∈ {champion, challenger, fallback} | error | |
| `score_rank` trong [0; 1] | error | |
| `feature_date` ≤ `prediction_date` | error | point-in-time |
| mỗi ngày ít nhất 150 mã có alias champion hoặc fallback | warn | như luật universe ở mục 1.2 |

### 1.5 Luật cảnh báo `ml_band_breach`

- **Luật cũ** `ml_high_volatility` (ngưỡng `score` ≥ 0,8, đang tắt) không bao giờ kích hoạt.
  - `score` là biến động: theo ADR-0013 phần Bối cảnh, std ngày khoảng 0,01–0,03; năm hoá thì khoảng 10–100 %.
- **Luật mới:** `|giá khớp / tham chiếu − 1| > threshold × sigma_1d`, với `threshold` = k = 2 (ADR-0013 mục 10).
  - `sigma_1d` lấy từ bản champion hoặc fallback trong `serving_batch.predictions`.
  - Vẫn `enabled: false` cho tới khi có T081 (predict) và T085 (alert engine).
- **Ước tần suất:**
  - Nếu lợi suất ngày xấp xỉ phân phối chuẩn với σ đúng, |r| > 2σ ở khoảng 4,6 % số phiên mỗi mã.
  - Đuôi dày thì nhiều hơn. Số thật đo sau T085, qua chỉ số `n_ml_signal` của `gold.ml_monitoring`.
- **Đổi tên** để luật mới không mang nghĩa cũ.
  - Luật cũ chưa từng bật, nên không có ghi đè nào trong `app.watchlists` theo tên này.
  - Xếp MINOR (1.2.0). Owner DA và consumer DE duyệt.

### 1.6 API

- **`Prediction`** thêm 7 field tuỳ chọn như mục 1.4.
- **`/api/v1/predictions`** thêm tham số `model_alias`.
  - Không truyền thì trả bản phát hành trong ngày: `champion`, hoặc `fallback` nếu champion lỗi (ADR-0013 mục 8: API mặc
    định chỉ trả bản champion).
  - Truyền `challenger` thì trả bản chấm bóng.
- **Code lọc** trong `services/api` do DE-3 viết sau khi PR được duyệt.

### 1.7 Kiểm tra

- `make contracts`: schema và tham chiếu chéo.
- Test của `vnstock-common`.
- `make catalog`.
- Test phía ML, nằm ở nhánh ML, không nằm trong PR contract. Contract phải khớp code ở các điểm:
  - tên và thứ tự 19 feature;
  - mã `ex_code`;
  - alias của registry;
  - định dạng `feature_set_version`;
  - cận của `score` chứa sàn nhãn.
  - Thứ tự merge: PR contract trước, nhánh ML sau, để test này không đỏ trên `main`.

## 2. Kết quả

- **`make contracts`:** 41 contract, 0 lỗi.
  - Trước T084 là 37. Thêm 2 dataset và 2 bộ luật DQ.
  - Lần chạy đầu báo 2 lỗi cú pháp: block scalar `>-` nằm trong mapping dạng `{…}`. Đã đổi các field đó sang dạng block.
- **Test:**
  - `libs/vnstock-common`, `services/api`, `pipelines/speed`: 80 đạt, 1 bỏ qua (test Spark streaming, máy không có
    pyspark).
  - `pipelines/speed/tests/test_alerts.py` đổi một dòng: assert luật ML đang tắt không được biên dịch, theo tên mới
    `ml_band_breach`. Với tên cũ, test vẫn qua nhưng không còn kiểm gì.
- **Test phía ML** `tests/unit/test_contracts_ml.py`: 4 đạt.
  - Cột của `gold.ml_features` đúng thứ tự `symbol, trade_date, feature_set_version, in_universe` + 19 feature +
    `computed_at`.
  - `ex_code` ∈ {0, 1, 2} khớp `EX_CODE`.
  - Một dòng feature với `feature_set_version` hiện tại (`v1-01f8bd04`) qua `record_errors`.
  - Alias khớp `tracking.conventions.ALIASES` cộng `fallback`.
  - Sàn nhãn năm hoá (1,587 %) nằm trong cận của `score`.
- **`make catalog`:** thêm 2 dòng, sửa 1 dòng trong `data-catalog.md`.
- **pre-commit** trên các file đổi: qua, gồm hook `validate contracts`.

## 3. PR contract

- **Nhánh:** `contract/ml-t084`, tạo từ `origin/main`, không lấy từ nhánh ML. Lý do: PR chỉ được chứa contract.
- **Các file trong PR:**
  - 7 file trong `contracts/`;
  - `docs/02-data-layer/data-catalog.md`;
  - một dòng của `pipelines/speed/tests/test_alerts.py`.
  - Tổng khoảng 265 dòng, dưới mức 400 của working agreement.
- **Không đưa vào PR:** log này và test phía ML. Hai file đó đi cùng nhánh ML, merge sau PR contract.
- **Người duyệt:**
  - owner DS;
  - consumer DE và DA, theo `consumers` của từng file (`price_predictions`, `ml_monitoring`, luật cảnh báo, OpenAPI);
  - CODEOWNERS của `contracts/`.
- **Quy trình** (README của `contracts/`): issue "Contract change", rồi PR sửa YAML. Code chỉ viết sau khi PR được duyệt
  (T080–T082 phía DS; lọc `model_alias` trong API và xử lý `ml_signal` phía DE-3).
- **Trạng thái 20/12/2026:** đã soạn xong ở local. Chờ chủ task đồng ý trước khi tạo nhánh, push và mở issue, PR.
- **Đã mở (20/12/2026, chủ task đồng ý):**
  - Issue [sonkd/VNStock#56](https://github.com/sonkd/VNStock/issues/56).
  - PR [sonkd/VNStock#57](https://github.com/sonkd/VNStock/pull/57): nhánh `contract/ml-t084`, commit `b1cf7b9`, 9 file,
    +248/−16 dòng.
  - Trước khi commit đã kiểm lại trong worktree của nhánh: 41 contract, 0 lỗi; catalog khớp contract của nhánh.
  - Nhãn `contract` mà template issue dùng chưa có trên repo, nên issue không gắn nhãn. Không tự tạo nhãn mới.
- **Đã merge (20/12/2026, 12:55 UTC):**
  - sonkd merge PR theo kiểu squash, commit `ecbda68` trên `main`. CI 3/3 xanh. Issue #56 tự đóng; nhánh
    `contract/ml-t084` trên GitHub tự xoá.
  - Trên PR không có review Approve nào được ghi lại: chủ repo merge thẳng.
  - Đã kiểm sau khi fetch: 9 file trên `main` giống hệt nhánh contract và bản trong working tree của nhánh ML.
  - Còn lại phía ML: log này và `tests/unit/test_contracts_ml.py` commit cùng nhánh ML. Trước khi commit phải merge
    `origin/main` vào nhánh ML.
