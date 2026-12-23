# T080 — Job Spark ghi `gold.ml_features`; train, predict, monitor cùng đọc bảng

- **Task:** T080 (M5, Should, 6 giờ, phụ thuộc T040). Tiêu chí nghiệm thu trong kế hoạch: test C11, Spark lệch bản pandas
  ≤ 1e-9.
- **Yêu cầu gốc:**
  - ADR-0013 mục 3: `gold.ml_features` tính bằng Spark (Window theo `symbol`, sắp theo `trade_date`); train và predict cùng
    đọc bảng này, để chỉ có một logic feature. Nhãn tính riêng, không nằm trong bảng.
  - ADR-0013 bảng phương án: phương án "pandas trong train/predict" bị loại vì hai đường tính dễ lệch nhau.
  - Log T082 mục 2.4: `ret5`, `ret20` tính bằng tổng trượt của pandas, tổng đúng bằng 0 lại ra ±1e-17. Log T083 mục 2.3: vì
    vậy 2/235 dự báo LightGBM khác nhau giữa máy DS và container.
  - Notebook MLOps tham chiếu §15 (feature store offline), §42 (một logic feature cho train và serving).
- **Phạm vi, do chủ khối ML chọn ngày 22/12/2026:**
  1. sửa tổng trượt `ret5`/`ret20` ngay, đổi `feature_set_version`, đăng ký lại model trên registry dev;
  2. làm luôn việc chuyển train, predict, monitor sang đọc bảng, thay vì để thành task riêng.

## 1. Thiết kế (ghi trước khi code)

### 1.1 Số đo nền: pandas trên toàn bộ bản kéo dev

| Bước | Kết quả |
|---|---|
| DQ gate (`load_checked_bars`) | 8,4 giây; 3.516.669 nến, 1.513 mã, lịch 3.677 phiên (20/03/2012–10/12/2026); RSS 982 MiB |
| Lưới + universe + 19 feature | 12,4 giây; 4.171.792 dòng; RSS đỉnh 2.204 MiB |
| Mã được kéo dài tới phiên cuối (nến cuối nằm trong 20 phiên trước đó) | 492 |
| `ret5`: ô có 0 < \|x\| < 1e-12 | 227.267 (ô đúng bằng 0: 928.404) |
| `ret20`: ô có 0 < \|x\| < 1e-12 | 175.150 (ô đúng bằng 0: 475.291) |

### 1.2 Phần nào chạy trên Spark

| Bước | Chạy bằng | Lý do |
|---|---|---|
| DQ gate | pandas, không đổi, chạy trong driver của job Spark | Là điểm dừng: fail thì không ghi gì. Có luật xét nhiều mã cùng lúc (ngày có ≥ 3 ca vượt biên độ lẻ loi) và luật ghép cặp bước nhảy cách nhau tới 250 phiên. Chuyển sang Spark là một bài so khớp riêng, trong khi gate chỉ mất 8,4 giây |
| Lưới phiên, universe, 19 feature | Spark, Window `partitionBy(symbol).orderBy(sess)` | Phần ADR-0013 yêu cầu; tính lại toàn lịch sử mỗi lần (batch layer của Lambda) |
| Nhãn | pandas, phía người đọc, từ cột `r1` của bảng | ADR: nhãn không nằm trong bảng feature |

- Job: `python -m vnstock_ml.features.job` trong image `vnstock/spark`. Driver chạy gate, ghi nến đã qua gate ra một file
  Parquet tạm, Spark đọc file đó.
  - Vì sao không `createDataFrame` từ pandas: Spark đọc file như mọi job batch khác, và driver nhả được 1 GB của pandas
    trước khi tính.

### 1.3 Cách tính từng feature trong Spark, và mức khớp mong đợi

- **Tổng và trung bình cửa sổ:** `ret5`, `ret20`, `cc5/20/60`, `pk5/20`, MA20, `traded20`.
  - Spark tính lại từng khung từ đầu, theo thứ tự dòng cũ → mới (`SlidingWindowFunctionFrame`). Bản pandas đổi sang cộng
    đúng thứ tự đó (cộng các cột dịch, thay cho `rolling().sum()`).
  - Hai bên làm đúng cùng các phép cộng, nên mong đợi trùng tới từng bit.
  - Riêng `ret5`/`ret20`: cộng theo thứ tự vẫn không cho đúng 0 khi giá quay về mức cũ (mục 1.4). Cả hai bản đưa
    \|tổng\| < 1e-12 về đúng 0, cùng một phép so nên vẫn trùng từng bit.
- **Trung vị** (`adv20`, trung vị GTGD trong `vol_surp`): `percentile(x, 0.5)` của Spark cho 0,5·a + 0,5·b, pandas cho
  (a + b)/2; nhân với 0,5 là phép chính xác, nên hai cách bằng nhau. Mong đợi trùng tới từng bit.
- **Độ lệch chuẩn** (Bollinger): thiết kế ban đầu là `stddev_samp` (Welford) so với `rolling().std()`, mong đợi lệch
  tương đối ~1e-12. Lần so C11 đầu tiên bác bỏ mong đợi này (mục 2.3), nên cả hai bản đổi sang tính từ hai tổng có thứ
  tự Σx, Σx² (mục 1.4, phần 3).
- **EWMA:** Spark không có phép đệ quy. Dùng dạng đóng `σ²_t = λ^t · (x_0 + (1 − λ) Σ_{k=1..t} λ^{−k} x_k)`, với k đếm từ
  phiên đầu của mã. Mong đợi lệch tương đối ≤ 1e-12.
  - Giới hạn: λ^{−k} tràn số thực khi k ≈ 11.450 (lịch hiện có 3.677 phiên). Job dừng với thông báo rõ nếu k > 10.000.
- **log, so sánh ngưỡng:**
  - `log` của Java và numpy có thể lệch 1 ulp.
  - Ngưỡng trần/sàn `log1p(biên độ) ± dung sai` tính sẵn bằng numpy rồi truyền vào làm hằng số, nên phép so sánh giống
    hệt bản pandas.
- **Cờ và universe:** `in_universe`, `hit_up/hit_dn`, `ex_code` phải trùng tuyệt đối, vì chúng quyết định dòng nào được
  chấm.
- **Phép chia:** Spark 4 bật ANSI (chia 0 là lỗi). Mọi phép chia có chặn mẫu số như bản pandas, hoặc trả trống.

### 1.4 Sửa `ret5`/`ret20`, và mã phiên bản feature

- Giả thuyết ban đầu (log T082 mục 2.4): `rolling().sum()` cộng giá trị mới rồi trừ giá trị cũ, nên sai số làm tròn dồn.
- Đo lại ngày 22/12 trên toàn bộ bản kéo dev: chỉ đổi sang cộng theo thứ tự cố định thì số ô `ret5` có 0 < \|x\| < 1e-12
  chỉ giảm từ 227.267 xuống 226.766.
  - Kết luận: nguyên nhân chính không nằm ở cách cộng trừ của `rolling`. Mỗi log-lợi suất đã bị làm tròn, nên
    log(b/a) + log(c/b) + … + log(a/e) không đúng bằng 0, cộng theo thứ tự nào cũng vậy.
- Cách sửa, hai phần:
  1. Mọi tổng và trung bình cửa sổ ở bản pandas cộng theo thứ tự cố định như Spark (mục 1.3). Mục đích: hai bản trùng
     từng bit, không phải để khử phần dư.
  2. `ret5`, `ret20`: \|tổng\| < 1e-12 đưa về đúng 0 (tham số `ret_zero_tol`).
     - Vì sao 1e-12: giá là số nguyên đồng và dưới ~1 triệu đồng, nên tổng thật khác 0 nhỏ nhất cỡ log(1 + 1/10⁶) ≈ 1e-6.
       Phần dư làm tròn cỡ vài ε (1e-17–1e-15). Ngưỡng 1e-12 cách cả hai nhiều bậc độ lớn.
- Kết quả trên toàn bộ bản kéo dev (4.171.792 dòng):

  | Cột | Ô dư 0 < \|x\| < 1e-12 (cũ → mới) | Ô đúng bằng 0 (cũ → mới) |
  |---|---|---|
  | `ret5` | 227.267 → 0 | 928.404 → 1.155.671 |
  | `ret20` | 175.150 → 0 | 475.291 → 650.441 |

  - `in_universe`, `adv20`, `traded20` không đổi một ô. Không feature nào đổi chỗ NaN.
  - Các feature khác chỉ đổi ở các bit cuối: lệch bản cũ lớn nhất `vol_ratio` 2,9e-12; `cc5` 3,4e-14; `pk5` 1,0e-14;
    `ret5`/`ret20` (ngoài các ô dư) 8,9e-16.
- Phần 3, thêm sau lần so C11 đầu tiên (mục 2.3): độ lệch chuẩn Bollinger tính bằng
  √((c·Σx² − (Σx)²) / (c·(c − 1))) từ hai tổng có thứ tự, ở cả pandas (`grid.window_std`) lẫn Spark.
  - Bằng chứng: giá lớn nhất 1.358.700 đồng, c·Σx² lớn nhất 5,55e14 < 2^53 ≈ 9,0e15. Giá là số nguyên đồng (gate ép
    `int64`), nên tử số là số nguyên tính đúng tuyệt đối. Chỉ phép chia và phép căn làm tròn, mỗi phép một lần, và hai
    máy làm tròn giống nhau theo IEEE 754.
  - So với bản cũ: `rolling().std()` để lại độ lệch chuẩn khác 0 (tới 0,0046 đồng) ở 24.459/274.652 cửa sổ giá đứng
    yên. Ở các cửa sổ đó `abs_pctb` ra số vô nghĩa (≤ 3,7e-8) thay vì để trống. Ở cửa sổ khác, độ lệch chuẩn trôi tới
    2,0e-7 tương đối. Bản mới để trống đúng 24.368 ô `abs_pctb` đó; ô khác lệch bản cũ ≤ 2,2e-7.
- `PARAMS` thêm `"window_sum": "ordered"`, `"ret_zero_tol": 1e-12`, `"rolling_std": "sums"`, nên `feature_set_version`
  đổi: `v1-01f8bd04` → `v1-4c9e186d` (bản trung gian chưa có phần 3: `v1-e7576729`, không đăng ký model nào).
  - `predict` so mã này với tag của model và chỉ chấm khi trùng (`check_fsv`). Vì vậy phải đăng ký lại cả champion
    (HAR) và challenger (LightGBM) trên registry dev.
  - HAR không dùng `ret5`/`ret20`. `cc5/20/60` chỉ có thể đổi ở bit cuối, nên hệ số và QLIKE của HAR phải gần như không đổi
    (mục 1.9, kỳ vọng 5).

### 1.5 Bảng `gold.ml_features`: contract 1.0.0 → 1.1.0

| Thay đổi | Lý do |
|---|---|
| Thêm `is_traded` | Nhãn và đếm phiên khớp phía người đọc |
| Thêm `label_excluded` = `bad_return` hoặc `is_jump` tại phiên t | Nhãn bỏ cửa sổ chứa lợi suất lỗi (labels.py) |
| Thêm `after_last_bar` | Dòng kéo từ nến cuối của mã tới phiên cuối của bảng (≤ 20 phiên): mã nghỉ đúng phiên cuối vẫn được chấm (T081). Train bỏ các dòng này, nên panel train y như trước |
| Thêm `source_data_version` | `data_version` của nến job đã đọc: người đọc ghi lại đúng giá trị như trước khi có bảng |
| `write_mode: merge` → `overwrite` theo partition `feature_set_version` | Mỗi lần chạy tính lại toàn lịch sử. Ghi đè partition là một commit Delta, nên người đọc không thấy bảng ghi dở, và version Delta là snapshot đọc lại được |

- Đổi nhỏ (minor): chỉ thêm cột. Contract còn `status: draft`, chưa có consumer khai.

### 1.6 Người đọc bảng

- Module mới `vnstock_ml.features.store`, hàm đọc bảng ra đúng khung dữ liệu mà ba người đọc đang dùng: `symbol, sess,
  trade_date, in_universe`, 19 feature, `y`, `r_use`, cùng lịch phiên.
  - **Lịch:** các phiên có trong bảng. Mã nào cũng có dòng ở mọi phiên giữa nến đầu và nến cuối, nên tập phiên của bảng
    chính là lịch của gate.
  - **Nhãn:** `make_labels` cũ, trên `r2 = r1²`, `is_traded`, `label_excluded`. `r1` và `r_use` của gate cùng được làm
    tròn ở một chỗ, nên `r1²` trùng từng bit với `r2` cũ.
  - **`r_use`:** chỉ GARCH dùng, và luôn qua `fillna(0)`, tức là đúng `r1`.
- **train:** bỏ dòng `after_last_bar`. Riêng phần ablation (feature ứng viên T062) vẫn tính bằng pandas, vì cần các cột của
  lưới không có trong bảng.
- **predict, monitor:** giữ dòng `after_last_bar`, như hiện nay.
  - Kiểm độ tươi: phiên cuối của bảng so với lịch giao dịch tại `asof`, cùng hàm `check_freshness` với gate.
  - Chấm bù một ngày cũ vẫn đọc bảng mới nhất. Mã đã ngừng giao dịch quá 20 phiên trước phiên cuối thì không còn dòng kéo
    dài ở ngày cũ đó. Đây là khác biệt duy nhất so với cách cũ; tác động sẽ đo ở mục 2.
- Cấu hình `ml.features.source`:
  - `table`: mặc định ở mọi môi trường.
  - `compute`: bản pandas, dùng cho parity, ablation và test.
- Vị trí bảng:
  - staging/prod: dataset `gold.ml_features` trên lake.
  - dev: thư mục Delta `data/processed/ml_features`. Job Spark trên máy DS ghi vào đó qua volume, train trên host đọc bằng
    delta-rs.

### 1.7 DAG

- `vnstock_ml_daily`: `is_trading_day` → **`ml_features`** → `predict` → `monitor`. `ml_features` chạy gate với `--asof`
  của phiên; gate fail thì dừng trước predict, như trước.
- `vnstock_ml_training`: **`ml_features`** → `train_challenger`. Train Chủ nhật không phụ thuộc việc DAG hằng ngày thứ
  Sáu có chạy hay không.
- Trần RAM và thời gian: đặt theo số đo ở mục 2.

### 1.8 Registry dev sau khi đổi mã feature

- Train lại trên bảng: các mốc (gồm HAR), rồi LightGBM.
- HAR: đăng ký, qua cổng, promote lên `@champion` theo đúng luồng T072 (dev: ghi chú thay cho PR).
- LightGBM: đăng ký thành `@challenger`.
- Version cũ v1, v2 chuyển `retired`. MLflow ghi `feature_set_version` cũ, nên vẫn đối chiếu được.

### 1.9 Kỳ vọng ghi trước khi chạy

| # | Kỳ vọng | Kiểm bằng |
|---|---|---|
| 1 | Spark và pandas mới khớp: tổng, trung bình, trung vị, cờ, `in_universe` trùng từng bit; log, EWMA, độ lệch chuẩn lệch ≤ 1e-9 (mong đợi ~1e-12 tương đối) | So toàn bộ 4,17 triệu dòng, không chỉ 20 mã |
| 2 | Bảng không còn ô `ret5`/`ret20` có 0 < \|x\| < 1e-12 | Đếm trên bảng |
| 3 | Panel train đọc từ bảng trùng panel tính bằng pandas mới | So từng ô |
| 4 | QLIKE phần chấm của LightGBM sau khi sửa nằm trong 0,583 ± 0,002 (container 0,5833, v2 0,5844) | Run MLflow |
| 5 | HAR champion: hệ số và QLIKE lệch bản cũ ≤ 1e-12 tương đối | So run cũ và mới |
| 6 | Job Spark < 5 phút, RAM container < 4 GB trên toàn bộ dữ liệu | Đo trong container |
| 7 | Predict qua bảng trên máy DS và trong container cho dự báo trùng nhau (hết 2/235 mã lệch của T083) | So hai lần chạy |

## 2. Kết quả (22/12/2026)

- Máy: laptop DS, Docker Desktop. Job Spark chạy trong image `vnstock/spark:dev` (Spark 4.2, Java 17, `local[2]`), code
  mới mount đè lên site-packages vì image chưa build lại. Train, predict, monitor chạy trên host (`.venv`).
- Dữ liệu: bản kéo dev, `data_version` `sha256:f1b50df1…`, cùng bản với mọi run M3–M4. 3.516.669 nến, 1.513 mã, lịch
  3.677 phiên (20/03/2012–10/12/2026).
- RAM container đo hai cách, mỗi 2–3 giây một mẫu:
  - `docker stats` (gồm cả page cache của file đang ghi);
  - `anon` trong `memory.stat` của cgroup: heap JVM cộng pandas, là phần thật sự gây OOM.

### 2.1 Tự kiểm trên dữ liệu dựng (`job self-check`)

- Dữ liệu: 6 mã × 220 phiên, 1.310 dòng, dựng để có đủ các ca biên:

  | Ca | Số dòng |
  |---|---|
  | Chạm trần / chạm sàn (`hit_up` / `hit_dn`) | 2 / 1 |
  | Ba sàn HOSE, HNX, UPCoM (`ex_code` 0, 1, 2); UPCoM không có cờ trần/sàn | có đủ |
  | Mã dừng sớm 4 phiên (`after_last_bar`) | 4 |
  | 30 phiên giá đứng yên: độ lệch chuẩn bằng 0, `abs_pctb` để trống | 26 |
  | Bước nhảy +40 % bị loại khỏi nhãn (`label_excluded`) | 1 |
  | Tổng log-lợi suất bằng đúng 0 | 98 |
  | `in_universe` | 904 |

- Kết quả: đạt. 18,3 giây trong job, container đỉnh 1.012 MiB.
- Trùng từng bit ở mọi cột trừ 7 cột có log hoặc EWMA:

  | Cột | Số ô khác | Lệch tuyệt đối lớn nhất |
  |---|---|---|
  | `ewma` | 759 | 1,4e-17 |
  | `pk5`, `pk20`, `range1` | 8, 5, 6 | ≤ 6,9e-18 |
  | `vol_ratio` | 30 | 8,9e-16 |
  | `vol_surp` | 76 | 1,1e-16 |
  | `log_adv` | 110 | 2,2e-16 |

### 2.2 Ghi bảng trên toàn bộ bản kéo dev (`job build`)

| Lần | `feature_set_version` | Heap driver | Gate | Spark | Tổng | Container đỉnh (`docker stats`) | `anon` đỉnh | RSS Python |
|---|---|---|---|---|---|---|---|---|
| 1 | `v1-e7576729` | 2g | 9,2 s | 75 s | 145 s | 3.059 MiB / trần 3 GiB | chưa đo | 2.185 MiB |
| 2 | `v1-4c9e186d` | 1536m | 7,4 s | 65,9 s | 140,7 s | 3.010 MiB / 3 GiB | chưa đo | 2.170 MiB |
| 3 | `v1-4c9e186d` | 1536m | 7,9 s | 66,0 s | 135,1 s | 3.022 MiB / 3 GiB | **2.878 MiB** | 2.174 MiB |

- Cả ba lần: exit 0, không OOM. 4.171.792 dòng, 235 mã universe ở phiên cuối (10/12/2026).
- Gate cảnh báo `enough_universe` (warn, không chặn): 1.442/3.618 phiên có dưới 150 mã universe, phần lớn là các năm
  đầu. Giống hệt gate của train trước đây, vì cùng luật và cùng dữ liệu.
- Bảng Delta sau lần 3: version 2. Mỗi lần ghi khoảng 338 MiB. File cũ của partition bị ghi đè còn nằm lại tới khi
  VACUUM.
  - Trên lake, job `compact` (DAG `vnstock_lake_maintenance`, thứ Bảy) đã OPTIMIZE + VACUUM 7 ngày mọi dataset
    `hdfs-delta` khai trong contracts, nên gồm cả `gold.ml_features`. Không cần thêm bước dọn trong job.
  - Ở dev (thư mục cục bộ) không có job `compact`, nên file cũ chỉ mất khi VACUUM tay. Thư mục còn cả partition
    `v1-e7576729` của lần 1 (338 MiB); người đọc lọc theo mã bộ feature nên không đọc tới.

### 2.3 C11 lần 1: trượt ở `abs_pctb`

- Bảng lần 1 (`v1-e7576729`) so với pandas trên toàn bộ 4.171.792 dòng, 1.513 mã: 21/22 cột đạt. Riêng `abs_pctb` có
  24.368 ô NaN khác chỗ; lệch lớn nhất ở các ô còn lại là 2,2e-7. Container 4 GiB, đỉnh 4.094 MiB, 62 giây.
- Tìm nguyên nhân (script đo riêng trên cùng bản nến):
  - 274.652 cửa sổ 20 phiên có giá đứng yên. Ở 24.459 cửa sổ trong số đó, `rolling().std()` của pandas vẫn trả độ lệch
    chuẩn khác 0 (lớn nhất 0,0046 đồng). Ví dụ: ABI ngày 04/09/2013, giá 1.450 đồng.
  - Nguyên nhân: pandas cập nhật phương sai trượt bằng cách cộng phần tử mới, trừ phần tử cũ, nên sai số làm tròn dồn
    qua cả chuỗi. Spark tính lại từng cửa sổ nên ra 0 đúng.
  - Hệ quả trên feature: ở các cửa sổ này, bản pandas cho `abs_pctb` là một số nhỏ vô nghĩa (≤ 3,7e-8) thay vì để
    trống. Ở các cửa sổ khác, độ lệch chuẩn của pandas trôi tới 2,0e-7 tương đối.
- Quyết định: không nới dung sai C11, mà sửa cách tính ở cả hai bên (mục 1.4, phần 3).
  - Vì sao: lỗi nằm ở bản pandas (đang dùng để train), không nằm ở Spark. Nới dung sai sẽ giữ lại lỗi đó.
  - Để làm gì: hai bên trùng từng bit; cửa sổ đứng yên để trống đúng như thiết kế của `abs_pctb` (log M2).

### 2.4 C11 lần 2: đạt

Bảng `v1-4c9e186d` (version 1) so với pandas, toàn bộ 4.171.792 dòng, 1.513 mã, cùng `data_version`:

| Cột | Ô NaN khác chỗ | Ô khác | Lệch tuyệt đối lớn nhất | Lệch tương đối lớn nhất |
|---|---|---|---|---|
| `in_universe`, `after_last_bar`, `hit_up`, `hit_dn`, `ex_code` | 0 | 0 | 0 | 0 |
| `cc5`, `cc20`, `cc60`, `r1`, `ret5`, `ret20`, `dist_ma20`, `abs_pctb`, `rel_tick`, `y` | 0 | 0 | 0 | 0 |
| `ewma` | 0 | 2.329.988 | 1,1e-16 | 2,1e-15 |
| `pk5` / `pk20` | 0 | 51.738 / 53.541 | 5,6e-17 | 5,6e-16 |
| `range1` | 0 | 37.197 | 2,2e-16 | 2,2e-16 |
| `vol_ratio` | 0 | 217.243 | 1,8e-15 | 2,5e-10 |
| `vol_surp` | 0 | 215.167 | 1,8e-15 | 2,2e-16 |
| `log_adv` | 0 | 123.349 | 8,9e-16 | 2,2e-16 |

- Luật C11 (`job.verdict`): không ô NaN khác chỗ; cột cờ và universe không ô nào khác; mọi cột lệch tuyệt đối ≤ 1e-9.
  Kết quả: **đạt, không cột nào trượt.** Lệch lớn nhất 1,8e-15, dưới ngưỡng 5,6 triệu lần.
- Các ô còn khác đều có `log` (Java so với numpy, lệch 1 ulp) hoặc EWMA dạng đóng. Lệch tương đối 2,5e-10 của
  `vol_ratio` nằm ở các ô giá trị rất gần 0; lệch tuyệt đối vẫn là 1,8e-15.
- Tiêu chí của kế hoạch là "20 mã". Phép so ở đây chạy trên cả 1.513 mã, vì chạy toàn bộ chỉ mất khoảng 1 phút.

### 2.5 Người đọc bảng

- **Panel train** (kỳ vọng 3): đọc bảng với `training=True`, so với pandas mới trên lưới không kéo dài.
  - 4.169.410 dòng mỗi bên, cùng lịch phiên. Bảng có 4.171.792 dòng; 2.382 dòng `after_last_bar` bị bỏ, khớp đúng hiệu
    số.
  - `y` trùng từng bit (4.155.335 nhãn hữu hạn); `r_use` trùng sau `fillna(0)` như GARCH dùng.
  - Các cột còn khác giống hệt mục 2.4 (do `log` và EWMA, ≤ 1,8e-15). Đọc bảng mất 54,7 giây gồm cả tính lại bằng pandas
    để so.
- **Predict** trên host, `--asof 2026-12-10`, sink Parquet ra thư mục tạm: exit 0, 10 giây.
  - Manifest ghi `features_table: delta:gold.ml_features@v2`, `feature_set_version: v1-4c9e186d`, cùng `data_version`
    với bảng. 741 phiên được đọc, 235 mã universe, luật `universe_core_features` đạt.
  - Phát hành **fallback** `naive_cc20`. Đúng như thiết kế: cả `@champion` v1 và `@challenger` v2 còn mang
    `feature_set_version` `v1-01f8bd04`, nên `check_fsv` loại cả hai (T081). Hết khi đăng ký lại (mục 2.8).
- **Monitor** trên host, `--no-notify`: exit 0, 10 giây. Drift 16 ok, 3 watch, 1 alert, gần như số của T082 (log T082:
  `ret5` 0,146, `abs_pctb` 0,157, `vol_surp` 0,174, `ret20` 0,398).
  - Lần này `ret5` 0,1463, `abs_pctb` 0,1569, `vol_surp` 0,1735, `ret20` 0,3927. `ret20` giảm 0,005. Chưa tách riêng
    nguyên nhân; khả năng cao là 175.150 ô dư ±1e-17 nay bằng đúng 0 nên rơi vào cùng một bin.
- **Chấm bù ngày cũ** (khác biệt duy nhất so với cách cũ, mục 1.6): bảng chỉ kéo mã tới phiên cuối của bảng. Mã có nến
  cuối L cách phiên cuối hơn 20 phiên thì khi chấm bù một ngày F trong (L, L + 20] sẽ không còn dòng.
  - Đếm trên bảng: 191 mã như vậy, 2 mã trong số đó ở universe tại nến cuối.
  - Luật universe cần khớp lệnh ≥ 90 % trong 20 phiên, nên sau nến cuối một mã chỉ còn ở universe tối đa 2 phiên
    (19/20 rồi 18/20).
  - Tác động tối đa: 2 mã × 2 ngày chấm bù. Không ảnh hưởng chấm hằng ngày.

### 2.6 Trần RAM của job

- Số đo lần 3: `anon` đỉnh 2.878 MiB. `docker stats` chạm 3 GiB ở cả ba lần mà không OOM: phần vượt là page cache của
  file Parquet đang ghi, kernel thu hồi được.
- Quyết định:
  - Heap driver 1536m (`ml.features.driver_memory` trong `base.yaml`). So với 2g: Spark nhanh hơn 9 s (65,9 so với 75 s),
    RSS Python không đổi.
  - Trần container 3584m (`ml-features` trong compose, task `ml_features` của hai DAG), thay cho 3g. Dư khoảng 20 % so
    với `anon` đỉnh.
  - Bảng lớn thêm trung bình 1.409 dòng mỗi phiên (250 phiên gần nhất), khoảng 352 nghìn dòng mỗi năm, tức 8,4 % bảng
    hiện tại. Nếu RAM tăng theo số dòng, phần dư 20 % đủ khoảng 2 năm. Job in `rows` và `driver_maxrss_mib` (RSS phía
    Python) ở mỗi lần chạy, nên log task cho thấy khi nào cần nâng trần.
  - Vì sao không giữ 3g: `anon` 2.878 MiB chỉ cách trần 3.072 MiB 6 %. Một đợt dữ liệu lớn hơn hay một lần GC chậm có
    thể gây OOM ở DAG hằng ngày, đúng trước predict.

### 2.7 Test

| Bộ | Kết quả |
|---|---|
| Unit ML, 4 nhóm chạy song song (gồm 11 test mới của `test_feature_store`, test registry mới) | 62 + 76 + 103 + 182 = **423 đạt**, 1 bỏ qua |
| Test DAG (`pipelines/orchestration/tests`) | 24 đạt (nằm trong nhóm 4) |
| `vnstock_common.contracts validate` | 41 contract, 0 lỗi |
| `docker compose config` (đủ profile) | service `ml-features`: image `vnstock/spark:dev`, lệnh `features.job build`, trần 3.584 MiB |

### 2.8 Train lại trên bảng (kỳ vọng 4, 5)

- Chạy `train baselines` rồi `train lgbm` với `--no-mlflow`, ghi ra thư mục tạm, không đụng registry. Panel đọc từ
  `delta:gold.ml_features@v2`. Cùng `data_version` với bộ chính thức cũ (`v1-01f8bd04`), nên mọi khác biệt chỉ đến từ
  feature. Baselines 235 s (không GARCH, không sanity), LightGBM 79 s.
- Cùng 69.388 ô chấm (val + test), cùng thứ tự khoá `symbol, sess, fold`.

| Mô hình | QLIKE val cũ → mới | QLIKE test cũ → mới | Dự báo: lệch tương đối lớn nhất |
|---|---|---|---|
| `naive`, `ewma`, `ewma_cal`, `har_lvl` | bằng nhau (≤ 1,4e-16) | bằng nhau | ≤ 5,4e-14 |
| `har` (`harlog_pool_wls_w250`) | 0,655937, lệch 2,5e-14 | 0,629524, lệch 2,1e-14 | 4,6e-12 |
| `lgbm` | 0,619953 → 0,619736 | **0,584359 → 0,583339** | 12 % ở vài ô; tương quan 0,9990 |

- **Kỳ vọng 4 đạt.** QLIKE test của LightGBM 0,5833, nằm trong 0,583 ± 0,002. Trùng tới 4 chữ số với số chạy trong
  container ở T083 (0,5833).
  - Vì sao LightGBM đổi nhiều hơn HAR (cơ chế, chưa tách riêng từng phần): HAR chỉ dùng các tổng `cc*`, vốn chỉ đổi ở
    bit cuối. LightGBM dùng thêm `ret5`, `ret20` (227.267 và 175.150 ô từ ±1e-17 thành đúng 0) và `abs_pctb` (24.368 ô
    nay để trống). Với cây, đổi phía so với điểm chia quanh 0, hoặc đổi sang nhánh NaN, đủ làm vài ô dự báo đổi tới
    12 %. QLIKE tốt lên 0,17 % ở test, 0,04 % ở val.
- **Kỳ vọng 5: QLIKE đạt, hệ số chưa đo trực tiếp.**
  - QLIKE của HAR lệch 2,1e-14 (test), 2,5e-14 (val), dưới mức 1e-12. Lưới 16 biến thể HAR trên val lệch ≤ 6,5e-12 ở
    mọi cột; biến thể được chọn vẫn là `harlog_pool_wls_w250`.
  - Hệ số chỉ có trong run MLflow, mà lần này chạy `--no-mlflow`. Suy ra gián tiếp: dự báo là exp(b·x) với
    \|x\| ~ 10 (log phương sai), nên dự báo lệch 4,6e-12 ứng với hệ số lệch cỡ 5e-13. Đo trực tiếp khi chạy bộ chính
    thức (mục 3). *Bổ sung 23/12: số đo thật là 5,6e-12, cao hơn ước lượng này 10 lần; xem mục 2.9.*
- Nhãn `y` khác ở 432/69.388 ô, ≤ 3,5e-16 tương đối: nhãn tính từ tổng trượt, nay cộng theo thứ tự cố định.

### 2.9 Bộ chạy chính thức và registry dev (23/12/2026)

- Code ở commit `639c89d` (02ac262: T080; 639c89d: lệnh `retire-stale`), cây làm việc sạch trước và sau khi chạy. MLflow
  cục bộ `127.0.0.1:5000`, experiment `vnstock-volatility`. Panel đọc từ `delta:gold.ml_features@v2`.

| Bước | Thời gian | Kết quả |
|---|---|---|
| `train baselines --garch-top 50 --sanity` | 440 s | HAR-log `f5d5e150`: QLIKE test 0,629524, val 0,655937, trùng mục 2.8 |
| `train lgbm` | 116 s | `f468bda6`: QLIKE test **0,583339**, val 0,619736, trùng từng chữ số với mục 2.8 |
| `train stability` (hình ghi vào `data/`, không đè hình của log T064) | 116 s | xong |
| `train inference` | 21 s | xong |
| `train calibration` (hình ghi vào `data/`) | 14 s | xong |
| `train ranking` | 46 s | xong |

- Lần chạy chính thức lặp lại đúng số của lần chạy thử hôm trước (mục 2.8), dù lần trước không có GARCH và sanity. Hai
  phần đó không đổi panel hay mô hình chính.

**Cho bản cũ nghỉ.** Cổng của HAR-log chỉ chạy ở chế độ champion đầu tiên, và chế độ đó từ chối khi registry đang có
`@champion` (`policy.evaluate`). Cách đăng ký lại một mô hình sau khi đổi bộ feature chưa có trong thiết kế T072.

- Thêm lệnh `train registry retire-stale --reason`: mọi version có `feature_set_version` khác bộ hiện tại thành
  `retired`, mất alias, kèm lý do và thời điểm. Version không bị xoá.
- Vì sao an toàn: từ lúc bộ feature đổi, predict đã loại cả v1 lẫn v2 (`check_fsv`, mục 2.5), nên cho nghỉ không làm
  mất bản đang chấm.
- Vì sao không sửa tay trong MLflow: lệnh để lại vết trên tag của version, và dùng lại được ở staging/prod lần đổi bộ
  feature sau. Có 5 test (client giả), trong đó có test chạy lại sau khi bị ngắt giữa chừng.
- Không đặt `@previous` về bản cũ: bản đó không chấm được với bộ feature mới, nên không phải chỗ rollback thật.

| # | Bước | Kết quả | Run / version |
|---|---|---|---|
| 1 | `registry retire-stale` | v1 (HAR, `@champion`), v2 (LightGBM, `@challenger`) → `retired`, mất alias | – |
| 2 | `governance --model har` (chế độ champion đầu tiên) | **cho qua.** G1 thiếu 0/19 mục; G2 6/6; G3 `639c89d6` sạch; G4 +20,24 %; G7 +9,48 % (test3); G5, G6, G8 không áp dụng | run cổng `4b5b26bd` |
| 3 | `registry register` run HAR-log | v3 `@challenger`, `candidate` | run `f5d5e150` |
| 4 | `registry promote --version 3` | v3 `@champion`, `approved`; không có `@previous` | approval "dev: chưa có PR; …" |
| 5 | `registry register` run LightGBM | v4 `@challenger`, `candidate`, commit sạch | run `f468bda6` |

- G4 và G7 trùng tới hai chữ số thập phân với cổng của T072 (+20,24 %, +9,48 %), đúng như kỳ vọng vì HAR gần như không
  đổi.
- Lần đầu tiên LightGBM trên registry mang commit sạch. v2 trước đây mang `-dirty`, là lý do cổng LightGBM trượt G3 ở
  T072. Chưa chạy lại cổng LightGBM: cổng đó cần thêm bảng importance (T067) của bộ feature mới, và ADR-0013 mục 11 vẫn
  đòi chấm bóng ≥ 2 tuần trước khi promote.
- Trạng thái registry sau khi chạy: [registry.md](2026-12-22-ml-features-spark-t080/registry.md). Card HAR-log:
  [model-card-harlog.md](2026-12-22-ml-features-spark-t080/model-card-harlog.md). Câu chữ "champion đầu tiên" của card
  là câu cố định của chế độ cổng.

**Hệ số HAR (kỳ vọng 5), đọc từ model đã log của run cũ `4b44fccd` và run mới `f5d5e150`:**

| | b0 | b(cc5) | b(cc20) | b(cc60) | c |
|---|---|---|---|---|---|
| Cũ (v1) | −0,99443221463694 | 0,21713211099016 | 0,29549598425366 | 0,28241933221469 | 1,90908849497649 |
| Mới (v3) | −0,99443221463847 | 0,21713211099000 | 0,29549598425499 | 0,28241933221310 | 1,90908849497647 |

- Lệch tương đối lớn nhất 5,6e-12 (b(cc60)); `c` lệch 1,3e-14. Cùng phiên fit 03/12/2026.
- **Mức 1e-12 đặt trước bị vượt 5,6 lần.** Mức đó quên rằng hồi quy khuếch đại sai số đầu vào.
  - Đo trên cửa sổ fit cuối (68.779 dòng universe, 250 phiên): cond(X) = 66,7, cond(X'X) = 4,45e3. log `cc5`, `cc20`,
    `cc60` tương quan 0,51–0,81.
  - Đầu vào chỉ đổi ở bit cuối (`cc5` lệch bản cũ ≤ 3,4e-14 tương đối, log của nó còn nhỏ hơn). Nhân với 4,45e3 ra cận
    trên cỡ 1e-10, nên 5,6e-12 nằm trong cận.
  - Kết luận: hai lần fit cho cùng một mô hình. QLIKE lệch 2,1e-14, dự báo lệch ≤ 4,6e-12.
- Ước lượng gián tiếp ở mục 2.8 (~5e-13) thấp hơn số đo 10 lần, vì đã tính ngược từ dự báo mà bỏ qua việc các hệ số
  lệch bù trừ nhau.

**Predict với model mới** (host, `--asof 2026-12-10`, sink Parquet ra thư mục tạm): exit 0, 16 giây.

- `@champion` v3 và `@challenger` v4 đều qua `check_fsv`. Phát hành **champion**: 470 dòng (235 phát hành, 235 chấm
  bóng).
- So với bản phát hành cũ của cùng ngày (v1, v2, bộ feature `v1-01f8bd04`, trong `data/processed/ml_predictions`):

  | Alias | Version cũ → mới | Mã chung | Lệch tương đối lớn nhất | Trung vị | Spearman |
  |---|---|---|---|---|---|
  | champion | 1 → 3 | 235/235 | 2,4e-12 | 2,6e-13 | 1,000000 |
  | challenger | 2 → 4 | 235/235 | 5,6 % | 1,4 % | 0,9948 |

### 2.10 Image mới, predict trong container, và RAM khi đọc bảng (23/12/2026)

**Build image.** `vnstock/spark:dev` từ commit `ce491bd` (67 s), `vnstock/ml:dev` từ `29a5b6d` (31 s). Wheel Python lấy
từ cache; lớp jar Delta và Kafka tải lại từ Maven Central, nặng 102 MB. Image spark mới, không mount code, chạy
`job self-check` đạt: 25,6 s, lệch lớn nhất 8,9e-16, không ô NaN nào khác chỗ.

**Predict trong container so với trên máy DS (kỳ vọng 7).** Cùng `--asof 2026-12-10`, cùng bảng
`delta:gold.ml_features@v2`, cùng registry (v3 `@champion`, v4 `@challenger`), 235 mã mỗi alias.

| Alias | Mã trùng từng bit | Lệch tương đối lớn nhất | Ở T083 (feature tính riêng từng máy) |
|---|---|---|---|
| challenger (LightGBM) | **235/235** | 0 | 233/235, hai mã MST và VHM lệch tới 7e-5 |
| champion (HAR-log) | 233/235 | 1,1e-16 | 3e-13 |

- Kết luận: chỗ lệch của T083 đúng là do feature. Hai bên đọc chung một bảng thì cây đi cùng nhánh. Hai mã còn khác ở HAR
  lệch 1 bit cuối, từ `log`/`exp` của hai hệ điều hành.

**Lỗi tìm thấy khi đo RAM.** Đọc bảng bằng `DeltaTable.to_pandas` đẩy predict và monitor tới sát trần 2 GB, dù không OOM
trong lần thử. Mục 2.5 chỉ đo thời gian trên máy DS nên không thấy.

- Nguyên nhân: job Spark ghi một file, ba row group tới 1,7 triệu dòng, sắp theo mã. Lọc theo ngày không bỏ được row
  group nào, nên phải giải nén cả 4,17 triệu dòng để lấy 1,05 triệu. Thêm vào đó là chuỗi `source_data_version` lặp ở mọi
  dòng, và một lần chép sâu cả bảng.
- Sửa ở phía đọc (`store._read_rows`): đọc từng lô 65.536 dòng và lọc ngay, gom hai cột phiên bản thành một giá trị, bỏ
  lần chép sâu. Bộ đệm đọc 1 MiB mỗi cột; để mặc định 8 KiB thì đọc mất 19,5 s.
- Vì sao không nâng trần: lỗi nằm ở cách đọc, và nâng trần thì lần dữ liệu lớn lên lại chạm.

| Task (container) | Trước T080 (log T083) | `to_pandas` | Đọc theo lô | Trần |
|---|---|---|---|---|
| predict | 1.189 MiB | 1.954 MiB | **1.278 MiB** | 2.048 |
| monitor | 1.243 MiB | 1.991 MiB | **1.282 MiB** | 2.048 |
| riêng bước đọc bảng | – | 1.814 MiB; 5,8 s | 1.199 MiB; 4,4 s | – |
| `train challenger` | 3.471 MiB | chưa đo | 3.063 MiB; 329 s | 4.096 |

  Cột "Trước T080" là đỉnh cgroup, hai cột sau là đỉnh `anon`.

- Nội dung không đổi: khung đọc ra cùng hash trên 1.050.882 dòng, cùng kiểu cột. Dự báo sau khi sửa so với máy DS vẫn như
  bảng ở trên.
- `train challenger` chạy trọn trong container với một MLflow tạm, nên registry dev không đổi.
- Test: thêm 3 test cho hàm đọc. Cả bộ 431 đạt, 1 bỏ qua.

**Chạy trọn `job build --asof 2026-12-10` trên image spark mới.** Đúng lệnh và trần RAM của DAG (3.584 MiB); thêm
giới hạn 4 CPU để máy còn chạy việc khác. Không mount code.

| Đo | Kết quả |
|---|---|
| Exit, thời gian | 0; job 133,8 s (gate 9,3 s, Spark 66,9 s), cả container 138 s |
| Bảng | `delta:gold.ml_features@v3`, 4.171.792 dòng, phiên cuối 10/12/2026, 235 mã universe |
| So với v2, ghép theo (`symbol`, `trade_date`) | 27 cột trùng từng ô; chỉ `computed_at` khác, vì là giờ ghi |
| Luật không đạt | chỉ `enough_universe` (warn), 1.442/3.618 phiên, như mục 2.2 |
| RAM container | `anon` đỉnh 2.993 MiB; `memory.peak` chạm trần 3.584 MiB do tính cả page cache, không OOM |

- `anon` đỉnh cao hơn lần 3 của mục 2.2 (2.878 MiB) và chỉ cách mức 3 GiB cũ 79 MiB. Quyết định nâng trần lên 3.584 MiB ở
  mục 2.6 là cần thiết.
- Lần thử đầu bị dừng tay ở giây 116, vì ổ C của máy DS còn 846 MB: các việc khác đang chạy làm bộ nhớ ảo của Windows nới
  tới 40 GB. Bảng không bị ảnh hưởng, vì Delta chỉ commit khi ghi xong. Lần chạy đạt ở trên làm lúc máy rảnh; RAM trống
  của máy (16 GB) vẫn xuống tới 93 MB. Trên máy DS không nên chạy job này cùng lúc với việc nặng khác.

## 3. Kỳ vọng và việc còn lại

| # | Kỳ vọng | Kết quả |
|---|---|---|
| 1 | Spark và pandas mới khớp; lệch ≤ 1e-9 | **Đạt** (mục 2.4). Sau khi sửa độ lệch chuẩn, tổng, trung vị, cờ, universe, `abs_pctb`, `y` trùng từng bit; lệch lớn nhất 1,8e-15. Mong đợi ~1e-12 cho độ lệch chuẩn bị bác bỏ ở lần 1 (mục 2.3) |
| 2 | Không còn ô `ret5`/`ret20` có 0 < \|x\| < 1e-12 | **Đạt.** Đếm trên bảng: 0 và 0. Ô bằng đúng 0: 1.155.671 và 650.441 |
| 3 | Panel train từ bảng trùng panel pandas | **Đạt** (mục 2.5): cùng 4.169.410 dòng, `y` trùng từng bit |
| 4 | QLIKE LightGBM 0,583 ± 0,002 | **Đạt**: 0,583339 (mục 2.8) |
| 5 | HAR: hệ số và QLIKE lệch ≤ 1e-12 | QLIKE **đạt** (2,1e-14). Hệ số **vượt**: 5,6e-12. Mức đặt trước quên hệ số khuếch đại cond(X'X) = 4,45e3; cận trên ~1e-10 (mục 2.9) |
| 6 | Job < 5 phút, RAM < 4 GB | **Đạt**: 134–146 s, `anon` đỉnh 2.993 MiB (mục 2.2, 2.10) |
| 7 | Predict máy DS và container trùng nhau | **Đạt** (mục 2.10): LightGBM trùng từng bit 235/235 mã; HAR lệch ≤ 1,1e-16 ở 2 mã |

Việc còn lại, theo thứ tự:

1. ~~Commit code T080~~: xong, `02ac262` và `639c89d` (chưa push).
2. ~~Chạy bộ chính thức, đăng ký lại~~: xong (mục 2.9). Registry dev: v3 `@champion` HAR-log, v4 `@challenger`
   LightGBM, cả hai trên bộ feature `v1-4c9e186d`.
3. ~~Build lại image `vnstock/spark` và `vnstock/ml`~~: xong (mục 2.10).
4. ~~Kỳ vọng 7~~: đạt. Phép đo RAM đi kèm tìm ra lỗi đọc bảng, đã sửa ở `29a5b6d`.
5. ~~Chạy trọn `job build --asof` trên image spark mới~~: đạt (mục 2.10). T080 xong.
