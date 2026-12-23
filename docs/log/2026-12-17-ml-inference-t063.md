# T063 — Kiểm định thống kê: DM gộp, DM từng mã, Model Confidence Set, bootstrap khối cho skill

- **Ngày:** 17/12/2026
- **Task:** T063 (M4), sau T062 ([log T062](2026-12-16-ml-ablation-t062.md))
- **Giả thuyết:** H6 (HAR thắng naive và EWMA), H7 (LightGBM đạt KPI và thắng HAR)
- **Mô hình:** mốc của M3 (`data/processed/ml_baselines`) và LightGBM `cfg12` với bộ v1 (`data/processed/ml_lgbm`)
- **Lệnh:** `python -m vnstock_ml.train inference`

## 1. Thiết kế (ghi trước khi chạy)

### Mục đích

- Bảng T6 của report: kiểm định cho H6 và H7, có p-value và khoảng tin cậy.
- Kế hoạch (T063) và ADR-0013 mục 5 yêu cầu bốn thứ:
  - DM trên chuỗi QLIKE trung bình theo ngày, so với HAR-log và naive;
  - DM riêng từng mã, báo tỉ lệ mã mà ML thắng/thua HAR-log có ý nghĩa, theo cách trình bày bảng 10 của Kılıç (2025, R26);
  - Model Confidence Set 90 % (Hansen, Lunde & Nason 2011, R21);
  - bootstrap khối cho khoảng tin cậy của skill.
- DM từng mã và MCS chỉ để báo cáo, không chặn promote (ADR-0013 mục 5). Lý do ADR ghi: chỉ có 126 phiên chấm, nên DM
  gộp có thể thiếu lực (Hansen & Lunde 2005).

### Cái gì đã biết, cái gì mới

- Số điểm của H7 đã có từ T061 (log T061 mục 3): trên phần chấm, skill so với `naive_cal` 26,0 %, so với HAR 7,2 %, DM p
  một phía 0,0011. Các con số đó không phải đầu ra mới của T063.
- Cái mới, chưa ai xem: khoảng tin cậy bootstrap, MCS, tỉ lệ mã thắng/thua. Luật đọc những thứ này được ghi ở đây, trước khi
  chạy.

### Dữ liệu và ô chấm

- Cùng tập ô với M3–M4: mã thuộc universe tại t, có nhãn, mọi mô hình đều có dự báo.
  - Phần chấm: 31.950 ô, 126 phiên (05/06–03/12/2026), 340 mã.
  - Validation: 37.431 ô, 126 phiên, 407 mã.
- **Kết luận đọc trên phần chấm.** Số validation báo kèm. Lý do (log T062 mục 3.3): cấu hình `cfg12` và bộ v1 đã được chọn
  trên chính 6 fold validation, nên số validation của LightGBM bị lạc quan.
- Mô hình trong so sánh: `naive`, `naive_cal`, `ewma`, `ewma_cal`, `har` (HAR-log gộp WLS 250, chọn ở T052), `har_lvl`,
  `lgbm`. GARCH/GJR chỉ có ở top 50 mã (tập ô khác), nên không đưa vào; M3 đã cho thấy chúng kém HAR.
- Kiểm nguồn trước khi chạy:
  - dự báo mốc và dự báo LightGBM phải có `data_version` và `feature_set_version` trùng nhau;
  - nhãn ở hai file phải trùng.
  - Dự báo LightGBM trước đây không có file meta, nên stage `lgbm` được bổ sung phần ghi `predictions_lgbm.meta.json` (dữ
    liệu, bộ feature, tham số LightGBM, seed). Chạy lại `train lgbm` để có meta, và kiểm dự báo trùng bản cũ.

### Phép kiểm và tham số

- **Loss:** QLIKE trên phương sai (Patton 2011), như mọi bước trước.
- **DM gộp:** chuỗi QLIKE trung bình theo phiên. Phương sai dài hạn gồm tự hiệp phương sai tới trễ H − 1 = 4 (nhãn 5 phiên
  chồng nhau), trọng số đều như bản gốc (Diebold & Mariano 1995, R19), hiệu chỉnh Harvey–Leybourne–Newbold (1997), phân
  phối t với n − 1 bậc tự do. Nếu phương sai ra ≤ 0 thì dùng trọng số Bartlett (Newey & West 1987, R20). Báo p một phía.
- **DM từng mã:** chuỗi QLIKE theo phiên của từng mã, cùng công thức.
  - Chỉ lấy mã có ít nhất 63 phiên được chấm trong phần đó, tức một nửa của 126 phiên: phần chấm có 256 mã, validation 290 mã.
  - Mã rời universe vài phiên thì chuỗi có chỗ đứt; DM coi các phiên còn lại là liên tiếp.
  - Báo tỉ lệ mã thắng có ý nghĩa (p một phía < 0,05) và thua có ý nghĩa (p một phía theo chiều ngược < 0,05). Nếu hai mô
    hình như nhau thì mỗi tỉ lệ kỳ vọng khoảng 5 %.
  - Không làm kiểm định nhị thức trên các tỉ lệ này, vì các mã tương quan với nhau qua thị trường chung.
- **Độ dài khối:** chọn tự động theo Politis & White (2004), bản cho stationary bootstrap, trên chuỗi chênh lệch QLIKE
  theo ngày `lgbm − har` của từng phần. Làm tròn lên, tối thiểu H = 5. Dùng chung cho bootstrap và MCS. Báo thêm kết quả với
  khối 5, 10, 21 phiên để xem độ nhạy, nhưng không chọn lại theo đó.
- **Bootstrap khoảng tin cậy của skill:** stationary bootstrap (Politis & Romano 1994) trên phiên, 10.000 lần, seed
  `ml.seed`.
  - Bốc cùng các phiên cho cả hai mô hình, cộng tổng loss rồi tính skill = 1 − tổng loss mô hình / tổng loss mốc. Cách này
    cho đúng skill gộp trên ô của các bước trước.
  - Khoảng tin cậy 95 % theo phân vị.
  - Các cặp: `lgbm` so với `har`, `lgbm` so với `naive_cal` (KPI), `har` so với `naive_cal`, `har` so với `ewma_cal`.
- **MCS 90 %** (`arch.bootstrap.MCS`): loss = QLIKE trung bình theo phiên, thống kê T_R, stationary bootstrap, 10.000 lần,
  seed `ml.seed`.
  - Tập 1: cả 7 mô hình (H7).
  - Tập 2: 6 mốc, không có LightGBM (H6).

### Luật đọc giả thuyết

- **H7** (kế hoạch, sheet Giả thuyết): chấp nhận nếu trên phần chấm skill QLIKE so với naive ≥ 10 % và DM một phía so
  với HAR có p < 0,05. Naive ở đây là `naive_cal`, mốc của KPI (ADR-0013).
  - Báo kèm, không đổi kết luận: khoảng tin cậy 95 % của skill so với HAR có loại 0 hay không; LightGBM có là mô hình duy
    nhất trong MCS 90 % hay không; tỉ lệ mã thắng/thua HAR.
  - Nếu khoảng tin cậy chứa 0 hoặc MCS còn HAR thì ghi rõ là "đạt ngưỡng nhưng chưa vững".
- **H6:** chấp nhận nếu trên phần chấm DM một phía của `har` so với từng mốc `naive`, `naive_cal`, `ewma`, `ewma_cal` có
  p < 0,05. Đã chấp nhận ở T052; T063 thêm DM từng mã và MCS của tập mốc.

## 2. Chuẩn bị và kiểm nguồn

- Bổ sung `train lgbm` ghi `predictions_lgbm.meta.json`. Chạy lại `train lgbm --no-mlflow` (17/12/2026), so với bản cũ
  của 16/12:
  - `predictions_lgbm.parquet` trùng tuyệt đối (`check_exact=True`);
  - `lgbm_val.csv`, `lgbm_test.csv` và hai bảng theo fold trùng;
  - `lgbm_folds.csv` trùng, trừ cột thời gian chạy.
  - Meta xác nhận: `data_version` `sha256:f1b50df1…`, `feature_set_version` `v1-01f8bd04`, HAR `harlog_pool_wls_w250`,
    tham số `cfg12` (127 lá, `min_data_in_leaf` 10.000, `learning_rate` 0,05, `feature_fraction` 0,5), seed 20261210.
- Stage `inference` kiểm hai file meta khớp nhau, kiểm hai file phủ đúng cùng các ô và có nhãn trùng.
- **C13** (`test_inference.py`): không có R trên máy, nên đối chiếu với statsmodels.
  - Hồi quy chuỗi chênh lệch lên hằng số, sai số chuẩn HAC kernel đều, trễ H − 1, không hiệu chỉnh bậc tự do. t của hệ
    số chặn nhân hệ số HLN khớp thống kê DM của ta tới sai số tương đối 1e−10, với H = 1, 3, 5.
  - Nhánh dự phòng Bartlett cũng khớp statsmodels kernel Bartlett.
  - Cách R `forecast::dm.test` tính (trọng số đều tới trễ h − 1, hiệu chỉnh HLN, t với n − 1 bậc tự do) giống hệt công thức
    này, nên đây là cùng phép kiểm.
- Độ dài khối Politis–White trên chênh lệch QLIKE theo ngày `lgbm − har`: 4,79 (validation), 4,96 (chấm). Làm tròn lên ra
  5, đúng mức sàn H. Tự tương quan của chuỗi chênh lệch ở trễ 1–5 (chấm): 0,76 / 0,48 / 0,29 / 0,04 / −0,10. Tức là tự
  tương quan tắt sau khoảng 4 trễ, khớp với nhãn 5 phiên chồng nhau.
- Chạy 12 s. MLflow: run `lgbm-v1-01f8bd04-inference-test` (`23f3ba61…`) và `…-inference-val` (`c1c03c95…`),
  `run_kind=inference`, 7 bảng làm artifact, tag kiểm bằng `validate_tags`.

## 3. Kết quả trên phần chấm (31.950 ô, 126 phiên)

### 3.1 DM gộp (QLIKE trung bình theo phiên)

| Mô hình | So với | QLIKE | QLIKE mốc | Skill | DM t | p một phía |
|---|---|---|---|---|---|---|
| `lgbm` | `har` | 0,5844 | 0,6295 | 7,17 % | −3,13 | 0,0011 |
| `lgbm` | `har_lvl` | 0,5844 | 0,6210 | 5,91 % | −4,32 | 1,6e−5 |
| `lgbm` | `naive_cal` | 0,5844 | 0,7893 | 25,97 % | −4,65 | 4,2e−6 |
| `lgbm` | `naive` | 0,5844 | 0,9000 | 35,07 % | −4,26 | 2,0e−5 |
| `lgbm` | `ewma_cal` | 0,5844 | 0,6553 | 10,82 % | −3,45 | 0,0004 |
| `lgbm` | `ewma` | 0,5844 | 0,6776 | 13,76 % | −2,71 | 0,0039 |
| `har` | `naive` | 0,6295 | 0,9000 | 30,06 % | −4,41 | 1,1e−5 |
| `har` | `naive_cal` | 0,6295 | 0,7893 | 20,24 % | −4,68 | 3,7e−6 |
| `har` | `ewma` | 0,6295 | 0,6776 | 7,09 % | −2,20 | 0,015 |
| `har` | `ewma_cal` | 0,6295 | 0,6553 | 3,93 % | −2,99 | 0,0017 |

### 3.2 Khoảng tin cậy 95 % của skill (stationary bootstrap, khối 5, 10.000 lần)

| Mô hình | So với | Skill | Khoảng tin cậy 95 % | Khối 10 | Khối 21 |
|---|---|---|---|---|---|
| `lgbm` | `har` | 7,2 % | [3,9 %; 10,8 %] | [3,9 %; 10,9 %] | [4,1 %; 10,4 %] |
| `lgbm` | `naive_cal` | 26,0 % | [19,0 %; 32,6 %] | [18,6 %; 32,8 %] | [18,8 %; 32,3 %] |
| `har` | `naive_cal` | 20,2 % | [14,9 %; 25,7 %] | [14,3 %; 26,1 %] | [14,3 %; 26,0 %] |
| `har` | `ewma_cal` | 3,9 % | [1,8 %; 6,1 %] | [1,8 %; 6,2 %] | [1,7 %; 6,0 %] |

- Khoảng tin cậy gần như không đổi khi đổi độ dài khối, nên kết luận không phụ thuộc lựa chọn này.
- Cận dưới skill so với `naive_cal` là 19,0 %, gần gấp đôi ngưỡng KPI 10 %.

### 3.3 DM từng mã (256 mã có ít nhất 63 phiên được chấm, trên 340 mã)

| Mô hình | So với | Thắng có ý nghĩa | Thua có ý nghĩa | Tốt hơn (ước lượng điểm) | Skill trung vị |
|---|---|---|---|---|---|
| `lgbm` | `har` | 12,9 % | 5,9 % | 62,1 % | 4,4 % |
| `lgbm` | `naive_cal` | 28,1 % | 3,1 % | 83,6 % | 17,7 % |
| `har` | `ewma` | 2,3 % | 3,1 % | 69,5 % | 4,9 % |
| `har` | `ewma_cal` | 12,1 % | 3,9 % | 69,1 % | 4,0 % |
| `har` | `naive_cal` | 30,5 % | 1,2 % | 87,1 % | 14,0 % |

- Đọc theo mức nền: nếu hai mô hình như nhau thì mỗi cột "có ý nghĩa" kỳ vọng khoảng 5 %.
  - LightGBM thua HAR có ý nghĩa ở 5,9 % số mã, ngang mức nền; thắng có ý nghĩa ở 12,9 %, cao hơn mức nền.
  - So với R26 (S&P 500, h = 5): ML tốt nhất thua HAR có ý nghĩa ở 52,5 % số mã và thắng có ý nghĩa ở 0 %. Ở đây chiều
    ngược lại.
- DM từng mã có lực yếu: chỉ khoảng 126 quan sát chồng nhau mỗi mã, loss của từng mã nhiễu.
  - Ví dụ: LightGBM hơn `naive_cal` 17,7 % ở mã trung vị, nhưng chỉ 28 % số mã qua được ngưỡng.
  - Vì vậy tỉ lệ "có ý nghĩa" thấp không có nghĩa là không có khác biệt. Đây là lý do ADR-0013 chỉ dùng phép này để báo
    cáo.

### 3.4 Model Confidence Set 90 % (T_R, stationary bootstrap khối 5, 10.000 lần)

| Tập | Mô hình (theo thứ tự bị loại) | p MCS | Trong MCS 90 % |
|---|---|---|---|
| Cả 7 | `naive`, `naive_cal`, `har_lvl`, `ewma_cal`, `har`, `ewma` | 0,0000 / 0,0000 / 0,0000 / 0,0005 / 0,0010 / 0,0025 | không |
| Cả 7 | `lgbm` | 1,000 | **có, duy nhất** |
| 6 mốc | `naive`, `naive_cal`, `ewma_cal`, `ewma` | 0,0000 / 0,0000 / 0,0030 / 0,0171 | không |
| 6 mốc | `har`, `har_lvl` | 0,442 / 1,000 | có |

- Trong tập mốc, HAR dạng mức (`har_lvl`, QLIKE 0,6210) tốt hơn HAR-log đã chọn (`har`, 0,6295) trên phần chấm, nhưng MCS
  không tách được hai bản. Không đổi mốc: biến thể HAR được chọn trên validation ở T052 và giữ cố định khi chấm.
  LightGBM thắng cả `har_lvl` (5,9 %, p 1,6e−5).

## 4. Kết quả trên validation (37.431 ô, 126 phiên; báo kèm)

| Phép kiểm | Validation | Phần chấm |
|---|---|---|
| Skill `lgbm` so với `naive_cal` | 23,1 % [17,4 %; 28,3 %] | 26,0 % [19,0 %; 32,6 %] |
| Skill `lgbm` so với `har` (DM p) | 5,5 % [2,3 %; 8,8 %] (p 0,0043) | 7,2 % [3,9 %; 10,8 %] (p 0,0011) |
| MCS 90 %, cả 7 mô hình | {`lgbm`} | {`lgbm`} |
| `lgbm` so với `har` theo mã: thắng / thua có ý nghĩa | 15,9 % / 3,1 % (290 mã) | 12,9 % / 5,9 % (256 mã) |
| DM `har` so với `ewma` | p 0,136 | p 0,015 |
| `har` so với `ewma` theo mã: thắng / thua | 2,4 % / 2,8 % | 2,3 % / 3,1 % |
| MCS 90 %, 6 mốc | {`ewma`, `har_lvl`, `har`} | {`har`, `har_lvl`} |

- Số validation của `lgbm` lạc quan vì `cfg12` và bộ v1 được chọn trên chính các fold này (log T062 mục 3.3), nhưng mọi
  kết luận vẫn cùng chiều với phần chấm.

## 5. Kết luận giả thuyết (đọc trên phần chấm)

| Giả thuyết | Tiêu chí | Kết quả | Kết luận |
|---|---|---|---|
| **H7:** LightGBM đạt KPI và thắng HAR | skill so với `naive_cal` ≥ 10 % và DM so với `har` p < 0,05 | 26,0 % [19,0; 32,6]; so với HAR 7,2 % [3,9; 10,8], DM p 0,0011 | **Chấp nhận, vững** |
| **H6:** HAR thắng naive và EWMA | DM `har` so với `naive`, `naive_cal`, `ewma`, `ewma_cal` đều p < 0,05 | p 1,1e−5 / 3,7e−6 / 0,015 / 0,0017 | **Chấp nhận**; riêng so với EWMA thô thì yếu |

- **H7 vững** theo các điều kiện báo kèm ghi trước:
  - khoảng tin cậy của skill so với HAR loại 0, ở mọi độ dài khối;
  - LightGBM là mô hình duy nhất trong MCS 90 %, ở cả hai phần dữ liệu;
  - tỉ lệ mã thua HAR có ý nghĩa ngang mức nền 5 %.
  - Kết quả này ngược với kỳ vọng ghi trước ngày 15/12 (khả năng cao không đạt, theo R24–R26). Phần giải thích đã có ở
    log T060 mục 6, log T062 mục 2.3: phần thắng đến từ feature ngoài lag HAR, chủ yếu biên độ trong ngày và chiều giá.
- **H6:** đạt tiêu chí. Nhưng so với EWMA thô thì bằng chứng chỉ có ở mức gộp trên phần chấm:
  - validation p 0,14;
  - DM từng mã ngang mức nền (2,3 % thắng, 3,1 % thua);
  - MCS của tập mốc trên validation còn giữ `ewma`.
  - Ghi trong report là: HAR thắng naive và EWMA hiệu chỉnh rõ ràng; thắng EWMA thô ở mức gộp, nhưng chênh lệch nhỏ (7,1 %)
    và không ổn định.

## 6. Đầu ra và việc còn lại

- `data/processed/ml_inference/inference_<vai>_{dm, ci, ci_sensitivity, stocks, stocks_summary, mcs, hypotheses}.csv`
  (gitignored). `stocks` là bảng từng mã, dùng tiếp cho T064 (độ ổn định theo sàn, nhóm thanh khoản).
- Code: `modeling/inference.py`, stage `train inference`, `log_report` trong `tracking/mlflow_io.py`, `compare` chuyển sang
  `modeling/metrics.py`, `train lgbm` ghi meta.
- Test: `test_inference.py` (C13 ×4, bootstrap, DM từng mã, MCS, độ dài khối, stage đầu-cuối, chặn meta lệch),
  `test_mlflow_io.py::test_run_bao_cao_kiem_dinh`.
- Bảng T6 của report lấy từ mục 3.1–3.4 và mục 5.
- Còn lại: bộ run chính thức sau commit (hai run hiện mang `git_commit` `-dirty`).
