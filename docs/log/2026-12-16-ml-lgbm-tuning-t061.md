# T061 — Tinh chỉnh tham số cây LightGBM trên fold validation

- **Ngày:** 16/12/2026
- **Task:** T061 (M4), sau T060 ([log T060](2026-12-15-ml-lightgbm-t060.md))
- **Đầu vào:** cùng panel, cùng 19 feature v1, cùng 6 fold validation và cùng 37.431 ô chấm như T060
- **Lệnh:** `python -m vnstock_ml.train lgbm-tune` → `data/processed/ml_lgbm_tune/` + MLflow (`run_kind = tuning`)

## 1. Thiết kế (ghi trước khi chạy)

### Mục đích

- Tham số cây của T060 lấy nguyên bản chạy thử của EDA 03. Bản đó chưa qua tinh chỉnh nào (log T060 mục 2).
- T061 tìm xem có cấu hình nào tốt hơn rõ trên fold validation không. Kế hoạch giới hạn: tối đa 30 cấu hình, 4 tham số
  (`num_leaves`, `min_data_in_leaf`, `learning_rate`, `feature_fraction`), không đụng fold chấm.

### Dữ liệu dùng để chọn

- **Chỉ 6 fold validation** (phiên chấm 27/11/2025 → 04/06/2026). ADR-0013 mục 4 yêu cầu mọi quyết định tham số chỉ dựa
  trên các fold đặt trước sáu fold chấm.
- Trong mỗi fold, số cây vẫn do early stopping chọn trên 126 phiên cuối cửa sổ train, như T060. Tức là số cây được chọn
  trong cửa sổ train, còn 4 tham số trên được chọn bằng fold validation.
- **Fold chấm không chạy.** Stage `lgbm-tune` lọc `role == "val"` trước khi fit.
  - `test_khong_doc_fold_cham`: đổi nhãn và feature sau phiên chấm cuối của fold validation cuối thì kết quả tinh chỉnh
    không đổi một bit.
  - Stage còn dừng hẳn nếu bảng chấm có ô ngoài fold validation.

### Không gian tìm

| Tham số | Lưới | Bản đang dùng (T060) |
|---|---|---|
| `num_leaves` | 7, 15, 31, 63, 127, 255 | 63 |
| `min_data_in_leaf` | 100, 300, 1.000, 3.000, 10.000 | 1.000 |
| `learning_rate` | 0,01; 0,02; 0,05; 0,1 | 0,05 |
| `feature_fraction` | 0,5; 0,65; 0,8; 1,0 | 0,8 |

- Lưới đặt quanh bản đang dùng, mỗi phía khoảng một bậc độ lớn.
- Cửa sổ train có khoảng 310–330 nghìn dòng mỗi fold, nên `min_data_in_leaf` 10.000 vẫn cho được khoảng 30 lá.
- Các tham số khác giữ như T060: bagging 0,8 mỗi vòng, `lambda_l2` 1, early stopping 100 vòng (trần 3.000 cây), fit lại cả
  cửa sổ, seed 20261210.

### Cách rút 30 cấu hình

- **Cấu hình 0 (`cfg00`) là bản đang dùng.** Mọi cấu hình khác được so với nó trên cùng ô chấm.
  - `test_cau_hinh_0_trung_lgbm`: dự báo của `cfg00` trùng tuyệt đối với đường chạy T060 trên cùng fold.
- **29 cấu hình còn lại rút kiểu Latin hypercube rời rạc** (McKay, Beckman & Conover 1979).
  - Với mỗi tham số, các mức được lặp cho đủ 29 rồi xáo, độc lập giữa các tham số. Mỗi mức vì vậy xuất hiện 4–8 lần, đủ
    để đọc ảnh hưởng riêng của từng tham số.
  - Không dùng lưới đầy đủ vì lưới có 480 điểm, quá trần 30. Tìm ngẫu nhiên hiệu quả hơn lưới khi chỉ vài tham số thật sự
    quan trọng (Bergstra & Bengio 2012).
  - Không dùng Optuna/TPE: với 30 lần thử, lợi thế của tìm tuần tự nhỏ, lại phải thêm một thư viện.
  - Có cấu hình trùng thì rút lại cả bộ. Đo trên 20.000 lần rút: 43 % số lần có trùng; seed của cấu hình được bộ không
    trùng ở lần rút thứ 6. Bản đầu rút lại riêng dòng trùng, làm lệch độ phủ đều; test đã bắt được và đã sửa.

### Luật chọn

- **QLIKE gộp trên 37.431 ô validation nhỏ nhất. Bằng nhau thì lấy số thứ tự nhỏ hơn**, tức ưu tiên bản đang dùng.
- Đây là cùng luật đã dùng để chọn HAR ở T052 ([log M3](2026-12-15-ml-walk-forward-baselines.md) mục 4). Giữ cùng luật để
  ứng viên và mốc được chọn theo một cách.
- Báo kèm, không dùng để chọn:
  - DM của cấu hình được chọn so với `cfg00` trên validation;
  - skill và DM so với HAR, fold validation tệ nhất;
  - số cây, thời gian chạy.
- Chọn cái tốt nhất trong 30 cấu hình thì QLIKE validation của nó lạc quan hơn thực tế. Con số không thiên lệch là kết quả
  trên 6 fold chấm. Fold chấm chỉ chạy một lần, cho cấu hình đã chọn, qua `train lgbm`.

### Sau khi chọn

- Cấu hình chọn được ghi vào `selected.json`; stage không tự sửa cấu hình.
- Nếu khác bản đang dùng: sửa `ml.lgbm` bằng tay (kèm log này), rồi chạy `train lgbm` để chấm trên cả 12 fold.

## 2. Kết quả (chạy 16/12/2026, 1.177 s, MLflow `lgbm-v1-01f8bd04-tune`, 30 run con, tag đủ)

- `cfg00` tái lập T060: số cây theo fold [49, 44, 49, 73, 44, 75], QLIKE val 0,6254, trùng T060.
- **Luật chọn ra `cfg12`**: `num_leaves` 127, `min_data_in_leaf` 10.000, `learning_rate` 0,05, `feature_fraction` 0,5.
  - QLIKE val 0,6200, tốt hơn `cfg00` 0,86 %, nhưng **không có ý nghĩa** (DM t = −0,85, p một phía = 0,20).
  - Skill so với HAR 5,5 % (DM p = 0,004); fold val tệ nhất so với HAR −1,5 % (val5), `cfg00` là −0,7 %.
  - Fold tệ nhất so với naive hiệu chỉnh ≥ 8,7 % ở mọi cấu hình.
- **Chỉ `min_data_in_leaf` có ảnh hưởng rõ.** QLIKE trung bình theo mức: 100 → 0,6329; 300 → 0,6265; 1.000 → 0,6254;
  3.000 → 0,6224; 10.000 → 0,6204. Cả 5 cấu hình đứng đầu đều có 10.000 (QLIKE 0,6200–0,6209) dù `num_leaves` từ 7 tới
  127 và `learning_rate` từ 0,01 tới 0,1. Ba tham số còn lại lệch trung bình dưới ±0,4 % (riêng 255 lá −0,8 %).
- Cách đọc trên validation: nhãn RV 5 phiên từ lợi suất ngày rất nhiễu, nên lá lớn (ít nhất 10.000 dòng) giúp mô hình
  không khớp nhiễu. Điều này khớp với M3, nơi HAR gộp thắng HAR từng mã. Mục 3 cho thấy phần chấm không xác nhận được cách
  đọc này.
- Tối ưu nằm ở biên lưới (10.000 là mức lớn nhất). Chưa mở rộng lưới, vì vượt trần 30 cấu hình đã khai.

## 3. Áp `cfg12` và chấm một lần trên 12 fold

- Đã sửa `ml.lgbm` trong `configs/env/base.yaml` theo luật, rồi chạy `train lgbm --sanity`. Cùng 37.431 ô validation và
  31.950 ô chấm. QLIKE của HAR không đổi (0,6559 / 0,6295).
- Kết quả của T060 trước khi chạy lại được giữ ngoài repo để so (thư mục `ml_lgbm` bị ghi đè).

| | QLIKE val | Skill so với HAR (val) | QLIKE chấm | Skill so với HAR (chấm) | DM p so với HAR (chấm) | Skill so với naive hiệu chỉnh (chấm) | Fold chấm tệ nhất so với HAR |
|---|---|---|---|---|---|---|---|
| T060 (`cfg00`) | 0,6254 | 4,7 % | 0,5780 | 8,2 % | 1,7e-5 | 26,8 % | +3,2 % |
| T061 (`cfg12`) | 0,6200 | 5,5 % | 0,5844 | 7,2 % | 0,001 | 26,0 % | +1,7 % |

- **Trên phần chấm, `cfg12` kém T060 1,1 %.** DM `cfg12` so với T060: t = 1,83, p hai phía = 0,069. Kém hơn nhưng chưa có ý
  nghĩa ở mức 5 %.
- Theo fold chấm, `cfg12` so với T060: −2,2; +1,3; −1,6; −1,6; −1,2; −1,1 %. Như vậy kém ở 5/6 fold.
- Trên validation, `cfg12` hơn T060 0,86 % (p = 0,20), cũng không có ý nghĩa. Phần hơn trên validation không mang sang
  phần chấm. Đây là trường hợp quen thuộc: chọn cái tốt nhất trong 30 cấu hình mà khác biệt nằm trong nhiễu, thì con số
  validation của cái được chọn bị lạc quan (mục 1, "Luật chọn").
- Số cây: 69–260 ở validation, 192–274 ở test0–test3, nhưng 1.745 và 1.523 ở test4, test5. Với lá lớn, mỗi cây học ít,
  nên early stopping chạy lâu hơn hẳn. Cả 12 fold mất 84 s.
- **Sanity (C09, H16) vẫn đạt:**
  - xáo nhãn: skill −0,01 % so với hằng số;
  - bỏ gap: +0,24 % trên toàn bộ, +0,78 % ở 4 phiên đầu mỗi fold, +0,11 % ở các phiên còn lại.
- Các điều kiện ngưỡng của H7 vẫn đạt ở `cfg12`:
  - skill so với naive hiệu chỉnh 23,1 % (val) và 26,0 % (chấm);
  - DM so với HAR p = 0,004 (val) và 0,001 (chấm);
  - fold tệ nhất so với naive hiệu chỉnh 10,2 % (val) và 11,0 % (chấm).

## 4. Quyết định

- **Giữ `cfg12`.** Luật đã khai là chọn trên validation, phần chấm chỉ để báo. Đổi về `cfg00` vì nó tốt hơn trên phần chấm
  là chọn bằng dữ liệu chấm, đúng điều ADR-0013 mục 4 cấm. Làm vậy thì con số chấm báo cáo không còn là ước lượng không
  thiên lệch. Cách xử lý này giống T052: HAR mức đứng nhất phần chấm nhưng không được chọn lại.
- **Con số báo cáo của LightGBM từ nay là của `cfg12`:** skill 7,2 % so với HAR trên phần chấm. Con số 8,2 % của T060 vẫn
  giữ trong log T060, ghi rõ là trước tinh chỉnh.
- **Bài học cho T062** (ablation; quyết định giữ/bỏ nhóm feature cũng trên validation): luật "nhỏ nhất là chọn" không
  phân biệt được khác biệt thật với nhiễu khi khác biệt dưới 1 %. Trước khi chạy T062 nên khai thêm một ngưỡng nhiễu, ví dụ
  "chỉ đổi khi DM trên validation có p < 0,05, không thì giữ bản đang dùng". Ngưỡng này phải chốt trước khi chạy.
  - Đã làm ở T062 (log T062 mục 1): ngưỡng là DM một phía qua Holm–Bonferroni 5 % trên họ 16 thay đổi. T062 cũng đo được
    lợi thế sân nhà của `cfg12` trên chính các fold validation này (log T062 mục 3.3).
- Không mở rộng `min_data_in_leaf`. Lý do: phần chấm không xác nhận hướng "lá càng lớn càng tốt", và mở thêm vòng tìm trên
  validation chỉ làm con số validation lạc quan thêm.

## 5. Mức QLIKE so với tài liệu và với mức sàn của bài toán

**Mục đích.** Trả lời câu hỏi "QLIKE khoảng 0,58 là tốt hay chưa", và chốt cách trình bày ở chương 7 của report.

### 5.1. Không so mức QLIKE tuyệt đối giữa các bài

Mức QLIKE phụ thuộc vào bốn thứ, đều khác nhau giữa các bài:

- **Độ nhiễu của nhãn.** Các bài báo dưới đây dùng RV tính từ dữ liệu trong ngày, nhãn ít nhiễu. Nhãn ở đây là trung
  bình 5 lợi suất ngày bình phương, nhiễu hơn hẳn (mục 5.3).
- **Công thức.** Ở đây là `y²/h² − ln(y²/h²) − 1` (Patton 2011), tối thiểu bằng 0. Một số bài dùng `ln h² + y²/h²`, lệch
  một hằng số. Ghi chú tài liệu của kế hoạch không ghi R26 dùng công thức nào.
- **Horizon và thị trường.**
- **Giai đoạn.** Cùng `cfg12` mà QLIKE validation là 0,620 và phần chấm là 0,584. Chỉ đổi nửa năm đã lệch 6 %, gần bằng
  phần LightGBM thắng HAR.

Ví dụ dễ hiểu nhầm: R26 báo HAR có QLIKE 0,623 ở h = 5 trên S&P 500, gần bằng HAR ở đây (0,630). Sự trùng này không phải
bằng chứng gì, vì nhãn khác và chưa kiểm được công thức.

### 5.2. So tương đối với HAR trên cùng dữ liệu

| Tài liệu | Dữ liệu | Horizon | ML so với HAR |
|---|---|---|---|
| R24: Christensen, Siggaard & Veliyev (2023), *J. Financial Econometrics* 21(5) | 29 mã DJIA, 2001–2017 | 1 tuần | MSE (bảng 4–5): gradient boosting chỉ với lag HAR 1,164 (kém 16 %); thêm 9 biến 0,930 (tốt hơn 7 %); random forest thêm biến 0,796 |
| R25: Audrino & Chassot (2026), *Int. J. Forecasting* 42(2) | 1.445 mã Mỹ, test 2022–2023 | 1 ngày | QLIKE (bảng 5): GBT 0,350 so với HAR-WLS từng mã 0,314, kém 11,5 % khi cùng đầu vào |
| R26: Kılıç (2025), FEDS Working Paper 2025-061 | S&P 500; 40 mã | 5 ngày | QLIKE (bảng 2): XGB 0,621, LSTM 0,619 so với HAR 0,623 (hơn 0,3–0,6 %); 40 mã (bảng 10): ML tốt nhất thua HAR có ý nghĩa ở 52,5 % số mã, thắng có ý nghĩa 0 % |
| Ở đây (T060, T061) | khoảng 250–300 mã VN mỗi phiên (31.950 ô / 126 phiên chấm) | 5 phiên | QLIKE phần chấm: LightGBM chỉ với 3 feature của HAR +2,7 % (p = 0,065; cấu hình T060, log T060 mục 6); với 19 feature (`cfg12`) +7,2 % (p = 0,001) |

- Cùng đầu vào với HAR thì cây không thắng được HAR. Điều này khớp R25 và R26.
- Thêm biến ngoài lag thì thắng khoảng 7 %. Con số này gần R24 (gradient boosting có thêm biến, 0,930).
- Kết quả ở đây vì vậy nằm trong vùng tài liệu báo cáo, không cao bất thường. Kết quả cao bất thường là dấu hiệu cần nghi
  rò rỉ (H16 đã kiểm, mục 3).

### 5.3. Mức sàn: QLIKE nhỏ nhất có thể, kể cả khi biết σ thật

Nhãn `y² = (r₁² + … + r₅²)/5`. Nếu `rᵢ = σ·zᵢ` với σ không đổi trong tuần, thì với dự báo đúng `h = σ` có
`QLIKE = X − ln X − 1`, trong đó `X = Σzᵢ²/5`, `E[X] = 1`. Phần này không giảm được bằng bất kỳ mô hình nào.

| Giả định về zᵢ | Sàn QLIKE | Cách tính |
|---|---|---|
| chuẩn | 0,213 | chính xác: `ln(2,5) − ψ(2,5)`; mô phỏng 2 triệu mẫu cho 0,2135 |
| Student-t, độ nhọn 6,04 (ν = 5,97) | 0,330 | mô phỏng 2 triệu mẫu, seed 1 |
| Student-t, độ nhọn 7,54 (ν = 5,32) | 0,353 | như trên |

- Độ nhọn 6,04 và 7,54 lấy từ EDA (log EDA, "Độ nhọn theo mẫu"). Đó là excess kurtosis 3,04 (universe 2016–2026) và 4,54
  (12/2022–11/2026), cộng 3. ν được chọn để t(ν) có cùng độ nhọn: `3 + 6/(ν − 4)`.
- Hai số này là độ nhọn **không điều kiện** (gộp mọi mã, mọi giai đoạn), luôn lớn hơn độ nhọn khi đã biết σ. Vì vậy 0,33–0,35
  có xu hướng cao hơn sàn thật.
- Ngược lại, σ thay đổi ngay trong tuần và các phiên không khớp lệnh thêm nhiễu mà giả định trên chưa tính. Hai yếu tố này
  kéo sàn lên.
- Ước lượng làm việc: **sàn khoảng 0,21–0,35**.

| Mức | QLIKE phần chấm |
|---|---|
| naive thô | 0,900 |
| naive hiệu chỉnh (mốc KPI) | 0,789 |
| HAR-log | 0,630 |
| LightGBM `cfg12` | 0,584 |
| sàn ước lượng | 0,21–0,35 |

- Trên quãng từ naive hiệu chỉnh xuống sàn, LightGBM đi được 36–47 %: `(0,789 − 0,584) / (0,789 − sàn)` với sàn 0,213 và
  0,353. HAR đi được 28–37 %.
- Vậy vẫn còn chỗ cải thiện, nhưng ít hơn nhiều so với con số 0,58 gợi ra. Khoảng 36–60 % của 0,584 là nhiễu nhãn (sàn chia cho 0,584) mà
  mô hình nào cũng không bỏ được.

### 5.4. Quyết định cho report

- Chương 7 báo skill so với HAR và so với naive hiệu chỉnh, kèm mức sàn ở mục 5.3. Không đặt mức QLIKE ở đây cạnh mức QLIKE
  của bài khác.
- Bảng so tài liệu dùng tỉ lệ so với HAR (mục 5.2), ghi rõ khác biệt về nhãn, horizon, thị trường.
- Kết luận "LightGBM thắng HAR" chờ T063. R26 cho thấy thắng khi gộp mọi mã vẫn có thể đi kèm thua ở nhiều mã riêng lẻ.

Đoạn tính sàn (chạy lại được):

```python
import numpy as np
from scipy.special import digamma

k = 5
print(np.log(k / 2) - digamma(k / 2))                 # 0,2131: lợi suất chuẩn
rng = np.random.default_rng(1)
for kurt in (6.04, 7.54):                             # độ nhọn không điều kiện ở EDA
    nu = 4 + 6 / (kurt - 3)
    z = rng.standard_t(nu, (2_000_000, k)) / np.sqrt(nu / (nu - 2))
    x = (z**2).mean(1)
    print(kurt, nu, np.mean(x - np.log(x) - 1))       # 0,330; 0,353
```

## 6. Còn lại

- Bộ run MLflow chính thức sau khi commit; các run hiện tại mang `git_commit` dạng `-dirty`.
- Dự báo của `cfg12` đang nằm ở `data/processed/ml_lgbm`. M5 (predict, fallback) sẽ dùng cấu hình này.

## 7. Thử nghiệm để sau: vòng Bayesian (Optuna) kiểm chứng (ghi 20/12/2026)

**Bối cảnh.** Chiến lược tinh chỉnh tham khảo có 5 bước:

1. random search 20–50 lần thử;
2. thu hẹp vùng tối ưu;
3. Bayesian (Optuna, TPE) 50–200 lần thử;
4. pruning nếu mỗi lần thử quá 1 phút;
5. luôn giữ một tập test riêng.

**Đối chiếu với T061:**

| Bước | Trạng thái | Căn cứ |
|---|---|---|
| 1 | Đã làm | 30 cấu hình Latin hypercube trên 6 fold validation (mục 1) |
| 2, 3 | Chưa làm | Mục 4: không mở rộng lưới; mục 1: không dùng Optuna với 30 lần thử |
| 4 | Không cần | Mỗi cấu hình (6 fold) mất trung vị 35,6 giây, tối đa 75,9 giây (`tuning_val.csv`); trong mỗi fold đã có early stopping 100 vòng |
| 5 | Đã làm | Fold chấm bị lọc trước khi fit (`test_khong_doc_fold_cham`), chỉ chạy một lần cho cấu hình đã chọn |

Chiến lược tham khảo dùng k-fold xáo ngẫu nhiên. Cách đó không áp dụng ở đây:

- Nhãn RV 5 phiên của hai dòng liền nhau dùng chung 4 phiên tương lai.
- Hệ thống giữ walk-forward với khoảng trống 5 phiên (ADR-0013 mục 4).

**Lý do chưa chạy bước 2–3** (số từ `data/processed/ml_lgbm_tune/tuning_val.csv`):

- **Mặt QLIKE trên validation gần như phẳng.**
  - 11/30 cấu hình nằm trong 0,5 % so với cấu hình tốt nhất; 20/30 nằm trong 1 %.
  - 5 cấu hình đầu cách nhau 0,15 %.
- **Lợi thế của cấu hình được chọn không mang sang phần chấm, ngay ở 30 lần thử.**
  - `cfg12` hơn `cfg00` 0,86 % trên validation (p = 0,20), nhưng kém 1,1 % trên phần chấm, ở 5/6 fold (mục 3).
  - Thêm 50–200 lần thử trên cùng 126 phiên validation làm thiên lệch chọn lớn thêm.
- **Chỉ `min_data_in_leaf` có ảnh hưởng rõ** (mục 2).
- **Quyết định 20/12/2026: giữ `cfg12`**, ưu tiên hoàn thiện các phần còn lại của hệ thống trước.

**Thiết kế nếu làm lại** (phải ghi trước kỳ vọng và luật vào log mới trước khi chạy):

- **Bước 1:** dùng lại 30 cấu hình của T061 làm phần random search, không chạy lại.
  - QLIKE theo fold đã có trong `tuning_val_by_fold.csv`.
- **Bước 2:** thu hẹp và mở chỗ T061 chạm biên:
  - `min_data_in_leaf` 3.000–50.000, thang log;
  - thêm `lambda_l2`, `bagging_fraction`, hai tham số chưa từng được tinh chỉnh;
  - `num_leaves`, `learning_rate`, `feature_fraction` lấy liên tục quanh vùng tốt.
- **Bước 3:** TPE khoảng 70 lần thử, mục tiêu là QLIKE gộp trên val0–val3. Seed cố định.
- **Xác nhận:**
  - So cấu hình tốt nhất của TPE với `cfg12` trên val4–val5. Hai fold này vòng tìm không đọc.
  - Chỉ đổi khi DM một phía có p < 0,05. Không thì giữ `cfg12`.
- **Pruning:** không dùng, vì mỗi lần thử dưới 1 phút.
  - Nếu sau này mỗi lần thử vượt 1 phút: báo QLIKE sau từng fold, dùng `MedianPruner`.
- **Fold chấm:** không đụng. Nếu cấu hình mới qua luật xác nhận thì mới chấm một lần, rồi chạy lại T062–T067, T071,
  T072 trên cấu hình mới.
- **Chi phí:**
  - thêm `optuna` vào extra `train` của `vnstock-ml` và `uv.lock`;
  - khoảng 40–60 phút máy với 4 luồng.
