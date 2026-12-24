# Vì sao LightGBM: so với hồi quy 19 feature, XGBoost, Random Forest, LSTM (T069 mở rộng)

- **Ngày:** 23/12/2026
- **Kế hoạch:** T069 (Could, M4) chỉ có LSTM trên top 50 mã (giả thuyết H15). Ở đây mở rộng thành bốn mô hình đối chứng,
  chấm trên toàn universe.
- **Vì sao làm:** hai câu hỏi về việc chọn LightGBM chưa có số đo.
  - Log T060 mục 6: với đúng 3 đầu vào của HAR, LightGBM chỉ ngang HAR; phần thắng đến từ 16 feature thêm. Vậy một hồi
    quy tuyến tính có đủ 19 feature đã đủ chưa?
  - LightGBM được chọn thay cho XGBoost, Random Forest, LSTM dựa vào tài liệu (Grinsztajn và cộng sự 2022; M5,
    Makridakis và cộng sự 2022), chưa đo trên dữ liệu của bài.
- **Code:** notebook [`20261223-dang-m4-02-model-comparison.ipynb`](../../notebooks/ds/20261223-dang-m4-02-model-comparison.ipynb). Bốn mô hình đối chứng chỉ nằm trong notebook, không
  vào `pipelines/ml`; notebook gọi lại từ đó phần chia fold, HAR, LightGBM và các phép kiểm định.

## 1. Thiết kế (ghi trước khi chấm trên phần test)

**Đã thấy gì trước khi ghi mục này:** thời gian chạy và QLIKE trên fold val0 của vài cấu hình, và bảng validation đầy đủ của
hồi quy tuyến tính (mục 2.1). Chưa mô hình nào ở đây được chấm trên phần test.

### 1.1 Điều kiện chung

| Điều kiện | Giá trị | Vì sao |
|---|---|---|
| Dữ liệu | `gold.ml_features` v3, `feature_set_version` `v1-4c9e186d`, `data_version` `f1b50df1…` | Cùng dữ liệu với lần chạy LightGBM và HAR hiện tại |
| Feature | 19 feature v1 cho mọi mô hình | Chỉ đổi thuật toán |
| Dòng train | Ô universe có nhãn, cửa sổ 1.000 phiên, `s + H < t` | Như T060. Riêng hồi quy chọn cửa sổ như HAR |
| Dò tham số | Chỉ trên 6 fold validation, chọn QLIKE nhỏ nhất | Luật của T052, T061. `tune` cắt bỏ mọi phiên sau fold validation cuối |
| Ngân sách | 30 cấu hình mỗi mô hình (hồi quy: 24, là toàn bộ lưới) | Bằng LightGBM ở T061, để không mô hình nào thua vì ít được chỉnh hơn |
| Tập ô chấm | 37.431 ô validation, 31.950 ô test (126 phiên mỗi phần) | Tập ô của T060–T068; code dừng nếu số ô khác |
| Kiểm định | DM trên QLIKE theo phiên, bootstrap khối cho skill, MCS 90 % | Cùng hàm với T063 |

### 1.2 Bốn mô hình

- **Hồi quy tuyến tính 19 feature (`lin19`).** Cách fit của HAR-log: gộp mọi mã, fit lại mỗi phiên, cửa sổ cuộn.
  - Nhóm biến động lấy ln như HAR; bỏ `vol_ratio` vì bằng ln cc5 − ln cc60; sàn thành biến giả.
  - Lưới: loss {OLS, WLS, GLM Gamma} × {không, có |r1|, |ret5|, |ret20|, |dist_ma20|} × cửa sổ {250, 500, 750, 1.000}.
  - GLM Gamma có deviance bằng 2·QLIKE, tức cùng loss với LightGBM. Nhờ vậy so được dạng hàm mà không lẫn với loss.
  - |x| là phi tuyến làm bằng tay. Thêm vào để hồi quy có cơ hội tốt nhất.
- **XGBoost (`xgb`).** `reg:gamma` trên y², cây mọc theo lá, lưới tham số giống hệt lưới LightGBM ở T061, dừng sớm và fit
  lại như LightGBM.
- **Random Forest (`rf`).** scikit-learn. Lưới: target {ln y² + smearing từ out-of-bag, y²}, số dòng tối thiểu mỗi lá
  10–3.000, tỉ lệ feature 0,2–0,8, tỉ lệ mẫu 0,15–0,6. Dò với 100 cây, bản cuối 500 cây.
- **LSTM (`lstm`).** Chuỗi 22 phiên của 19 feature (T069), loss QLIKE, AdamW.
  - Lưới: hidden 16–128, 1–2 lớp, dropout 0–0,4, learning rate 1e−4 – 3e−3, weight decay 0 – 1e−2.
  - Dừng sớm đo mỗi 16 bước. Chạy thử trên val0 cho điểm tốt nhất ở epoch 1–4, nên đo theo epoch là quá thưa.
  - Dò với 1 seed. Bản cuối là trung bình 5 seed (Gu, Kelly & Xiu 2020), có lợi cho LSTM.

### 1.3 Nhịp fit lại: phép tách cần có

Hồi quy fit lại **mỗi phiên**; LightGBM trong walk-forward fit **một lần mỗi 21 phiên**. Production thì train tuần (ADR-0013
mục 4). So hai bản đó với nhau là lẫn hai thứ: thuật toán và độ mới của mô hình. Vì vậy đo thêm:

| Bản | Fit lại | Dùng để |
|---|---|---|
| `lin19_r21` | mỗi 21 phiên | so với `lgbm`: cùng nhịp walk-forward |
| `lin19_r5`, `lgbm_r5` | mỗi 5 phiên | so với nhau: cùng nhịp production |

`lgbm_r5` giữ nguyên tham số T061, chỉ đổi nhịp.

### 1.4 Kỳ vọng ghi trước (đọc trên phần test)

| # | Kỳ vọng | Lý do |
|---|---|---|
| A1 | `lin19` thắng HAR có ý nghĩa (DM một phía p < 0,05) | Phần thắng của LightGBM đến từ feature thêm (log T060 mục 6) |
| A2 | `lin19` và LightGBM không khác nhau có ý nghĩa (DM hai phía p > 0,05) | Trên validation hồi quy đạt 0,6141, LightGBM 0,6197 |
| A3 | Cùng nhịp fit lại thì LightGBM tốt hơn hồi quy | Hồi quy hưởng lợi từ fit lại mỗi phiên |
| A4 | XGBoost ngang LightGBM (DM hai phía p > 0,05) | Cùng loại cây, cùng loss, cùng lưới |
| A5 | Random Forest kém LightGBM, tốt hơn HAR | Loss bình phương không khớp QLIKE (như Spark GBT, log T068) |
| A6 (H15) | LSTM không tốt hơn LightGBM có ý nghĩa | R26, R29; Grinsztajn và cộng sự 2022 |

**Luật đọc kết quả:**

- Phần test chỉ để báo cáo. Không đổi `@challenger` hay `@champion` dựa trên bảng này.
- Một mô hình thắng LightGBM có ý nghĩa ở **cả** validation và test thì đưa vào vòng chọn tiếp theo, chọn lại bằng dữ
  liệu mới.
- Không thắng thì ghi đúng như vậy, kể cả khi kết luận là LightGBM không cần thiết cho độ chính xác.

## 2. Kết quả

### 2.1 Dò tham số trên validation

| Mô hình | Số cấu hình | QLIKE nhỏ nhất / trung vị / lớn nhất | Cấu hình được chọn |
|---|---|---|---|
| `lin19` | 24 | 0,6141 / 0,6253 / 0,6410 | WLS, có \|x\|, cửa sổ 250 phiên |
| `rf` | 30 | 0,6226 / 0,6342 / 0,6518 | target y², ≥ 30 dòng mỗi lá, 20 % feature, 30 % mẫu |
| `xgb` | 30 | 0,6200 / 0,6245 / 0,6275 | 127 lá, `min_child_weight` 10.000, learning rate 0,05, 50 % feature |
| `lstm` | 30 (1 seed) | 0,6145 / 0,6250 / 0,6318 | hidden 64, 2 lớp, không dropout, learning rate 1e−3, weight decay 1e−4 |

- XGBoost chọn đúng bộ tham số mà LightGBM đã chọn ở T061. Hai công cụ độc lập cho cùng một kết luận về độ phức tạp.
- LSTM ít nhạy với tham số: trung bình theo từng mức chỉ chênh tối đa 0,0025. Điểm 0,6145 của cấu hình thắng đo bằng 1 seed; trung
  bình 5 seed ở bản cuối cho 0,6188, nên 0,6145 có phần do may.
- Random Forest: target y² tốt hơn ln y² + smearing (trung bình 0,627 so với 0,639).
- Hồi quy: cửa sổ ngắn (250 phiên) tốt hơn 1.000 phiên ở mọi loss, giống lựa chọn của HAR (`harlog_pool_wls_w250`).

![Mọi cấu hình đã thử](2026-12-23-ml-alternatives-t069/10-tuning.png)

### 2.2 Bảng so sánh

**Phần test** (31.950 ô, 126 phiên). Khoảng tin cậy 95 % bằng stationary bootstrap, 10.000 lần, khối 5 phiên.

| Mô hình | QLIKE | Skill so với `naive_cal` | Skill so với HAR-log | MAE của σ | Spearman | Precision top 10 % |
|---|---|---|---|---|---|---|
| `naive_cal` | 0,7893 | 0 | −25,4 % | 0,0100 | 0,502 | 0,368 |
| HAR-log | 0,6295 | 20,2 % | 0 | 0,0084 | 0,528 | 0,387 |
| `lin19` | 0,5973 | 24,3 % | 5,1 % [2,9; 7,2] | **0,0081** | 0,550 | 0,379 |
| LSTM (5 seed) | 0,5836 | 26,1 % | 7,3 % [4,1; 10,7] | 0,0084 | **0,554** | 0,390 |
| **LightGBM** | 0,5833 | 26,1 % | 7,3 % [4,0; 11,0] | 0,0084 | 0,544 | **0,400** |
| XGBoost | 0,5825 | 26,2 % | 7,5 % [4,2; 11,1] | 0,0084 | 0,544 | **0,400** |
| Random Forest | **0,5805** | **26,5 %** | 7,8 % [4,4; 11,5] | 0,0084 | 0,549 | 0,398 |

**LightGBM so với từng mô hình** (skill > 0: LightGBM tốt hơn; p hai phía):

| So với | Validation | Test |
|---|---|---|
| `lin19` | −0,9 % [−3,2; 1,3], p 0,50 | 2,3 % [−0,1; 5,2], p 0,13 |
| Random Forest | 0,3 % [−0,4; 0,8], p 0,47 | −0,5 % [−1,2; 0,1], p 0,22 |
| XGBoost | 0,0 % [−0,3; 0,3], p 0,98 | −0,1 % [−0,4; 0,1], p 0,36 |
| LSTM | −0,2 % [−1,3; 0,9], p 0,81 | 0,0 % [−0,8; 0,8], p 0,96 |

![Mức hơn HAR](2026-12-23-ml-alternatives-t069/02-skill-vs-har.png)

![LightGBM so với từng mô hình](2026-12-23-ml-alternatives-t069/03-lightgbm-vs-others.png)

- **MCS 90 %** trên {HAR, `lin19`, RF, XGBoost, LSTM, LightGBM}: chỉ loại HAR, giữ cả năm mô hình còn lại, ở cả validation
  và test.
- **Câu "MCS 90 % chỉ còn LightGBM" ở [log T063](2026-12-17-ml-inference-t063.md) chỉ đúng trong tập 7 mô hình khi đó**
  (LightGBM và 6 mốc). Thêm các mô hình ở đây thì LightGBM không còn là mô hình tốt nhất duy nhất. Report phải viết theo
  bảng này.

### 2.3 Thêm feature hay thuật toán?

QLIKE test: HAR 0,6295 → `lin19` 0,5973 → LightGBM 0,5833.

- **Khoảng 70 % mức cải thiện trên test đến từ thêm feature** (0,0322 trên 0,0462). Phần này có ý nghĩa ở cả hai phần dữ liệu:
  validation p < 0,001, test p 0,0005 (hai phía).
- **Khoảng 30 % đến từ phi tuyến** (0,0140). Phần này chưa chắc: test p 0,13, còn trên validation thì đổi dấu (hồi quy tốt
  hơn 0,9 %).
- Theo fold, hồi quy tốt hơn LightGBM ở 8/12 fold. LightGBM thắng ít fold hơn nhưng thắng đậm: test1 0,531 so với 0,586,
  test4 0,567 so với 0,611.

![Thêm feature hay thuật toán](2026-12-23-ml-alternatives-t069/04-gain-decomposition.png)

![Theo thời gian](2026-12-23-ml-alternatives-t069/07-over-time.png)

**Cùng nhịp fit lại** (skill của LightGBM so với hồi quy):

| Nhịp | QLIKE test hồi quy / LightGBM | Validation | Test |
|---|---|---|---|
| 21 phiên | 0,5987 / 0,5833 | 0,5 % [−2,2; 3,1] | 2,6 % [0,1; 5,3], p 0,097 hai phía |
| 5 phiên (production) | 0,5978 / 0,5827 | −0,6 % [−3,1; 1,8] | 2,5 % [0,1; 5,2], p 0,096 hai phía |

- LightGBM gần như không cần train dày hơn: nhịp 5 phiên chỉ tốt hơn 21 phiên 0,1 % ở cả hai phần. Train tuần như DAG hiện
  tại là đủ.

### 2.4 Top 50 mã thanh khoản (tập mã của GARCH, 6.300 ô test)

| LightGBM so với | Validation | Test |
|---|---|---|
| HAR-log | 9,5 %, p 0,007 | 5,2 %, p 0,053 |
| `lin19` | 5,8 %, p 0,25 | **5,3 %, p 0,003** |
| Random Forest | −0,1 %, p 0,93 | −0,4 %, p 0,56 |
| XGBoost | 0,0 %, p 1,00 | 0,0 %, p 0,81 |
| LSTM | 1,3 %, p 0,44 | 1,3 %, p 0,076 |

- p hai phía. Trên nhóm mã lớn, hồi quy chỉ ngang HAR ở phần test (0,4753 so với 0,4751), nên phi tuyến có ích hơn ở nhóm này.
- Phép so với `lin19` ở đây là khám phá: nhóm top 50 được khai cho H15, không khai cho hồi quy.

### 2.5 Chi phí và tính tái lập

Trung vị của 12 fold, 4 luồng CPU (LSTM: RTX 4060 Ti). Mỗi fold gồm fit có early stopping và fit lại cả cửa sổ.

| Mô hình | Giây fit mỗi fold | So với LightGBM | Cần thêm |
|---|---|---|---|
| `lin19` | 0,8 (21 lần fit) | 0,2 lần | – |
| **LightGBM** | 4,2 | 1 | – |
| XGBoost | 8,5 | 2 lần | thêm một thư viện |
| Random Forest (500 cây) | 36 | khoảng 9 lần | – |
| LSTM (5 seed) | 78 | khoảng 18 lần, trên GPU | GPU, PyTorch 4,2 GB |

**Kết quả có đổi theo số luồng CPU không** (fold val1, toàn universe, so với bản 4 luồng):

| Số luồng | 1 | 2 | 6 | 8 | 16 |
|---|---|---|---|---|---|
| LightGBM, lệch tương đối lớn nhất | 0 | 0 | 0 | 0 | 0 |
| XGBoost, lệch tương đối lớn nhất | 6,4 % | 7,3 % | 6,2 % | 7,2 % | 6,2 % |

- LightGBM chạy với `deterministic=True` nên trùng từng bit ở mọi số luồng. XGBoost đổi cả số cây tốt nhất (83–99 cây ở fold này).
- Trên cả 12 fold, XGBoost 4 so với 6 luồng lệch tối đa 18 % ở một ô, trung bình 1,7 %; QLIKE chung chỉ đổi 0,0002.
- **Để làm gì:** máy train và container có thể khác số luồng. Với LightGBM, kiểm "chạy lại ra cùng số" là so bằng tuyệt đối; với
  XGBoost thì không làm được, trừ khi cố định số luồng ở mọi nơi.

### 2.6 Kiểm cách đo trên dữ liệu biết trước đáp án

Nhãn được sinh ra từ một công thức biết trước trên feature thật của 59 mã, nên biết điểm QLIKE tốt nhất có thể đạt. Bảng ghi phần QLIKE
cao hơn mức đó (0 là hoàn hảo).

| Mô hình | Quy luật thật tuyến tính | Quy luật có ngưỡng và tương tác |
|---|---|---|
| HAR-log | 0,017 | 0,072 |
| Hồi quy 19 feature, cửa sổ 250 / 1.000 phiên | 0,003 / 0,000 | 0,050 / 0,048 |
| LSTM | 0,000 | 0,021 |
| XGBoost | 0,001 | 0,018 |
| Random Forest | 0,002 | 0,037 |
| LightGBM | 0,001 | 0,019 |

- Cách đo nhận ra đúng mô hình phù hợp ở cả hai trường hợp, nên kết quả "ngang nhau" ở mục 2.2 không phải do cách đo.
- Một điều trái kỳ vọng ban đầu: ở quy luật tuyến tính, hồi quy cửa sổ 250 phiên kém các mô hình khác. Nhãn sinh ra không đổi quy luật
  theo thời gian, nên cửa sổ ngắn chỉ thêm nhiễu; với 1.000 phiên thì hồi quy đạt đúng mức tốt nhất.

![Dữ liệu sinh ra](2026-12-23-ml-alternatives-t069/01-synthetic-truth.png)

### 2.7 Với 126 phiên, kiểm định phát hiện được chênh lệch cỡ nào

Mô phỏng: lấy chuỗi chênh lệch QLIKE theo phiên, trừ trung bình, cộng một mức chênh lệch biết trước, bốc lại theo khối 1.000 lần rồi chạy
Diebold–Mariano hai phía 5 %.

| Chênh lệch thật | 0 | 1 % | 2 % | 3 % | 4 % | 5 % |
|---|---|---|---|---|---|---|
| LightGBM và hồi quy: tỉ lệ phát hiện | 9 % | 8 % | 21 % | 51 % | 87 % | 99 % |
| LightGBM và XGBoost: tỉ lệ phát hiện | 7 % | 100 % | 100 % | 100 % | 100 % | 100 % |

- So với hồi quy: mức quan sát 2,3 % chỉ có khoảng 30 % cơ hội được phát hiện. "p 0,13" ở đây là chưa đủ dữ liệu để kết luận, không
  phải bằng chứng hai mô hình ngang nhau.
- So với XGBoost: 1 % đã đủ để phát hiện, nên có thể nói hai mô hình ngang nhau thật.

![Lực kiểm định](2026-12-23-ml-alternatives-t069/09-test-power.png)

## 3. Kết luận

| # | Kỳ vọng | Kết quả |
|---|---|---|
| A1 | `lin19` thắng HAR | **Đúng:** 5,1 % [2,9; 7,2], p một phía 0,0002 |
| A2 | `lin19` và LightGBM không khác nhau có ý nghĩa | **Đúng:** p 0,13; validation p 0,50 |
| A3 | Cùng nhịp thì LightGBM tốt hơn hồi quy | **Chưa chắc:** test đúng chiều (2,5–2,6 %, p hai phía 0,10), validation không thấy |
| A4 | XGBoost ngang LightGBM | **Đúng:** p 0,36; validation p 0,98 |
| A5 | Random Forest kém LightGBM, tốt hơn HAR | **Sai vế đầu:** RF ngang LightGBM (test tốt hơn 0,5 %, p 0,22). Vế sau đúng |
| A6 (H15) | LSTM không tốt hơn LightGBM | **Đúng**, cả toàn universe và top 50 |

**Vì sao vẫn giữ LightGBM làm ứng viên:**

1. **Độ chính xác không phải lý do phân biệt.** LightGBM, XGBoost, Random Forest và LSTM ngang nhau; không mô hình nào thắng
   LightGBM có ý nghĩa ở cả validation và test, nên theo luật ở mục 1.4 không đổi ứng viên.
2. **Chi phí thấp nhất trong bốn mô hình phi tuyến** (mục 2.5), chạy trên CPU, hợp với train tuần trong container 4 GB.
3. **Tái lập được từng bit** ở mọi số luồng CPU; XGBoost thì không (mục 2.5).
4. **Đã qua toàn bộ quy trình:** calibration, ổn định, cổng duyệt, model card, chấm bóng (T063–T083). Đổi sang mô hình ngang
   điểm thì phải làm lại hết mà không được gì.

**Điều phải nói thẳng trong report:**

- Phần thắng HAR chủ yếu đến từ feature, không phải từ LightGBM.
- Hồi quy 19 feature đơn giản, đọc được hệ số, đạt khoảng 70 % mức cải thiện. Lợi thế của LightGBM so với nó là 2,3 % trên
  test và chưa có ý nghĩa thống kê trên toàn universe.

## 4. Giới hạn

- Phần test này đã được dùng từ T060 tới T068. Bốn mô hình mới chỉ chấm một lần, nhưng người thiết kế đã biết kết quả của
  LightGBM trên đó.
- Hồi quy được chọn cửa sổ (250–1.000 phiên), LightGBM thì cố định 1.000 phiên từ T060. Chưa đo LightGBM với cửa sổ ngắn hơn.
- 126 phiên test: so với hồi quy, chênh lệch dưới khoảng 4 % chưa chắc phát hiện được (mục 2.7).
- Dữ liệu là bản kéo DNSE trên máy DS, không phải `gold.bars_1d` trên lake.
- Các mô hình đối chứng không có run MLflow, vì không phải ứng viên và không nằm trong `pipelines/ml`. Số liệu tái lập bằng notebook.

## 5. Chạy lại

Mở notebook [`20261223-dang-m4-02-model-comparison.ipynb`](../../notebooks/ds/20261223-dang-m4-02-model-comparison.ipynb). Cách cài XGBoost 3.5.0 và PyTorch 2.14.1 ra thư mục riêng
nằm ở phụ lục của notebook; hai thư viện này không thêm vào `uv.lock` vì chỉ dùng cho phép so.

| Cờ | Chạy gì | Thời gian đo được |
|---|---|---|
| mặc định | dữ liệu sinh ra + mẫu 59 mã, vẽ lại mọi hình | khoảng 8 phút; 1 phút nếu kết quả mẫu đã lưu |
| `RUN_FULL = True` | thêm 5 mô hình trên toàn universe, 12 fold, và ba bản đổi nhịp train | 34 phút |
| `RUN_TUNE = True` | dò lại tham số trên validation | hồi quy 2, XGBoost 22, Random Forest 33, LSTM 79 phút |

Kết quả trung gian ở `data/processed/ml_t069/` (không vào Git); mẫu nhỏ ở `data/samples/ml_t069_sample.parquet`.

## Tài liệu tham khảo

- Corsi (2009), HAR; Patton (2011), QLIKE; Hansen, Lunde & Nason (2011), MCS; Diebold & Mariano (1995).
- Grinsztajn, Oyallon & Varoquaux (2022), cây so với deep learning trên dữ liệu bảng. Ở đây LSTM ngang cây, không thua rõ.
- Christensen, Siggaard & Veliyev (2023): ML thắng HAR khi có biến ngoài lag biến động. Khớp với mục 2.3.
- Audrino & Chassot (2026): hồi quy fit lại thường xuyên khó bị đánh bại. Khớp với việc `lin19` bám sát LightGBM.
- Gu, Kelly & Xiu (2020), lấy trung bình nhiều seed cho mạng nơ-ron. McCullagh & Nelder (1989), GLM Gamma.
