# 2026-12-15 — Walk-forward, thước đo và các mốc naive / EWMA / HAR / GARCH (M3: T050–T055)

**Loại:** Số đo · **Máy:** máy DS (Windows, venv, MLflow 3.18 chạy local) · **Code:** `pipelines/ml/src/vnstock_ml/{modeling,tracking/mlflow_io.py,train.py}` ·
**ADR:** 0013 mục 1, 4, 5 · **Trước đó:** [lưới phiên, nhãn, feature M2](2026-12-15-ml-features-labels.md)

Chạy lại: `python -m vnstock_ml.train baselines --garch-top 50 --sanity`, với `VNSTOCK__ML__DATA__SOURCE=dnse_crawl`
(bản kéo DNSE 10/12/2026, `data_version` `sha256:f1b50df1…87250066`). Toàn bộ số dưới đây lấy từ lần chạy đó, trừ chỗ
ghi rõ là lưới đầy đủ 25 biến thể (chạy bằng cùng code, thêm cửa sổ expanding và HAR mức). Lần chạy đầu (trước commit) mất 361 s. Lần chạy chính thức sau commit `ead6f08` mất
324 s và cho số trùng tuyệt đối (mục 8). Chia thời gian lần đầu: panel và mốc đơn giản
25 s, lưới 16 biến thể HAR trên validation khoảng 3 phút 50 s, GARCH/GJR khoảng 50 s, sanity khoảng 30 s, ghi MLflow
khoảng 20 s.

## Đã làm

| Task | Code | Test |
|---|---|---|
| T050 | `modeling/split.py`: `walk_forward` (fold cố định) và `rolling_window` (fit lại mỗi phiên) | C03 (`test_split.py`, 5 test) |
| T051 | `modeling/metrics.py`: QLIKE, MAE, MSE, RMSE, skill, Spearman theo ngày, precision@top 10 %, Diebold–Mariano | C04 (`test_metrics.py`, 5 test) |
| T052 | `modeling/baselines.py`: naive, EWMA, bản hiệu chỉnh, HAR-log / HAR mức × gộp / từng mã × OLS / WLS | C12 (`test_baselines.py`, 8 test) |
| T053 | `modeling/garch.py`: GARCH(1,1), GJR trên top 50 mã; fit VN-Index để so V-Lab | C10 phần GARCH |
| T054 | `tracking/mlflow_io.py`, `modeling/har_model.py` (pyfunc có signature) | `test_mlflow_io.py`, 2 test |
| T055 | `modeling/sanity.py`; mô phỏng trong `tests/model/test_garch_sanity.py` | C09 (dữ liệu thật), C10 (mô phỏng, 4 test) |

`train.py` là điểm vào `baselines`, nối mọi bước trên. Kế hoạch ghi T055 làm bằng notebook; ở đây làm bằng module và test
thay cho notebook, để M4 chạy lại đúng các phép thử đó với LightGBM.

## Quyết định, số liệu và lý do

### 1. Lịch và fold (T050)

- **Một năm = 250 phiên.** Lịch có 3.677 phiên (20/03/2012 → 10/12/2026). Các năm 2013–2025 có 247–252 phiên, trung bình
  249,6. Train 4 năm = 1.000 phiên, khớp với `har_windows` 250 / 500 / 750 / 1.000.
- **Fold chấm** là 6 × 21 phiên, kết thúc ở phiên cuối còn đủ nhãn (03/12/2026), tức 05/06 → 03/12/2026. Trùng "sáu tháng
  chấm 06–11/2026" của log EDA.
- **Thêm `ml.training.val_folds: 6`**, là 6 fold validation đặt ngay trước fold chấm (27/11/2025 → 04/06/2026).
  - Lý do: ADR-0013 mục 4 và 5 yêu cầu chọn biến thể HAR, ablation và tham số trên "các fold validation đặt trước sáu
    fold chấm", nhưng chưa nói bao nhiêu fold.
  - Chọn cùng cỡ với phần chấm (126 phiên) để lực kiểm định hai bên như nhau.
  - Đặt sát phần chấm để chế độ thị trường gần nhất. Phát hiện ở mục 4 cho thấy điều này quan trọng.
- **Một luật chống rò rỉ cho cả fold và cửa sổ cuộn:** phiên s được train cho dự báo tại t khi và chỉ khi `s + 5 < t`.
  - Luật này đúng bằng tiêu chí C03, `max(train) + 5 < min(test)`.
  - Điều kiện tối thiểu chỉ cần `s + 5 ≤ t`, vì nhãn của s kết thúc ở s+5 và đã biết lúc đóng cửa t. Luật ở đây
    chặt hơn một phiên. Đổi lại, fold và cửa sổ cuộn dùng chung một luật, test cũng chung.

| Fold | Train | Chấm |
|---|---|---|
| val0 | 17/11/2021 → 19/11/2025 | 27/11/2025 → 25/12/2025 |
| val5 | 22/04/2022 → 24/04/2026 | 07/05/2026 → 04/06/2026 |
| test0 | 25/05/2022 → 28/05/2026 | 05/06/2026 → 03/07/2026 |
| test5 | 21/10/2022 → 27/10/2026 | 04/11/2026 → 03/12/2026 |

### 2. Thước đo (T051)

- QLIKE tính trên phương sai: `y²/h² − ln(y²/h²) − 1`.
  - Test C04 so với `0,5 · sklearn.mean_gamma_deviance(y², h²)`: lệch ≤ 1e-9.
  - Nhờ đẳng thức này, LightGBM `objective="gamma"` trên y² ở M4 tối ưu đúng QLIKE.
- Diebold–Mariano lấy tự hiệp phương sai tới trễ H − 1 = 4, vì nhãn 5 phiên của các ngày liền nhau chồng lên nhau, rồi
  hiệu chỉnh mẫu nhỏ theo Harvey, Leybourne & Newbold (1997).
  - Test kiểm rằng khi H = 1, DM trùng với t-test một mẫu (sai lệch 1e-12).

### 3. Mốc của KPI là naive hiệu chỉnh

| Trên 6 fold validation | QLIKE | MAE (σ/ngày) |
|---|---|---|
| naive `cc20` thô | 0,888 | 1,02 % |
| naive hiệu chỉnh, `c` fit trên cửa sổ 1.000 phiên | 0,806 | 1,26 % |

- Hiệu chỉnh nghĩa là `σ̂² = c · cc20²` với `c = mean(y²/cc20²)` trên cửa sổ train. Đây đúng là hằng số làm QLIKE trên
  train nhỏ nhất.
  - c của naive: trung vị 1,47 (trong khoảng 1,43–1,53).
  - c của EWMA: trung vị 1,22.
- Chọn bản hiệu chỉnh làm mốc KPI (`KPI_BASE = "naive_cal"`) vì hai lý do:
  1. EDA chấm naive theo cách này khi đặt ngưỡng 10 %. Con số "riêng EWMA đã đạt 11 %", căn cứ để thêm điều kiện thắng
     HAR-log vào cổng ngày 12/12, cũng đo so với naive hiệu chỉnh.
  2. Nếu so với naive thô, mọi mô hình được tặng khoảng 9 % skill chỉ nhờ chỉnh thang (0,888 → 0,806), và KPI sẽ dễ hơn
     mức đã thống nhất.
- Naive thô vẫn được báo cáo ở mọi bảng, và vẫn là fallback khi chấm hằng ngày (ADR-0013 mục 7). Skill so với naive thô có
  trong cột `skill_qlike_vs_naive`.

### 4. Chọn HAR trên fold validation (T052)

**Đầu vào và cách fit:**

- Đầu vào là `cc5, cc20, cc60` giống HAR-log của EDA. Không dùng tầng 1 phiên, vì |r| ngày bằng 0 ở phiên không khớp nên
  không lấy log được.
- Fit lại mỗi phiên trên chỉ các ô universe có nhãn. Bản gộp với cửa sổ 250 phiên có khoảng 78 nghìn quan sát mỗi lần
  fit (69–82 nghìn).
- **WLS.** A&C chỉ ghi WLS theo Clements & Preve (2021), không nêu trọng số (đã đọc bản HTML arXiv 2406.08041 v1, mục
  4.1). Vì vậy dùng FGLS theo Wooldridge: fit OLS → hồi quy `ln e²` lên cùng biến → trọng số `1/exp(fitted)`.
  - C12 so cả ba bước với statsmodels (OLS, OLS phụ, WLS): lệch ≤ 1e-10.
- **Đổi ngược về phương sai.** `σ̂² = c · exp(2x'b)`, với `c = mean(exp(2e))` (smearing của Duan 1983), cũng là hằng số
  tối ưu QLIKE. Với bản gộp 250 phiên, c ≈ 1,90–2,21. Bỏ hằng số này thì dự báo thấp có hệ thống, mà QLIKE phạt dự báo
  thấp nặng hơn.
- **Bản từng mã.** Mã có dưới 100 quan sát trong cửa sổ (khoảng 25 quan sát cho mỗi hệ số) thì dùng dự báo của bản gộp.
  Tỉ lệ ô phải dùng bản gộp: 7,2 % (cửa sổ 250), 5,6 % (500), 4,7 % (750), 4,1 % (1.000), 3,3 % (expanding).

**Lưới đầy đủ 25 biến thể.** Gồm 4 biến thể ADR × 5 cửa sổ (thêm expanding) và HAR mức gộp OLS × 5 cửa sổ. Mọi mô hình
chấm trên cùng 37.431 ô validation và 31.950 ô chấm. Dưới đây là một số dòng chọn lọc:

| Biến thể | QLIKE val | Hạng val | QLIKE chấm | Hạng chấm |
|---|---|---|---|---|
| **HAR-log gộp WLS, 250** | **0,6559** | 1 | 0,6295 | 5 |
| HAR-log gộp OLS, 250 | 0,6566 | 2 | 0,6296 | 6 |
| HAR mức gộp OLS, 250 | 0,6653 | 3 | **0,6210** | 1 |
| HAR-log gộp OLS, 500 / 750 / 1.000 | 0,6662 / 0,6686 / 0,6766 | 5 / 11 / 15 | 0,6300 / 0,6311 / 0,6375 | 7 / 10 / 12 |
| HAR-log gộp OLS, expanding | 0,6762 | 14 | 0,6403 | 14 |
| HAR-log từng mã OLS, 1.000 / 250 | 0,6785 / 0,7174 | 18 / 26 | 0,6669 / 0,7616 | 26 / 30 |
| EWMA (thô) | 0,7275 | 30 | 0,6776 | 27 |
| naive hiệu chỉnh | 0,8063 | 31 | 0,7893 | 34 |

**Chọn HAR-log gộp WLS, cửa sổ 250 phiên** (`harlog_pool_wls_w250`), theo đúng luật đã khai trước: QLIKE trên validation
nhỏ nhất. Bản OLS cùng cửa sổ gần như ngang (0,6566; DM một phía p = 0,052 trên validation, p = 0,38 trên phần chấm). Bốn
phát hiện:

1. **Cửa sổ 1 năm tốt nhất, dữ liệu cũ làm HAR kém đi.** QLIKE validation: 250 phiên 0,657, 1.000 phiên 0,677, expanding
   0,676. Trên phần chấm, HAR-log 250 thắng HAR-log 1.000 có ý nghĩa (DM p = 0,004).
   - Điều này khớp với lo ngại về đổi chế độ thị trường đã ghi ở ADR-0013 mục 5. Nó lệch với con số 2,5–4 năm của A&C
     trên cổ phiếu Mỹ.
2. **Bản gộp thắng bản từng mã ở mọi cửa sổ**, ngược với A&C, nơi từng mã WLS thắng gộp OLS 10,2 % (bảng 5). Hai giải
   thích:
   - A&C dự báo 1 ngày từ RV 5 phút, nhãn ít nhiễu. Nhãn ở đây là RV 5 phiên từ lợi suất ngày, nhiều nhiễu hơn hẳn,
     nên hệ số riêng từng mã có phương sai lớn.
   - Với cửa sổ 250 phiên, mỗi mã có tối đa 250 quan sát, so với khoảng 78 nghìn của bản gộp.
3. **WLS (FGLS) gần như không giúp gì** (0,6559 so với 0,6566). Vẫn chọn WLS vì luật chọn đã khai trước, nhưng chi phí
   chạy gấp đôi (10 s so với 4,8 s cho 252 lần fit).
4. **HAR mức đứng nhất trên phần chấm** (0,6210, hơn HAR-log đã chọn 1,3 %) dù chỉ xếp thứ 3 trên validation. DM: HAR-log
   so với HAR mức trên phần chấm cho p = 0,73 một phía, tức không khác có ý nghĩa.
   - Không đổi lựa chọn sau khi đã nhìn phần chấm.
   - HAR mức cùng cửa sổ vẫn được chấm và ghi MLflow (`har_lvl`), để chương 7 so ML với cả hai.

Thứ hạng 20 biến thể HAR-log trên validation và trên phần chấm có Spearman 0,913, tức chọn trên validation không bị lệch
khi sang phần chấm.

### 5. Kết quả các mốc trên 6 fold chấm

Mọi mô hình chấm trên cùng 31.950 ô (universe, có nhãn) của 126 phiên. Skill tính theo QLIKE, MAE tính trên σ ngày. Bảng
gốc nằm ở `data/processed/ml_baselines/baselines_universe_{val,test}.csv` và trong artifact của run.

| Mô hình | QLIKE | MAE | Spearman/ngày | prec@top10 % | Skill so với naive hiệu chỉnh | Skill so với naive thô | Fold tệ nhất |
|---|---|---|---|---|---|---|---|
| naive thô | 0,9000 | 0,82 % | 0,502 | 0,368 | −14,0 % | 0 | −35,2 % |
| naive hiệu chỉnh (mốc KPI) | 0,7893 | 1,00 % | 0,502 | 0,368 | 0 | 12,3 % | 0 |
| EWMA | 0,6776 | 0,80 % | 0,532 | 0,392 | 14,2 % | 24,7 % | −1,3 % |
| EWMA hiệu chỉnh | 0,6553 | 0,88 % | 0,532 | 0,392 | 17,0 % | 27,2 % | 6,9 % |
| **HAR-log gộp WLS 250** | **0,6295** | 0,84 % | 0,528 | 0,387 | **20,2 %** | 30,1 % | **9,5 %** |
| HAR mức gộp OLS 250 | 0,6210 | 0,86 % | 0,525 | 0,377 | 21,3 % | 31,0 % | 4,9 % |

Trên validation, HAR-log đạt 0,6559, tức skill 18,6 % (fold tệ nhất 10,7 %). EWMA đạt 0,7275 (skill 9,8 %).

Bản hiệu chỉnh tốt hơn theo QLIKE nhưng kém hơn theo MAE (naive: 0,82 % → 1,00 %). Lý do là hằng số tối ưu QLIKE đẩy
dự báo lên, mà QLIKE phạt dự báo thấp nặng hơn. Hai thước đo cho kết luận ngược nhau, và theo ADR-0013 mục 1 thì theo
QLIKE.

**H6 (HAR thắng naive và EWMA).** DM một phía trên chuỗi QLIKE trung bình theo ngày, 126 phiên mỗi phần:

| HAR-log đã chọn so với | p, validation | p, phần chấm |
|---|---|---|
| naive thô | 0,019 | < 0,0001 |
| naive hiệu chỉnh | 0,0001 | < 0,0001 |
| EWMA thô | 0,136 | 0,015 |
| EWMA hiệu chỉnh | 0,021 | 0,002 |

**Kết luận H6:** chấp nhận trên phần chấm (p < 0,05 với cả bốn mốc). Trên validation, HAR chưa thắng EWMA thô có ý
nghĩa. Đây là vấn đề lực kiểm định với 126 phiên mà ADR-0013 mục 5 đã nêu, và là lý do báo cáo thêm DM theo từng mã ở
T063.

**Skill theo fold** (QLIKE, so với naive hiệu chỉnh):
- HAR-log: thấp nhất 9,5 % (test3), cao nhất 33,6 % (test2). Không fold nào kém naive.
- EWMA thô: âm ở val1 (−4,9 %), val2 (−0,3 %) và test4 (−1,3 %). Nếu đi qua cổng, EWMA sẽ trượt điều kiện "fold tệ nhất
  kém hơn naive".

### 6. GARCH và GJR (T053)

**Top 50 mã.** Chọn tại phiên trước fold validation đầu tiên (26/11/2025), theo ADV20 trong universe, và yêu cầu mã có
đủ 1.006 phiên trên lưới (point-in-time, giữ cố định cho cả 12 fold). Kết quả:

- 50 mã × 12 fold × 2 mô hình = 1.200 lần fit. **Cả 1.200 hội tụ và thoả điều kiện dừng**, không mã nào bị bỏ.
- Trung vị tham số: GARCH α = 0,102, β = 0,863, độ bền 0,964; GJR α = 0,066, γ = 0,070, β = 0,860. γ > 0 ở 87 % lần
  fit, tức hiệu ứng đòn bẩy có mặt ở mức từng mã.
- Thời gian khoảng 50 s.

Chấm trên ô của 50 mã này, mọi mô hình trên cùng tập (6.280 ô validation, 6.300 ô chấm):

| Mô hình | QLIKE val | QLIKE chấm | Skill chấm so với naive hiệu chỉnh |
|---|---|---|---|
| naive hiệu chỉnh | 0,5899 | 0,5570 | 0 |
| EWMA | 0,5252 | 0,4975 | 10,7 % |
| HAR-log gộp WLS 250 | 0,4956 | 0,4751 | 14,7 % |
| HAR mức gộp OLS 250 | **0,4789** | 0,4720 | 15,3 % |
| GARCH(1,1) | 0,4834 | 0,4709 | 15,5 % |
| **GJR** | 0,4821 | **0,4642** | **16,7 %** |

**Phát hiện: với nhóm mã thanh khoản nhất, GARCH và GJR fit riêng từng mã nhỉnh hơn HAR-log gộp**, khoảng 2–3 % QLIKE.
- GJR có QLIKE thấp hơn HAR ở 31/50 mã (validation) và 34/50 mã (phần chấm).
- Chênh lệch chưa có ý nghĩa: DM một phía GJR so với HAR p = 0,32 (validation) và 0,11 (phần chấm); GARCH so với HAR
  p = 0,34 và 0,26.
- Kết quả cùng hướng với Hansen & Lunde (2005), rằng GARCH(1,1) rất khó thắng trên lợi suất ngày.
- Hệ quả cho M4: báo cáo ứng viên ML trên top 50 so với cả GJR. GARCH vẫn là mốc "Should" (ADR-0013 không đưa GARCH vào
  cổng), vì chỉ fit được cho mã đủ dài và đủ thanh khoản.

**Đối chiếu VN-Index với NYU V-Lab (R46).** Bản kéo DNSE có VN-Index từ 28/07/2000, cùng điểm đầu mẫu với V-Lab. Có 6.381
lợi suất ngày, 42 chỗ cách nhau hơn 5 ngày lịch. Fit một lần trên cả chuỗi, lợi suất × 100, trung bình 0, phân phối chuẩn.
Số của V-Lab ghi theo trang ngày 14/12/2026, mẫu 28/07/2000 → 11/12/2026:

| Tham số | GARCH (khối ML) | GARCH (V-Lab) | GJR (khối ML) | GJR (V-Lab) |
|---|---|---|---|---|
| ω | 0,0472 | 0,0426 | 0,0505 | 0,0461 |
| α | 0,1768 | 0,1847 | 0,1580 | 0,1658 |
| γ | — | — | 0,0472 (t = 2,3) | 0,0476 (t = 1,2) |
| β | 0,8086 | 0,8063 | 0,8027 | 0,8002 |
| Độ bền (α + β + γ/2) | 0,985 | 0,991 | 0,984 | 0,990 |
| Nửa đời (phiên) | 47 | 76 | 44 | 67 |

Các tham số lệch ≤ 0,008, độ bền lệch 0,006. Đường GARCH của khối ML (`arch`, ×100, trung bình 0) cho kết quả hợp lý.
- Chênh còn lại có thể do V-Lab dùng mô hình trung bình hoặc phân phối khác (trang không ghi), hoặc xử lý ngày thiếu khác.
- Nửa đời lệch nhiều hơn vì nó rất nhạy khi độ bền gần 1.
- t của γ khác nhau có thể do V-Lab dùng sai số chuẩn khác (không ghi).

### 7. Sanity (T055, H16)

Chạy trên 6 fold validation (37.431 ô) với HAR đã chọn. Mốc so là dự báo hằng số `sqrt(mean y²)` của cùng cửa sổ train:

| Phép thử | QLIKE | So với | Skill | Spearman/ngày | Kết luận |
|---|---|---|---|---|---|
| Hằng số `sqrt(mean y²)` | 0,8477 | — | — | — | mốc |
| HAR thật | 0,6559 | hằng số | 22,6 % | 0,539 | tham chiếu |
| **C09: xáo nhãn trong cửa sổ train** | 0,8476 | hằng số | **+0,02 %** | 0,018 | **pass** (< 1 %) |
| Xáo nhãn trong từng ngày (cách ghi trong kế hoạch) | 0,8224 | hằng số | 3,0 % | 0,114 | đúng dự đoán: vẫn còn tín hiệu |
| Bỏ gap (train tới t − 1) | 0,6499 | HAR thật | +0,9 % | 0,539 | tăng giả, đúng dự đoán |

- C09 đổi cách xáo so với kế hoạch: hoán vị nhãn trong cửa sổ train của từng lần fit, thay cho "xáo nhãn trong từng ngày".
  - Xáo trong ngày giữ nguyên mức biến động trung bình của từng ngày. HAR gộp vẫn học được hệ số dương từ biến động theo
    thời gian, nên còn 3,0 % skill. Phép thử đó không thể ra ≈ 0 kể cả khi pipeline sạch, vì vậy không dùng làm tiêu chí.
  - Hoán vị trong cửa sổ train giữ đúng phân phối nhãn, không đưa nhãn tương lai vào, và đưa skill về +0,02 %.
- **Bỏ gap chỉ làm HAR tốt lên 0,9 %**, vì HAR chỉ có 4 hệ số nên không khai thác được nhiều thông tin rò rỉ. M4 chạy lại
  phép này với LightGBM, mô hình đủ linh hoạt để rò rỉ hiện rõ hơn.
- **Kết luận H16** (ở mức mốc HAR): không thấy rò rỉ. Kết luận cuối chờ M4.

Mô phỏng (C10, `tests/model/test_garch_sanity.py`):
- GARCH(1,1) với (ω, α, β) = (0,05; 0,10; 0,85) và GJR với (0,05; 0,06; γ 0,08; 0,85), 4.000 phiên: mọi tham số thật nằm
  trong khoảng tin cậy 95 % của ước lượng.
- Dự báo GARCH point-in-time: đổi lợi suất sau t không đổi dự báo tại ≤ t, so bằng tuyệt đối.
- Panel 20 mã GARCH: HAR-log fit lại mỗi phiên thắng naive hơn 5 % QLIKE.

### 8. MLflow (T054)

Experiment `vnstock-volatility`, server local (`mlflow server --backend-store-uri sqlite:///mlruns/mlflow.db
--artifacts-destination mlruns/artifacts`, cách chạy ở README khối ML).

**Bộ run chính thức** có `git_commit` = `ead6f08d186ca60169a727921ab7f0863ad43f5f`, là commit M3, không có `-dirty`.
Bộ này chạy lại sau khi commit, mất 324 giây.

- **Số run.** 16 run cha (8 mô hình × 2 vai, tag `scope` = `universe` hoặc `top50`) và 96 run con, tổng 112.
- **Tag.**
  - Cả 112 run có 4 tag lineage, đọc lại từ server vẫn qua `validate_tags`.
  - Ngoài lineage có tag `role`, `model`, `run_kind`, `scope`, `fold` và version 10 thư viện (`lib.*`).
- **Params chỉ ghi ở run cha, vì các fold dùng chung một cấu hình.**
  - 14 run cha có 23 params: toàn bộ cấu hình `ml:` + `kpi_base` = `naive_cal`.
  - 2 run HAR-log có 28 params, thêm `har.form`, `har.pooled`, `har.wls`, `har.window`, `har.regressors`.
  - Run con chỉ có tag và 8 metric của fold.
- **Artifact.** Run cha có thêm bảng `summary`. Run của HAR có thêm `har_grid_val`, run của GARCH thêm `garch_fits`.
- **Model `pyfunc`.**
  - Nằm ở run `harlog_pool_wls_w250` vai `test`: `4b44fccd272d44e482b11b5acb5a6b6f`, logged model
    `m-5ca8560b099b4b6fad9e4cca00f6b354`.
  - Signature là `cc5, cc20, cc60` (double) → σ̂. Hệ số lấy từ lần fit ngày 03/12/2026.
- **Run ID theo mô hình** (run cha, `scope` = `universe`):

  | Mô hình | Run vai `val` | Run vai `test` |
  |---|---|---|
  | `naive` | `e782d2c2fdf040abb909310a86c4dcbc` | `c24d4aa6edbe452e85f7e4d97dbaa2d8` |
  | `naive_cal` | `16ecc7aa48234633a7818c7b87a0749f` | `a43be67dacc04690a58ee294925d6b88` |
  | `ewma` | `5ff25424272a45edbf391138460edd91` | `67aeb5e1da0a4293a5eb663f255623f0` |
  | `ewma_cal` | `eccba4f1690c4d5ea7d8f1ebda5bddfa` | `c6550f2c0442472b91ab07187ddf4f65` |
  | `harlog_pool_wls_w250` | `cc6136a29b5f4056944c9d26a6b9e103` | `4b44fccd272d44e482b11b5acb5a6b6f` |
  | `har_lvl` | `fe95dcf49abe4764bfedb9ebcf3cf058` | `32b9c2a2e8d14acca864e8efb836cfa4` |

  Với `scope` = `top50`:

  | Mô hình | Run vai `val` | Run vai `test` |
  |---|---|---|
  | `garch` | `d02c0af33d6a4acbb8519069e3bde3b6` | `579e3e87648a4b51a2c5b20e9fe18cde` |
  | `gjr` | `f2a0a5a44f6d4be7aa310c3c809967c0` | `fe149cc112dc4978a3f3ad24460566a5` |

- **Tái lập.**
  - Lần chạy trước commit sinh 112 run có `git_commit` mang hậu tố `-dirty`, khi đó run HAR test là
    `a529b965de7941168bbed2deb1af2804`.
  - So 11 bảng kết quả của hai lần chạy: lệch tuyệt đối lớn nhất bằng 0, chữ và vị trí NaN trùng hết.
  - Vậy mọi số ở log này đúng với commit `ead6f08`. Các run `-dirty` giữ làm bản nháp; lọc bộ chính thức trên UI bằng
    `tags.git_commit = 'ead6f08d186ca60169a727921ab7f0863ad43f5f'`.
- **Kết quả theo từng dòng.** Lần chạy chính thức ghi thêm `data/processed/ml_baselines/predictions.parquet`. T063 (DM
  theo từng mã) dùng file này. File nằm trong `data/` nên không vào git.
  - Mỗi dòng gồm mã, phiên, ngày, fold, y và dự báo của 8 mô hình.
  - Có 69.388 dòng: 37.431 validation + 31.957 phần chấm.
  - 7 dòng phần chấm có y = NaN, vì cửa sổ nhãn có `bad_return`/`is_jump`. Các dòng này không được chấm, nên bảng kết quả
    có 31.950 ô.
  - Cột `garch`, `gjr` chỉ có giá trị ở 50 mã lớn: 12.580 dòng.
- Trước khi chạy đã thử ghi thẳng vào file SQLite nhưng phải dừng giữa chừng: experiment tạo từ T006 lưu artifact ở
  `mlflow-artifacts:/1`, loại địa chỉ chỉ ghi được qua server. Vì vậy lần chạy chính đi qua server local.

### 9. Việc kèm theo

- **`feature_set_version` đổi từ 12 về 8 ký tự hash** (`v1-01f8bd043f76` → `v1-01f8bd04`).
  - Bản M2 không qua `validate_tags`, vì quy ước T006 là `v<số>-<8 hex>`.
  - Nội dung bộ feature không đổi. `test_pit.py` giờ kiểm luôn định dạng tag.
- **CI.** Thêm `statsmodels`, `arch` vào nhóm `dev` của `pyproject.toml` gốc, giống cách `scikit-learn` và `mlflow` đã
  được thêm cho test ML, vì CI không cài extra `train`. `uv.lock` chỉ thêm 2 dòng manifest, không gói nào đổi version.
- **Chưa làm của T052.** Đăng ký HAR-log làm `@champion` (ADR-0013 mục 5) phải đi qua PR kèm model card, mà model card và
  `registry.py` thuộc M4 (T071, T072). Model `pyfunc` có signature đã nằm trong run, chỉ chờ bước đăng ký.

### 10. Job `ml-train` trong container

**Vì sao làm.**
- `infra/compose/ml.yml` hẹn job `ml-train` "có lại ở M3" (PR #49–#54 của DE), nhưng job chưa chạy được.
- Lệnh `python -m vnstock_ml.train` thiếu lệnh con `baselines`.
- Image không có git, mà compose chỉ truyền `GIT_COMMIT` lúc chạy. `make job` không truyền biến này nên giá trị thành
  `unknown`, và `git_commit()` cố ý dừng để không ghi run thiếu lineage.

**Đã sửa.**

| Chỗ | Thay đổi | Lý do |
|---|---|---|
| `ml.yml` | lệnh `baselines --garch-top 50 --sanity`; volume `./data:/opt/vnstock/data` | cùng tham số với lần chạy chính thức; job cần `data/interim` (bản kéo, bảng sàn gần đúng, snapshot DQ) và ghi bảng ra `data/processed` |
| `python-service.Dockerfile` | `ARG/ENV GIT_COMMIT` ở cuối image | commit ghi lúc **build**, nên tag `git_commit` đúng với code trong image, kể cả khi image cũ hơn HEAD (`make job` không tự build lại). Airflow (`ml_job`) dùng cùng image nên cũng đúng |
| `Makefile` | export `GIT_COMMIT` = `git rev-parse HEAD` (+ `-dirty`), cùng luật với `git_commit()` | compose truyền vào build arg |
| `python-service.Dockerfile` | cài `libgomp1` khi `EXTRAS` có `train` | wheel LightGBM cần OpenMP, image slim không có (`OSError: libgomp.so.1`). Service khác không đổi |
| `mlflow_io.library_versions` | đọc version qua `importlib.metadata`, không import | import LightGBM hỏng ném `OSError`, không phải `ImportError`, làm chết cả run. 9 thư viện: version metadata trùng `__version__` |
| `configs/env/dev.yaml` | `ml.data.source: dnse_crawl` | lake còn lẫn giá chưa điều chỉnh (Bối cảnh ADR-0013); dev dùng cùng nguồn với lần chạy chính thức. `staging`/`prod` giữ `delta` |

**RAM.** Docker VM 8 GB, 16 CPU. Panel 4.169.410 dòng × 26 cột, nặng 1,05 GiB (đo bằng `memory_usage(deep=True)`).
`memory.peak` và `memory.stat` (anon) đọc từ cgroup của container, mỗi giây một mẫu.

| Lần | Trần | Kết quả |
|---|---|---|
| 1 | 2g (mặc định cũ) | OOM-kill ngay sau khi chọn HAR trên validation (`memory.peak` = trần, `oom_kill 1`) |
| 2 | 6g (thử) | OOM-kill sau GARCH: anon 2,64 GiB khi giữ panel → 3,48 sau GARCH → > 5,2 trong sanity |
| 3 | 6g, sau khi bỏ bản sao | xong, **anon đỉnh 3,06 GiB** lúc dựng panel, `memory.peak` 3,16 GiB, sau đó ≤ 2,73 GiB |

- **Nguyên nhân lần 2.** `garch_predictions` và `run_sanity` chép cả panel (~1 GiB mỗi bản, tổng 3 bản).
- **Cách sửa.**
  - `garch_predictions` trả 2 cột dự báo, không chép panel.
  - `run_sanity` chỉ chép 7 cột cần (`symbol`, `sess`, `in_universe`, `y`, `cc5`, `cc20`, `cc60`).
  - `train.py` bỏ 16 cột của lưới HAR ngay sau khi chọn.
  - Không phép tính nào đổi; lần 3 so khớp ở dưới.
- **Trần mới 4g.** Mức này cao hơn `memory.peak` đo được 27 % (cao hơn anon 31 %). Với vai DS, cả máy còn có
  MLflow 768m, tổng khoảng 4,8 GiB, vừa VM 8 GB. Muốn xuống 2g phải giảm chính panel (dtype, cột); để M4 đo lại cùng
  LightGBM.
- **Thời gian lần 3: 266 s.** Panel 30 s, lưới HAR đến lúc chọn khoảng 2 phút 30 s, HAR chấm toàn bộ + HAR mức +
  GARCH 52 s, sanity 21 s, ghi MLflow 14 s.

**Kết quả so với lần chạy chính thức (venv Windows, commit `ead6f08`).**
- Image Linux, cùng `uv.lock`, chỉ khác Python 3.12.16 so với 3.12.13.
- `data_version` trùng.
- Bảng naive, EWMA, HAR, sanity, lưới HAR lệch ≤ 1e-13.
- GARCH:
  - Tham số lệch ≤ 4,6e-5 (tuyệt đối), loglik lệch tương đối 2e-10. Bộ tối ưu dừng ở điểm hơi khác trên mặt likelihood
    phẳng.
  - Trạng thái hội tụ và dừng trùng ở cả 1.200 lần fit.
  - Bảng top 50 trùng khi làm tròn 4 chữ số; dự báo từng ô lệch tương đối ≤ 3e-5.
- MLflow (container `mlflow` của compose, cổng 5001 để không đụng server local):
  - 112 run, cả 112 qua `validate_tags`.
  - `git_commit` lấy từ image: `8eed07c…-dirty`, đúng là code chưa commit lúc build.
  - `lib.*` có đủ 10 thư viện.
  - Model HAR có signature.

Lần thử này không thay bộ run chính thức ở mục 8. Bảng trong `data/processed/ml_baselines` đã được khôi phục về bản
chính thức sau khi so.

**Chưa làm.**
- `staging`/`prod` chưa chạy được `ml-train`.
- Nguồn `delta` chờ DE kéo lại lịch sử đã điều chỉnh. `staging` chưa có `data/interim` (bảng sàn gần đúng; bảng sàn của
  DE chưa có).
- Airflow `ml_job` vẫn để trần mặc định 2g (`VNSTOCK_TASK_MEM`). Phải nâng khi DAG ML có lại ở M5.
