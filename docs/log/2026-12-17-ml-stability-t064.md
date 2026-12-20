# T064 — Độ ổn định của mức cải thiện: theo fold, sàn, nhóm thanh khoản, giai đoạn biến động

- **Ngày:** 17/12/2026
- **Task:** T064 (M4), sau T063 ([log T063](2026-12-17-ml-inference-t063.md))
- **Giả thuyết:** H8 — mức cải thiện ổn định, không chỉ nhờ một giai đoạn. Ngưỡng trong kế hoạch: skill > 0 ở mọi fold
  và cả 3 sàn. Thước đo: skill tệ nhất. Hình F5.
- **Căn cứ:**
  - ADR-0013 mục 1 (độ ổn định qua các fold, fold tệ nhất);
  - ADR-0013 mục 4 (kiểm độ bền theo fold, theo sàn);
  - ADR-0013 mục 5 (gate: fold tệ nhất không kém naive);
  - notebook MLOps tham chiếu §19 (validation gate: stability qua time window).

## 1. Thiết kế (ghi trước khi chạy)

### 1.1 Đã biết và cái mới

- Skill theo fold trên phần chấm đã có ở T060/T062: LightGBM thắng HAR ở 6/6 fold (+1,7 % đến +15,0 %).
- **Mới ở T064:**
  - chia theo sàn, nhóm thanh khoản, chế độ biến động thị trường;
  - khoảng tin cậy cho từng nhóm;
  - một cửa sổ stress ở giai đoạn biến động cao trong quá khứ.

### 1.2 Dữ liệu và cỡ nhóm (đếm trước, chưa tính skill)

- Dự báo đã chấm của T063: `predictions.parquet` (mốc) và `predictions_lgbm.parquet` (LightGBM `cfg12`, bộ v1). Cùng
  `data_version` `sha256:f1b50df1…`.
- Phần chấm: 31.950 ô, 126 phiên. Theo sàn tại ngày t:

  | Sàn | Ô | Mã |
  |---|---|---|
  | HOSE | 22.961 | 227 |
  | HNX | 4.760 | 54 |
  | UPCoM | 4.236 | 62 |

- Validation: 37.431 ô; HOSE 25.404, HNX 6.139, UPCoM 5.888.
- Biến động thị trường `mkt_cc20` (trung bình đều lợi suất universe, cuộn 20 phiên, biết tại t; công thức ở
  `features/candidates.py`), năm hoá:
  - toàn lịch sử: trung vị 17,1 %, phân vị 67 là 22,7 %, phân vị 90 là 34,3 %;
  - phần chấm (06–12/2026): từ 6,9 % đến 20,9 %. **Không phiên nào vượt phân vị 67 của lịch sử**;
  - validation: 21/126 phiên vượt phân vị 67.
  - Vì vậy riêng phần chấm không trả lời được câu "giai đoạn biến động cao", nên cần thêm cửa sổ stress (mục 1.4).

### 1.3 Cách chia nhóm (mỗi ô thuộc đúng một nhóm trong mỗi cách chia)

| Cách chia | Định nghĩa | Vì sao |
|---|---|---|
| Fold | 6 fold × 21 phiên | Ngưỡng H8; gate ADR mục 5 |
| Sàn | `ex_code` tại t (sàn theo ngày, bảng lịch sử sàn gần đúng của EDA 06) | Ngưỡng H8. Biên độ giá và cơ cấu mã khác nhau giữa các sàn |
| Nhóm thanh khoản | Tercile ADV20 tại t, cắt **trong từng phiên** trên các ô được chấm: thấp, vừa, cao | Cắt trong từng phiên để nhóm không lẫn với xu hướng thanh khoản theo thời gian |
| Chế độ biến động | `mkt_cc20` tại t: 1/3 số phiên cao nhất **trong vai** là "cao tương đối", còn lại là "thường" | Biết trước tại t (ex-ante). Không chia theo nhãn y, vì chia theo kết quả sẽ thiên vị mô hình dự báo cao |

### 1.4 Cửa sổ stress (chỉ để báo cáo)

- **Luật chọn** (chỉ dùng `mkt_cc20`, không nhìn kết quả mô hình):
  - xét các khối 126 phiên liên tiếp;
  - phiên đầu khối phải có đủ 1.000 phiên train, cộng gap H, cộng 60 phiên lịch sử trước đó;
  - phiên cuối khối phải cách phiên validation đầu tiên ít nhất H + 1 phiên, để nhãn không chồng lên validation;
  - chọn khối có `mkt_cc20` trung bình lớn nhất; bằng nhau thì lấy khối sớm hơn.
- **Cách chạy:**
  - 6 fold × 21 phiên, gap 5, cửa sổ train 1.000 phiên. Đúng cấu hình đã chốt: HAR `harlog_pool_wls_w250`, LightGBM
    `cfg12`, bộ v1, seed 20261210;
  - fit lại từ đầu trên dữ liệu trước mỗi fold; không chọn lại gì.
- **Hạn chế ghi trước:**
  - cấu hình được chọn trên các fold validation 2025–2026, mà cửa sổ train của các fold đó có chứa giai đoạn stress;
  - nên số stress là backtest của cấu hình cố định, không phải chấm mù như phần chấm.
  - Vì vậy stress chỉ dùng cho điều kiện "vững", không dùng cho kết luận chính.

### 1.5 Thước đo và khoảng tin cậy

- **Skill QLIKE trong nhóm** = 1 − QLIKE_model / QLIKE_mốc, gộp trên các ô của nhóm.
  - Hai mốc: `naive_cal` (mốc KPI) và `har` (HAR-log).
  - Skill MAE báo kèm theo quy ước của nhóm (problem framing §5).
- **Khoảng tin cậy 95 %:** stationary bootstrap trên phiên, dùng tổng QLIKE theo phiên của riêng nhóm. Khối cố định 5
  (Politis–White ở T063 cho 4,79 và 4,96; ước lượng lại trên nhóm 21 phiên thì không ổn định), 10.000 lần, seed
  20261210.
  - Với fold chỉ có 21 phiên, khoảng tin cậy rất rộng: chỉ để tham khảo.

### 1.6 Luật kết luận (đọc trên phần chấm)

- **H8 chấp nhận** nếu skill của LightGBM so với `naive_cal` > 0 ở cả 6 fold chấm và cả 3 sàn. Đây đúng là ngưỡng của kế
  hoạch.
- **"Vững"** nếu thêm: skill so với `har` > 0 ở mọi nhóm của mục 1.3 trên phần chấm (6 fold, 3 sàn, 3 nhóm thanh khoản,
  2 chế độ), và skill so với `har` trên cả cửa sổ stress > 0.
- Báo kèm (không dùng cho luật):
  - skill tệ nhất của mỗi cách chia;
  - số nhóm có cận dưới khoảng tin cậy > 0;
  - điều kiện gate ADR "fold tệ nhất không kém naive", với cả `naive` và `naive_cal`;
  - mọi bảng trên validation.

### 1.7 Đầu ra dự kiến

- Stage `train stability`, module `modeling/stability.py`, test.
- Bảng: `data/processed/ml_stability/`.
- Hình F5: `docs/log/2026-12-17-ml-stability-t064/f5-on-dinh.png`.
- Một run MLflow mỗi vai (`run_kind = stability`). Bảng stress gắn vào run của phần chấm.

## 2. Sửa trước khi có kết quả

- **Lần chạy đầu (17/12) dừng ở cửa sổ stress.** Chốt chặn của `group_table` báo có ô không thuộc sàn nào.
  - Luật mục 1.4 chọn cửa sổ stress **19/09/2022 – 21/03/2023** (phiên 2622–2747).
  - Trong 34.004 ô universe có nhãn của cửa sổ này, có 9 ô (mã ACG, 19–29/09/2022) không có `ex_code`.
  - Lý do: bảng lịch sử sàn gần đúng của EDA 06 ghi ACG là `HNX|UPCoM`, "chưa rõ: bằng chứng yếu" trong giai đoạn
    04/08/2021 – 27/09/2022, rồi lên HOSE từ 10/10/2022.
  - Tỉ lệ ô universe thiếu sàn theo năm: 0 % ở 2012–2016 và 2023–2026; 0,07–0,96 % ở 2017–2022. Validation và phần chấm
    không có ô nào thiếu.
- **Sửa:** thêm nhóm sàn `chưa rõ` (`EX_UNKNOWN`), không bỏ ô nào.
  - Nhóm rỗng bị bỏ qua, nên trên validation và phần chấm vẫn đúng 3 sàn.
  - Luật H8 không đổi: điều kiện "vững" chỉ dùng dòng cả cửa sổ của stress.
- Lần chạy đầu đã ghi `stability_val_groups.csv` và `stability_test_groups.csv` trước khi dừng, nhưng chưa ai đọc. Kết
  quả dưới đây lấy từ lần chạy lại sau khi sửa.
- **Sau lần chạy thứ hai (đã thấy kết quả), thêm hai phần báo cáo. Luật H8 không đổi.**
  - Hình F5 vẽ thêm 6 fold của cửa sổ stress. Lý do: nếu chỉ vẽ dòng tổng thì fold 18/10–15/11/2022, nơi LightGBM thua,
    bị che đi.
  - Thêm dòng gate "fold tệ nhất so với `naive` / `naive_cal`" tính trên cửa sổ stress, chỉ để báo cáo.
  - Lần chạy thứ ba cho bảng phần chấm và bảng stress **trùng tuyệt đối** với lần thứ hai (`check_exact`), kể cả phần fit
    lại LightGBM và bootstrap.
- Số ô theo sàn ở mục 1.2 (22.961 / 4.760 / 4.236) đếm trước khi lọc. Bảng dưới đây dùng đúng tập ô của T063 (đủ dự báo
  của cả 7 mô hình): HOSE 22.954, tức bớt 7 ô.

## 3. Kết quả trên phần chấm (31.950 ô, 126 phiên)

Skill QLIKE của LightGBM, kèm khoảng tin cậy 95 % (stationary bootstrap, khối 5, 10.000 lần):

| Nhóm | Số ô | So với `naive_cal` | So với `har` |
|---|---|---|---|
| **Cả phần chấm** | 31.950 | 26,0 % [19,0; 32,6] | 7,2 % [3,9; 10,8] |
| Fold 05/06–03/07 | 5.509 | 12,3 % [5,7; 17,9] | 1,7 % [−0,3; 3,8] |
| Fold 06/07–03/08 | 5.393 | 36,8 % [26,8; 45,7] | 15,0 % [6,0; 23,9] |
| Fold 04/08–04/09 | 5.464 | 36,6 % [24,9; 46,8] | 4,5 % [0,3; 9,1] |
| Fold 07/09–05/10 | 5.206 | 11,0 % [2,7; 18,0] | 1,7 % [−2,7; 6,2] |
| Fold 06/10–03/11 | 5.196 | 18,9 % [12,7; 24,1] | 7,0 % [1,5; 11,8] |
| Fold 04/11–03/12 | 5.182 | 32,4 % [20,2; 43,7] | 12,9 % [7,1; 19,3] |
| HOSE | 22.954 | 29,5 % [21,0; 37,5] | 7,7 % [3,5; 12,5] |
| HNX | 4.760 | 15,4 % [8,5; 21,6] | 9,9 % [2,2; 16,7] |
| UPCoM | 4.236 | 16,3 % [9,1; 22,8] | 1,1 % [−2,1; 4,7] |
| Thanh khoản thấp | 10.692 | 30,4 % [21,3; 40,1] | 6,6 % [3,0; 10,2] |
| Thanh khoản vừa | 10.651 | 25,6 % [15,0; 35,6] | 9,0 % [3,2; 15,4] |
| Thanh khoản cao | 10.607 | 18,2 % [12,9; 23,6] | 5,5 % [2,3; 8,8] |
| Biến động thị trường cao (42 phiên) | 10.677 | 35,8 % [28,7; 42,4] | 9,3 % [4,8; 14,4] |
| Biến động thị trường thường (84 phiên) | 21.273 | 20,1 % [12,8; 28,2] | 6,1 % [2,3; 10,8] |

- **So với `naive_cal`:** dương ở 14/14 nhóm, và cả 14 khoảng tin cậy đều nằm trên 0. Nhóm tệ nhất là fold 07/09–05/10:
  11,0 %.
- **So với HAR:** dương ở 14/14 nhóm theo ước lượng điểm. Nhưng 3 nhóm có khoảng tin cậy chứa 0:
  - fold 05/06–03/07: 1,7 %;
  - fold 07/09–05/10: 1,7 %;
  - UPCoM: 1,1 %.
  - Ở ba nhóm này, phần hơn HAR nằm trong mức nhiễu.
  - UPCoM cũng là sàn yếu nhất trên validation (2,6 % [−0,5; 5,6]). Tức là ở cả hai phần dữ liệu, LightGBM thêm được ít
    nhất so với HAR ở UPCoM. Chưa có giải thích đã kiểm chứng.
- **Theo thanh khoản:**
  - so với `naive_cal`, skill giảm dần khi thanh khoản tăng (30,4 → 25,6 → 18,2 %);
  - so với HAR thì đều nhau (5,5–9,0 %).
  - Phần hơn HAR không phải chỉ nhờ nhóm mã ít thanh khoản.
- **Theo chế độ biến động:** phần hơn lớn hơn ở các phiên thị trường biến động cao (tương đối trong phần chấm): 9,3 % so
  với 6,1 % khi so với HAR. Validation cũng vậy: 12,2 % [7,6; 16,4] so với 1,9 % [−0,4; 4,1].
- **MAE (báo kèm):**
  - skill MAE so với HAR trên cả phần chấm là −0,2 % (`lgbm_test.csv`: MAE 0,0084, bằng HAR). Bản T060 trước tinh chỉnh
    hơn HAR 1,7 %.
  - Theo nhóm, MAE so với HAR dao động từ −4,2 % (HNX) đến +2,6 % (fold 04/11–03/12).
  - Theo quy ước của nhóm (problem framing §5), khi hai thước đo mâu thuẫn thì theo QLIKE. Nhưng report phải ghi rằng
    LightGBM không hơn HAR về sai số tuyệt đối.
- **Gate ADR "fold tệ nhất không kém naive":** đạt. Fold tệ nhất so với `naive` là 05/06–03/07 (+18,9 %); so với
  `naive_cal` là 07/09–05/10 (+11,0 %).

## 4. Cửa sổ stress 19/09/2022 – 21/03/2023 (34.004 ô, 126 phiên; backtest cấu hình cố định)

- **Cửa sổ:**
  - `mkt_cc20` trung bình 38,0 %/năm, so với phân vị 2/3 của lịch sử là 22,6 % (mục 1.2 dùng phân vị 0,67: 22,7 %);
  - 96,8 % số phiên của cửa sổ vượt phân vị 67;
  - fold đầu train từ 11/09/2018.
  - Đây là đợt VN-Index giảm mạnh cuối năm 2022.
- Số cây LightGBM do early stopping chọn ở 6 fold: 148, 468, 576, 439, 93, 85.

| Fold | `naive` | `naive_cal` | `ewma_cal` | `har` | `har_lvl` | `lgbm` | Skill so với `naive_cal` | Skill so với `har` |
|---|---|---|---|---|---|---|---|---|
| 19/09–17/10/22 | 0,919 | 0,637 | 0,573 | 0,520 | 0,512 | 0,469 | 26,3 % [14,3; 35,3] | 9,7 % [−1,6; 18,5] |
| 18/10–15/11/22 | 0,533 | 0,422 | 0,422 | 0,493 | 0,568 | 0,534 | **−26,7 % [−80,3; 10,4]** | **−8,4 % [−20,3; 3,3]** |
| 16/11–14/12/22 | 0,460 | 0,587 | 0,466 | 0,449 | 0,435 | 0,397 | 32,5 % [24,2; 37,9] | 11,6 % [−1,1; 18,8] |
| 15/12/22–13/01/23 | 0,510 | 0,612 | 0,589 | 0,553 | 0,542 | 0,443 | 27,6 % [23,4; 31,3] | 19,9 % [12,2; 25,6] |
| 16/01–20/02/23 | 0,385 | 0,380 | 0,374 | 0,375 | 0,398 | 0,340 | 10,5 % [6,5; 14,8] | 9,4 % [5,9; 12,4] |
| 21/02–21/03/23 | 0,505 | 0,599 | 0,550 | 0,563 | 0,613 | 0,464 | 22,5 % [18,6; 26,6] | 17,6 % [12,9; 21,4] |
| **Cả cửa sổ** | | | | | | | 18,5 % [7,2; 26,5] | **10,3 % [3,9; 15,4]** |

(Các cột mô hình là QLIKE trung bình của fold.)

- **Cả cửa sổ:** LightGBM hơn HAR 10,3 % và hơn `naive_cal` 18,5 %, cả hai khoảng tin cậy đều trên 0.
  - Theo sàn: so với HAR, HOSE 11,0 %, HNX 10,5 %, UPCoM 7,6 %, cả ba khoảng tin cậy trên 0.
  - Nhóm `chưa rõ` chỉ có 9 ô (−52,2 %), không đọc được.
  - Theo thanh khoản: 8,5–11,9 %, cả ba khoảng tin cậy trên 0.
- **Ngoại lệ là fold 18/10–15/11/2022, tháng sập mạnh nhất:**
  - LightGBM thua HAR 8,4 % và thua `naive_cal` 26,7 %;
  - ngang `naive` (−0,3 %);
  - vì vậy điều kiện gate "fold tệ nhất không kém naive" sẽ **không đạt** nếu áp lên cửa sổ này.
  - Trong cửa sổ stress, 42 phiên biến động cao nhất cũng chỉ cho 2,6 % [−8,9; 12,0] so với HAR.
- **Vì sao thua ở tháng đó:** so tỉ số mean(y²) / mean(σ̂²) theo fold. Tỉ số > 1 nghĩa là dự báo thấp hơn thực tế.

  | Fold | `naive_cal` | `har` | `lgbm` |
  |---|---|---|---|
  | 18/10–15/11/22 | 0,92 | 1,38 | 1,49 |
  | 16/11–14/12/22 | 0,49 | 0,72 | 1,02 |
  | 15/12/22–13/01/23 | 0,48 | 0,61 | 0,81 |

  - Khi biến động bùng lên, LightGBM dự báo thấp hơn thực tế nhiều nhất. `naive_cal` dùng 20 phiên gần nhất nên bắt kịp
    nhanh hơn.
  - Sau đỉnh, biến động hạ: phương sai dự báo của `naive_cal` gấp khoảng hai lần thực tế (tỉ số 0,48–0,49), còn
    LightGBM sát thực tế nhất.
  - Đây là quan sát trên một cửa sổ, chưa phải kiểm định. Nó khớp với việc mô hình học được xu hướng biến động quay về
    mức trung bình: phản ứng chậm khi biến động vừa tăng vọt.

## 5. Validation (37.431 ô; báo kèm, số lạc quan vì cấu hình chọn trên các fold này)

- So với `naive_cal`: dương ở mọi nhóm. Tệ nhất là fold val5 (07/05–04/06/2026): 10,2 % [6,3; 13,6]. Sàn tệ nhất là HNX
  17,2 %.
- So với HAR: dương ở 5/6 fold, 3/3 sàn, 3/3 nhóm thanh khoản, 2/2 chế độ.
  - Fold val5: −1,5 % [−3,8; 0,6];
  - UPCoM: 2,6 % [−0,5; 5,6];
  - chế độ "thường": 1,9 % [−0,4; 4,1].

## 6. Kết luận

| Giả thuyết | Tiêu chí (mục 1.6) | Kết quả | Kết luận |
|---|---|---|---|
| **H8:** mức cải thiện ổn định | skill so với `naive_cal` > 0 ở 6 fold chấm và 3 sàn | tệ nhất 11,0 % (fold 07/09–05/10); cả 9 khoảng tin cậy trên 0 | **Chấp nhận** |
| "Vững" | so với HAR > 0 ở mọi nhóm của phần chấm, và trên cả cửa sổ stress > 0 | 14/14 nhóm dương (tệ nhất UPCoM 1,1 %); stress 10,3 % [3,9; 15,4] | **Đạt theo luật** |

- **Những điểm report phải ghi kèm:**
  1. Phần hơn HAR ở UPCoM và hai fold (05/06–03/07, 07/09–05/10) nằm trong mức nhiễu. UPCoM yếu ở cả validation lẫn phần
     chấm.
  2. Ở tháng đầu của cú sốc (18/10–15/11/2022), LightGBM thua HAR và `naive_cal`, ngang `naive`. Mô hình phản ứng chậm khi
     biến động vừa tăng vọt.
  3. Về MAE, LightGBM `cfg12` không hơn HAR (−0,2 %).
- **Đầu vào cho các task sau (chưa quyết ở đây):**
  - **T071 gate:** gate hiện chỉ xét fold của phần chấm, nên cú sốc kiểu 10/2022 không lộ ra. Cần cân nhắc báo kèm cửa
    sổ stress trong model card.
  - **T081 predict và giám sát:** khi `mkt_cc20` tăng vọt, so dự báo LightGBM với `naive_cal`. Fallback hiện thiết kế cho
    lỗi model hoặc lỗi dữ liệu, chưa cho trường hợp đổi chế độ biến động.

## 7. Đầu ra

- **Bảng** (gitignored), trong `data/processed/ml_stability/`:
  - `stability_{val,test,stress}_groups.csv`, `stability_detail.csv`, `stability_hypotheses.csv`, `f5_rows.csv`;
  - `stress_window.json` (luật, phiên, ngày, số cây từng fold);
  - `predictions_stress.parquet` (34.004 ô × 7 mô hình).
- **Hình F5:** [f5-on-dinh.png](2026-12-17-ml-stability-t064/f5-on-dinh.png).
- **MLflow:** dùng lần chạy thứ ba: `lgbm-v1-01f8bd04-stability-test` (`dfad883a…`, 4 bảng + hình) và `…-stability-val`
  (`a704cb04…`). Hai run của lần thứ hai (`3ef58be4…`, `c2f6965e…`) cho cùng bảng; khác ở hình và dòng gate stress.
  `git_commit` mang `-dirty`.
- **Code:** `modeling/stability.py`, stage `train stability`. Test `test_stability.py` (7 test).
