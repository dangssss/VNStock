# T065 — Hiệu chuẩn: hồi quy Mincer–Zarnowitz trên phương sai

- **Ngày:** 17/12/2026
- **Task:** T065 (M4), sau T063 ([log T063](2026-12-17-ml-inference-t063.md)) và T064
  ([log T064](2026-12-17-ml-stability-t064.md))
- **Giả thuyết:** H9 — dự báo được hiệu chuẩn, không lệch hệ thống. Ngưỡng trong kế hoạch: hồi quy y² = a + b·h²
  (sai số chuẩn HAC, gộp theo ngày), Wald test a = 0, b = 1; **chấp nhận nếu b ∈ [0,8; 1,2]**. Đầu ra: bảng MZ.
- **Căn cứ:**
  - Mincer & Zarnowitz (1969), R22: hồi quy giá trị thực lên dự báo để kiểm dự báo có lệch hay không;
  - Patton (2011), R18: làm trên phương sai, không trên log. Với nhãn nhiễu E[ln y²] ≠ ln σ², nên hệ số chặn của dạng
    log lệch ngay cả khi dự báo đúng (đổi dạng ngày 15/12, ghi ở kế hoạch);
  - notebook MLOps tham chiếu §19: validation gate có mục *calibration* (CODE 29 vẽ calibration curve: chia dự báo
    thành bin, so trung bình dự báo với trung bình thực tế);
  - ADR-0013 mục 1: QLIKE trên phương sai là thước đo chính.

## 1. Thiết kế (ghi trước khi chạy)

### 1.1 Vì sao kiểm trên phương sai là đúng với mô hình này

- Cả hai mô hình chính đều nhắm tới **E[y² | thông tin tại t]**:
  - LightGBM dùng `objective="gamma"` trên y² (log-link), tức tối ưu QLIKE (`modeling/lgbm.py`, test C04);
  - HAR-log đổi ngược về phương sai bằng hệ số smearing của Duan (1983), cũng là hằng số làm QLIKE trên train nhỏ nhất
    (`modeling/baselines.py`).
- Dự báo tối ưu QLIKE là kỳ vọng có điều kiện của y² (Patton 2011). Nên điều kiện "hiệu chuẩn" đúng nghĩa là
  E[y² | σ̂²] = σ̂², tức a = 0 và b = 1 trong hồi quy trên phương sai.
- Đọc hệ số b:
  - b < 1: dự báo **phản ứng quá mức**. Chỗ dự báo cao thì thực tế thấp hơn dự báo, chỗ dự báo thấp thì thực tế cao hơn;
  - b > 1: dự báo **phản ứng thiếu**, bị nén về giữa.

### 1.2 Đã biết trước khi chạy

- Ở T064 đã thấy một số đo gần với hiệu chuẩn, trên cửa sổ stress, fold 18/10–15/11/2022: mean(y²)/mean(σ̂²) của
  LightGBM là 1,49, HAR 1,38, `naive_cal` 0,92. Đây là hiệu chuẩn "trung bình" của một fold, không phải hệ số b.
- Chưa tính hệ số MZ nào, chưa tính tỉ số trung bình trên phần chấm.

### 1.3 Dữ liệu

- Dự báo đã chấm của T063 (`predictions.parquet` của mốc, `predictions_lgbm.parquet` của LightGBM `cfg12`, bộ v1).
  Cùng `data_version` `sha256:f1b50df1…`, HAR `harlog_pool_wls_w250`.
- Cùng tập ô như T063/T064:
  - validation: 37.431 ô, 126 phiên liên tiếp;
  - phần chấm: 31.950 ô, 126 phiên liên tiếp.
- Cửa sổ stress 19/09/2022–21/03/2023: `predictions_stress.parquet` do lần chạy T064 dùng cho log ghi ra (MLflow
  `dfad883a`, cùng `data_version`). 34.004 ô, 126 phiên. **Chỉ để báo cáo**, vì lý do đã ghi ở log T064 mục 1.4.
- Mô hình: LightGBM và 6 mốc (`naive`, `naive_cal`, `ewma`, `ewma_cal`, `har`, `har_lvl`), trên cùng ô.

### 1.4 Hồi quy và sai số chuẩn

- Đơn vị: y và σ̂ nhân 100 (%/ngày), nên y² và σ̂² là %²/ngày. Hệ số b không đổi theo đơn vị; hệ số a đọc theo %²/ngày
  và theo tỉ lệ so với mean(y²).
- **MZ-OLS (dạng của kế hoạch):** y²_it = a + b·σ̂²_it + u_it, gộp mọi ô (mã i, phiên t) của một khung.
- **Sai số chuẩn Driscoll–Kraay** (đây là cách hiểu "HAC, gộp theo ngày" của kế hoạch):
  - cộng điểm số x·u của mọi ô trong cùng phiên, rồi áp Newey–West (trọng số Bartlett) lên chuỗi 126 tổng theo phiên;
  - lý do: các mã trong cùng phiên chịu chung cú sốc thị trường, nên ô cùng phiên tương quan; nhãn 5 phiên chồng nhau
    nên tự tương quan tới trễ 4; sai số còn có phương sai thay đổi;
  - trễ tối đa 5: phủ phần chồng nhãn (H − 1 = 4) và trùng khối bootstrap của T063/T064 (Politis–White 4,79 / 4,96);
  - hiệu chỉnh mẫu nhỏ G/(G − 1)·(N − 1)/(N − k), mặc định `cluster` của statsmodels (`cov_type="hac-groupsum"`);
  - khoảng tin cậy dùng t(T − 1), Wald dùng F(2, T − 1), với T là số phiên. Lý do: cỡ mẫu hiệu dụng của
    Driscoll–Kraay là số phiên, không phải số ô; cách này thận trọng giống hiệu chỉnh HLN của DM ở T063;
  - độ nhạy: trễ 10 và 21.
- **Wald a = 0, b = 1** (kiểm đồng thời), báo cáo p-value.
- **MZ-GLS** (Patton & Sheppard 2009, R50, DOI 10.1007/978-3-540-71297-8_36): chia hai vế cho σ̂²,
  y²/σ̂² = a·(1/σ̂²) + b + v, cùng sai số Driscoll–Kraay.
  - Lý do: nếu dự báo đúng thì Var(y² | t) tỉ lệ với σ̂⁴. Khi đó MZ-OLS trên phương sai thô bị vài ô biến động rất cao
    chi phối; chia cho σ̂² làm sai số đồng đều hơn. Theo tài liệu này, phép kiểm MZ-GLS đúng cỡ và mạnh hơn hẳn các
    dạng MZ khác ở mẫu hữu hạn.
- **R² của MZ-OLS**: để đối chiếu với Corsi (2009, R04). Ở horizon 1 tuần, HAR có R² 0,44–0,70 trên chỉ số và tỉ
  giá, với biến động thực hiện từ dữ liệu trong phiên. Ở đây là từng mã, nhãn từ 5 lợi suất ngày, nhiễu hơn nhiều, nên
  dự kiến R² thấp hơn. R² không dùng cho luật.
- **Hiệu chuẩn "trung bình"**: mean(y²)/mean(σ̂²).
- **Bảng theo decile** (tương tự calibration curve của notebook §19):
  - chia các ô của một khung thành 10 nhóm theo σ̂² của chính mô hình đó;
  - xếp hạng ổn định: hoà thì theo phiên, rồi theo mã;
  - mỗi nhóm báo: số ô, mean(σ̂²), mean(y²), tỉ số.

### 1.5 Khung và cách chia

- Mỗi mô hình, mỗi khung: phần chấm (chính), validation, cửa sổ stress (chỉ báo cáo).
- Theo từng fold 21 phiên: chỉ báo hệ số và khoảng tin cậy, với 21 phiên thì khoảng tin cậy rộng.

### 1.6 Luật kết luận (đọc trên phần chấm, mô hình LightGBM)

- **H9 chấp nhận** nếu b̂ của MZ-OLS ∈ [0,8; 1,2]. Đây đúng là ngưỡng của kế hoạch.
- **"Vững"** nếu thêm hai điều kiện:
  - khoảng tin cậy 95 % của b (Driscoll–Kraay, trễ 5) nằm trọn trong [0,8; 1,2];
  - b̂ của MZ-GLS cũng ∈ [0,8; 1,2].
- Báo kèm, không dùng cho luật:
  - Wald a = 0, b = 1;
  - R², tỉ số trung bình, bảng decile;
  - b theo fold, độ nhạy theo trễ;
  - cùng các số cho 6 mốc, trên validation và trên cửa sổ stress.
- Wald không nằm trong luật vì kế hoạch đặt ngưỡng theo dải b ± 20 %. Wald bác bỏ cả những lệch nhỏ không đáng kể
  khi đủ dữ liệu.
- Nếu H9 bị bác bỏ: không sửa mô hình trong T065. Ghi làm đầu vào cho T071 (gate) và T081 (dự báo phục vụ), ví dụ
  một bước hiệu chỉnh affine trên phương sai, fit trên validation.

### 1.7 Đầu ra dự kiến

- `modeling/calibration.py` (hồi quy MZ, Driscoll–Kraay, bảng decile, hình) và stage `train calibration`.
- Bảng trong `data/processed/ml_calibration/` (không đưa lên git): MZ theo khung, theo fold, độ nhạy, decile, luật H9.
- Hình hiệu chuẩn (bổ sung, ngoài danh sách F của kế hoạch): `docs/log/2026-12-17-ml-calibration-t065/hieu-chuan.png`.
- 2 run MLflow (val, test), `run_kind=calibration`.

## 2. Thay đổi sau khi thấy kết quả

- **Hình hiệu chuẩn đổi trục tung** (chỉ là cách trình bày, luật H9 không đổi):
  - lần chạy 1 vẽ biến động thực hiện theo biến động dự báo trên thang log, kèm đường chéo;
  - trên thang log, các lệch 10–20 % gần như trùng đường chéo nên không đọc được;
  - lần chạy 2 vẽ tỉ số mean(y²)/mean(σ̂²) của từng decile, đường 1 là hiệu chuẩn đúng.
- Lần chạy 2 cho bảng MZ và bảng theo fold trùng tuyệt đối với lần 1 (`assert_frame_equal`, `check_exact=True`).
- Run MLflow của lần 1 (`07a14e11`, `d0adff1c`) mang hình cũ; số liệu dùng trong log là của lần 2.

## 3. Kết quả trên phần chấm (31.950 ô, 126 phiên)

### 3.1 Bảng MZ (trễ Driscoll–Kraay 5, khoảng tin cậy 95 %)

| Mô hình | b MZ-OLS | b MZ-GLS | a / mean(y²) (OLS) | Wald p (OLS) | Wald p (GLS) | mean(y²)/mean(σ̂²) | R² |
|---|---|---|---|---|---|---|---|
| `naive` | 0,513 [0,359; 0,667] | 1,274 [0,997; 1,550] | 45,6 % | < 0,0001 | < 0,0001 | 0,943 | 0,172 |
| `naive_cal` | 0,353 [0,247; 0,458] | 0,875 [0,683; 1,066] | 45,5 % | < 0,0001 | 0,176 | 0,647 | 0,171 |
| `ewma` | 0,638 [0,474; 0,802] | 0,983 [0,834; 1,131] | 33,4 % | 0,0001 | 0,002 | 0,958 | 0,194 |
| `ewma_cal` | 0,529 [0,393; 0,666] | 0,814 [0,690; 0,938] | 33,4 % | < 0,0001 | 0,002 | 0,794 | 0,193 |
| `har` | 0,884 [0,696; 1,072] | 0,845 [0,700; 0,989] | 1,5 % | 0,099 | 0,074 | 0,897 | 0,213 |
| `har_lvl` | 0,974 [0,710; 1,237] | 1,138 [0,974; 1,303] | −4,1 % | 0,410 | < 0,0001 | 0,936 | 0,216 |
| **`lgbm`** | **1,092 [0,885; 1,299]** | **0,850 [0,756; 0,945]** | **−24,4 %** | **0,0003** | **0,005** | **0,878** | **0,257** |

- Kiểm lại bằng script độc lập (`np.polyfit` cho OLS, `lstsq` cho GLS): a, b, tỉ số và R² của `lgbm`, `har`,
  `naive_cal` khớp tới 4 chữ số.

### 3.2 Luật H9

- b̂ MZ-OLS của LightGBM = 1,092 ∈ [0,8; 1,2] → **H9 chấp nhận** (ngưỡng của kế hoạch).
- **Không "vững"**: cận trên khoảng tin cậy của b là 1,299 > 1,2. Điều kiện thứ hai (b̂ MZ-GLS = 0,850 ∈ [0,8; 1,2])
  thì đạt.
- Wald bác bỏ hiệu chuẩn hoàn hảo a = 0, b = 1: p = 0,0003 (OLS), 0,005 (GLS).

### 3.3 Đọc kết quả

**(1) Lệch của LightGBM chủ yếu là lệch mức, không phải lệch độ dốc.**

- Trung bình, LightGBM dự báo phương sai **cao hơn thực tế khoảng 14 %** (1/0,878 = 1,14).
- Theo decile, tỉ số thực hiện/dự báo nằm trong 0,82–0,99 ở **cả 10 decile**:
  - decile thấp nhất 0,994;
  - decile 2–9: 0,82–0,91;
  - decile cao nhất 0,935.
- Đường cong gần như nằm ngang dưới mức 1, tức là dịch đều xuống. Không phải dạng "phản ứng quá mức" (tỉ số giảm dần
  khi dự báo tăng).

**(2) Vì sao b của MZ-OLS > 1 mà b của MZ-GLS < 1.**

- MZ-OLS bị decile cao nhất chi phối: decile này chiếm 73,8 % tổng Σ(σ̂² − mean)², tức phần lớn "đòn bẩy" của hồi quy.
  - Ở decile cao nhất tỉ số là 0,935, ở các decile 5–9 khoảng 0,82–0,86.
  - Đường nối từ giữa lên đỉnh dốc hơn 1, nên b = 1,09 và a âm.
- MZ-GLS chia cho σ̂², nên nặng về các ô biến động thấp và vừa.
  - Ở decile 2–9 tỉ số nằm trong 0,82–0,91 (decile 1 là 0,99), nên b ≈ 0,85 và a ≈ 0 (1,5 % của mean(y²)).
- Hai cách cùng chỉ ra một chuyện: ở phần lớn các ô, dự báo cao hơn thực tế khoảng 10–20 %; riêng hai đầu (decile thấp
  nhất và cao nhất) lệch ít hơn.

**(3) Lệch mức phụ thuộc giai đoạn, và chung cho mọi mô hình.**

Tỉ số mean(y²)/mean(σ̂²) theo fold chấm:

| Fold | `lgbm` | `har` | `naive_cal` | b MZ-OLS của `lgbm` |
|---|---|---|---|---|
| 05/06–03/07 | 0,904 | 0,876 | 0,654 | 1,741 [1,000; 2,482] |
| 06/07–03/08 | 1,022 | 1,113 | 0,817 | 1,064 [0,928; 1,200] |
| 04/08–04/09 | **0,659** | **0,617** | **0,392** | 0,671 [0,547; 0,796] |
| 07/09–05/10 | 0,887 | 0,928 | 0,775 | 1,195 [0,725; 1,666] |
| 06/10–03/11 | 0,897 | 0,949 | 0,680 | 0,794 [0,502; 1,087] |
| 04/11–03/12 | 0,871 | 0,898 | 0,637 | 0,917 [0,692; 1,143] |

- Fold 04/08–04/09/2026: mọi mô hình dự báo cao hơn thực tế rất nhiều. Biến động thực hiện giảm xuống dưới mức mà mọi
  lịch sử dự đoán. Đây là lệch theo giai đoạn, không riêng LightGBM.
- Với 21 phiên mỗi fold, khoảng tin cậy của b rất rộng: chỉ để tham khảo.

**(4) So với HAR: LightGBM có hình dạng hiệu chuẩn tốt hơn, mức lệch tương tự.**

- HAR cũng nằm trong dải: b = 0,884, Wald không bác bỏ ở 5 % (p = 0,099), tỉ số 0,897.
- Nhưng đường decile của HAR dốc xuống, kiểu phản ứng quá mức:
  - decile thấp nhất 1,49 (dự báo thấp hơn thực tế 33 %);
  - decile 2 và 3: 1,18 và 1,11; decile 4–10: 0,78–0,96.
- LightGBM phẳng hơn (0,82–0,99) và có R² cao hơn (0,257 so với 0,213), khớp với skill ở T063.

**(5) `naive_cal` lệch mức có hệ thống, do chính cách hiệu chỉnh.**

- Tỉ số 0,647: phương sai dự báo cao hơn thực tế 55 %. Đường decile dốc mạnh, từ 2,10 xuống 0,45, b = 0,35.
- Lý do (từ code, không phải giả thuyết):
  - `baselines.calibrated` nhân phương sai với c = mean(y²/naive²), là hằng số làm QLIKE nhỏ nhất;
  - vì 1/x là hàm lồi, khi `naive` nhiễu thì mean(y²/naive²) lớn hơn mean(y²)/mean(naive²) (bất đẳng thức Jensen),
    nên hằng số tối ưu QLIKE đẩy mức dự báo lên cao hơn mức trung bình.
- Đây cũng là lý do ở T064 phương sai dự báo của `naive_cal` sau đỉnh 2022 gấp đôi thực tế.

**(6) R².** Phần chấm 0,17–0,26, thấp hơn mức 0,44–0,70 của HAR trong Corsi (2009). Đúng như dự kiến ở mục 1.4: ở đây
là từng mã, nhãn từ 5 lợi suất ngày.

## 4. Validation (37.431 ô)

| Mô hình | b MZ-OLS | b MZ-GLS | Wald p (OLS) | Tỉ số | R² |
|---|---|---|---|---|---|
| `naive_cal` | 0,345 [0,276; 0,415] | 0,565 [0,416; 0,715] | < 0,0001 | 0,612 | 0,217 |
| `har` | 0,825 [0,672; 0,978] | 0,761 [0,622; 0,900] | 0,080 | 0,847 | 0,245 |
| `lgbm` | 0,986 [0,823; 1,148] | 0,960 [0,801; 1,118] | 0,901 | 0,965 | 0,263 |

- Trên validation, LightGBM hiệu chuẩn rất tốt:
  - b gần 1 ở cả hai dạng; khoảng tin cậy OLS nằm trọn trong [0,8; 1,2];
  - Wald không bác bỏ (p = 0,90).
- Tỉ số theo fold validation của `lgbm`: 0,872 / 1,091 / 1,304 / 0,977 / 0,682 / 0,724.
- **Hệ quả:** một bước hiệu chỉnh affine fit trên validation sẽ gần như là phép đồng nhất (a = −0,14 %²/ngày,
  b = 0,99). Nó không sửa được lệch mức trên phần chấm. Lệch đến từ giai đoạn, không phải một độ lệch cố định của mô hình.

## 5. Cửa sổ stress 19/09/2022–21/03/2023 (34.004 ô, chỉ báo cáo)

| Mô hình | b MZ-OLS | b MZ-GLS | Wald p (OLS) | Tỉ số | R² |
|---|---|---|---|---|---|
| `naive_cal` | 0,430 [0,316; 0,543] | 0,657 [0,528; 0,785] | < 0,0001 | 0,674 | 0,272 |
| `har` | 0,730 [0,546; 0,915] | 0,916 [0,717; 1,115] | 0,015 | 0,898 | 0,275 |
| `lgbm` | 1,086 [0,861; 1,311] | 1,146 [0,957; 1,335] | 0,561 | 1,095 | 0,363 |

- Trên cả cửa sổ, LightGBM dự báo **thấp hơn thực tế khoảng 9 %**. Decile 1,00–1,17: nhóm giữa bị dự báo thấp nhiều
  nhất.

Tỉ số theo fold stress:

| Fold | `lgbm` | `har` | `naive_cal` |
|---|---|---|---|
| 19/09–17/10/2022 | 1,294 | 1,290 | 0,993 |
| 18/10–15/11/2022 | 1,494 | 1,384 | 0,919 |
| 16/11–14/12/2022 | 1,022 | 0,721 | 0,488 |
| 15/12/2022–13/01/2023 | 0,806 | 0,612 | 0,483 |
| 16/01–20/02/2023 | 0,927 | 0,754 | 0,684 |
| 21/02–21/03/2023 | 0,724 | 0,552 | 0,497 |

- Mọi mô hình đều trễ một nhịp so với giai đoạn:
  - lúc biến động vọt lên (2 fold đầu) thì dự báo thấp;
  - lúc biến động giảm dần thì dự báo cao.
- Trong giai đoạn giảm (4 fold cuối), LightGBM lệch ít hơn HAR rõ rệt:
  - tệ nhất 0,724, tức dự báo cao hơn thực tế 38 %;
  - HAR tệ nhất 0,552, tức cao hơn 81 %.
- Lúc biến động vọt lên, LightGBM lệch nhiều hơn HAR một chút (1,494 so với 1,384). Khớp với tháng thua ở T064.

## 6. Độ nhạy theo trễ Driscoll–Kraay (phần chấm, LightGBM)

| Trễ | b MZ-OLS [95 %] | Wald p (OLS) | b MZ-GLS [95 %] |
|---|---|---|---|
| 5 | 1,092 [0,885; 1,299] | 0,0003 | 0,850 [0,756; 0,945] |
| 10 | 1,092 [0,856; 1,328] | 0,0007 | 0,850 [0,748; 0,952] |
| 21 | 1,092 [0,827; 1,357] | 0,0002 | 0,850 [0,748; 0,952] |

- Kết luận "chấp nhận, không vững" không đổi theo trễ: cận trên của b MZ-OLS luôn > 1,2.

## 7. Kết luận

- **H9 chấp nhận** theo ngưỡng của kế hoạch: b̂ = 1,092 ∈ [0,8; 1,2]. **Không "vững"**:
  - khoảng tin cậy của b vượt 1,2;
  - Wald bác bỏ a = 0, b = 1 (p = 0,0003).
- **Thông điệp cho report:**
  - hình dạng hiệu chuẩn của LightGBM tốt: đường decile phẳng, tốt hơn HAR và các mốc;
  - nhưng **mức** dự báo trôi theo giai đoạn: cao hơn thực tế ~14 % ở phần chấm (giai đoạn êm), thấp hơn ~9 % ở cửa sổ
    stress, lệch tới 1,49 lần ở tháng đầu cú sốc;
  - HAR và các mốc trôi theo cùng chiều, thường còn nhiều hơn.
- **Đầu vào cho task sau:**
  - **T071** (gate, model card): ghi H9 "chấp nhận, không vững", Wald bác bỏ, tỉ số mức theo khung (0,965 validation;
    0,878 phần chấm; 1,095 stress);
  - **T081** (dự báo phục vụ, giám sát): theo dõi tỉ số mean(y²)/mean(σ̂²) cuộn 21 phiên làm chỉ báo trôi hiệu chuẩn.
    Hiệu chỉnh affine cố định fit trên validation không giải quyết được (mục 4). Nếu cần sửa mức thì phải là một bước
    cuộn theo thời gian, và phải có thiết kế chọn trên validation riêng.

## 8. Đầu ra

- Code:
  - `pipelines/ml/src/vnstock_ml/modeling/calibration.py`: `mz`, `decile_table`, `session_codes`, `plot_reliability`;
  - `train.py`: stage `calibration`, luật `_h9`.
- Test: `pipelines/ml/tests/unit/test_calibration.py`, 7 test:
  - dự báo đúng thì a ≈ 0, b ≈ 1;
  - b = 0,5 khi phương sai dự báo gấp đôi, b = 2 khi dự báo bị nén một nửa;
  - sai số Driscoll–Kraay khớp công thức tay và không phụ thuộc thứ tự dòng;
  - dừng khi phiên không liên tục;
  - bảng decile;
  - luật H9;
  - hình.
- Bảng (`data/processed/ml_calibration/`, không đưa lên git): `calibration_{mz,folds,lags,deciles,hypotheses}.csv`,
  `calibration_info.json` (có sha256 của file dự báo stress: `sha256:d9655fda…`).
- Hình: [hieu-chuan.png](2026-12-17-ml-calibration-t065/hieu-chuan.png).
- MLflow (lần 2, `git_commit` có hậu tố `-dirty` vì chưa commit):
  - `lgbm-v1-01f8bd04-calibration-test` `52bf09e6`;
  - `lgbm-v1-01f8bd04-calibration-val` `1ecfcf91`.
- Lệnh chạy: `python -m vnstock_ml.train calibration` (khoảng 10 giây, không fit mô hình nào).
