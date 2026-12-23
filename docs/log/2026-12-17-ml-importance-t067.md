# T067 — Giải thích mô hình: permutation importance theo từng fold chấm

- **Ngày:** 17/12/2026
- **Task:** T067 (M4), sau T062 ([log T062](2026-12-16-ml-ablation-t062.md))
- **Mục tiêu trong kế hoạch:** permutation importance theo từng fold (trên phần chấm); kiểm thứ hạng có ổn định giữa
  các fold không. Đầu ra: hình F6. Tiêu chí xong: top feature ổn định giữa fold.
- **Căn cứ:**
  - notebook MLOps tham chiếu §36 (explainability: giải thích mô hình là một phần của governance; không đưa dữ liệu
    giải thích thô ra ngoài mà quy về lý do đã được duyệt);
  - ADR-0013, bảng "Validate": importance trong report phải tái lập được từ code;
  - Breiman (2001), *Random Forests*, Machine Learning 45, 5–32: định nghĩa permutation importance;
  - Hooker, Mentch & Zhou (2021), *Unrestricted permutation forces extrapolation*, Statistics and Computing 31, 82
    (DOI 10.1007/s11222-021-10057-z): khi các feature phụ thuộc nhau, xáo từng feature đẩy mô hình ra vùng không có dữ
    liệu train nên importance bị thổi phồng. Các tác giả khuyên đối chiếu với ít nhất một mô hình nữa, ví dụ bỏ feature
    rồi fit lại;
  - Kendall & Babington Smith (1939), *The problem of m rankings*, Annals of Mathematical Statistics 10(3): hệ số
    đồng thuận W của m bảng xếp hạng.

## 1. Thiết kế (ghi trước khi chạy)

### 1.1 Đã biết trước khi chạy

- T062 đã đo theo kiểu **bỏ nhóm rồi fit lại**. Trên phần chấm, skill QLIKE so với v1 (âm là bỏ đi thì kém hơn):

  | Bỏ | Skill so với v1 |
  |---|---|
  | `chieu_gia` (r1, ret5, ret20, dist_ma20, abs_pctb) | −1,35 % |
  | `bien_dong` (ewma, pk5, pk20, range1, vol_ratio) | −1,15 % |
  | `thanh_khoan` (vol_surp, log_adv, rel_tick, ex_code) | +0,01 % |
  | `tran_san` (hit_up, hit_dn) | +0,32 % |
  | `har` (cc5, cc20, cc60) | +0,35 % |
  | `pk5` | +0,45 % |
  | `ex_code` | +0,17 % |

- Chưa tính permutation importance, chưa xem gain của LightGBM.

### 1.2 Hai câu hỏi khác nhau

- **Bỏ rồi fit lại (T062):** feature có đóng góp gì mà feature khác **không thay được**. Bỏ `har` không mất gì có
  thể vì `ewma`, `pk20` thay được.
- **Xáo trên mô hình đã fit (T067):** mô hình đang **dựa vào** feature nào khi dự báo. Một feature có thể được dựa vào
  nhiều mà bỏ đi vẫn không mất gì.
- Hai số đo bổ sung cho nhau. Theo Hooker và cộng sự (2021), con số xáo từng feature không được đọc một mình khi các
  feature tương quan mạnh. Các feature biến động quá khứ của v1 đúng là tương quan mạnh. Vì vậy:
  - báo cả importance **theo nhóm**: xáo cả nhóm bằng cùng một hoán vị dòng, giữ quan hệ bên trong nhóm;
  - đối chiếu bảng nhóm với T062.

### 1.3 Mô hình và dữ liệu

- Fit lại LightGBM cho 6 fold chấm với đúng cấu hình đã chốt (`cfg12`, bộ v1 `v1-01f8bd04`, seed 20261210,
  `num_threads` 4) và giữ Booster.
- **Kiểm tái lập:** dự báo của lần fit lại phải trùng tuyệt đối với `predictions_lgbm.parquet` trên mọi ô chấm (chênh
  lệch lớn nhất bằng 0). Không trùng thì dừng, không tính importance.
- Ô dùng để đo: đúng tập ô chấm của T063 trong từng fold:

  | Fold | Ô |
  |---|---|
  | test0 | 5.509 |
  | test1 | 5.393 |
  | test2 | 5.464 |
  | test3 | 5.206 |
  | test4 | 5.196 |
  | test5 | 5.182 |
  | Cộng | 31.950 |

### 1.4 Cách đo

- **Importance của feature (hoặc nhóm) j trong fold f** = (QLIKE sau khi xáo j − QLIKE gốc) / QLIKE gốc, tính bằng %.
  Dương nghĩa là mô hình dựa vào j; âm nghĩa là xáo j còn làm dự báo tốt hơn.
- **Cách xáo:** hoán vị ngẫu nhiên giá trị của j trên mọi ô của fold. Với nhóm, mọi cột trong nhóm dùng cùng một hoán vị
  dòng. Mọi feature của v1 là feature theo từng mã (không có feature cấp thị trường), nên xáo trên cả fold không làm
  mất nghĩa của feature nào.
- **Lặp 10 lần** mỗi (fold, j), mỗi lần một hoán vị riêng, sinh từ `SeedSequence(seed, fold, j)`. Báo trung bình và độ
  lệch chuẩn qua 10 lần.
- **Nhóm:** 5 nhóm của T062, cộng nhóm `bien_dong_qua_khu` = `har` ∪ `bien_dong` (8 feature biến động quá khứ, tương quan
  mạnh với nhau).
- **Gain của LightGBM** (tỉ trọng tổng gain theo feature) chỉ báo để đối chiếu. Gain đo trên dữ liệu train và thiên về
  feature có nhiều điểm cắt, nên không dùng cho kết luận.

### 1.5 Độ ổn định thứ hạng giữa 6 fold

- Xếp 19 feature theo importance (từng feature) trong mỗi fold.
- **Kendall W** của 6 bảng xếp hạng (0 = không đồng thuận, 1 = trùng hoàn toàn). Kiểm định: m(n − 1)W ~ χ²(n − 1), với
  m = 6 fold, n = 19 feature.
- Spearman giữa từng cặp fold (15 cặp): trung bình và nhỏ nhất.
- Số fold mà mỗi feature nằm trong top 5.

### 1.6 Tiêu chí "top feature ổn định" (định nghĩa của dự án, ghi trước)

- Kế hoạch không cho ngưỡng số, và chưa tìm được ngưỡng W nào trong tài liệu đã xác minh. Định nghĩa dùng ở đây:
  - Kendall W có ý nghĩa: p < 0,05;
  - **và** 3 feature có importance trung bình cao nhất (qua 6 fold) đều nằm trong top 5 ở **cả 6 fold**.
- Lý do chọn: câu hỏi của kế hoạch là "top feature", nên điều kiện thứ hai bám vào top đầu. Top 5 trên 19 feature (khoảng
  1/4) cho phép xê dịch thứ hạng giữa các vị trí đầu mà không coi là bất ổn.
- Báo kèm, không dùng cho tiêu chí: giá trị W, Spearman cặp, bảng nhóm, gain, đối chiếu với T062.

### 1.7 Đầu ra dự kiến

- `modeling/importance.py` (xáo, importance theo fold, Kendall W, hình F6) và stage `train importance`.
- Bảng trong `data/processed/ml_importance/` (không đưa lên git).
- Hình F6: `docs/log/2026-12-17-ml-importance-t067/f6-importance.png`.
- 1 run MLflow (vai test), `run_kind=importance`.

## 2. Thay đổi so với thiết kế

- **Lần chạy 1 dừng trước khi đo** (lỗi code, không phải kết quả):
  - `ewma` vừa là tên feature, vừa là tên mô hình nền trong `predictions_baselines.parquet`. Khi ghép bảng, pandas đổi
    tên hai cột thành `ewma_x` và `ewma_y`, nên bước lọc ô chấm báo thiếu cột `ewma`;
  - sửa: đổi tên các cột dự báo thành `pred_<mô hình>` trước khi ghép;
  - thêm một cổng tái lập thứ hai: theo từng fold, hàm dự báo dùng khi xáo, chạy trên dữ liệu chưa xáo, phải cho kết quả
    trùng tuyệt đối với `predictions_lgbm.parquet`. Cổng ở mục 1.3 chỉ kiểm dự báo do `lgbm_forecast` trả về, chưa kiểm
    đúng hàm được dùng để đo.
- **Sau khi thấy kết quả, chỉ đổi hình F6:**
  - lần 2 vẽ hai ô chung trục x. Ô nhóm lên tới 65 %, còn feature lớn nhất chỉ khoảng 7 %, nên ô feature không đọc được;
  - đổi: mỗi ô một trục x riêng. Không đổi số, cách đo hay luật;
  - chạy lại cả stage (lần 3) để hình trong MLflow khớp với hình trong repo. So từng file giữa lần 2 và lần 3:
    - 6 file CSV trùng từng byte;
    - 1.500 dòng xáo trong `importance_repeats.parquet` trùng nhau;
    - `importance_info.json` chỉ khác ở thời gian fit.

    Số dùng trong log là của lần 3.
- **Kiểm chéo:**
  - chênh lệch lớn nhất giữa dự báo fit lại và `predictions_lgbm.parquet`: 0, trên 31.950 ô. Cổng theo từng fold cũng
    bằng 0;
  - QLIKE gốc từng fold trùng `lgbm_test_by_fold.csv` của T060. Ví dụ test0 0,657109, test5 0,588068. QLIKE gộp
    31.950 ô là 0,584359, bằng v1 của T062;
  - Spearman cặp trung bình phải bằng (mW − 1)/(m − 1) khi không có hạng trùng:
    - feature: (6 · 0,5444 − 1)/5 = 0,4533, khớp;
    - nhóm: (6 · 0,9746 − 1)/5 = 0,9695, khớp;
  - χ² = m(n − 1)W = 6 · 18 · 0,5444 = 58,8, khớp với bảng;
  - cột "gộp ô" (QLIKE gộp mọi ô, cách tính của T062) lệch trung bình 6 fold tối đa 0,03 điểm % với feature
    (`dist_ma20`) và 0,16 điểm % với nhóm (`chieu_gia`). Đọc theo cột nào cũng ra cùng kết luận.

## 3. Kết quả theo từng feature (31.950 ô, 6 fold, 10 lần xáo)

Importance = QLIKE tăng bao nhiêu % khi xáo. Cột "bỏ rồi fit lại" lấy từ T062 và đổi dấu cho cùng chiều với importance:
dương nghĩa là bỏ đi thì QLIKE tăng (kém hơn). Bảng sinh bằng script từ `importance_feature.csv`.

Cột "bỏ rồi fit lại" chia cho QLIKE của v1, giống importance: QLIKE bỏ / QLIKE v1 − 1. Log T062 và giả thuyết H12 ghi
`chieu_gia` là 1,33 %: đó là skill của v1 so với mô hình bỏ nhóm, chia cho mô hình bỏ nhóm (1 − 0,584359/0,592230).
Cả hai cách tính dùng cùng một cặp QLIKE; ở đây ra 1,35 %.

| Feature | TB 6 fold | Fold thấp nhất | Fold cao nhất | Hạng TB | Hạng tệ nhất | Số fold top 5 | Gộp ô (như T062) | Bỏ rồi fit lại (T062) | Gain (tỉ trọng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pk20` | +5,62 | +3,66 | +7,12 | 1,5 | 2 | 6 | +5,61 | – | 21,6 |
| `ewma` | +5,18 | +4,30 | +6,52 | 1,5 | 2 | 6 | +5,21 | – | 35,8 |
| `pk5` | +2,21 | +0,82 | +4,54 | 3,8 | 5 | 6 | +2,22 | −0,45 | 14,4 |
| `dist_ma20` | +0,88 | −0,43 | +3,12 | 8,0 | 19 | 2 | +0,85 | – | 3,6 |
| `log_adv` | +0,70 | +0,12 | +1,41 | 7,2 | 11 | 3 | +0,67 | – | 0,9 |
| `cc20` | +0,63 | −0,88 | +2,86 | 10,5 | 19 | 2 | +0,62 | – | 6,1 |
| `cc5` | +0,60 | +0,36 | +0,94 | 7,0 | 12 | 2 | +0,60 | – | 4,6 |
| `vol_ratio` | +0,42 | −0,01 | +1,41 | 10,7 | 18 | 1 | +0,41 | – | 0,9 |
| `rel_tick` | +0,31 | −0,13 | +0,71 | 10,3 | 19 | 1 | +0,33 | – | 0,9 |
| `range1` | +0,31 | −0,31 | +0,67 | 11,7 | 18 | 0 | +0,29 | – | 2,2 |
| `r1` | +0,26 | +0,12 | +0,40 | 11,2 | 14 | 0 | +0,26 | – | 1,3 |
| `abs_pctb` | +0,24 | −0,26 | +0,79 | 11,7 | 18 | 0 | +0,24 | – | 1,9 |
| `ret20` | +0,20 | −0,23 | +0,92 | 12,3 | 18 | 0 | +0,19 | – | 1,7 |
| `ret5` | +0,12 | −0,14 | +0,44 | 14,0 | 19 | 0 | +0,12 | – | 0,7 |
| `vol_surp` | +0,12 | −0,11 | +0,50 | 13,3 | 18 | 0 | +0,12 | – | 0,7 |
| `hit_up` | +0,06 | +0,01 | +0,13 | 14,3 | 16 | 0 | +0,06 | – | 0,1 |
| `cc60` | +0,03 | −1,45 | +0,78 | 11,5 | 19 | 1 | +0,03 | – | 2,3 |
| `hit_dn` | +0,02 | −0,12 | +0,12 | 14,3 | 17 | 0 | +0,02 | – | 0,1 |
| `ex_code` | −0,01 | −0,23 | +0,12 | 15,2 | 17 | 0 | −0,01 | −0,17 | 0,2 |

- **Top 5 từng fold** (theo importance của fold đó):

  | Fold | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | test0 | `ewma` | `pk20` | `pk5` | `cc20` | `cc5` |
  | test1 | `ewma` | `pk20` | `dist_ma20` | `pk5` | `log_adv` |
  | test2 | `ewma` | `pk20` | `pk5` | `cc5` | `rel_tick` |
  | test3 | `pk20` | `ewma` | `pk5` | `cc60` | `log_adv` |
  | test4 | `pk20` | `ewma` | `cc20` | `log_adv` | `pk5` |
  | test5 | `pk20` | `ewma` | `vol_ratio` | `dist_ma20` | `pk5` |

- **Nhiễu của phép xáo** nhỏ so với mức importance của top 3. Độ lệch chuẩn qua 10 lần xáo, theo fold:
  - `pk20`: 0,40–0,79 điểm %;
  - `ewma`: 0,36–0,52 điểm %;
  - `pk5`: 0,24–0,64 điểm %.

  Sai số của trung bình 10 lần chỉ bằng khoảng 1/√10 các số trên, nên thứ hạng top 3 không do nhiễu của lần xáo.
- **Importance âm** (xáo còn làm dự báo tốt hơn) xuất hiện ở 12 trên 19 feature, mỗi feature tối đa 3 fold. Lớn nhất:
  - `cc60` −1,45 % ở test5;
  - `cc20` −0,88 % ở test2.

  Trong các fold đó, cách mô hình dùng feature học từ cửa sổ train không còn đúng ở phần chấm.

## 4. Kết quả theo nhóm (xáo cả nhóm bằng cùng một hoán vị dòng)

| Nhóm | TB 6 fold | Fold thấp nhất | Fold cao nhất | Hạng TB | Gộp ô (như T062) | Bỏ rồi fit lại (T062) |
|---|---:|---:|---:|---:|---:|---:|
| `bien_dong_qua_khu` | +51,25 | +36,16 | +65,54 | 1,0 | +51,36 | – |
| `bien_dong` | +38,72 | +27,81 | +46,44 | 2,0 | +38,80 | +1,15 |
| `chieu_gia` | +5,60 | +1,58 | +12,33 | 3,0 | +5,44 | +1,35 |
| `har` | +2,35 | +0,65 | +3,70 | 4,3 | +2,34 | −0,35 |
| `thanh_khoan` | +1,24 | +0,82 | +2,19 | 4,7 | +1,23 | −0,01 |
| `tran_san` | +0,11 | −0,11 | +0,29 | 6,0 | +0,11 | −0,32 |

- Ba nhóm đầu giữ đúng thứ tự `bien_dong_qua_khu` > `bien_dong` > `chieu_gia` ở cả 6 fold.
- **Xáo cả nhóm làm QLIKE tăng nhiều hơn tổng của từng feature trong nhóm:**

  | Nhóm | Xáo cả nhóm | Cộng importance từng feature |
  |---|---:|---:|
  | `bien_dong_qua_khu` | +51,25 | +15,01 |
  | `bien_dong` | +38,72 | +13,75 |
  | `chieu_gia` | +5,60 | +1,70 |
  | `har` | +2,35 | +1,26 |
  | `thanh_khoan` | +1,24 | +1,12 |
  | `tran_san` | +0,11 | +0,08 |

  - Cách đọc: khi xáo một feature, các feature tương quan với nó trong cùng nhóm vẫn mang phần lớn thông tin, nên mô
    hình mất ít. Xáo cả nhóm thì mất hết. Vì vậy importance từng feature **đánh giá thấp** nhóm có feature tương quan
    mạnh (`bien_dong`, `chieu_gia`), đúng lý do mục 1.2 yêu cầu báo theo nhóm.
  - Một nguyên nhân khác có thể góp phần (chưa kiểm): QLIKE lồi theo sai số, nên sai số lớn hơn khi xáo nhiều feature
    làm QLIKE tăng nhanh hơn tuyến tính.

## 5. Độ ổn định thứ hạng giữa 6 fold

| Mức | Kendall W | χ² (df) | p | Spearman cặp TB | Spearman cặp nhỏ nhất | Dẫn đầu (theo TB) | Cả 3 ở top 5 mọi fold |
|---|---:|---:|---:|---:|---:|---|---|
| Feature (n = 19) | 0,544 | 58,8 (18) | 3,2 · 10⁻⁶ | 0,453 | 0,170 | `pk20`, `ewma`, `pk5` | có |
| Nhóm (n = 6) | 0,975 | 29,2 (5) | 2,1 · 10⁻⁵ | 0,970 | 0,943 | `bien_dong_qua_khu`, `bien_dong`, `chieu_gia` | có |

- **Tiêu chí của kế hoạch ("top feature ổn định giữa fold") đạt** theo định nghĩa ghi trước ở mục 1.6: p của W < 0,05,
  và `pk20`, `ewma`, `pk5` nằm trong top 5 ở cả 6 fold.
- Mức độ ổn định:
  - `pk20` và `ewma` luôn chiếm hạng 1 và 2. Ba fold đầu `ewma` đứng nhất, ba fold sau `pk20` đứng nhất;
  - `pk5` đạt **sát ngưỡng**: hạng 3 ở test0, test2, test3; hạng 4 ở test1; hạng 5 ở test4, test5. Nếu luật dùng top 3
    thay vì top 5 thì `pk5` không đạt. Hai fold test4, test5 có mô hình sâu hơn nhiều (`best_iter` 1.745 và 1.523,
    các fold khác 192–274), và `pk5` ở đó chỉ còn +1,12 % và +0,82 %;
  - **từ hạng 4 trở xuống không ổn định:**
    - Spearman cặp nhỏ nhất chỉ 0,170;
    - `dist_ma20` và `cc20` có fold ở hạng 3 và có fold ở hạng 19;
    - hạng 4–5 đổi giữa 7 feature khác nhau qua các fold (tính cả `pk5`).

    Không diễn giải thứ hạng của các feature này.

## 6. Đối chiếu: xáo (T067), bỏ rồi fit lại (T062), gain

| Mục | Xáo, mô hình đã fit (T067) | Bỏ rồi fit lại (T062) |
|---|---:|---:|
| `bien_dong` | +38,72 | +1,15 |
| `chieu_gia` | +5,60 | +1,35 |
| `har` | +2,35 | −0,35 |
| `pk5` | +2,21 | −0,45 |
| `thanh_khoan` | +1,24 | −0,01 |
| `tran_san` | +0,11 | −0,32 |
| `ex_code` | −0,01 | −0,17 |

- **Hai cách đo xếp thứ tự khác nhau, đúng như mục 1.2 dự kiến:**
  - `bien_dong`:
    - mô hình đã fit dựa vào rất nhiều (+38,72 %);
    - bỏ đi rồi fit lại chỉ mất 1,15 %: `har` (cc5, cc20, cc60) thay được phần lớn thông tin.
  - `chieu_gia`:
    - xáo chỉ đứng thứ 3 (+5,60 %);
    - bỏ đi rồi fit lại thì mất nhiều nhất (+1,35 %): thông tin về chiều và vị trí của giá không có nhóm nào khác thay
      được.
  - `har` và `pk5`:
    - mô hình đã fit dựa vào (+2,35 % và +2,21 %);
    - bỏ đi rồi fit lại còn tốt hơn một chút.

    Đây đúng là trường hợp Hooker và cộng sự (2021) cảnh báo: importance xáo đo mức mô hình **đang dựa vào**, không đo
    feature có **cần** cho dự báo hay không.
- **Hai cách đo thống nhất ở cuối bảng:** `tran_san` và `ex_code` gần như không đóng góp. Xáo ≤ +0,11 %, bỏ rồi fit
  lại ≤ 0.
- **Gain (chỉ báo, không dùng cho kết luận; mục 1.4):**
  - Spearman giữa importance xáo trung bình và gain trung bình qua 19 feature là 0,777 (p 9 · 10⁻⁵). Theo từng fold:
    0,36 (test2) đến 0,80 (test1);
  - gain đặt `ewma` xa trên `pk20` (35,8 % so với 21,6 %), trong khi xáo cho hai feature gần bằng nhau;
  - gain đánh giá thấp `log_adv` (0,9 %, trong khi xáo xếp hạng 5 theo trung bình) và đánh giá cao `cc20` (6,1 %, trong
    khi xáo chỉ +0,63 %).

## 7. Kết luận

- **T067 đạt tiêu chí của kế hoạch:**
  - top 3 `pk20`, `ewma`, `pk5` nằm trong top 5 ở cả 6 fold;
  - Kendall W 0,544, p 3,2 · 10⁻⁶;
  - ở mức nhóm, thứ hạng gần như trùng hoàn toàn giữa các fold (W 0,975).
- **Thông điệp cho report:**
  - LightGBM dựa chủ yếu vào biến động quá khứ, nhất là biên độ giá 20 phiên (Parkinson, `pk20`) và EWMA;
  - `chieu_gia` là nhóm duy nhất vừa được mô hình dựa vào, vừa không nhóm nào khác thay được khi bỏ đi (T062);
  - thứ hạng của từng feature từ hạng 4 trở xuống không ổn định giữa fold, nên không diễn giải.
- **Đầu vào cho task sau:**
  - **T071 (model card), mục giải thích:**
    - ghi top 3 kèm bảng nhóm (mục 4) và bảng đối chiếu (mục 6);
    - cảnh báo rằng importance xáo đo mức mô hình dựa vào, không phải nhân quả hay mức cần thiết;
    - các feature biến động tương quan mạnh nên phải đọc theo nhóm;
  - **T081 (dashboard):** nếu cần hiển thị "lý do" (notebook §36, reason code), dùng **mức nhóm** (biến động quá khứ,
    chiều giá, thanh khoản) thay vì từng feature, vì nhóm ổn định (W 0,975) còn từng feature dưới top 3 thì không.
    Đây là giải thích toàn cục. Lý do cho từng dự báo (giải thích cục bộ) nằm ngoài phạm vi T067.
- **Hạn chế:**
  - chỉ đo trên 6 fold chấm (126 phiên);
  - xáo trên cả fold tạo ra tổ hợp giá trị không có thật, ví dụ `ewma` cao đi cùng `pk20` thấp (Hooker và cộng sự
    2021). Bảng nhóm và bảng đối chiếu T062 giảm bớt vấn đề này nhưng không loại bỏ;
  - chưa thử xáo có điều kiện. Việc này nằm ngoài phạm vi.

## 8. Đầu ra

- Code:
  - `pipelines/ml/src/vnstock_ml/modeling/importance.py`: `permutation_importance`, `rank_desc`, `kendall_w`,
    `rank_stability`, `plot_importance`;
  - `train.py`: stage `importance`, `_log_importance`.
- Test: `pipelines/ml/tests/unit/test_importance.py`, 7 test:
  - feature không dùng cho 0, feature có dùng cho số dương;
  - nhóm xáo cùng một hoán vị dòng;
  - tái lập được và không phụ thuộc thứ tự mục;
  - Kendall W khớp ví dụ sách và `scipy.stats.friedmanchisquare`, kể cả khi có hạng trùng;
  - luật ổn định;
  - vẽ hình.
- Bảng (`data/processed/ml_importance/`, không đưa lên git):
  - `importance_repeats.parquet`: từng lần xáo;
  - `importance_{base,by_fold,feature,group,gain,stability}.csv`;
  - `importance_info.json`: cổng tái lập, danh sách nhóm, nguồn T062, bảng fold.
- Hình F6: [f6-importance.png](2026-12-17-ml-importance-t067/f6-importance.png).
- MLflow (`git_commit` có hậu tố `-dirty` vì chưa commit): `lgbm-v1-01f8bd04-importance-test` `c7fbe49d` (lần 3).
  Bảng và hình F6 là artifact của run.
- Lệnh chạy: `python -m vnstock_ml.train importance`. Mất 140–150 giây, trong đó 80–90 giây để dựng panel và fit lại
  6 fold.
