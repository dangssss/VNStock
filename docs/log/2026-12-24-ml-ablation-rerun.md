# Chạy lại ablation và permutation importance trên bộ feature hiện tại, và cổng duyệt của LightGBM (T062, T067, T071)

- **Ngày:** 24/12/2026. Máy DS, bản clone sạch ở commit `528ec5b`, nến 10/12/2026 (`data_version` `sha256:f1b50df1…`).
- **Vì sao làm:** [T062](2026-12-16-ml-ablation-t062.md) và [T067](2026-12-17-ml-importance-t067.md) chạy trên `v1-01f8bd04`, trước khi
  [T080](2026-12-22-ml-features-spark-t080.md) sửa lỗi làm tròn của `ret5`, `ret20` và độ lệch chuẩn Bollinger. Chương 7 phải ghi hai
  phần này là "chưa chạy lại", còn cổng duyệt của LightGBM thiếu bảng importance đúng bộ feature. Mục này thay ghi chú (2)
  "Không chạy lại" trong [log chương 7](2026-12-23-ml-report-ch7.md) cho phần ablation và importance; dò tham số (T061) và Spark GBT
  (T068) vẫn là số của bộ cũ.
- **Kết luận:** quyết định không đổi (giữ bộ v1; H11 và H12 được ủng hộ, H13 không). Có một điều đổi: ở mức từng feature, tiêu chí
  "top feature ổn định" của T067 không còn đạt. LightGBM lần đầu qua đủ 8/8 luật của cổng, nhưng **chưa promote** (mục 5).

## 1. Cách chạy

| Bước | Thời gian, đỉnh RAM | Run MLflow |
|---|---|---|
| `lgbm-ablation --role val` | 390 giây, 3.072 MiB | `83ffe864` |
| `lgbm-ablation --role test` | 941 giây, 3.075 MiB | `93ac425b` |
| `importance` | 116 giây, 2.737 MiB | `408740ed` |
| `governance` | 18 giây, 1.925 MiB | `40b15822` |

- Luật chọn và tiêu chí của H11–H13 giữ nguyên bản đã ghi trước ở T062 và T067, không sửa gì sau khi thấy số.
- Ba bước đầu chạy hai lần, lần đầu không ghi MLflow: 1,8 triệu ô của bảng và dự báo trùng tuyệt đối, trừ cột thời gian và cột
  `refit_drop` của importance (lần đầu để trống vì truyền sai đường dẫn bảng ablation).
- Lần fit lại của `importance` trùng tuyệt đối dự báo LightGBM của báo cáo trên 31.950 ô (cổng tái lập của T067).
- So hai lần chạy, hình và phép tính Holm viết lại để đối chiếu: notebook
  [M4-03](../../notebooks/ds/20261224-dang-m4-03-ablation-rerun.ipynb), đọc bảng từ artifact của run.

## 2. Ablation: vẫn giữ v1

| | Bộ cũ (16/12) | Bộ hiện tại (24/12) |
|---|---|---|
| Thay đổi tốt hơn v1, validation / test | 3 / 13 trong 16 | 2 / 7 trong 16 |
| p một phía nhỏ nhất trên validation, sau Holm | 0,171 → 1,000 | 0,431 → 1,000 |
| Thay đổi được nhận | 0 | 0 |
| H11, thêm Bollinger bandwidth: QLIKE val / test | +0,1 % / −0,3 % | +0,3 % / −0,2 % |
| H12, bỏ nhóm chiều giá: QLIKE val / test | +1,5 % (p 0,030) / +1,3 % (p 0,022) | +1,6 % (p 0,024) / +1,7 % (p 0,004) |
| H13, thêm sự kiện có lịch: QLIKE val / test | +1,0 % / −1,2 % (p 0,090) | +1,1 % / −1,1 % (p 0,128) |

![Hai lần chạy ablation](2026-12-24-ml-ablation-rerun/ablation-two-runs.png)

- **Quyết định: giữ v1**, `decision.json` của hai lần giống nhau ở mọi khoá trừ mã bộ feature và bảng số.
- H12 chắc hơn một chút trên test, H13 vẫn đổi chiều giữa hai khối nên vẫn là "không ủng hộ".

## 3. Một lần train lệch bao nhiêu là bình thường

Hai lần chạy chỉ khác nhau ở ba feature được làm tròn đúng, nên phép so này cho biết điểm của một bộ feature dịch bao nhiêu khi
đầu vào đổi rất ít:

- 42 lần chấm (21 bộ × 2 khối): QLIKE dịch trung vị 0,05 %, 90 % số lần dưới 0,15 %. Lớn nhất 0,67 %, ở bộ thêm nhóm thị trường.
- Riêng v1 trên test dịch 0,24 % (0,5844 → 0,5829). v1 là mốc so của cả 16 thay đổi, nên chỉ riêng việc này đã kéo số "thay đổi tốt
  hơn v1" từ 13 xuống 10. Điểm của chính các bộ kia cũng dịch: thêm bốn bộ rớt, một bộ quay lại, còn 7.
- **Hệ quả:** con số "13/16 thay đổi hơn v1 trên phần chấm" của T062 không lặp lại được dù đầu vào chỉ đổi rất ít, nên nó không phải
  dấu hiệu v1 là lựa chọn tồi. Đó cũng là lý do luật của T062 đòi kiểm định trên validation chứ không nhìn điểm test.
- **Cách đọc từ nay:** hai cấu hình chênh dưới khoảng 0,25 % QLIKE trên một lần fit thì coi như ngang nhau.

## 4. Importance: hai feature đầu vững, feature thứ ba thì không

| | Bộ cũ (17/12) | Bộ hiện tại (24/12) |
|---|---|---|
| Ba feature đầu (QLIKE tăng khi xáo) | `pk20` 5,6 %, `ewma` 5,2 %, `pk5` 2,2 % | `pk20` 5,5 %, `ewma` 5,0 %, `pk5` 2,2 % |
| Hạng xấu nhất của ba feature đó qua 6 fold | 2, 2, 5 | 2, 2, **6** |
| Kendall W: từng feature / theo nhóm | 0,544 / 0,975 | 0,547 / 0,946 |
| Tiêu chí ổn định của T067: từng feature / theo nhóm | đạt / đạt | **không đạt** / đạt |
| Xáo cả tám feature biến động quá khứ | +51,2 % | +51,1 % |
| Nhóm biến động ngoài HAR: xáo / bỏ rồi fit lại | +38,7 % / +1,15 % | +37,9 % / +1,39 % |

- Tiêu chí đặt trước đòi cả ba feature đứng đầu nằm trong top 5 ở đủ 6 fold. `pk5` xếp thứ 6 ở fold test5 nên trượt. T067 đã ghi
  `pk5` "sát ngưỡng" (hạng 5 ở hai fold), nên đây là dao động quanh ngưỡng chứ không phải mô hình đổi cách dựa vào feature: tương quan
  hạng giữa hai lần là 0,993.
- **Quyết định:** không nới tiêu chí để cho đạt. Chương 7 đổi câu thành "chỉ hai feature đầu giữ được vị trí"; ở mức nhóm, ba nhóm đứng
  đầu giữ nguyên hạng ở cả 6 fold.
- Importance chỉ để giải thích mô hình. Giữ hay bỏ feature vẫn theo ablation, nên kết quả này không đổi bộ feature.

## 5. Cổng duyệt của LightGBM

Chạy `train governance` trên bảng của lần chạy này, không promote. Hai lần trước, cùng ngày 20/12, cổng đều từ chối:
[lần đầu](2026-12-20-ml-governance-t071.md) trượt G3, G6, G8; [lần hai](2026-12-20-ml-registry-t072.md), khi HAR-log đã vào registry, chỉ
còn trượt G3.

| Luật | Kết quả | Giá trị | Ngưỡng | Ghi chú của cổng |
|---|---|---|---|---|
| G1 | đạt | thiếu 0 mục | 0 mục thiếu | đủ mục |
| G2 | đạt | 6/6 | đủ cả | đủ, cùng lineage |
| G3 | đạt | 639c89d6 | commit sạch | run f468bda626fb45b8b8a735894052ba76 |
| G4 | đạt | +26,09 % | ≥ +10,00 % | problem framing §5 |
| G5 | đạt | 0,0009 | p < 0,0500 | ADR-0013 mục 5 |
| G6 | đạt | 0,0009 | p < 0,0500 | champion là HAR-log (harlog_pool_wls_w250): trùng G5 |
| G7 | đạt | +11,00 % | ≥ +0,00 % | fold tệ nhất: test3 |
| G8 | đạt | harlog_pool_wls_w250 | có | rollback về harlog_pool_wls_w250 |

- **Quyết định của cổng:** `cho qua`. G3 trượt ở cả hai lần trước vì run ứng viên khi đó train trên code chưa commit. Ứng viên nay là run
  `f468bda6`, train ở commit sạch `639c89d`, và sáu báo cáo kiểm định cùng `data_version`, cùng bộ feature với nó.
- **Chưa promote.** ADR-0013 mục 11 đòi chấm bóng ít nhất 2 tuần rồi mới mở PR promote. Khối ML chưa chạy hằng ngày trên lake, nên
  chưa có phiên chấm bóng nào được tính. HAR-log vẫn là `@champion`, LightGBM (version 4) vẫn là `@challenger`.
- Kết quả gắn với đúng run ứng viên này. Train tuần tạo ứng viên mới thì phải chạy lại cổng.
- **Sửa một câu viết cứng trong card.** Card sinh ở lần này ghi "thứ hạng feature từ hạng 4 trở xuống không ổn định". Con số 4 nằm
  cứng trong code, còn theo bảng mới thì hạng 3 cũng không ổn định. `governance/evidence_lgbm.py` nay đếm xem bao nhiêu feature đầu
  ở lại top 5 trong cả 6 fold rồi mới viết câu đó, kèm test `test_card_ghi_dung_hang_bat_dau_khong_on_dinh`. Câu này không tham gia
  luật nào, nên kết quả cổng không đổi.

## 6. Đã sửa theo kết quả này

- Chương 7 trên Overleaf: bảng ablation, ba dòng H11–H13, đoạn importance, bảng run, câu về cổng duyệt và mục giới hạn. Mỗi con số đã
  đối chiếu bằng script với bảng CSV.
- Hình importance của chương 7 vẽ lại từ bảng mới: [ml-importance.png](2026-12-24-ml-ablation-rerun/ml-importance.png). Notebook
  [M6-01](../../notebooks/ds/20261223-dang-m6-01-report-figures.ipynb) trỏ sang ba run mới; hình cũ trong log chương 7 giữ nguyên.

## 7. Chưa làm

- **Dò tham số (T061) và Spark GBT (T068)** chưa chạy lại trên bộ hiện tại. Ablation cho thấy phép sửa làm tròn dịch QLIKE 0,05 %, còn hai
  kết luận kia dựa trên chênh lệch lớn hơn nhiều: lá nhỏ kém lá lớn khoảng 2 %, Spark GBT kém LightGBM 5,9 %.
- Ablation tính feature bằng pandas vì cần các cột ứng viên không có trong `gold.ml_features`, nên v1 ở bảng này là 0,5829 còn bảng kết
  quả chính là 0,5833 (qua bảng Spark). Chênh lệch cỡ này nằm trong mức nhiễu ở mục 3.
