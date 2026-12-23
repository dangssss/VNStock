# Model card — HAR-log dự báo biến động 5 phiên (`harlog_pool_wls_w250`), champion đầu tiên

- **Ngày sinh card:** 20/12/2026
- **Mô hình:** `harlog_pool_wls_w250`
- **data_version:** `sha256:f1b50df1c0dd003e2325c0316f737f98eb915a3d94fb01712a13d39b87250066`
- **feature_set_version:** `v1-01f8bd04`
- **Run ứng viên:** `4b44fccd272d44e482b11b5acb5a6b6f`
- **git_commit:** `ead6f08d186ca60169a727921ab7f0863ad43f5f`
- **Model đã log:** `m-5ca8560b099b4b6fad9e4cca00f6b354`
- Card sinh tự động bởi `python -m vnstock_ml.train governance`; không sửa tay số trong card.

## 1. Mục tiêu nghiệp vụ

Câu hỏi Q3 của hệ thống: mã nào có khả năng biến động mạnh trong 5 phiên tới. Model dự báo biến động thực hiện 5 phiên của từng mã thanh khoản, mỗi ngày giao dịch; kết quả dùng để xếp hạng mã trên trang Dự báo và làm dải cảnh báo `ml_signal` trong speed layer (ADR-0013 mục 1, 7, 10).

## 2. Chủ model

`data-science` (cấu hình `ml.governance.owner`). Người duyệt promote: reviewer của PR promote theo ADR-0008; không ai promote trực tiếp vào registry.

## 3. Mục đích dùng và ngoài phạm vi

- **Dùng cho:** xếp hạng mức biến động 5 phiên tới giữa các mã trong universe; ước lượng σ ngày (`sigma_1d`) cho luật cảnh báo vượt dải.
- **Ngoài phạm vi:**
  - dự báo chiều giá, khuyến nghị mua bán;
  - mã ngoài universe thanh khoản (mục Lấy mẫu);
  - horizon khác 5 phiên;
  - dùng trong phiên giao dịch thay cho dữ liệu realtime: model chấm theo lô sau phiên.

## 4. Giai đoạn dữ liệu train

HAR-log fit lại **mỗi phiên** t trên cửa sổ cuộn 250 phiên kết thúc tại t − 5 − 1 (bỏ 5 phiên cuối vì nhãn của chúng chưa biết lúc t), chỉ trên ô thuộc universe và có nhãn (ADR-0013 mục 5). Walk-forward 6 fold validation + 6 fold chấm, mỗi fold 21 phiên. Lịch có dữ liệu từ 20/03/2012 tới 10/12/2026.

| Fold | Phiên chấm | Cửa sổ fit của phiên chấm đầu tiên |
|---|---|---|
| val0 | 27/11/2025 – 25/12/2025 | 19/11/2024 – 19/11/2025 |
| val1 | 26/12/2025 – 27/01/2026 | 18/12/2024 – 18/12/2025 |
| val2 | 28/01/2026 – 04/03/2026 | 17/01/2025 – 20/01/2026 |
| val3 | 05/03/2026 – 02/04/2026 | 24/02/2025 – 25/02/2026 |
| val4 | 03/04/2026 – 06/05/2026 | 25/03/2025 – 26/03/2026 |
| val5 | 07/05/2026 – 04/06/2026 | 24/04/2025 – 24/04/2026 |
| test0 | 05/06/2026 – 03/07/2026 | 28/05/2025 – 28/05/2026 |
| test1 | 06/07/2026 – 03/08/2026 | 26/06/2025 – 26/06/2026 |
| test2 | 04/08/2026 – 04/09/2026 | 25/07/2025 – 27/07/2026 |
| test3 | 07/09/2026 – 05/10/2026 | 25/08/2025 – 25/08/2026 |
| test4 | 06/10/2026 – 03/11/2026 | 25/09/2025 – 28/09/2026 |
| test5 | 04/11/2026 – 03/12/2026 | 24/10/2025 – 27/10/2026 |

Model ghi trong run ứng viên là ảnh chụp hệ số của lần fit tại phiên 03/12/2026 (phiên chấm cuối). Job hằng ngày (M5) fit lại trên cửa sổ mới rồi chấm, như cách chấm walk-forward.

## 5. Định nghĩa nhãn

y(i, t) = max(√((1/5) · Σ r²(i, t+k), k = 1…5), 0,001), với r = ln(C_t / C_{t−1}) trên lưới phiên (phiên không khớp r = 0), trung bình 0. Đơn vị: σ ngày. Nhãn để trống khi chưa đủ 5 phiên tương lai, hoặc cửa sổ t+1…t+5 có nến lỗi (`bad_return`) hay bước nhảy chưa giải thích (`is_jump`). Dự báo và chấm trên phương sai (y², σ̂²) bằng QLIKE (ADR-0013 mục 1, 2, 3).

## 6. Lấy mẫu

- Universe tại ngày t: giá trị giao dịch trung vị 20 phiên ≥ 1 tỷ đồng, khớp ≥ 90 % số phiên trong 20 phiên, ≥ 60 phiên đã khớp (point-in-time, ADR-0013 mục 3).
- Phần chấm: 31.950 ô mã × phiên trên 126 phiên (trung bình 253,6 mã mỗi phiên). Không lấy mẫu con, không cân bằng lại.

## 7. Tiền xử lý

- DQ gate trước khi tính feature (ADR-0013 mục 2): dung sai giá 0,5 %, bước giá 100 đồng, độ phủ tối thiểu 50 % số mã, phiên cuối của dữ liệu trễ tối đa 0 phiên so với lịch. Snapshot qua gate: `sha256:f1b50df1c0dd003e2325c0316f737f98eb915a3d94fb01712a13d39b87250066`.
- Nguồn nến: `dnse_crawl`. Lưới phiên theo lịch giao dịch; phiên không khớp có r = 0, không điền giá về trước.
- Nhãn chặn dưới ở 0,001 (tránh log 0). Đầu vào HAR chặn dưới ở 0,001 rồi lấy log. Không chuẩn hoá: hệ số tự co giãn theo đơn vị.

## 8. Feature

HAR-log dùng 3 trong các feature của bộ `v1-01f8bd04`: `cc5`, `cc20`, `cc60`, tức biến động close-to-close 5, 20, 60 phiên (tầng tuần, tháng, quý của Corsi 2009), lấy log. Không dùng tầng 1 phiên: |r| ngày bằng 0 ở phiên không khớp nên log không xác định (T052).

## 9. Thuật toán và tham số

Hồi quy log-HAR (Corsi 2009): ln y = b0 + b1 · ln cc5 + b2 · ln cc20 + b3 · ln cc60 + e. Đổi về phương sai: σ̂² = c · exp(2 · x'b), với c = mean(exp(2e)) trên cửa sổ fit (smearing, Duan 1983).

| Tham số | Giá trị |
|---|---|
| Biến thể | `harlog_pool_wls_w250` |
| Gộp mọi mã | có |
| Ước lượng | WLS khả thi (FGLS, Wooldridge mục 8.4) |
| Cửa sổ | 250 phiên |
| Fit lại | mỗi phiên |

Chọn biến thể (T052): lưới 16 biến thể {gộp, từng mã} × {OLS, WLS} × cửa sổ 250, 500, 750, 1000 phiên, trên 6 fold validation, luật QLIKE nhỏ nhất ghi trước (ADR-0013 mục 5). Năm biến thể tốt nhất:

| Biến thể | QLIKE validation |
|---|---:|
| `harlog_pool_wls_w250` ← chọn | 0,6559 |
| `harlog_pool_ols_w250` | 0,6566 |
| `harlog_pool_wls_w500` | 0,6661 |
| `harlog_pool_ols_w500` | 0,6662 |
| `harlog_pool_wls_w750` | 0,6684 |

Hệ số của lần fit cuối (phiên 03/12/2026):

| b0 | b1 (cc5) | b2 (cc20) | b3 (cc60) | c |
|---:|---:|---:|---:|---:|
| −0,9944 | 0,2171 | 0,2955 | 0,2824 | 1,9091 |

## 10. Hiệu năng

Cổng đọc trên phần chấm; biến thể HAR được chọn trên validation (log T071 mục 1.2). Khoảng tin cậy: stationary bootstrap khối 5 phiên, 10.000 lần (T063). HAR mức không thuộc lưới chọn của ADR-0013 mục 5, in để so.

| Thước đo | Validation | Chấm |
|---|---:|---:|
| Ô / phiên | 37.431 / 126 | 31.950 / 126 |
| QLIKE | 0,6559 | 0,6295 |
| QLIKE `naive_cal` / HAR mức (chỉ để so) | 0,8063 / 0,6653 | 0,7893 / 0,6210 |
| Skill so với `naive_cal` [KTC 95 %] | +18,6 % [13,6 %; 23,7 %] | +20,2 % [14,9 %; 25,7 %] |
| DM một phía so với `naive_cal`, p | 6,1 · 10^-5 | 3,7 · 10^-6 |
| Skill so với naive thô | +26,1 % | +30,1 % |
| Skill so với `ewma_cal` [KTC 95 %] | +8,1 % [2,9 %; 13,2 %] | +3,9 % [1,8 %; 6,1 %] |
| MAE (σ ngày); skill MAE so với `naive_cal` | 0,01064; +15,8 % | 0,00835; +16,8 % |
| Spearman theo ngày / precision@top 10 % | 0,539 / 0,422 | 0,528 / 0,387 |
| Mã thắng / thua `naive_cal` có ý nghĩa | 19,3 % / 0,7 % trên 290 mã | 30,5 % / 1,2 % trên 256 mã |
| Model Confidence Set 90 % trong nhóm mốc | `ewma`, `har_lvl`, `har` | `har`, `har_lvl` |

## 11. Hiệu chuẩn

Hồi quy Mincer–Zarnowitz trên phương sai, y² = a + b · σ̂² (T065; OLS sai số Driscoll–Kraay, và GLS):

| Phần | b (OLS) [KTC 95 %] | b (GLS) [KTC 95 %] | Wald a = 0, b = 1, p | mean(y²)/mean(σ̂²) |
|---|---:|---:|---:|---:|
| Validation | 0,825 [0,672; 0,978] | 0,761 [0,622; 0,900] | 0,0801 | 0,847 |
| Chấm | 0,884 [0,696; 1,072] | 0,845 [0,700; 0,989] | 0,0993 | 0,897 |
| Cửa sổ stress | 0,730 [0,546; 0,915] | 0,916 [0,717; 1,115] | 0,0150 | 0,898 |

Trên phần chấm, Wald không bác bỏ hiệu chuẩn đúng ở mức 5 %. Tỉ số theo fold chấm: 0,617 – 1,113; b theo fold 0,511 – 1,316.

## 12. Giải thích mô hình

Mô hình tuyến tính trên log nên hệ số là độ co giãn: ∂ ln σ̂ / ∂ ln cc = b. Tại lần fit cuối (03/12/2026):

| Tầng | Hệ số | Phần trong tổng b1 + b2 + b3 |
|---|---:|---:|
| tuần (`cc5`) | 0,2171 | 27,3 % |
| tháng (`cc20`) | 0,2955 | 37,2 % |
| quý (`cc60`) | 0,2824 | 35,5 % |

Tổng b1 + b2 + b3 = 0,795: σ̂ tăng khoảng 0,80 % khi cả ba tầng cùng tăng 1 % (dưới 1 là biến động quay về mức dài hạn).

## 13. Hạn chế

- **Thua ứng viên ML trên phần chấm:** LightGBM tốt hơn +7,2 % [3,9 %; 10,8 %] (DM p 0,0011); Model Confidence Set 90 % trên mọi mô hình chỉ giữ `lgbm`. HAR-log giữ champion tới khi ứng viên qua cổng và chấm bóng (ADR-0013 mục 5, 11).
- **HAR mức thấp hơn trên phần chấm:** QLIKE 0,6210 so với 0,6295; Model Confidence Set 90 % của nhóm mốc giữ cả hai (p của HAR-log 0,4416). Trên validation, nơi chọn mô hình, HAR-log tốt hơn (0,6559 so với 0,6653); HAR mức không thuộc lưới chọn của ADR-0013 mục 5.
- **Tháng sốc:** trong cửa sổ stress, xếp hạng không hơn naive có ý nghĩa (Spearman, p 0,2682); hiệu chuẩn lệch (b 0,730, Wald p 0,0150).
- **Từng mã:** 1,2 % số mã thua `naive_cal` có ý nghĩa (mức nền của kiểm định 5 %).
- **Hệ số theo thời gian chưa lưu vào run:** run chỉ giữ ảnh chụp hệ số của lần fit cuối; độ ổn định hệ số giữa các phiên chưa có trong báo cáo.
- **Theo sàn:** chưa đo cho HAR-log.
- **Cỡ mẫu:** 126 phiên chấm; DM trên chuỗi trung bình theo phiên có thể thiếu lực (ADR-0013 mục 5).
- **Nguồn dữ liệu:** số đo trên bản kéo DNSE của máy DS; chạy lại trên `gold.bars_1d` khi DE kéo lại lịch sử các mã qua GDKHQ (log 2026-12-17-ml-integration-gap).

## 14. Fairness

Không áp dụng: dữ liệu là giá và khối lượng giao dịch của mã chứng khoán, không có dữ liệu cá nhân hay thuộc tính nhạy cảm (notebook §52 ghi "nếu phù hợp").

## 15. Độ bền

Theo fold (bảng theo fold của T052; skill = 1 − QLIKE / QLIKE `naive_cal`):

| Fold | QLIKE HAR-log | QLIKE `naive_cal` | Skill |
|---|---:|---:|---:|
| val0 | 0,6062 | 0,6789 | +10,7 % |
| val1 | 0,5999 | 0,7584 | +20,9 % |
| val2 | 0,6563 | 0,8192 | +19,9 % |
| val3 | 0,7015 | 0,9579 | +26,8 % |
| val4 | 0,7246 | 0,8817 | +17,8 % |
| val5 | 0,6490 | 0,7336 | +11,5 % |
| test0 | 0,6685 | 0,7490 | +10,7 % |
| test1 | 0,6248 | 0,8402 | +25,6 % |
| test2 | 0,6201 | 0,9333 | +33,6 % |
| test3 | 0,5754 | 0,6357 | +9,5 % |
| test4 | 0,6117 | 0,7018 | +12,8 % |
| test5 | 0,6753 | 0,8695 | +22,3 % |

Cửa sổ stress (T064 chọn, chỉ báo cáo): xếp hạng so với naive, Spearman theo phiên 0,640 so với 0,635 (p một phía 0,2682); Mincer–Zarnowitz b 0,730, Wald p 0,0150. Theo sàn: chưa đo cho HAR-log (T064 chỉ đo LightGBM).

## 16. Ngưỡng monitoring

Theo ADR-0013 mục 9, ngưỡng đọc từ `ml.governance.monitoring` (T082 dùng cùng chỗ):

| Lớp | Tín hiệu | Ngưỡng |
|---|---|---|
| Drift | PSI từng feature và của `score` so với tập train | 0,10 theo dõi · 0,25 cảnh báo |
| Hiệu năng (nhãn trễ) | QLIKE/MAE trượt 20 phiên của champion, challenger, naive | chưa đặt ngưỡng (T082) |
| Chất lượng dữ liệu | tỉ lệ thiếu, miền giá trị, độ tươi của feature ngày cuối | DQ gate fail → fallback (mục 7) |
| Nghiệp vụ | số mã được chấm, số cảnh báo `ml_signal`/ngày | chưa đặt ngưỡng (T082) |

Chỉ cảnh báo khi drift đi kèm hiệu năng xấu đi, không cảnh báo vì một feature lệch đơn lẻ.

## 17. Điều kiện train lại

DAG tuần `vnstock_ml_training`, hoặc khi monitoring báo hiệu năng xấu đi (ADR-0013 mục 11). Lần train lại chỉ tạo `@challenger`, **không bao giờ tự promote**: ứng viên → cổng này → chấm bóng ≥ 2 tuần → PR → `--promote`.

## 18. Fallback và rollback

- **Fallback** (ADR-0013 mục 7): không nạp được model hoặc DQ gate fail → chấm bằng naive `vol_20`, ghi `model_alias = fallback`; lỗi ML không dừng pipeline của lớp khác.
- **Rollback** (ADR-0013 mục 6): champion đầu tiên nên chưa có `@previous`; `--rollback` từ chối và predict dùng fallback ở trên. Khi một ứng viên ML qua cổng và được promote, `harlog_pool_wls_w250` thành `@previous`.

## 19. Lịch sử duyệt

Card sinh lúc chạy cổng, trước mọi lần duyệt. Mỗi lần promote ghi lên tag của model version: `approval` (PR), `gate_run_id` (run cổng chứa card này), `promoted_at`; rollback ghi `retired_reason`. Lệnh `python -m vnstock_ml.train registry show` in lại lịch sử (T072).

## Kết quả cổng duyệt

**Quyết định: cho qua** (chế độ champion đầu tiên). Cổng không promote; cho qua nghĩa là đủ điều kiện mở PR promote (ADR-0013 mục 6, 11). Luật và căn cứ: log T071 mục 1.3; bộ báo cáo của HAR-log và chế độ champion đầu tiên: log T072 mục 1.4.

| Mã | Luật | Kết quả | Giá trị | Ngưỡng | Ghi chú |
|---|---|---|---:|---:|---|
| G1 | Model card đủ 19 mục (notebook §52) và có chủ model | đạt | thiếu 0 mục | 0 mục thiếu | đủ mục |
| G2 | Đủ báo cáo kiểm định T052, T063, T065, T066, cùng data_version và feature_set_version, file khớp run | đạt | 6/6 | đủ cả | đủ, cùng lineage |
| G3 | Lineage của run ứng viên đủ: có run, data_version, feature_set_version, git_commit sạch | đạt | ead6f08d | commit sạch | run 4b44fccd272d44e482b11b5acb5a6b6f |
| G4 | KPI: skill QLIKE so với naive_cal trên phần chấm | đạt | +20,24 % | ≥ +10,00 % | problem framing §5 |
| G5 | Thắng HAR-log (harlog_pool_wls_w250): DM một phía trên QLIKE theo phiên | không áp dụng | – | p < 0,0500 | đăng ký champion đầu tiên (ADR-0013 mục 5, bổ sung 15/12) |
| G6 | Thắng champion hiện tại: DM một phía trên QLIKE theo phiên | không áp dụng | – | p < 0,0500 | chưa có champion: đây là lần đăng ký champion đầu tiên |
| G7 | Fold chấm tệ nhất không kém naive_cal | đạt | +9,48 % | ≥ +0,00 % | fold tệ nhất: test3 |
| G8 | Có chỗ rollback: @champion hiện tại (sẽ thành @previous) hoặc @previous | không áp dụng | – | có | champion đầu tiên; lỗi thì fallback naive vol_20 (ADR-0013 mục 7) |

## Nguồn số liệu

Mọi số trong card lấy từ các file dưới. Cột cuối: file trên đĩa so với bảng run đã ghi làm artifact (lọc theo frame của run, bỏ cột thời gian chạy, so tuyệt đối); cách xử lý rủi ro K10.

| Báo cáo | Task | File | Run MLflow | git_commit | File ↔ bảng của run |
|---|---|---|---|---|---|
| candidate | T052 | `ml_baselines/baselines_universe_{val,test}.csv`, `…_by_fold.csv`, `har_grid_val.csv` | `4b44fccd272d44e482b11b5acb5a6b6f` | `ead6f08d` | khớp |
| baseline_val | T052 | `ml_baselines/baselines_universe_val.csv`, `ml_baselines/baselines_universe_val_by_fold.csv`, `ml_baselines/har_grid_val.csv` | `cc6136a29b5f4056944c9d26a6b9e103` | `ead6f08d` | khớp |
| baseline_test | T052 | `ml_baselines/baselines_universe_test.csv`, `ml_baselines/baselines_universe_test_by_fold.csv` | `4b44fccd272d44e482b11b5acb5a6b6f` | `ead6f08d` | khớp |
| inference_val | T063 | `ml_inference/inference_val_dm.csv`, `ml_inference/inference_val_ci.csv`, `ml_inference/inference_val_mcs.csv`, `ml_inference/inference_val_stocks_summary.csv` | `c1c03c95f72346f692802aaaee3834fa` | `33477466`-dirty | khớp |
| inference_test | T063 | `ml_inference/inference_test_dm.csv`, `ml_inference/inference_test_ci.csv`, `ml_inference/inference_test_mcs.csv`, `ml_inference/inference_test_stocks_summary.csv`, `ml_inference/inference_test_hypotheses.csv` | `23f3ba6171a4432aa284e0353179eb43` | `33477466`-dirty | khớp |
| calibration | T065 | `ml_calibration/calibration_mz.csv`, `ml_calibration/calibration_folds.csv` | `52bf09e606b84fcf8ad117c32a276d18` | `33477466`-dirty | khớp |
| ranking | T066 | `ml_ranking/ranking_hypotheses.csv`, `ml_ranking/ranking_pairs.csv` | `f54b43ca04df4f6288850a8ec58b20e0` | `33477466`-dirty | khớp |
