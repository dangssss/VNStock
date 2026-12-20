# Model card — LightGBM dự báo biến động 5 phiên (`lgbm`, `v1-01f8bd04`)

- **Ngày sinh card:** 20/12/2026
- **Mô hình:** `lgbm`
- **data_version:** `sha256:f1b50df1c0dd003e2325c0316f737f98eb915a3d94fb01712a13d39b87250066`
- **feature_set_version:** `v1-01f8bd04`
- **Run ứng viên:** `25c4c20a6c4c4ee8bad3fa5f46029b62`
- **git_commit:** `33477466b96f57d3ba686cc79684f478f68f666a-dirty`
- **Mốc HAR-log:** `harlog_pool_wls_w250`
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

Walk-forward 6 fold validation + 6 fold chấm, mỗi fold 21 phiên; cửa sổ train cuộn 4 năm, cách phần chấm 5 phiên. Lịch có dữ liệu từ 20/03/2012 tới 10/12/2026.

| Fold | Train | Chấm | Ô train | Số cây |
|---|---|---|---:|---:|
| val0 | 17/11/2021 – 19/11/2025 | 27/11/2025 – 25/12/2025 | 328.145 | 130 |
| val1 | 16/12/2021 – 18/12/2025 | 26/12/2025 – 27/01/2026 | 323.906 | 69 |
| val2 | 17/01/2022 – 20/01/2026 | 28/01/2026 – 04/03/2026 | 320.465 | 112 |
| val3 | 22/02/2022 – 25/02/2026 | 05/03/2026 – 02/04/2026 | 318.268 | 124 |
| val4 | 23/03/2022 – 26/03/2026 | 03/04/2026 – 06/05/2026 | 315.821 | 153 |
| val5 | 22/04/2022 – 24/04/2026 | 07/05/2026 – 04/06/2026 | 312.053 | 260 |
| test0 | 25/05/2022 – 28/05/2026 | 05/06/2026 – 03/07/2026 | 309.232 | 247 |
| test1 | 23/06/2022 – 26/06/2026 | 06/07/2026 – 03/08/2026 | 307.490 | 274 |
| test2 | 22/07/2022 – 27/07/2026 | 04/08/2026 – 04/09/2026 | 306.306 | 192 |
| test3 | 22/08/2022 – 25/08/2026 | 07/09/2026 – 05/10/2026 | 305.318 | 225 |
| test4 | 22/09/2022 – 28/09/2026 | 06/10/2026 – 03/11/2026 | 303.467 | 1.745 |
| test5 | 21/10/2022 – 27/10/2026 | 04/11/2026 – 03/12/2026 | 302.217 | 1.523 |

Model ghi trong run ứng viên là bản fit ở fold chấm cuối (test5): train 21/10/2022 – 27/10/2026.

## 5. Định nghĩa nhãn

y(i, t) = max(√((1/5) · Σ r²(i, t+k), k = 1…5), 0,001), với r = ln(C_t / C_{t−1}) trên lưới phiên (phiên không khớp r = 0), trung bình 0. Đơn vị: σ ngày. Nhãn để trống khi chưa đủ 5 phiên tương lai, hoặc cửa sổ t+1…t+5 có nến lỗi (`bad_return`) hay bước nhảy chưa giải thích (`is_jump`). Dự báo và chấm trên phương sai (y², σ̂²) bằng QLIKE (ADR-0013 mục 1, 2, 3).

## 6. Lấy mẫu

- Universe tại ngày t: giá trị giao dịch trung vị 20 phiên ≥ 1 tỷ đồng, khớp ≥ 90 % số phiên trong 20 phiên, ≥ 60 phiên đã khớp (point-in-time, ADR-0013 mục 3).
- Phần chấm: 31.950 ô mã × phiên trên 126 phiên (trung bình 253,6 mã mỗi phiên). Không lấy mẫu con, không cân bằng lại.

## 7. Tiền xử lý

- DQ gate trước khi tính feature (ADR-0013 mục 2): dung sai giá 0,5 %, bước giá 100 đồng, độ phủ tối thiểu 50 % số mã, phiên cuối của dữ liệu trễ tối đa 0 phiên so với lịch. Snapshot qua gate: `sha256:f1b50df1c0dd003e2325c0316f737f98eb915a3d94fb01712a13d39b87250066`.
- Nguồn nến: `dnse_crawl`. Lưới phiên theo lịch giao dịch; phiên không khớp có r = 0, không điền giá về trước.
- Nhãn chặn dưới ở 0,001 (tránh log 0). Feature không chuẩn hoá: cây quyết định không cần.

## 8. Feature

Bộ `v1-01f8bd04`: 19 feature, tính point-in-time từ nến ngày (ADR-0013 mục 4).

| Nhóm | Feature |
|---|---|
| `har` | `cc5`, `cc20`, `cc60` |
| `bien_dong` | `ewma`, `pk5`, `pk20`, `range1`, `vol_ratio` |
| `thanh_khoan` | `vol_surp`, `log_adv`, `rel_tick`, `ex_code` |
| `chieu_gia` | `r1`, `ret5`, `ret20`, `dist_ma20`, `abs_pctb` |
| `tran_san` | `hit_up`, `hit_dn` |

Chọn bộ feature (T062): thử 16 thay đổi trên 6 fold validation, luật ghi trước (Holm–Bonferroni 5 %); 0 thay đổi được nhận, giữ `v1`.

## 9. Thuật toán và tham số

LightGBM, `objective = gamma` trên y² (½ deviance Gamma = QLIKE, ADR-0013 mục 1). Tham số cây chọn ở T061 trên 6 fold validation; early stopping trên 126 phiên cuối cửa sổ train (dừng sau 100 vòng không cải thiện, trần 3000 cây), rồi fit lại cả cửa sổ với số cây tốt nhất. Số cây ở 6 fold chấm: 192–1.745.

| Tham số | Giá trị |
|---|---|
| `objective` | `gamma` |
| `metric` | `gamma_deviance` |
| `learning_rate` | `0.05` |
| `num_leaves` | `127` |
| `min_data_in_leaf` | `10000` |
| `feature_fraction` | `0.5` |
| `bagging_fraction` | `0.8` |
| `bagging_freq` | `1` |
| `lambda_l2` | `1.0` |
| `seed` | `20261210` |
| `deterministic` | `True` |
| `force_col_wise` | `True` |
| `num_threads` | `4` |

## 10. Hiệu năng

Cổng đọc trên phần chấm; validation lạc quan vì tham số và feature được chọn trên đó (log T071 mục 1.2). Khoảng tin cậy: stationary bootstrap khối 5 phiên, 10.000 lần (T063).

| Thước đo | Validation | Chấm |
|---|---:|---:|
| Ô / phiên | 37.431 / 126 | 31.950 / 126 |
| QLIKE | 0,6200 | 0,5844 |
| QLIKE `naive_cal` / HAR-log | 0,8063 / 0,6559 | 0,7893 / 0,6295 |
| Skill so với `naive_cal` [KTC 95 %] | +23,1 % [17,4 %; 28,3 %] | +26,0 % [19,0 %; 32,6 %] |
| Skill so với naive thô | +30,2 % | +35,1 % |
| Skill so với HAR-log [KTC 95 %] | +5,5 % [2,3 %; 8,8 %] | +7,2 % [3,9 %; 10,8 %] |
| DM một phía so với HAR-log, p | 0,0043 | 0,0011 |
| MAE (σ ngày); skill MAE so với `naive_cal` | 0,00988; +21,8 % | 0,00837; +16,6 % |
| Spearman theo ngày / precision@top 10 % | 0,553 / 0,433 | 0,543 / 0,399 |
| Mã thắng / thua HAR-log có ý nghĩa | 15,9 % / 3,1 % trên 290 mã | 12,9 % / 5,9 % trên 256 mã |
| Model Confidence Set 90 % | `lgbm` | `lgbm` |

## 11. Hiệu chuẩn

Hồi quy Mincer–Zarnowitz trên phương sai, y² = a + b · σ̂² (T065, phần chấm):

| Thước đo | Giá trị |
|---|---:|
| b (OLS, Driscoll–Kraay) [KTC 95 %] | 1,092 [0,885; 1,299] |
| b (GLS) [KTC 95 %] | 0,850 [0,756; 0,945] |
| Wald a = 0, b = 1 (OLS), p | 0,0003 |
| mean(y²) / mean(σ̂²) | 0,878 |
| Tỉ số theo fold chấm | 0,659 – 1,022 |

H9: chấp nhận, không vững. Tỉ số dưới 1 nghĩa là trung bình dự báo cao hơn biến động thực hiện. Thước đo xếp hạng (Spearman theo phiên, mục Hiệu năng) không đổi khi dự báo bị nhân với một hằng số.

## 12. Giải thích mô hình

Permutation importance trên mô hình đã fit, đo trên 6 fold chấm: QLIKE tăng bao nhiêu % khi xáo một feature (hoặc cả nhóm, cùng một hoán vị dòng), 10 lần xáo mỗi fold (T067).

| Feature | TB 6 fold | Fold thấp nhất | Số fold trong top 5 |
|---|---:|---:|---:|
| `pk20` | +5,62 % | +3,66 % | 6/6 |
| `ewma` | +5,18 % | +4,30 % | 6/6 |
| `pk5` | +2,21 % | +0,82 % | 6/6 |
| `dist_ma20` | +0,88 % | −0,43 % | 2/6 |
| `log_adv` | +0,70 % | +0,12 % | 3/6 |

| Nhóm | TB 6 fold | Bỏ rồi fit lại (T062) |
|---|---:|---:|
| `bien_dong_qua_khu` | +51,2 % | – |
| `bien_dong` | +38,7 % | +1,15 % |
| `chieu_gia` | +5,6 % | +1,35 % |
| `har` | +2,3 % | −0,35 % |
| `thanh_khoan` | +1,2 % | −0,01 % |
| `tran_san` | +0,1 % | −0,32 % |

- Thứ hạng giữa fold: Kendall W 0,544 (p 3,2 · 10^-6); theo nhóm W 0,975.
- Importance xáo đo mức mô hình **dựa vào** feature, không phải nhân quả hay mức cần thiết; feature biến động tương quan mạnh nên đọc theo nhóm và đối chiếu cột bỏ rồi fit lại (Hooker, Mentch & Zhou 2021).

## 13. Hạn chế

- **Tháng sốc.** Fold stress tệ nhất (18/10/2022 – 15/11/2022): skill so với `naive_cal` −26,7 %, so với naive thô −0,3 %; biến động thực hiện gấp 1,49 lần dự báo (mean(y²)/mean(σ̂²)). Cổng không xét cửa sổ này (ghi trước ở T064).
- **Mức dự báo trôi.** H9 không vững: KTC của b tới 1,299, Wald p 0,0003; tỉ số mean(y²)/mean(σ̂²) trên phần chấm 0,878. Dùng cho xếp hạng tin cậy hơn dùng mức.
- **Xếp hạng so với EWMA:** hơn chưa có ý nghĩa (Spearman, p một phía 0,0508; T066).
- **Giải thích:** thứ hạng feature từ hạng 4 trở xuống không ổn định giữa fold (Spearman cặp nhỏ nhất 0,17).
- **Từng mã:** 5,9 % số mã thua HAR-log có ý nghĩa, ngang mức nền 5 % của kiểm định.
- **Cỡ mẫu:** 126 phiên chấm; DM trên chuỗi trung bình theo phiên có thể thiếu lực (ADR-0013 mục 5).
- **Nguồn dữ liệu:** số đo trên bản kéo DNSE của máy DS; chạy lại trên `gold.bars_1d` khi DE kéo lại lịch sử các mã qua GDKHQ (log 2026-12-17-ml-integration-gap).

## 14. Fairness

Không áp dụng: dữ liệu là giá và khối lượng giao dịch của mã chứng khoán, không có dữ liệu cá nhân hay thuộc tính nhạy cảm (notebook §52 ghi "nếu phù hợp").

## 15. Độ bền

Theo fold chấm (skill QLIKE [KTC 95 %], T064):

| Fold | So với `naive_cal` | So với HAR-log |
|---|---:|---:|
| test0 | +12,3 % [5,7 %; 17,9 %] | +1,7 % [−0,3 %; 3,8 %] |
| test1 | +36,8 % [26,8 %; 45,7 %] | +15,0 % [6,0 %; 23,9 %] |
| test2 | +36,6 % [24,9 %; 46,8 %] | +4,5 % [0,3 %; 9,1 %] |
| test3 | +11,0 % [2,7 %; 18,0 %] | +1,7 % [−2,7 %; 6,2 %] |
| test4 | +18,9 % [12,7 %; 24,1 %] | +6,9 % [1,5 %; 11,8 %] |
| test5 | +32,4 % [20,2 %; 43,7 %] | +12,9 % [7,1 %; 19,3 %] |
| gộp | +26,0 % [19,0 %; 32,6 %] | +7,2 % [3,9 %; 10,8 %] |

Theo sàn:

| Sàn | So với `naive_cal` | So với HAR-log |
|---|---:|---:|
| HOSE | +29,5 % [21,0 %; 37,4 %] | +7,7 % [3,4 %; 12,5 %] |
| HNX | +15,4 % [8,4 %; 21,6 %] | +9,9 % [2,2 %; 16,7 %] |
| UPCoM | +16,3 % [9,1 %; 22,8 %] | +1,1 % [−2,1 %; 4,7 %] |
| gộp | +26,0 % [19,0 %; 32,6 %] | +7,2 % [3,9 %; 10,8 %] |

Cửa sổ stress 19/09/2022 – 21/03/2023: khối 126 phiên có biến động thị trường 20 phiên (`mkt_cc20`) trung bình cao nhất, cấu hình giữ cố định, chỉ để báo cáo (T064): so với `naive_cal` +18,5 % [7,2 %; 26,5 %], so với HAR-log +10,3 % [3,9 %; 15,4 %].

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
- **Rollback** (ADR-0013 mục 6): `--rollback` trỏ `@champion` về `@previous`, không train lại. Khi `lgbm` được promote, champion đang chạy (`harlog_pool_wls_w250`) thành `@previous`.

## 19. Lịch sử duyệt

Card sinh lúc chạy cổng, trước mọi lần duyệt. Mỗi lần promote ghi lên tag của model version: `approval` (PR), `gate_run_id` (run cổng chứa card này), `promoted_at`; rollback ghi `retired_reason`. Lệnh `python -m vnstock_ml.train registry show` in lại lịch sử (T072).

## Kết quả cổng duyệt

**Quyết định: từ chối**. Cổng không promote; cho qua nghĩa là đủ điều kiện mở PR promote (ADR-0013 mục 6, 11). Luật và căn cứ: log T071 mục 1.3.

| Mã | Luật | Kết quả | Giá trị | Ngưỡng | Ghi chú |
|---|---|---|---:|---:|---|
| G1 | Model card đủ 19 mục (notebook §52) và có chủ model | đạt | thiếu 0 mục | 0 mục thiếu | đủ mục |
| G2 | Đủ báo cáo kiểm định T063–T067, cùng data_version và feature_set_version, file khớp run | đạt | 6/6 | đủ cả | đủ, cùng lineage |
| G3 | Lineage của run ứng viên đủ: có run, data_version, feature_set_version, git_commit sạch | trượt | 33477466…-dirty | commit sạch | run chạy trên code chưa commit (-dirty): không chỉ ra được code đã chạy (ADR-0013 mục 8) |
| G4 | KPI: skill QLIKE so với naive_cal trên phần chấm | đạt | +25,96 % | ≥ +10,00 % | problem framing §5 |
| G5 | Thắng HAR-log (harlog_pool_wls_w250): DM một phía trên QLIKE theo phiên | đạt | 0,0011 | p < 0,0500 | ADR-0013 mục 5 |
| G6 | Thắng champion hiện tại: DM một phía trên QLIKE theo phiên | đạt | 0,0011 | p < 0,0500 | champion là HAR-log (harlog_pool_wls_w250): trùng G5 |
| G7 | Fold chấm tệ nhất không kém naive_cal | đạt | +11,00 % | ≥ +0,00 % | fold tệ nhất: test3 |
| G8 | Có chỗ rollback: @champion hiện tại (sẽ thành @previous) hoặc @previous | đạt | harlog_pool_wls_w250 | có | rollback về harlog_pool_wls_w250 |

## Nguồn số liệu

Mọi số trong card lấy từ các file dưới. Cột cuối: file trên đĩa so với bảng run đã ghi làm artifact (lọc theo frame của run, bỏ cột thời gian chạy, so tuyệt đối); cách xử lý rủi ro K10.

| Báo cáo | Task | File | Run MLflow | git_commit | File ↔ bảng của run |
|---|---|---|---|---|---|
| candidate | T060 | `ml_lgbm/lgbm_{val,test}.csv`, `ml_lgbm/lgbm_folds.csv` | `25c4c20a6c4c4ee8bad3fa5f46029b62` | `33477466`-dirty | khớp |
| inference_val | T063 | `ml_inference/inference_val_dm.csv`, `ml_inference/inference_val_ci.csv`, `ml_inference/inference_val_mcs.csv`, `ml_inference/inference_val_stocks_summary.csv` | `c1c03c95f72346f692802aaaee3834fa` | `33477466`-dirty | khớp |
| inference_test | T063 | `ml_inference/inference_test_dm.csv`, `ml_inference/inference_test_ci.csv`, `ml_inference/inference_test_mcs.csv`, `ml_inference/inference_test_stocks_summary.csv`, `ml_inference/inference_test_hypotheses.csv` | `23f3ba6171a4432aa284e0353179eb43` | `33477466`-dirty | khớp |
| stability | T064 | `ml_stability/stability_test_groups.csv`, `ml_stability/stability_stress_groups.csv`, `ml_stability/stability_hypotheses.csv`, `ml_stability/stress_window.json` | `dfad883aaa814c948f8c84c1e8600a7f` | `33477466`-dirty | khớp |
| calibration | T065 | `ml_calibration/calibration_hypotheses.csv`, `ml_calibration/calibration_folds.csv` | `52bf09e606b84fcf8ad117c32a276d18` | `33477466`-dirty | khớp |
| ranking | T066 | `ml_ranking/ranking_hypotheses.csv`, `ml_ranking/ranking_pairs.csv` | `f54b43ca04df4f6288850a8ec58b20e0` | `33477466`-dirty | khớp |
| importance | T067 | `ml_importance/importance_feature.csv`, `ml_importance/importance_group.csv`, `ml_importance/importance_stability.csv` | `c7fbe49d42704a249dc23a7ff90ede68` | `33477466`-dirty | khớp |
