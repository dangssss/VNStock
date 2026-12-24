# Log: số đo, quan sát, sự cố

Nhật ký có ngày, mới nhất ở trên. Mỗi mục là một file `YYYY-MM-DD-<chủ-đề>.md` ghi lại *đã thấy gì, đo thế nào,
trên máy nào* và đã dẫn tới thay đổi gì (link PR).

Quy tắc:
- **Chỉ thêm, không sửa** (trừ lỗi chính tả). Số liệu cũ sai thì viết mục mới và link tới mục cũ.
- Guide và runbook chỉ dẫn con số kết luận, rồi link về đây; không chép bảng đo sang đó.
- Cách sửa một lỗi để dùng lại thì viết vào [troubleshooting](../runbook/troubleshooting.md). Log giữ diễn biến và số đo.

| Ngày | Loại | Mục |
|---|---|---|
| 2026-12-24 | Quyết định | [HNX chuyển sang HOSE từ 28/12/2026: thiếu bảng sàn theo ngày thì khối ML bỏ nhầm thêm 12.269 lợi suất thật mà cổng kiểm vẫn qua; đưa bảng sàn vào `configs/ml/`, thêm cảnh báo khi cả một sàn không có nến; σ̂ của mã HNX thấp đi vì hai phiên nghỉ](2026-12-24-ml-hnx-to-hose.md) |
| 2026-12-24 | Số đo | [Khối ML chạy lần đầu trên lake (HDFS, Kafka, MongoDB, API): 6.474 dự báo trùng bản kéo riêng; train lại, LightGBM thấp hơn HAR-log 7,77 % QLIKE test; hai lỗi về tên sàn; bắt đầu chấm bóng 24/12](2026-12-24-ml-first-lake-run.md) |
| 2026-12-24 | Sự cố | [Nến ngày trong lake: lịch sử nối hai thang giá (38 mã trong 9 phiên), ba ngày có hai nến (552 nến sai), `history` làm đầy RAM, MongoDB thiếu index; sau khi sửa khớp bản kéo một lượt ở 3.527.080 nến](2026-12-24-ingestion-price-scale.md) |
| 2026-12-24 | Số đo | [Chạy lại ablation và permutation importance trên bộ feature hiện tại: vẫn giữ v1, một lần fit dịch QLIKE trung vị 0,05 % và tới 0,7 % khi đầu vào đổi rất ít, `pk5` không còn ổn định ở mức từng feature; LightGBM lần đầu qua đủ 8 luật của cổng, chưa promote (M4: T062, T067, T071)](2026-12-24-ml-ablation-rerun.md) |
| 2026-12-24 | Số đo | [Chấm thử 14 phiên sau bản kéo 10/12: 9 phiên đủ nhãn có sai số nằm giữa khoảng lịch sử, HAR-log lúc phục vụ trùng từng bit với backtest, LightGBM hơn 2,7 % (chưa đủ phiên để promote); nguồn điều chỉnh giá mà không điều chỉnh khối lượng nên có mã bị loại oan](2026-12-24-ml-new-sessions.md) |
| 2026-12-24 | Số đo | [Dựng lại số của báo cáo từ bản clone sạch (C17 đạt): đi qua bảng feature của Spark thì trùng tuyệt đối mọi ô; tính feature bằng pandas thì LightGBM chênh 4e-4 QLIKE; train trong container Linux lệch dưới 1e-12; số khi thiếu bảng sàn và khi dùng bản nến 23/12 trên DVC (M6: T093)](2026-12-24-ml-reproduce-t093.md) |
| 2026-12-24 | Số đo | [Ba chỗ nối chưa có test: test đầu–cuối bằng đúng lệnh DAG gọi (5/5 lỗi cố ý bị bắt), CI build image ML và chạy job Spark, API dự báo thêm `model_alias`; phép kiểm C05 của ước lượng biến động](2026-12-24-ml-seams-e2e-ci-api.md) |
| 2026-12-24 | Số đo | [Chạy lại job feature trên Spark thật sau khi sắp lại code: bảng trùng từng bit với bảng đang dùng (4.171.792 dòng); sửa chỗ Python giữ RAM trong lúc Spark tính, đỉnh 3.280 → 2.552 MiB](2026-12-24-ml-spark-rerun.md) |
| 2026-12-24 | Quyết định | [Dự báo theo ngành `gold.sector_predictions` 1.0.0: trung bình đều dự báo của các mã, ngành từ 5 mã; vì sao không gộp theo phương sai; xếp hạng ngành ngang với biến động 20 phiên gần nhất, dấu của `score − baseline_score` không báo được tăng/giảm](2026-12-24-ml-sector-forecast.md) |
| 2026-12-23 | Quyết định | [Rà và sắp lại code khối ML theo SOLID: `train.py` 2.409 → 55 dòng, gói `training/`, `evaluation/`, `experiments/`, bỏ phần không ai gọi, hình vẽ chuyển sang notebook; so cũ–mới: 99 file kết quả, 169 run MLflow, 369.362 ô predict/monitor không đổi (M6)](2026-12-23-ml-code-cleanup.md) |
| 2026-12-23 | Số đo | [Chương 7 của báo cáo: bảng và hình ↔ run MLflow, CSV trùng metric của 18 run, 63 trích dẫn đủ mục; đính chính cách dẫn Hansen & Lunde (2005) trong log M3; đã lên Overleaf, 70 trang; đã sửa 16 chỗ ở phần chung: 10 chỗ tả bản ML cũ, 6 chỗ nhỏ (M6: T090, T091)](2026-12-23-ml-report-ch7.md) |
| 2026-12-23 | Số đo | [Vì sao LightGBM: hồi quy tuyến tính 19 feature, XGBoost, Random Forest, LSTM trên cùng tập ô; khoảng 70 % phần thắng HAR đến từ feature, bốn mô hình phi tuyến ngang nhau (QLIKE test 0,581–0,584), hồi quy 0,597; MCS 90 % chỉ loại HAR; chọn LightGBM vì chi phí; H15 chấp nhận (M4: T069)](2026-12-23-ml-alternatives-t069.md) |
| 2026-12-23 | Số đo | [Kéo lại bản nến DNSE cho nguồn `dnse_crawl` (bản 10/12 bị mất): 3.528.178 nến, 1.513 mã, `data_version` mới; đưa vào DVC (`make ml-crawl`)](2026-12-23-dnse-recrawl.md) |
| 2026-12-22 | Số đo | [Job Spark ghi `gold.ml_features` (contract 1.1.0); C11 trên 4,17 triệu dòng: cờ, universe, tổng, `abs_pctb`, `y` trùng từng bit, lệch lớn nhất 1,8e-15; sửa `ret5`/`ret20` và độ lệch chuẩn Bollinger (`v1-4c9e186d`); train, predict, monitor đọc bảng; DAG thêm task `ml_features`; registry dev đăng ký lại: HAR-log v3 `@champion`, LightGBM v4 `@challenger` (QLIKE test 0,5833) (M5: T080); predict trong container trùng máy DS (LightGBM từng bit 235/235 mã); đọc bảng theo lô, predict 1.954 → 1.278 MiB](2026-12-22-ml-features-spark-t080.md) |
| 2026-12-21 | Số đo | [DAG `vnstock_ml_daily` (predict → monitor theo asset `bars_1d`) và `vnstock_ml_training` (challenger hằng tuần, giữ 21 ngày chấm bóng); ngày của run kích bằng asset, volume `ml-state`, RAM và thời gian trong container (M5: T083)](2026-12-21-ml-dags-t083.md) |
| 2026-12-21 | Số đo | [Monitor `vnstock_ml.monitor`: PSI (C16), hiệu năng trên nhãn trễ, luật cảnh báo kết hợp; PSI hằng ngày và skill trượt trên một năm; chấm bù 24 phiên, skill_20 champion 0,320 khớp tập đánh giá; lệch 2,7 % dòng LightGBM do tổng trượt ±1e-18 (M5: T082)](2026-12-21-ml-monitor-t082.md) |
| 2026-12-21 | Số đo | [Batch prediction `vnstock_ml.predict`: champion HAR fit lại khi chấm, chấm bóng challenger, fallback naive; kiểm điểm số theo contract; sink Delta/Mongo/Parquet; cửa sổ 1.100 ngày khớp toàn bộ dữ liệu; RAM `ml-predict` 2g (M5: T081)](2026-12-21-ml-predict-t081.md) |
| 2026-12-20 | Quyết định | [Contract của khối ML: thêm `gold.ml_features`, `gold.ml_monitoring`; `gold.price_predictions` 1.1.0 (7 field tuỳ chọn, `merge`); luật vượt dải `ml_band_breach`; API `model_alias` (M5: T084)](2026-12-20-ml-contracts-t084.md) |
| 2026-12-20 | Số đo | [Spark ML GBT so với LightGBM trên cùng 12 fold: QLIKE phần chấm 0,6187 so với 0,5844 (DM p = 0,006), fit chậm 20 lần, RAM gấp 5,7 lần; không vào `@challenger` (M4: T068)](2026-12-20-ml-spark-gbt-t068.md) |
| 2026-12-20 | Số đo | [Registry `@challenger`/`@champion`/`@previous`: đăng ký, promote, rollback không train lại; HAR-log lên champion đầu tiên trên registry dev, LightGBM vào `@challenger` (M4: T072)](2026-12-20-ml-registry-t072.md) |
| 2026-12-20 | Số đo | [Cổng duyệt G1–G8 dạng policy-as-code, model card 19 mục tự sinh, đối chiếu file ↔ bảng của run; kết quả: từ chối vì commit dirty và registry rỗng (M4: T071)](2026-12-20-ml-governance-t071.md) |
| 2026-12-17 | Số đo | [Permutation importance theo fold chấm, theo nhóm, Kendall W, đối chiếu bỏ rồi fit lại, hình F6 (M4: T067)](2026-12-17-ml-importance-t067.md) |
| 2026-12-17 | Số đo | [Năng lực xếp hạng: Spearman, precision@top 10 %, so sánh cặp, trong từng sàn, cửa sổ stress; kết luận H10 (M4: T066)](2026-12-17-ml-ranking-t066.md) |
| 2026-12-17 | Số đo | [Hiệu chuẩn: Mincer–Zarnowitz trên phương sai (OLS, GLS, Driscoll–Kraay), decile, cửa sổ stress; kết luận H9 (M4: T065)](2026-12-17-ml-calibration-t065.md) |
| 2026-12-17 | Số đo | [Độ ổn định theo fold, sàn, thanh khoản, chế độ biến động + cửa sổ stress 2022; kết luận H8 (M4: T064)](2026-12-17-ml-stability-t064.md) |
| 2026-12-17 | Quan sát | [Khối ML so với luồng chung (Lambda, Spark): kiểm kê, thứ tự nối sau M4](2026-12-17-ml-integration-gap.md) |
| 2026-12-17 | Số đo | [Kiểm định thống kê: DM gộp và từng mã, MCS 90 %, bootstrap khối; kết luận H6, H7 (M4: T063)](2026-12-17-ml-inference-t063.md) |
| 2026-12-16 | Số đo | [Ablation theo nhóm feature, giữ bộ v1 (M4: T062)](2026-12-16-ml-ablation-t062.md) |
| 2026-12-16 | Số đo | [Tinh chỉnh tham số cây LightGBM trên fold validation (M4: T061)](2026-12-16-ml-lgbm-tuning-t061.md) |
| 2026-12-15 | Số đo | [LightGBM, ứng viên chính (M4: T060)](2026-12-15-ml-lightgbm-t060.md) |
| 2026-12-15 | Số đo | [Walk-forward, thước đo, mốc naive/EWMA/HAR/GARCH, sanity (M3: T050–T055)](2026-12-15-ml-walk-forward-baselines.md) |
| 2026-12-15 | Số đo | [Lưới phiên, nhãn, 19 feature v1 + test point-in-time (M2: T040–T043)](2026-12-15-ml-features-labels.md) |
| 2026-12-15 | Số đo | [DQ gate khối ML trên bản kéo DNSE (M1: T030–T034)](2026-12-15-ml-dq-gate.md) |
| 2026-12-13 | Quan sát | [MLflow local + quy ước tag bắt buộc cho run (T006)](2026-12-13-mlflow-local.md) |
| 2026-12-11 | Số đo | [EDA khối ML: chất lượng dữ liệu, biến động, bộ feature v1, xử lý phiên trống, kiểm định H4–H5](2026-12-11-ml-eda.md) |
| 2026-12-07 | Quan sát | [Ngày đầu Airflow điều phối 4 lớp trên `make up-all`](2026-12-07-airflow-first-day.md) |
| 2026-12-01 | Số đo | [RAM staging khi phát lại phiên](2026-12-01-staging-ram.md) |
| 2026-12-01 | Số đo | [RAM từng preset theo role](2026-12-01-ram-presets.md) |
| 2026-12-01 | Sự cố | [VM Docker 8 GB hết RAM khi chạy cả stack](2026-12-01-oom-full-stack.md) |
| 2026-11-30 | Quan sát | [Hành vi API DNSE](2026-11-30-dnse-observations.md) |
| 2026-11-27 | Số đo | Đỉnh tải ingest: 293 msg/s lúc 13:00 (44 mã), ~0,6 GB dữ liệu/phiên. Đo bằng `infra/scripts/load/`; xem [problem framing §6](../01-problem-framing/README.md#6-ràng-buộc--giả-định) |
