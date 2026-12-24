# Chương 7 của báo cáo: số ↔ run MLflow, kiểm số và trích dẫn (T090, T091)

- **Ngày:** 23/12/2026; đưa lên Overleaf và đọc lại PDF ngày 24/12 (mục 6)
- **Vì sao làm:** T090 đòi mọi số trong chương có run MLflow và mọi bảng kết quả có cả QLIKE lẫn MAE. T091 đòi mọi trích
  dẫn có trong danh mục. File này là bằng chứng nghiệm thu, và là chỗ tra khi có người hỏi "số này ở đâu ra".
- **Chương:** phần ML (mục 7.3–7.10, tiếng Anh), viết lại ngày 23/12 để gồm toàn bộ M3–M5. Bản 12/12 chỉ có EDA và một lần
  chia dữ liệu.
- **Hình:** notebook [`20261223-dang-m6-01-report-figures.ipynb`](../../notebooks/ds/20261223-dang-m6-01-report-figures.ipynb),
  bản xem nhanh ở [`2026-12-23-ml-report-ch7/`](2026-12-23-ml-report-ch7/). Package không còn hàm vẽ nào.

## 1. Bảng và hình ↔ nguồn số

Bảng CSV nằm trong `data/processed/`. Cột run ghi 8 ký tự đầu của run id trong experiment `vnstock-volatility`.

| Bảng, hình | Nguồn số | Run MLflow |
|---|---|---|
| `tab:ml-dq`, `tab:ml-empty` | [log EDA](2026-12-11-ml-eda.md) (notebook 01, 04, 06), [log DQ gate](2026-12-15-ml-dq-gate.md) | không có (1) |
| `fig:ml-gap` | notebook EDA 04; vẽ lại ở notebook M6-01, mục 8 | không có (1) |
| `tab:ml-empty-cmp`, `tab:ml-calendar` | notebook EDA 04 | không có (1) |
| `tab:ml-estimators` | notebook EDA 02 | không có (1) |
| `tab:ml-hyp` | H1–H5: notebook EDA 02, 03, 05; H11–H13: `ml_ablation/` | `5f742423` (val), `17a606f8` (test) (2) |
| `tab:ml-ablation`, cột bằng chứng của `tab:ml-features` | `ml_ablation/ablation_{val,test}.csv` | `5f742423`, `17a606f8` (2) |
| `tab:ml-results`, universe | `ml_baselines/baselines_universe_*.csv`, `ml_lgbm/lgbm_*.csv` | mục 2 |
| `tab:ml-results`, top 50 | `ml_baselines/baselines_top50_*.csv`; dòng LightGBM: notebook M4-02 | mục 2; LightGBM không có run riêng (3) |
| `tab:ml-algos`, `fig:ml-algorithms`, H15 | notebook M4-02, [log T069](2026-12-23-ml-alternatives-t069.md) | không có (3) |
| `fig:ml-stability`, H8 | `ml_stability/` | `f9eb8593` (val `3f00fa87`) |
| `fig:ml-calibration`, H9 | `ml_calibration/` | `560ca724` (val `7d2f347c`) |
| `fig:ml-importance` | `ml_importance/` | `c7fbe49d` (2) |
| H6, H7 trong `tab:ml-tests` | `ml_inference/` | `a4c2572a` (val `7fd597cb`) |
| H10 trong `tab:ml-tests` | `ml_ranking/` | `029c870e` (val `4d47fd0c`) |
| H16 trong `tab:ml-tests` | `ml_baselines/sanity_val.csv`, [log M3](2026-12-15-ml-walk-forward-baselines.md) | không có, chỉ là phép thử |
| `fig:ml-sectors` | notebook M5-01, [log dự báo theo ngành](2026-12-24-ml-sector-forecast.md) | không có (3) |
| `fig:ml-monitoring` | notebook M6-01: `skill_20` tính như monitor trên dự báo của `ml_baselines/`, `ml_lgbm/` | `f5d5e150`, `f468bda6` |
| Tinh chỉnh tham số, Spark ML | `ml_lgbm_tune/`, `ml_spark/compare/` | `b6b878eb`, `420a4360` (2) |
| `fig:mlflow` | ảnh chụp MLflow UI ngày 23/12 | các run test ở mục 2 |
| `tab:ml-ops` | log T032, T071, T072, T080–T083 | cổng của HAR-log: `4b5b26bd` |

1. EDA chạy ngày 11–12/12, trước khi có quy ước run (13/12). Số nằm trong output đã ghi vào log.
2. Bộ feature `v1-01f8bd04`, trước khi sửa lỗi làm tròn của ba feature (T080), và commit còn thay đổi chưa ghi. Chương nói rõ
   điều này ở chú thích bảng. Không chạy lại, vì quyết định rút ra không phụ thuộc: LightGBM trên bộ cũ 0,5844, bộ mới 0,5833.
3. So sánh thuật toán và phần đo dự báo theo ngành nằm trong notebook theo quy ước của dự án, nên không ghi run. Chương dẫn
   tên notebook.

## 2. Run của bảng kết quả chính

Commit `639c89d` (sạch), `data_version` `sha256:f1b50df1…`, bộ feature `v1-4c9e186d`.

| Mô hình | Tập chấm | Validation | Test |
|---|---|---|---|
| Naive cc20 | universe | `6fc3720c` | `f94fd70a` |
| Naive cc20 hiệu chỉnh (mốc KPI) | universe | `4162bf25` | `5bb0f34c` |
| EWMA | universe | `30ba7b37` | `8dc9b39a` |
| EWMA hiệu chỉnh | universe | `8d41fa95` | `a742e0b6` |
| HAR-log (champion) | universe | `16f1fa53` | `f5d5e150` |
| HAR mức | universe | `e96d27c1` | `0ea57f72` |
| LightGBM (challenger) | universe | `35d1c8b7` | `f468bda6` |
| GARCH(1,1) | top 50 | `b82a6653` | `4cc2dc33` |
| GJR-GARCH | top 50 | `4a73a57e` | `4606a335` |

## 3. Kiểm số

| Phép kiểm | Kết quả |
|---|---|
| CSV so với metric của run: 18 run ở mục 2, 13–19 chỉ số mỗi run | trùng tuyệt đối |
| Bảng trong chương so với CSV (`tab:ml-results`, `tab:ml-ablation`), làm tròn như bảng | 22 dòng, 0 lệch |
| 21 run id in trong chương | đều tồn tại, trạng thái `FINISHED`, đúng `data_version` |
| Bảng kết quả có cả QLIKE và MAE | `tab:ml-results`, `tab:ml-ablation`, `tab:ml-algos`: có. Ba bảng EDA chỉ có QLIKE vì dùng để chọn cách dựng feature |

## 4. Kiểm trích dẫn (T091)

- Chương dẫn 63 tài liệu. 58 mục do khối ML soạn, 5 mục có sẵn trong danh mục chung của báo cáo. Không thiếu mục nào.
- Mỗi tài liệu mới đã đối chiếu tên, năm, tập, trang với trang của nhà xuất bản hoặc Crossref. Hai mục cũ sai và đã sửa
  trên Overleaf: Yang & Zhang (2000) trang 477–492; Josse và cộng sự (2024) tập 65(9), trang 5447–5479.
- **Đính chính log M3** ([mục nhận xét GARCH](2026-12-15-ml-walk-forward-baselines.md)): câu "cùng hướng với Hansen & Lunde (2005), rằng
  GARCH(1,1) rất khó thắng trên lợi suất ngày" chỉ đúng với tỉ giá. Với cổ phiếu IBM, bài báo kết luận GARCH(1,1) **thua** các
  mô hình có hiệu ứng đòn bẩy. Số của bài này khớp với kết luận đúng: GJR tốt hơn GARCH trên phần test (0,4642 so với 0,4709).

## 5. Điều phải viết cẩn thận

- **MCS:** trên 7 mô hình của M3–M4, tập tin cậy 90 % chỉ còn LightGBM. Thêm XGBoost, Random Forest, LSTM và hồi quy 19 feature
  thì cả năm thuật toán học đều ở lại (log T069). Chương ghi cả hai câu, không viết "LightGBM thắng mọi mô hình".
- **Dữ liệu:** mọi số của M3–M5 đo trên bản kéo DNSE, chưa phải trên lake. Chương ghi ở mục giới hạn.
- **MAE:** đơn vị là điểm phần trăm biến động ngày; QLIKE là thước đo chính. EWMA có MAE thấp nhất nhưng QLIKE kém LightGBM.

## 6. Đưa lên Overleaf (24/12)

| Phần | Kết quả |
|---|---|
| `content/07_analytics_ml.tex`, mục 7.3–7.10 | thay bằng bản 23/12, SHA-256 của phần đã dán trùng file nguồn (`9018f62a…`). Mục 7.1–7.2 không đổi |
| Hình | 6 file `img/ml-*`. Ảnh MLflow mang tên `ml-mlflow-runs.png`, vì `mlflow-runs.png` là ảnh ngày 01/12 của nhóm. Ảnh đó được giữ, nhưng không còn nơi nào dùng |
| `report.tex`, danh mục tài liệu | thêm 18 mục, sửa 2 mục (Yang & Zhang; Josse và cộng sự), bỏ `newey1987` vì không còn nơi dẫn: 72 mục, không trùng |
| Biên dịch có hình | 68 trang; 0 lỗi, 0 tham chiếu hoặc trích dẫn thiếu, 0 hộp tràn lề |
| Đọc lại PDF | mọi trang của mục 7.3–7.10 và các mục tài liệu mới. Đã sửa ba bảng tràn lề (kết quả, thuật toán, kiểm định) và vị trí của một hình, hai bảng để không bỏ trống nửa trang |

- Biên dịch mất 4,9 giây khi nhãn không đổi và 8,4 giây khi nhãn đổi. Overleaf bản miễn phí báo "near the compile timeout
  limit" ở lần 8,4 giây, nên thêm nhiều nội dung có thể quá giờ.
- Chế độ "Skip images (draft mode)" của Overleaf thay mọi hình bằng khung trống. Bản nộp phải biên dịch khi tắt chế độ này.

## 7. Phần chung của báo cáo: mười chỗ tả bản ML cũ, đã sửa ngày 24/12

Quét chữ trên cả 68 trang theo từ khoá của khối ML, rồi đọc các chỗ có nhắc tới: mười chỗ ở phần chung còn tả bản ML đầu
tiên. Người phụ trách khối ML đồng ý sửa ngày 24/12. Mỗi câu được thay bằng phép khớp đúng một lần (16 câu, 5 file), không
ghi đè cả file. Câu cũ và câu mới lưu trong `edits_common_2412.json`, cùng thư mục bản nháp chương 7 (ngoài repo), để quay lui.

| Chỗ (số trang in sau khi sửa) | Trước | Sau | Căn cứ |
|---|---|---|---|
| Khung Summary (tr. 1), kết luận (tr. 56–57) | hơn naive 12,3 % MAE | QLIKE thấp hơn naive hiệu chỉnh 26,1 % và thấp hơn HAR-log 7,3 %, walk-forward sáu tháng | run `f468bda6` so với `5bb0f34c` và `f5d5e150` |
| Bảng công nghệ (tr. 4) | scikit-learn, MLflow, DVC | thêm LightGBM 4.7.0 | `uv.lock` |
| Bảng ký hiệu (tr. 5) | `y` là độ lệch chuẩn; Skill theo MAE so với naive thô | `y` là căn trung bình bình phương lợi suất 5 phiên, sàn 0,001; thêm dòng QLIKE; Skill theo QLIKE so với naive hiệu chỉnh | `vnstock_ml.labels`, `modeling/metrics.py`, mục 7.3 của báo cáo |
| Số lượng contract (tr. 7) | 25 dataset, 4 bộ luật chất lượng | 27 dataset (15 bronze, 5 silver, 7 gold), 6 bộ luật | đếm file trong `contracts/datasets`, `contracts/rules/quality` |
| Mục 3.3, luồng ML (tr. 8) | huấn luyện tay; dự báo ghi cả Kafka `ml.predictions.v1` | Spark → `gold.ml_features`; DAG tuần huấn luyện `@challenger`, promote bằng tay; DAG ngày: feature → predict → monitor; bỏ Kafka | hai DAG `vnstock_ml_*`; `serving/sinks.py` chỉ ghi Delta, Parquet, Mongo (publish Kafka thuộc T085) |
| Phạm vi Airflow, bảng DAG (tr. 15), chú thích hình 5 (tr. 16) | `vnstock_ml_daily` chỉ có predict | thêm `ml_features`, chấm bóng, `monitor`; thêm DAG `vnstock_ml_training` (03:00 Chủ nhật) | như trên |
| Bảng luật cảnh báo (tr. 18) | `ml_high_volatility`, score ≥ 0,8 | `ml_band_breach`, vượt 2 lần `sigma_1d`, vẫn tắt | `contracts/rules/alerts/default.yaml` 1.2.0 |
| Kịch bản demo (tr. 52) | so `naive-vol20` với `hgb` theo MAE | naive, HAR-log, LightGBM theo QLIKE và MAE từng fold; `@champion`, `@challenger` | mục 2 |
| Phụ lục A, B (tr. 63–64) | B gọi `features.build` và `train.evaluate`, hai hàm đã bỏ, nên không chạy được | B1: đoạn mã tính đủ bảy dòng của bảng 15; B2: dãy lệnh `vnstock_ml.train` theo thứ tự phụ thuộc; A thêm `ml-features` | hai phép kiểm dưới đây |

**Đoạn mã ở phụ lục B** chạy trên bản export thật của staging (`bars_1d.parquet`, 21/12) và trên bản kéo 10/12 cắt tới
30/11/2026. Máy DS không có snapshot 30/11 mà báo cáo dùng, nên phép so chỉ cho thấy định nghĩa của từng dòng là đúng:

| Bảng 15 | Báo cáo | Bản kéo 10/12 | Export 21/12 |
|---|---|---|---|
| Quan sát / mã | 324.305 / 695 | 324.032 / 695 | 321.637 / 696 |
| Trung bình / độ lệch chuẩn (%) | 0,007 / 2,61 | 0,004 / 2,61 | −0,002 / 2,60 |
| Độ lệch / độ nhọn | 0,04 / 6,18 | 0,03 / 6,17 | 0,00 / 6,48 |
| Phân vị 1 % / 99 % (%) | −7,22 / 7,37 | −7,22 / 7,30 | −7,22 / 7,25 |
| \|r\| ≥ 6,5 % (%) | 4,61 | 4,60 | 4,58 |
| VR ≥ 2 / ≥ 3 (%) | 8,62 / 3,18 | 8,60 / 3,17 | 8,65 / 3,19 |
| Tự tương quan trễ 1 của r / \|r\| | 0,053 / 0,318 | 0,053 / 0,318 | 0,053 / 0,319 |
| Biến động năm HOSE / HNX / UPCoM (%) | 35,8 / 47,5 / 53,8 | 35,7 / 47,4 / 53,8 | 35,7 / 47,3 / 53,7 |

**Dãy lệnh ở phụ lục B:** cả 11 lệnh đúng tên và tham số trên code hiện tại (kiểm bằng `--help`, không huấn luyện lại; kết quả
từng bước sau khi dọn code đã đối chiếu ở [log dọn code](2026-12-23-ml-code-cleanup.md)). Thứ tự lấy từ đầu vào mặc định của
từng bước (`artifacts.py`, `cli.py`): `calibration` và `ranking` cần dự báo stress của `stability`, `importance` cần bảng ablation,
`governance` cần các báo cáo trước nó. Phụ lục ghi rõ số đo trên bản kéo 10/12, còn DVC giữ bản 23/12 (PR 66, log
`2026-12-23-dnse-recrawl.md` trên main), nên chạy lại không trùng từng chữ số. Khi bản 10/12 được đưa lên DVC thì sửa câu này.

**Biên dịch:** 70 trang, 0 lỗi, 0 tham chiếu thiếu, 0 hộp tràn lề, đủ hình. Lần đầu sau khi sửa mất 9,4 giây, các lần sau
4,4–4,7 giây; giới hạn của gói miễn phí là 10 giây. Quét lại 70 trang không còn `12.3`, `hgb`, `naive-vol20`,
`ml_high_volatility`, `25 datasets`, `ml.predictions`.

## 8. Sáu chỗ nhỏ ngoài mười chỗ trên, đã sửa ngày 24/12

Người phụ trách khối ML đồng ý sửa thêm. Tám câu, ba file; câu cũ và câu mới ở `edits_common_2412b.json`, cùng chỗ với file trên.

| Chỗ (số trang in) | Trước | Sau | Căn cứ |
|---|---|---|---|
| Bảng 2, dòng Value (tr. 2) | 279 mã ở lần chạy staging cũ | 235 mã, phiên 10/12/2026 | manifest của `predict` ngày 10/12; mục 7.8 của báo cáo ghi cùng số |
| Bảng 10 (tr. 14) | `volatility` phục vụ feature ML | chuyển sang dòng `bars` | `contracts/datasets/gold/ml_features.yaml`: upstream là `gold.bars_1d`; khối ML không đọc `gold.sector_volatility` |
| Bảng 36 (tr. 52) | `pipelines/ml/{features,train}`, `pipelines/ml/predict` | `pipelines/ml` kèm tên package đang có | cây thư mục `pipelines/ml/src/vnstock_ml` |
| Ba chữ thừa (tr. 18, tr. 63) | "session" cuối mục 6.3, "is" trên bảng 13, "Advertised" đầu phụ lục A | bỏ | không thuộc câu nào |

Biên dịch lại: 70 trang, 0 lỗi, 0 tham chiếu thiếu, 0 hộp tràn lề, 5,0 giây. Đã đọc lại năm trang có sửa.

## 9. Còn lại ở phần chung (chưa sửa)

- **Dự báo theo ngành:** *đã làm ngày 24/12/2026* ([log](2026-12-24-ml-sector-forecast.md)). Mục 1.1 và 1.4 ghi "volatility
  forecasts per stock and sector", và đề bài cũng nêu cả ngành (`docs/01-problem-framing/README.md`: câu Q3, mục tiêu 4, phạm
  vi), nhưng lúc viết chương 7 khối ML chỉ dự báo theo mã. Đã thêm bước gộp theo ngành, nên hai câu của báo cáo giữ nguyên.
- Hình 3 chưa có `ml_features` và `ml_monitoring`. Bảng 38 dừng ở ngày 07/12. Mục CI ghi "32 modules, 241 tests".
- Bìa và bảng 36 còn chỗ trống cho tên thành viên và giảng viên.
- `docs/team/roles-and-ownership.md` trong repo còn đường dẫn cũ như bảng 36.
- Kịch bản demo cần các run mới và registry trên MLflow của staging; hiện chúng chỉ có trên máy DS (T092).
