# Rà và sắp lại code khối ML: tách module, bỏ phần thừa, so kết quả cũ và mới

- **Ngày:** 23/12/2026
- **Vì sao làm:** M3–M5 thêm dần từng task vào cùng một chỗ, nên `train.py` lên 2.409 dòng, và so sánh thuật toán, hình vẽ
  nằm lẫn với luồng chạy thật. Người đọc code (hoặc chấm bài) khó biết lệnh nào chạy hằng ngày, lệnh nào chỉ chạy một lần.
- **Mốc so sánh:** commit `d5e73d3`.
- **Luật khi sửa:** không đổi kết quả. Mọi bước chạy trên cùng dữ liệu bằng code cũ và code mới, rồi so từng file (mục 5).

## 1. Rà thấy gì

Tiêu chí là năm nguyên tắc SOLID, cộng với code lặp và code không ai gọi.

| Nguyên tắc | Chỗ chưa đạt ở `d5e73d3` |
|---|---|
| Một module, một việc | `train.py` chứa 14 bước, dòng lệnh, in bảng và ghi MLflow. `monitor.py` (630 dòng) chứa cả đầu vào, tham chiếu PSI, năm lớp chỉ số. Hàm dài nhất: `collect_har` 331 dòng, `collect` 324, `main` của `train.py` 231, `load_config` 222, `clean_bars` 184 |
| Mở rộng không phải sửa code cũ | Thêm một bước train phải sửa chuỗi `if` trong `main`. Thêm một loại mô hình phải sửa các câu hỏi "HAR hay LightGBM" rải trong `scoring.py` và `monitor.py` |
| Thay thế được, giao diện gọn | `HarModel` và `LgbmModel` không có giao diện chung, nên nơi gọi phải biết từng loại |
| Phụ thuộc đúng chiều | Module tính toán vẽ hình; module này gọi hàm riêng (`_…`) của module kia; `config` import ngược `modeling` |
| Không lặp | Đoạn đọc dự báo rồi kiểm nhãn trùng: 5 lần. Đoạn ghi lineage vào MLflow: 6 lần. Hai bộ chấm luật contract bằng pandas gần như nhau. Hai file bằng chứng của cổng duyệt lặp chung một khung |
| Không thừa | Danh sách ở mục 3 |

## 2. Đã sắp lại thế nào

Bản đồ gói và chỗ sửa khi thêm thứ mới: [README của khối ML](../../pipelines/ml/README.md#cấu-trúc-package).

- **`train.py` còn 55 dòng**: một bảng `STAGES`, mỗi bước là một `Stage` khai ở module của nó.
  - `training/`: luồng chạy thật và train tuần.
  - `evaluation/`: kiểm định, báo cáo mà cổng duyệt đọc lại.
  - `experiments/`: tinh chỉnh, ablation, Spark GBT. Giữ lại vì ADR-0013 và báo cáo dẫn số của chúng, nên phải chạy lại được.
- **`modeling/served.py`**: giao diện `ServedModel`. Mỗi mô hình tự biết cần cột nào, bao nhiêu phiên, chấm thế nào; `predict.py`
  không còn hỏi loại mô hình.
- **Cổng duyệt**: khung chung `ModelEvidence`, mỗi mô hình một lớp con, mỗi mục của model card một hàm.
- **DQ gate**: `clean_bars` là danh sách các bước nhỏ; biên độ, lợi suất, gate tách thành ba module.
- **Monitor**: tách đầu vào, tham chiếu, các lớp chỉ số. **Job feature**: tách phần ghi bảng, phép so C11, dữ liệu giả.
- **Hình vẽ** chuyển hết sang notebook, theo nguyên tắc: so sánh, thống kê, biểu đồ nằm ở notebook; package chỉ giữ luồng chạy
  và phép tính có test.

Đường dẫn `modeling/{har_model,lgbm_model,baselines}.py` và tên lớp trong đó **không đổi được**: model v3, v4 trong registry
lưu bằng pickle theo tên module. Đổi tên thì không nạp lại được model đã đăng ký.

## 3. Đã bỏ

Không nơi nào trong repo gọi, hoặc chỉ test của chính nó gọi:

- Hàm, hằng: `config.rng`, `MLConfig.gap_days`, `split.ROLES`, `split.iter_rolling`, `garch.fit_full`, `psi.expected_noise`,
  `registry.STATUSES`, `conventions.experiment_name`, `conventions.registered_model_name`, `ablation.GROUPS_NEW`,
  `calendar.from_market_calendar`, `GateReport.raise_if_failed`, `GateReport.to_frame`, `predict.build_frame`; tham số `explained` của
  `clean_bars`.
- Trùng việc với chỗ khác: `spark.check_ewma_range`, `monitoring/quality.py` (gộp vào `contract_rules.py` và `features/rules.py`),
  hai cột không ai đọc của lưới phiên.
- Ba hàm vẽ và tham số `--fig` của `stability`, `calibration`, `importance`: hình của báo cáo nằm ở notebook M6-01.
- Tham số không có giá trị nào khác được truyền vào, ở các module thước đo và kiểm định.
- Khoá `ml.registry.champion_alias` trong `configs/env/base.yaml` (file dùng chung): không code nào đọc, alias nằm ở
  `tracking.conventions.ALIASES`.

## 4. Lỗi có sẵn, tìm ra khi rà

| Lỗi | Hậu quả | Sửa |
|---|---|---|
| `train --help` dừng vì ký tự `%` trong mô tả một bước | Không xem được danh sách bước | Đã sửa, có test |
| Monitor đếm luật `accepted_values` theo ô, Spark đếm theo dòng | Luật có hai cột (`hit_flags_binary`) có thể ra hai số khác nhau ở hai nơi | Đếm theo dòng, có test |
| Test MLflow ghi file rác vào `mlruns/` thật | 28 thư mục, mỗi cái một file 21 byte | Test chạy trong thư mục tạm; đã xoá rác |

## 5. So kết quả code cũ và code mới

Code cũ là gói ở `d5e73d3`, code mới là bản sau cùng của lần sửa này. Hai bên đọc cùng dữ liệu.

| Phần | Dữ liệu | Kết quả |
|---|---|---|
| 12 bước train, từ mốc tới registry | Bản trích 160 mã, 461.792 nến | 99 file: 86 trùng từng byte, 13 chỉ khác cột thời gian chạy |
| Run MLflow của các bước đó | như trên | 169 run trùng 3.159 tag, 2.539 tham số, 1.877 chỉ số (trừ `seconds`) |
| Kiểm định, hiệu chuẩn, xếp hạng, độ ổn định | Đủ dữ liệu, so với kết quả chính thức | 34 file trùng từng byte; `stress_window.json` chỉ khác số giây fit |
| Predict và monitor với model v3, v4 thật | Bảng `gold.ml_features` thật | 117 file, 369.362 ô: không ô nào khác |
| Cổng duyệt và model card, LightGBM và HAR-log | Bảng kết quả chính thức | 4 card trùng từng byte, quyết định giống nhau |
| DQ gate, 9 tình huống (đủ dữ liệu, dữ liệu hỏng, dữ liệu cũ, …) | 3.516.669 nến | nến trùng từng ô; chỉ bỏ cụm "0 có sự kiện" trong một câu mô tả |
| C11: pandas so với bảng do Spark ghi | 465.992 dòng của 160 mã | đạt, lệch lớn nhất 1,8e-15 |
| Biểu thức gửi cho Spark | `pyspark` giả, ghi lại từng biểu thức | hai chuỗi 11.032 ký tự giống hệt |
| Test | – | 433 test ML qua, 1 bỏ qua vì cần Java (trước đó tổng 408); 24 test DAG qua |

Khi chạy DQ gate trên riêng 160 mã, 20 nến của 19 mã bị phân loại khác so với chạy trên đủ dữ liệu, vì gate nhìn cả thị
trường để nhận ra ngày lệch. Muốn kiểm trên bản trích thì phải chạy gate trên đủ dữ liệu trước, rồi mới lọc mã.

**Chưa chạy lại:** `features.job build` và `self-check` trên Spark thật (image `vnstock/spark`), vì Docker không bật lúc
làm. Bằng chứng thay thế là hai dòng C11 và biểu thức Spark ở trên. Chạy lại khi có Docker:

```powershell
make build S=ml-features
docker compose run --rm ml-features python -m vnstock_ml.features.job self-check
```

## 6. Kích thước trước và sau

| | `d5e73d3` | Sau |
|---|---|---|
| Số file | 55 | 92 |
| Dòng lệnh, không tính import, chú thích, docstring | 8.819 | 8.044 |
| File trên 450 dòng | 6 (lớn nhất 2.409) | 0 (lớn nhất 426) |
| Hàm trên 80 dòng | 13 (dài nhất 331) | 3 (dài nhất 93) |

Số file tăng vì mỗi file chỉ còn một việc. Ba hàm trên 80 dòng còn lại là bảng câu chữ của model card, `self-check` của
Spark GBT và bước ablation; tách nữa không dễ đọc hơn.

## 7. Để giữ được như vậy

- `tests/unit/test_architecture.py` chặn vòng lặp import, chặn gói tính toán gọi ngược gói phía trên, và chặn job hằng ngày kéo theo
  phần train, kiểm định, thí nghiệm.
- So sánh thuật toán, thống kê, biểu đồ mới: viết notebook trong `notebooks/ds/`, gọi hàm của package.
