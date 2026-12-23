# Dự báo biến động theo ngành: trung bình dự báo của các mã

- **Ngày:** 24/12/2026
- **Vì sao làm:** đề bài hỏi cả ngành (`docs/01-problem-framing/README.md`: câu Q3, mục tiêu 4, phạm vi) và báo cáo ghi "volatility
  forecasts per stock and sector", nhưng khối ML mới dự báo theo mã.
- **Kết quả:** bảng `gold.sector_predictions` 1.0.0, do `vnstock_ml.predict` ghi cùng lần chạy với bảng theo mã. Ngày 10/12/2026 có 11
  ngành, phủ 225 trong 235 mã được chấm.
- **Số đo:** notebook [`20261224-dang-m5-01-sector-forecast.ipynb`](../../notebooks/ds/20261224-dang-m5-01-sector-forecast.ipynb), chạy
  trên dự báo ngoài mẫu đã lưu (6 fold validation, 6 fold test, 6 fold stress 09/2022–03/2023), không train lại mô hình nào. Ngành lấy
  từ bản export staging của `silver.sector_map` (ảnh chụp 07/12/2026).
- **Cách đọc:** ba số cách nhau bởi dấu `/` là validation / test / stress. Chọn trên validation. Lúc thăm dò đã nhìn cả ba khối, nên test
  ở đây không còn là phần chưa ai xem.

## 1. Quyết định

### 1.1 Gộp từ dự báo theo mã, không train mô hình riêng cho ngành

- **Số liệu:** mỗi phiên có 250–300 mã được chấm nhưng chỉ 11–13 ngành đủ mã. Mô hình riêng cho ngành sẽ có ít quan sát hơn trên 20 lần.
- **Tài liệu:** Hyndman & Athanasopoulos (2021, mục 11.2) gọi đây là cách gộp từ dưới lên. Ưu điểm: không mất thông tin vì gộp. Nhược
  điểm: chuỗi ở mức thấp nhiễu, khó dự báo; ở đây mô hình fit chung mọi mã nên phần này đã được xử lý ở bước trước.
- **Quyết định:** gộp thẳng từ bản phát hành theo mã của cùng lần chạy.
- **Để làm gì:** chỉ có một mô hình phải duyệt và theo dõi, và số của ngành luôn khớp với bảng theo mã. Đổi champion thì bảng ngành đổi
  theo, không phải làm gì thêm.

### 1.2 Trung bình đều các mã, không phải căn trung bình phương sai

Đích lấy theo định nghĩa biến động ngành nhóm đang dùng (`sector_volatility_20d` trong `contracts/metrics/risk.yaml`): trung bình biến
động của các mã. Ba cách gộp dự báo, chấm bằng HAR-log trên các ngành từ 5 mã:

| Tiêu chí | Trung bình | Căn trung bình phương sai | Trung vị |
|---|---|---|---|
| Xếp hạng ngành (Spearman) | **0,633 / 0,638 / 0,753** | 0,633 / 0,621 / 0,744 | 0,591 / 0,544 / 0,734 |
| Ngành đứng đầu rơi khỏi top 3 khi bỏ một mã | 6 % / 16 % / 0 % | 21 % / 35 % / 6 % | 2 % / 0 % / 1 % |
| Thực tế chia dự báo (1 = đúng mức) | 0,82 / 0,84 / 0,87 | 0,89 / 0,92 / 0,91 | 0,75 / 0,78 / 0,85 |

- **Quyết định:** lấy trung bình đều.
- **Vì sao:**
  - Q3 hỏi "ngành nào", nên xếp hạng là tiêu chí đầu tiên. Trung bình ngang với cách phương sai trên validation, nhỉnh hơn ở hai khối kia
    (chênh 0,017 chưa có ý nghĩa thống kê; 0,009 thì có).
  - Bình phương làm một mã cá biệt lấn át ngành ít mã. Ngày 10/12/2026, cách phương sai xếp Tiện ích đầu bảng (40,9 %/năm) chỉ vì VCP
    (82,6), mã chiếm 45 % phương sai của ngành. Trung vị của ngành này là 27,3, và cách trung bình xếp nó thứ 7.
  - Cùng công thức với metric của nhóm, và người xem tự kiểm được từ bảng theo mã.
- **Suýt chọn nhầm:** nhìn QLIKE so với naive thì cách phương sai có vẻ hơn hẳn (+9 % / +13 % so với −6 % / −13 %). Phép so này không công
  bằng, vì mỗi cách đổi luôn cả đích. Chấm hai dự báo trên cùng một đích thì chênh −2,7 % / +2,3 % / −2,7 %, không có ý nghĩa thống kê
  (p hai phía 0,53 / 0,76 / 0,62).
- **Tài liệu:** trung bình đều phương sai của các mã là cách của Goyal & Santa-Clara (2003), đo trên cả thị trường Mỹ. Bali và cộng sự
  (2005) cho thấy kết quả của bài đó đến từ các mã nhỏ trên Nasdaq, tức trung bình đều dễ bị một nhóm mã biến động mạnh chi phối. Ở ngành
  chỉ có 5–9 mã, "nhóm" đó có khi chỉ là một mã.
- **Trọng số đều** vì lake chưa có vốn hoá, và metric của nhóm cũng dùng trọng số đều.

### 1.3 Chỉ công bố ngành có từ 5 mã được chấm

QLIKE của dự báo ngành theo số mã:

| Số mã | 1 | 2 | 3–4 | 5–9 | 10–19 | 20+ |
|---|---|---|---|---|---|---|
| Validation | 0,874 | 0,492 | 0,392 | **0,254** | 0,225 | 0,229 |
| Test | 1,225 | 0,347 | 0,282 | **0,188** | 0,130 | 0,134 |
| Stress | 0,475 | 0,437 | 0,360 | **0,248** | 0,221 | 0,203 |

- **Quyết định:** ngưỡng 5, khai ở luật `enough_members` của `gold_sector_predictions`; code đọc từ luật.
- **Vì sao:** từ 3–4 mã lên 5–9 mã, QLIKE giảm 35 % / 33 % / 31 %, giống nhau ở cả ba khối.
- **Đánh đổi:** giữ 93–94 % số mã. Ngày 10/12 bỏ 6 ngành có 1–3 mã (Phần mềm, Viễn thông, Bảo hiểm…), tổng 10 mã. Ngành 5–9 mã vẫn nhiễu
  hơn ngành đông mã, nên bảng có cột `n_symbols` để người xem cân nhắc.

### 1.4 Chỉ gộp bản phát hành, và thiếu bảng ngành không chặn dự báo theo mã

- Gộp từ champion, hoặc fallback khi champion lỗi. Không gộp bản chấm bóng: so hai mô hình ở mức ngành là việc của notebook.
- Không đọc được `silver.sector_map` thì ghi cảnh báo và bỏ phần ngành. Dự báo theo mã mới là đầu ra chính: KPI và luật cảnh báo đều dựa
  vào nó.
- Khi đó các dòng ngành của ngày đang chạy bị xoá, để không còn số của lần chạy trước đứng cạnh dự báo mới. Monitor ghi `sector_rows`,
  trạng thái `watch` khi không có dòng nào, nên việc này không lặng lẽ trôi qua.

## 2. Dự báo ngành tốt tới đâu

### 2.1 So với các mốc

| So sánh (HAR-log) | Validation | Test | Stress |
|---|---|---|---|
| QLIKE thấp hơn naive có hiệu chuẩn (mốc KPI) | 24 % (p = 0,004) | 33 % (p < 0,001) | 14 % (p = 0,08) |
| QLIKE thấp hơn biến động 20 phiên gần nhất | −6 % (p = 0,67) | −13 % (p = 0,88) | −17 % (p = 0,88) |
| Spearman, so với biến động 20 phiên gần nhất | 0,633 / 0,617 (p = 0,16) | 0,638 / 0,623 (p = 0,24) | 0,753 / 0,752 (p = 0,46) |
| Trúng 3 ngành biến động nhất; naive; chọn bừa | 59 %; 60 %; 24 % | 55 %; 54 %; 27 % | 62 %; 64 %; 27 % |

Ở hàng Spearman, số trước là HAR-log, số sau là naive.

- Xếp hạng ngành tốt hơn chọn bừa rất nhiều, nhưng **không hơn rõ rệt so với nhìn biến động 20 phiên gần nhất**. Gộp nhiều mã đã san bớt
  nhiễu, đúng phần mà mô hình theo mã vốn giúp.
- LightGBM (challenger) xếp hạng ngành tốt hơn HAR-log ở cả ba khối: hơn 0,021 / 0,017 / 0,019 (p = 0,02 / 0,23 / 0,06).

### 2.2 Mức điểm cao hơn biến động thực tế

Dự báo cao hơn thực tế 15–23 %, ở mức ngành cũng như ở mức mã (thực tế chia dự báo theo mã: 0,81 / 0,84 / 0,88). Hai nguyên nhân, đều không
do bước gộp: `score` là căn của phương sai kỳ vọng, luôn cao hơn biến động trung bình (bất đẳng thức Jensen); và biến động đo trên 5 phiên
có xu hướng thấp hơn biến động thật. Mô hình vẫn đúng mức hơn trên thang phương sai, thang nó được fit.

### 2.3 Không dùng dấu của `score − baseline_score` để báo tăng hay giảm

| | Dự báo cao hơn mốc | Thực tế cao hơn mốc | Đúng hướng |
|---|---|---|---|
| Ngành | 83 % / 86 % / 77 % | 31 % / 35 % / 34 % | 45 % / 45 % / 44 % |
| Mã | 76 % / 77 % / 73 % | 37 % / 39 % / 41 % | 50 % / 52 % / 50 % |

- **Hệ quả:** trang dự báo nên xếp hạng theo `score` (đã có `score_rank` ở bảng theo mã), không vẽ mũi tên tăng/giảm từ hiệu hai cột. Đây
  là hệ quả của mục 2.2, và đúng cho cả bảng theo mã đang có.
- Mô tả `baseline_score` trong contract của bảng ngành ghi rõ điều này.

### 2.4 Ngành nói được ít về từng mã

Trong một phiên, ngành giải thích 7 % / 9 % / 10 % khác biệt dự báo giữa các mã (6 % / 7 % / 7 % với biến động thực tế; xáo ngẫu nhiên nhãn
ngành thì về 0). Khác biệt có thật nhưng nhỏ, nên bảng ngành là phần nhìn nhanh, không thay bảng theo mã.

### 2.5 Ngày 10/12/2026

![QLIKE theo số mã của ngành, và dự báo ngành ngày 10/12/2026](2026-12-24-ml-sector-forecast/ml-sectors.png)

Năng lượng (38,4 %/năm), Dịch vụ tài chính (38,3), Bất động sản (37,1) cao nhất; Thực phẩm, đồ uống thấp nhất (27,6). Bảy ngành đầu nằm
trong khoảng 35–38, nên thứ tự giữa chúng không nói lên nhiều.

## 3. Đã thêm gì

| Chỗ | Nội dung |
|---|---|
| `contracts/datasets/gold/sector_predictions.yaml` | Bảng mới: khoá (`sector`, `prediction_date`), `score`, `baseline_score`, `n_symbols`, lineage chép từ bảng theo mã; Delta và Mongo `serving_batch.sector_predictions` |
| `contracts/rules/quality/gold_sector_predictions.yaml` | Khoá, trường bắt buộc, miền `score`, từ 5 mã, alias, point-in-time |
| `pipelines/ml/src/vnstock_ml/serving/sectors.py` | `load_sector_map`, `sector_records` |
| `predict.py`, `serving/records.py`, `serving/sinks.py` | Gộp sau khi chọn bản phát hành, kiểm theo contract, ghi cả hai bảng; manifest thêm mục `sectors` |
| `monitoring/layers.py` | Chỉ số `sector_rows` ở lớp hệ thống |
| `configs/env/` | `ml.prediction.sector_map`: trống ở staging/prod (đọc `silver.sector_map` trên lake), ở dev trỏ tới `data/staging/sector_map.parquet` |

## 4. Kiểm

- **Test:** công thức, ngành ít mã, mã không có ngành, mã thiếu mốc so, fallback, không lấy challenger, mất bảng ngành, chạy lại thay trọn
  ngày (Parquet, Delta thật ở thư mục tạm, Mongo giả), khớp contract, cấu hình. Phá code ở 9 chỗ trong một bản sao: lần nào cũng có test trượt.
- **Cả repo:** khối ML 449 test qua, 1 bỏ qua; orchestration và `vnstock-common` 65; services 43; ingestion và speed 110, 1 bỏ qua; batch
  48, 2 bỏ qua; `tests/` 5 (không tính test cần Kafka). Không test nào trượt. `ruff` sạch, 43 contract không lỗi.
- **Đúng công thức nghiên cứu:** hàm chạy thật cho cùng số với notebook trên 1.402 dòng (phiên × ngành) của test, lệch lớn nhất 4·10⁻¹⁶.
- **Chạy thật ngày 10/12/2026** với registry dev (champion v3): 235 mã, 11 ngành. Tính lại bằng SQL (DuckDB) từ file theo mã: lệch lớn nhất
  1·10⁻¹⁴. Dự báo theo mã của champion không đổi so với lần chạy 21/12 (lệch lớn nhất 2·10⁻¹² trên 235 mã).
- **Mất registry** (`--no-registry`): 11 ngành, `score` bằng đúng `baseline_score`. **Monitor** đọc manifest mới: `sector_rows` = 11, `ok`.

## 5. Đưa vào báo cáo (Overleaf, 24/12)

| Chỗ | Nội dung | Căn cứ |
|---|---|---|
| Mục 7.3, 7.8, 7.10 | câu Q3 nêu cả ngành; đoạn "From stocks to sectors" và Hình 15 (trang in 44–45); dòng Scoring ở bảng vòng đời, dòng ngành ở bảng run; một ý hạn chế | mục 1, 2 |
| Mục 7.9, ý 9 | bỏ câu "cần ngưỡng cảnh báo theo ngành", thay bằng: ngưỡng nên theo dự báo của từng mã | ngành chỉ giải thích 6–7 % khác biệt biến động thực tế giữa các mã (mục 2.4) |
| Phần chung: số lượng contract, luồng ML, bảng DAG | 28 dataset (8 gold), 7 bộ luật chất lượng; thêm `gold.sector_predictions` | đếm trong `contracts/`; `serving/sinks.py` |
| Danh mục tài liệu | [73] Goyal & Santa-Clara, [74] Hyndman & Athanasopoulos | mục 1.1, 1.2 |

Hai câu "per stock and sector" ở mục 1.1 và 1.4 giữ nguyên, vì nay đã đúng. Biên dịch có hình: 72 trang, 0 lỗi, 0 tham chiếu thiếu, 0 hộp
tràn lề, đủ 19 hình. Câu cũ và câu mới ở `edits_sector_2412.json` và `edits_light_2412.json`, cùng thư mục bản nháp chương 7 (ngoài repo).

**Báo cáo sát giới hạn biên dịch 10 giây của gói miễn phí** ([Overleaf](https://docs.overleaf.com/getting-started/free-and-premium-plans/plan-limits):
gói trả phí 240 giây, [tính theo gói của chủ project](https://docs.overleaf.com/getting-started/free-and-premium-plans/premium-features)).
Sau khi thêm nội dung, lần biên dịch tiếp theo quá giờ. Mỗi lần quá giờ Overleaf xoá bộ đệm, nên lần sau phải chạy đủ ba lượt từ đầu và
lại quá giờ. Báo cáo được làm nhẹ ba đợt để thoát vòng này.

Đợt 1, phần ML:

- Hình 8 và Hình 9 trước đây được TikZ/pgfplots vẽ lại ở mỗi lượt. Nay là file PDF vẽ từ notebook M6-01 (mục 8, 9). Số của Hình 8 tính lại
  từ dữ liệu, trùng số trong báo cáo.
- Bảy hình khác và hai hình này có chú thích ngắn cho danh mục hình, nên danh mục còn một trang.

Đợt 2, thêm Hình 7 ở phần chung:

- Hình 7 (mục 7.2, trang in 21) nay là `img/sector-volatility.pdf`. 11 con số lấy nguyên từ mã pgfplots cũ, không tính lại. Chiều dài 11 cột
  đo trên ảnh của hai bản đều khớp số (lệch lớn nhất 0,04 trên trục 0–60).
- Gói `pgfplots` được bỏ khỏi `report.tex`: quét 16 file `.tex` thì Hình 7 là chỗ dùng duy nhất. Muốn vẽ thêm bằng pgfplots thì phải khai báo
  lại gói. Hai hình TikZ còn lại trong bài (Hình 3, Hình 5) vẫn hiện đúng.
- Ảnh MLflow của phần ML đổi từ PNG dùng bảng màu sang PNG RGB, từng điểm ảnh giữ nguyên. Sau khi đổi, số ảnh PNG mà Overleaf báo còn tối ưu
  được giảm từ 6 xuống 5, thời gian chèn hình mỗi lượt giảm từ 365–403 xuống 289–360 mili giây (bốn lần đo mỗi bên).

Đợt 3, sáu ảnh PNG ở phần chung, đổi giống ảnh MLflow:

- `kafka-topics`, `slack-alerts`, `solution-architecture`, `streamlit-alerts`, `streamlit-symbol`, `spark-streaming-ui` (ảnh cuối hiện không
  dùng trong bài). So từng điểm ảnh trước và sau: giống hệt cả sáu.
- Thời gian chèn hình mỗi lượt giảm từ 289–360 xuống 125–144 mili giây. File PDF tăng từ 3,9 lên 4,9 MB, vì PNG RGB nén kém hơn.

| Tình huống | Ban đầu | Sau đợt 1 | Sau đợt 2 | Sau đợt 3 |
|---|---|---|---|---|
| Bộ đệm còn, nội dung không đổi (một lượt) | 4,4 giây | 3,6–4,4 giây | 3,3–4,6 giây | 3,4–4,0 giây |
| Từ đầu, bật "Skip images" (ba lượt) | quá giờ cả 4 lần | 9,2 giây | 9,4 giây | không đo lại |
| Từ đầu, có hình (ba lượt) | quá giờ | quá giờ (1 lần thử) | qua 6 trong 8 lần, 9,4–10,2 giây | qua cả 8 lần, 9,0–10,5 giây |

Máy chủ lúc nhanh lúc chậm, nên hai dòng đầu coi như không đổi. Khác biệt rõ nằm ở dòng cuối. Riêng Hình 7 và `pgfplots` chưa đủ: thử một
lần từ đầu, có hình, vẫn quá giờ; tám lần ở cột đợt 2 là sau khi đổi thêm ảnh MLflow. Thời gian đo ở trình duyệt, gồm cả đường truyền; phần
biên dịch của tám lần sau đợt 3 là 8,3–9,9 giây. Vậy báo cáo hiện qua được giới hạn, nhưng dư ít: phần còn lại là chữ và các gói khai báo
chung, khoảng 2,2 giây CPU mỗi lượt. Viết thêm nhiều thì vẫn có thể quá giờ. Kết quả sau đợt 3: 72 trang, 0 lỗi, 0 tham chiếu thiếu, 0 hộp
tràn lề.

- **Khi ai đó gặp lỗi quá giờ:** bấm Recompile lại một lần. Vẫn quá giờ thì bật "Skip images (draft mode)", bấm Recompile, tắt đi rồi bấm
  Recompile lần nữa. Bộ đệm riêng theo từng tài khoản, nên mỗi người tự làm một lần.
- **Thêm ảnh chụp màn hình mới:** nên lưu PNG dạng RGB 8 bit. Ảnh dùng bảng màu thì đổi bằng `doi_png_rgb.py`.
- **Quay lui:** câu cũ và câu mới của đợt 2 ở `edits_fig7_2412.json`; hình vẽ bằng `ve_hinh7.py`; bảy ảnh PNG gốc ở `img_goc_2412/`. Tất cả
  cùng thư mục bản nháp chương 7 (ngoài repo).
- **Xoá hai chữ thừa ở phần chung** (`08_data_visualization.tex`): "volatility" dưới Bảng 31 (trang in 50) và "zeros" ngay trước chương 9
  (trang in 51). Cả hai có sẵn trong bản PDF ngày 08/12. Quét 16 file `.tex` không còn chỗ nào tương tự. Sau khi xoá: vẫn 72 trang, 0 lỗi.

## 6. Giới hạn, việc còn lại

- **Chưa chạy trên lake thật:** Docker trên máy DS đang tắt, nên đường đọc `silver.sector_map` và ghi Delta/Mongo mới kiểm bằng Delta ở thư
  mục tạm và Mongo giả. Bảng `silver.sector_map` có trong bộ khôi phục của staging.
- **API và trang dự báo** (DE, DA): chưa có endpoint đọc `serving_batch.sector_predictions`. Khi làm: xếp theo `score`, hiện `n_symbols`, theo
  lưu ý ở mục 2.3.
- `score` là trung bình của các mã, không phải biến động của rổ ngành: rổ thấp hơn nhờ đa dạng hoá.
- Bảng ngành là ảnh chụp hiện tại; phần đo ở mục 1 và 2 gắn ngành hôm nay cho cả quá khứ.

## Tài liệu tham khảo

- Bali, T. G., Cakici, N., Yan, X., & Zhang, Z. (2005). Does Idiosyncratic Risk Really Matter? *The Journal of Finance*, 60(2), 905–929.
  [doi:10.1111/j.1540-6261.2005.00750.x](https://doi.org/10.1111/j.1540-6261.2005.00750.x), tóm tắt trên
  [IDEAS](https://ideas.repec.org/a/bla/jfinan/v60y2005i2p905-929.html).
- Goyal, A., & Santa-Clara, P. (2003). Idiosyncratic Risk Matters! *The Journal of Finance*, 58(3), 975–1007.
  [doi:10.1111/1540-6261.00555](https://doi.org/10.1111/1540-6261.00555).
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.), mục 11.2.
  [otexts.com/fpp3/single-level.html](https://otexts.com/fpp3/single-level.html).
