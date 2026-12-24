# Chấm thử trên các phiên sau bản kéo 10/12/2026

- **Ngày:** 24/12/2026. Máy DS, commit `528ec5b`, hai model đang nằm trong registry dev: `@champion` v3 (HAR-log) và
  `@challenger` v4 (LightGBM).
- **Để làm gì:** mọi số của báo cáo dừng ở nến 10/12/2026. Chấm các phiên sau đó bằng đúng lệnh của DAG trả lời hai câu hỏi:
  luồng có chạy trên dữ liệu chưa từng thấy không, và sai số có còn nằm trong khoảng đã đo khi backtest không.
- **Kết luận:** 14/14 phiên chấm được, cả hai model qua mọi phép kiểm. Trên 9 phiên đã đủ nhãn, sai số nằm giữa khoảng lịch sử,
  không có dấu hiệu model hỏng. LightGBM hơn HAR-log 2,7 %, quá ít phiên để dùng làm căn cứ promote. HAR-log lúc phục vụ trùng
  từng bit với backtest. Phát hiện thêm một lỗi dữ liệu nguồn: giá được điều chỉnh khi chia tách còn khối lượng thì không, nên có
  mã bị loại oan khỏi danh sách dự báo (mục 4).

## 1. Cách chạy

| Bước | Lệnh | Kết quả |
|---|---|---|
| Kéo nến tới 23/12 | crawler REST của `make ml-crawl`, ghi vào thư mục riêng | thêm 9 phiên (11, 14–18, 21–23/12) |
| Chấm từng phiên 04 → 23/12 | `vnstock_ml.predict --feature-date <ngày>` | 14 lần, 15–18 giây mỗi lần, 228–234 mã, bản phát hành luôn là champion |
| Giám sát | `vnstock_ml.monitor --asof 2026-12-23` | 67 dòng |

- Mọi đầu ra ghi ngoài repo; bản 10/12 và registry không bị đụng tới (MLflow chạy trên bản sao của cơ sở dữ liệu).
- HAR-log fit lại ở mỗi phiên như khi chạy thật. LightGBM v4 học tới phiên 27/10/2026, nên lúc chấm đã 27–35 phiên tuổi; trong
  backtest tuổi lớn nhất là 26 phiên.

## 2. Sai số trên 9 phiên đã đủ nhãn (04–16/12, 2.091 ô)

Nhãn và QLIKE tính lại độc lập từ giá đóng cửa bằng pandas. Cột "khoảng lịch sử" là 5 %–95 % của mọi cửa sổ 9 phiên liền nhau
trong 252 phiên của backtest.

| | HAR-log v3 | LightGBM v4 | Biến động 20 phiên |
|---|---|---|---|
| QLIKE | 0,6326 | 0,6158 | 0,7565 |
| Khoảng lịch sử | 0,525–0,840 | 0,502–0,756 | 0,565–1,450 |
| Phân vị của số mới trong lịch sử | 55 % | 62 % | 40 % |
| Spearman với biến động thật, trung bình ngày | 0,531 | 0,560 | 0,523 |
| Σy² / Σσ̂² (1 là vừa) | 1,03 | 1,07 | 1,06 |
| QLIKE của 5 phiên 10–16/12, nhãn nằm trọn sau 10/12 | 0,6474 | 0,6474 | 0,7550 |

- **LightGBM so với HAR-log:** hơn 2,7 % (backtest: 7,3 % trên phần test). Cửa sổ 9 phiên trong lịch sử dao động −3,3 % đến
  +19,1 %, và LightGBM kém HAR-log ở 20 % số cửa sổ. Trên 5 phiên cuối hai model bằng nhau.
- **Xếp hạng trong ngày:** LightGBM cao hơn HAR-log ở cả 9/9 phiên, HAR-log cao hơn biến động 20 phiên ở 7/9 phiên.
- **Cỡ mẫu:** nhãn nhìn 5 phiên tới nên các ngày liền nhau dùng chung dữ liệu; 9 phiên tương đương khoảng 2 cửa sổ độc lập. Vì
  vậy không làm kiểm định, chỉ đặt cạnh khoảng lịch sử.
- **Đối chiếu:** nhãn của package và nhãn tự tính lệch tối đa 1,6e-13. Package có thêm 3 ô của mã TLD, vì phiên không khớp lệnh
  được tính lợi suất 0 theo thiết kế nhãn. Trên đúng các ô đó QLIKE trùng số của monitor (0,631706 và 0,614983).

## 3. Luồng phục vụ có khớp backtest không

Train lại toàn bộ walk-forward trên nến tới 23/12 ([log T093](2026-12-24-ml-reproduce-t093.md) mục 5), rồi so dự báo của chính các
phiên này:

| QLIKE trung bình theo phiên, 2.094 ô | Lệnh `predict` | Walk-forward |
|---|---|---|
| HAR-log | 0,631706 | 0,631706 |
| LightGBM | 0,614983 (v4, học tới 27/10) | 0,613912 (học lại, tới 09/11) |

- **HAR-log:** dự báo của hai đường code trùng tuyệt đối ở cả 2.094 ô, dù `predict` chỉ đọc 1.100 ngày gần nhất còn backtest đọc
  từ 2012. Số backtest của HAR-log vì vậy đại diện được cho lúc phục vụ.
- **LightGBM:** bản học tới 27/10 kém bản học thêm 9 phiên 0,001. Trên mẫu nhỏ này không thấy model cũ kém hẳn đi.

## 4. Khối lượng không được điều chỉnh theo chia tách

- **Hiện tượng:** so hai bản kéo trên 3.520.509 nến chung, 38 mã có giá lịch sử bị chỉnh lại (hệ số tới 3,95 ở TMB), còn khối
  lượng không đổi ở nến nào. Giá trị giao dịch tính bằng `close × volume` của các phiên trước ngày chia vì vậy thấp hơn thật đúng
  bằng hệ số chia.
- **Lúc chạy thật:** ngưỡng "giá trị giao dịch trung vị 20 phiên ≥ 1 tỷ" của universe đọc thấp hơn thật cho tới khi cửa sổ 20
  phiên qua hẳn ngày chia. TMB bị loại ở cả 14 phiên: nguồn cho trung vị 0,35–0,59 tỷ, nhân lại hệ số chia thì là 1,14–2,34 tỷ.
  Hai feature dùng giá trị giao dịch (`log_adv`, `vol_surp`) lệch trong cùng khoảng đó.
- **Lúc train lại:** mọi phiên trước ngày chia bị kéo xuống. Giữa hai bản kéo có 33 ô rớt khỏi universe, cả 33 đều vì lý do này
  (trung vị từ trên xuống dưới 1 tỷ), và không ô nào được thêm vào:

  | Mã | Số ô rớt | Hệ số chỉnh giá | Trung vị 20 phiên trước → sau (tỷ đồng) |
  |---|---|---|---|
  | TMB | 15 | 3,952 | 1,688 → 0,427 |
  | DHG | 7 | 1,075 | 1,067 → 0,993 |
  | LLM | 5 | 1,317 | 1,068 → 0,811 |
  | THG, BMI, MPC | 6 | 1,03–1,04 | khoảng 1,03 → 0,99 |

- **Không ảnh hưởng** tới nhãn và các feature biến động: chúng tính từ lợi suất, và lợi suất cần giá đã điều chỉnh.
- **Mức độ:** 33/66.688 ô (0,05 %), QLIKE trên các ô còn lại chênh dưới 0,001. Chưa sửa trong khối ML, vì cách tránh hẳn là giữ
  `value_vnd` của lần ghi đầu, khi giá còn chưa điều chỉnh; phần đó thuộc job ghi `gold.bars_1d`.
- **Đề nghị DE:** khi kéo lại lịch sử cho mã qua ngày chia, chỉ thay các cột giá, giữ nguyên `value_vnd` cũ.

## 5. Monitor

- Lớp hệ thống 6/6 và chất lượng dữ liệu 27/27 đạt. Lớp hiệu năng để `unknown` vì mới có 9/20 phiên đủ nhãn, đúng thiết kế.
- Hai feature vượt ngưỡng 0,25 của PSI: `ret5` 0,55 và `abs_pctb` 0,32. Trong một năm đo ở [log T082](2026-12-21-ml-monitor-t082.md)
  mục 1.5, `ret5` vượt 0,25 ở 57 % số ngày. PSI của `score` là 0,10. Luật cảnh báo cần hiệu năng xấu đi kèm nên không phát cảnh
  báo.

## 6. Quyết định và việc còn lại

- **HAR-log giữ `@champion`, LightGBM giữ `@challenger`.** ADR-0013 đòi chấm bóng ít nhất 2 tuần trước khi mở PR promote, còn ở
  đây mới có 9 phiên đủ nhãn, và là chấm bù chứ chưa phải chấm hằng ngày.
- Nếu chấm đều từ 04/12, cửa sổ 20 phiên của monitor đầy khi phiên 31/12/2026 đủ nhãn, tức sau 5 phiên giao dịch của tháng
  1/2027.
- Chưa kiểm được trên lake: các phép đo ở đây đọc nến từ DNSE và tính feature bằng pandas, chưa đi qua `gold.bars_1d`.
