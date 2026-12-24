# Khối ML chạy lần đầu trên lake: dự báo trùng bản kéo riêng, train lại ra cùng kết luận

- **Ngày:** 24/12/2026. **Máy:** laptop DS, 16 GB RAM, Docker 7,7 GB. Code `504f99a` cộng các sửa đổi trong ba log cùng ngày: log này,
  [nến ngày](2026-12-24-ingestion-price-scale.md), [HNX sang HOSE](2026-12-24-ml-hnx-to-hose.md).
- **Để làm gì:** tới nay mọi số của khối ML đo trên bản kéo riêng từ DNSE, vì nến trong lake nối hai thang giá (ADR-0013, Bối cảnh). Lỗi
  đó đã sửa, nên cần biết hai điều: khối ML đọc lake thật có chạy không, và số có giống bản kéo riêng không.
- **Kết luận:**
  - Chạy đủ từ kéo nến tới API sau khi sửa hai lỗi chỉ lộ ra khi đọc lake (mục 2).
  - 6.474 dự báo của 14 phiên 04–23/12 trùng bản kéo riêng, lệch lớn nhất 2,6e-13 (mục 4).
  - Train lại trên lake: LightGBM có QLIKE test thấp hơn HAR-log 7,77 % (DM p = 0,0006), cùng kết luận với báo cáo (mục 5).
  - Số của báo cáo vẫn là số trên bản kéo 10/12/2026.

## 1. Lake dùng để chạy

Các service của `docker-compose.yml` trong repo, trên một máy: HDFS (một namenode, một datanode), Kafka, MongoDB, `hdfs-sink`, `rest-ingest`,
job Spark `local[2]` trần 2 GB, bốn job `ml-*`, MLflow, API. Khối ML chạy với `ml.data.source: delta` như staging và prod.

Khác lake chung ở bốn điểm:

- Không có Airflow. Lệnh chạy tay, đúng thứ tự của hai DAG `vnstock_batch_daily` và `vnstock_ml_daily`.
- `silver.sector_map` nạp từ bản Parquet xuất ở staging, không crawl lại.
- Registry MLflow là bản chép registry dev của máy DS: `@champion` v3 (HAR-log), `@challenger` v4 (LightGBM).
- Không có Elasticsearch, luồng streaming, tin tức. Slack tắt.

## 2. Hai lỗi chỉ lộ ra khi đọc lake

Bản kéo riêng lấy tên sàn từ danh mục mã và tự đổi sang tên của khối ML, nên chưa bao giờ gặp hai ca này.

| Lỗi | Hậu quả | Sửa |
|---|---|---|
| Bốn mã chưa có sàn trong gold (AMY, DVV, HGI, VUG: vừa niêm yết, bảng ngành chưa có) | Cổng kiểm dừng ngay lần đọc đầu tiên | Mang nhãn `HOSE\|HNX\|UPCoM`: lợi suất đạt biên độ của một sàn bất kỳ là đủ |
| Lake ghi `UPCOM`, khối ML so theo `UPCoM` | Không báo lỗi gì, cổng kiểm vẫn qua (số đo bên dưới) | Đổi về một tên ngay khi đọc (`data/schema.py`); gặp tên lạ thì dừng |

**Nếu chỉ vá chỗ dừng** mà để tên sàn lệch, đo trên cùng bản nến của lake:

- 1.121 trong 2.940 nến có khớp của mã UPCoM sau 10/12 bị coi là vượt biên độ: 70 lợi suất bị bỏ, 1.051 cờ bước nhảy. Đúng ra là 0.
- 29 trong 228 mã được chấm ngày 24/12 mất feature `ex_code`.
- σ̂ lệch trên 0,1 %: HAR-log 6 mã, lớn nhất 0,1 % (KDC); LightGBM 26 mã, lớn nhất 2,0 % (ABB).

Hai lỗi đều có test, chạy trên code cũ thì trượt.

## 3. Từng bước

| Bước | Thời gian | Kết quả |
|---|---|---|
| `ml-features` | 148 giây | `gold.ml_features` 4.185.739 dòng, 228 mã được chấm ở phiên 24/12 |
| `ml-predict`, 15 phiên 04–24/12 | 175 giây | Hai model qua mọi phép kiểm; 6.930 dự báo theo mã, 165 theo ngành (11 ngành); MongoDB trùng Delta |
| `ml-monitor`, phiên 24/12 | 11 giây | 67 dòng đo. Vận hành 6/6 và chất lượng dữ liệu 27/27 đều `ok`; hiệu năng chưa đủ nhãn |
| `ml-train` | 370 giây | Mục 5. Registry không đổi: challenger đang chấm bóng chưa đủ 21 ngày thì giữ nguyên |
| API đọc MongoDB | 13–59 ms | Thiếu khoá thì từ chối; dự báo champion và challenger đủ 228 mã; biểu đồ FPT, TMB trùng giá đóng cửa với lake |

Lớp drift báo `alert` ở 8 feature, `watch` ở 2. Hôm đó cả thị trường giảm (lợi suất trung vị −2,27 %) và HNX nghỉ. Drift không tự gửi cảnh báo.

## 4. Dự báo: lake so với bản kéo riêng

Bản kéo riêng ngày 23/12 không đi qua Kafka, HDFS hay Spark ([log các phiên mới](2026-12-24-ml-new-sessions.md)). So 14 phiên 04–23/12, cùng version
model, đủ khoá ở cả hai bên:

| | Số dự báo | Trùng từng bit | Lệch lớn nhất |
|---|---|---|---|
| HAR-log | 3.237 | 1.856 | 2,6e-13 |
| LightGBM | 3.237 | 3.230 | 2,2e-16 |

Lệch cỡ 1e-13 là do thứ tự cộng khác nhau, không có ý nghĩa với dự báo.

## 5. Train lại trên lake

Cùng lệnh, cùng cấu hình với lần chạy chính thức: 6 fold validation, 6 fold test, mỗi fold 21 phiên.

| Nguồn nến | Các phiên test | Số ô | HAR-log | LightGBM | LightGBM thấp hơn | DM p |
|---|---|---|---|---|---|---|
| Lake, 24/12 | 19/06–17/12/2026 | 31.558 | 0,625405 | 0,576836 | 7,77 % | 0,0006 |
| Kéo riêng, 23/12 | 18/06–16/12/2026 | 31.624 | 0,625828 | 0,577203 | 7,77 % | 0,0005 |
| Báo cáo, 10/12 | 05/06–03/12/2026 | 31.950 | 0,629524 | 0,583339 | 7,34 % | 0,0009 |

- **Lake và bản kéo 23/12, trên 31.367 ô chung:** nhãn trùng hết. HAR-log trùng tới 5e-13 (QLIKE 0,625917 ở cả hai). LightGBM 0,576580 so với
  0,577304, σ̂ lệch trung vị 1,7 %. Lake có thêm phiên 24/12 nên ranh giới các fold dời một phiên và cây được học lại; HAR-log ước lượng lại mỗi
  phiên trên 250 phiên gần nhất nên không phụ thuộc ranh giới fold.
- **Lake và báo cáo, trên 29.273 ô chung:** HAR-log 0,625487 so với 0,625657, LightGBM 0,574059 so với 0,575538. 679 nhãn khác nhau trên 0,1 %, vì
  DNSE điều chỉnh lại giá của các mã qua GDKHQ sau ngày 10/12.

## 6. Chấm bóng

ADR-0013 mục 11 đòi `@challenger` chấm bóng ít nhất hai tuần trước khi mở PR promote. Lake này chấm từ phiên 24/12/2026, đủ hai tuần từ 07/01/2027.
Cả chuỗi của một phiên (kéo nến, gold, feature, chấm, giám sát) mất 7 phút. 14 phiên 04–23/12 là chấm bù, không tính vào hai tuần.

Đợt này trùng lúc HNX chuyển sang HOSE nên đọc hai bảng: mọi mã, và bỏ 299 mã HNX cũ ([lý do](2026-12-24-ml-hnx-to-hose.md)). Kết quả chấm bóng trên lake
này có được tính để promote hay không do người duyệt PR quyết định.

## 7. Chưa phủ

- **Lake chung chưa được đo.** Cần cập nhật code, kéo lại lịch sử nến ([các bước](2026-12-24-ingestion-price-scale.md)), rồi mới so như mục 4.
- **Lịch chạy và kích theo asset của Airflow** không chạy ở đây. Phần này đã thử ở [log T083](2026-12-21-ml-dags-t083.md).
- **Một máy, một datanode:** thời gian ở mục 3 không dùng để suy ra tốc độ của cụm.
