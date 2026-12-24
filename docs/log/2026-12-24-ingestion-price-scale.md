# Nến ngày trong lake: một thang giá cho mỗi mã, một nến cho mỗi ngày

- **Ngày:** 24/12/2026. **Máy:** laptop DS, 16 GB RAM, Docker 7,7 GB. Lake dựng bằng đúng `docker-compose.yml` của repo: HDFS,
  Kafka, MongoDB, `hdfs-sink`, `rest-ingest`, job Spark trong image `vnstock/spark`. Code `504f99a` cộng các sửa đổi trong log này.
- **Để làm gì:** ADR-0013 (Bối cảnh) nêu `gold.bars_1d` nối hai thang giá trong cùng một mã, nên feature và nhãn của khối ML sai. Khối
  ML vì vậy chưa chạy được trên lake. Dựng một lake riêng để tái hiện lỗi, sửa và đo, không đụng lake chung.
- **Kết luận:** sửa ba lỗi của đường nến ngày và một chỗ chậm của MongoDB. Sau khi sửa, `gold.bars_1d` khớp bản kéo một lượt từ DNSE
  ở cả 3.527.080 nến chung: khối lượng trùng hết, giá lệch nhiều nhất 1 đồng (mục 5). Kết quả chạy khối ML trên lake này:
  [log riêng](2026-12-24-ml-first-lake-run.md).

| Lỗi | Hậu quả đo được | Cách sửa |
|---|---|---|
| Lịch sử nối hai thang giá | 38 mã trong 9 phiên, bước nhảy giả tới 74,8 % | `snapshot` nhớ giá đóng cửa 10 phiên, thấy DNSE đổi thì kéo lại cả lịch sử mã đó |
| Ngày có hai nến, gold lấy ngẫu nhiên | 552 nến của 535 mã sai, giá đóng cửa lệch tới 20,5 % | Lấy nến khối lượng lớn hơn, bằng nhau thì lấy nến 09:00 |
| `history` xếp hàng gửi Kafka không giới hạn | RAM 827 MB và còn tăng, tốc độ tụt còn 107 nến/giây | Tối đa 5.000 bản ghi chưa được Kafka xác nhận |
| `serving_batch.bars_1d` không có index | Biểu đồ một mã mất hơn 1 giây | Job `bars` tạo hai index |

## 1. Lịch sử nối hai thang giá

**Nguyên nhân.** Sau ngày GDKHQ, DNSE sửa lại toàn bộ giá quá khứ của mã đó. `history` chỉ kéo mỗi mã một lần, `snapshot` chỉ làm mới 14
ngày, nên lake giữ giá cũ ở phần xa và giá mới ở 14 ngày gần nhất.

**Bằng chứng.** So hai bản kéo thật ngày 10/12 và 23/12 (3.519.688 nến chung): 38 mã đổi giá quá khứ, 92.074 nến, hệ số mới/cũ từ 0,253 (TMB)
tới 0,9895, trung vị 0,9546. Phát lại đúng hai bản này qua `RestIngest`, 97 mã gồm đủ 38 mã trên:

| | Code cũ | Code mới |
|---|---|---|
| Nến sai thang giá | 92.049 (38 mã) | 0 |
| Bước nhảy giả giữa hai phiên liền nhau | 34, lớn nhất 74,8 % | 0 |
| Số lời gọi DNSE | 97 | 135 (thêm một lời gọi cho mỗi mã đổi giá) |

**Cách sửa.** `history` và `snapshot` ghi giá đóng cửa 10 phiên đã xong gần nhất vào `ops.ingest_state.closes`. Lần `snapshot` sau thấy
giá của phiên cũ khác giá đã ghi thì gọi `history` cho mã đó ngay trong lượt chạy. Bronze chỉ ghi thêm, bản ingest sau cùng thắng ở gold.

- **Vì sao so giá mà không dùng lịch sự kiện:** `bronze.corp_events` lấy từ trang web, có thể thiếu hoặc trễ. Giá DNSE trả về là chính
  thứ cần đúng.
- **Vì sao 10 phiên:** trên hai bản kéo thật, so 10 phiên bắt đủ 38/38 mã, không báo nhầm mã nào.
- **Vì sao đọc lùi tới phiên cuối đã ghi:** 266/1.513 mã không có phiên nào trong 14 ngày (mã ít giao dịch). Chỉ đọc 14 ngày thì không
  có giá nào để so. Cách này cũng lấp được khoảng trống khi lake tắt lâu hơn 14 ngày.
- **Mã chưa có `closes`** được `history` kéo lại một lần, vì không biết lịch sử của nó theo thang giá nào.

**Thử trên lake thật.** Đặt lại giá đã nhớ của TMB về bản 10/12 (72,7 nghìn cho phiên 09/12, nay DNSE trả 18,39). `snapshot` phát hiện,
kéo lại 2.434 nến của TMB và ghi giá mới; cả lượt 1.520 mã mất 10 giây.

## 2. Ngày có hai nến

**Nguyên nhân.** DNSE đổi giờ đóng dấu nến ngày từ 07:00 sang 09:00. Ở ba ngày chuyển đổi, API trả cả hai nến trong cùng một câu trả lời,
nên hai nến có cùng `ingest_time`. Gold xếp theo `ingest_time`, bằng nhau thì Spark lấy nến nào cũng được.

| Ngày | Số mã có hai nến | Nến 09:00 khối lượng lớn hơn | Nến 07:00 lớn hơn | Bằng nhau |
|---|---|---|---|---|
| 27/12/2022 | 661 | 507 | 122 | 32 |
| 07/04/2023 | 436 | 30 | 352 | 54 |
| 10/04/2023 | 1 | 1 | 0 | 0 |

**Quyết định.** Lấy nến khối lượng lớn hơn, bằng nhau thì lấy nến 09:00. Nến thiếu là nến chụp dở phiên, nên khối lượng của nó không thể
lớn hơn nến đủ. Luật "luôn lấy 09:00" đúng ở ngày 27/12/2022 nhưng sai ở ngày 07/04/2023. DQ gate của khối ML dùng cùng luật này từ
[log EDA](2026-12-11-ml-eda.md).

**Số đo.** Tính gold bằng code cũ rồi code mới trên cùng bronze: 552/3.527.722 nến đổi, thuộc 535 mã (521 nến ngày 27/12/2022, 30 nến ngày
07/04/2023, 1 nến ngày 10/04/2023). Giá đóng cửa đổi ở 488 nến, trung vị 2,95 %, lớn nhất 20,5 % (NFC 27/12/2022: 11.530 → 9.570 đồng).
Ở 538 nến lệch khối lượng, bản cũ giữ trung vị 36,9 % khối lượng thật.

## 3. `history` làm đầy RAM

**Hiện tượng.** Lượt kéo toàn bộ đầu tiên bằng code cũ tụt từ 330 xuống 107 nến/giây, RAM tăng từ 556 lên 827 MB trong trần 1 GB, phải dừng
tay. kafka-python 3 không còn `buffer_memory`, nên bốn luồng đọc DNSE xếp hàng nhanh hơn luồng gửi.

**Số đo** (nến sinh ra để đo, topic tạm):

| Trần bản ghi chờ xác nhận | Nến gửi được mỗi giây | RAM |
|---|---|---|
| không có (code cũ) | khoảng 450, còn 205.268 nến chờ sau 43 giây | 257 MB, còn tăng |
| 1.000 | 4.600 | 50 MB |
| 5.000 (chọn) | 4.700 | 56 MB |
| 20.000 | 4.850 | 72 MB |
| 50.000 | 4.900 | 103 MB |

**Quyết định.** Trần 5.000: tăng thêm chỉ nhanh hơn 4 % mà tốn gấp đôi RAM. Mất một bản ghi là cả lượt phải chạy lại, nên từ bản ghi mất
đầu tiên code dừng luôn, không tốn thêm quota DNSE.

**Kéo lại toàn bộ bằng code mới:** 1.515 mã, 3.528.820 nến, 0 lỗi, 870 giây, RAM 72–74 MB. Bronze nhận đủ 3.528.820 dòng của lượt này.

## 4. Bản sao trong MongoDB

- **Lịch sử đổi thì gửi lại.** API vẽ biểu đồ từ `serving_batch.bars_1d`, còn job `bars` chỉ gửi 10 ngày gần nhất, nên mã vừa kéo lại sẽ
  hiện một bước nhảy không có thật. Job giờ so mã băm nến cũ–mới của từng mã trước khi ghi gold và gửi lại cả lịch sử của mã nào đổi.
  Đo khi chuyển từ code cũ sang mới: 535 mã, 1.605.668 bản ghi. Chạy lại khi không có gì đổi: 0 mã, 7.384 bản ghi, cả job 87 giây. Lượt
  trong phiên (`--since`) bỏ qua bước này.
- **Index.** Mongo giữ đủ 3,5 triệu nến mà chỉ có index `_id`. Job tạo hai index, mất 11 giây ở lần đầu, tốn 89 MB:

| Truy vấn của API | Chưa có index | Có index |
|---|---|---|
| Biểu đồ một mã, `(symbol, trade_date)` | 1.044–1.340 ms | 22–75 ms |
| Khối lượng 7 ngày toàn thị trường, `(trade_date)` | 1.095–1.138 ms | 18–229 ms |

## 5. Kiểm

- **So với nguồn độc lập.** Bản kéo một lượt tới 23/12 (crawler của v1, không qua Kafka hay Spark) có 3.527.080 cặp (mã, ngày); lake có đủ
  cả, không thừa cặp nào tới ngày đó. Khối lượng trùng hết. 1.973 nến của 24 mã lệch đúng 1 đồng ở 5.321 ô giá: giá điều chỉnh có phần
  lẻ nửa đồng, Spark làm tròn lên còn pandas làm tròn về số chẵn. Không ô nào lệch hơn 1 đồng.
- **Test.** `test_rest_ingest.py` thêm bảy ca: chờ Kafka xác nhận và dừng khi mất bản ghi, kéo lại trong cùng lượt, kéo lại hỏng thì
  lượt sau thử tiếp, đọc lùi tới phiên cuối, lịch sử chưa ghi giá, câu trả lời rỗng, lưu `closes` trong Mongo. `test_jobs_spark.py` thêm
  ba ca (hai nến một ngày, gửi lại Mongo, index), cả ba trượt trên code cũ. CI không cài Spark nên file này chạy tay trong image
  `vnstock/spark`: 13/13 ca qua.
- **`.gitattributes`:** ép `*.sh` về LF. Clone trên Windows đổi ba script (`hadoop/entrypoint.sh`, `mongo-backup.sh`, `stg-release.sh`)
  sang CRLF, shell trong container Linux không đọc được. Sửa trước khi build nên chưa thấy lỗi xảy ra.

## 6. Khi đưa lên staging, prod

- Lake đã nạp từ trước: lượt `history` đầu tiên sau khi cập nhật kéo lại toàn bộ vì chưa mã nào có `closes`. Chạy `make load-mode` trước,
  xong thì `make spark-job J=bars` ([runbook prod](../runbook/prod.md)).
- Số trên đo ở laptop DS. Lake staging chưa được đo.

## 7. Chưa phủ

- **Khối lượng không được DNSE điều chỉnh theo chia tách**, nên giá trị giao dịch trước ngày chia vẫn thấp hơn thật:
  [log các phiên mới](2026-12-24-ml-new-sessions.md) mục 4.
- **Nến 1H, 1m** không được kéo lại sau GDKHQ. Chưa có bảng nào đọc chúng từ bronze.
- **Mã mới niêm yết chưa có sàn, ngành** trong gold cho tới lần cập nhật `silver.sector_map` tiếp theo: ngày 24/12 là AMY, DVV, HGI, VUG.
