# Chạy lại job feature trên Spark thật sau khi sắp lại code (PR 67)

- **Ngày:** 24/12/2026. Bổ sung cho mục 5 của [log sắp lại code](2026-12-23-ml-code-cleanup.md): lúc đó Docker chưa bật nên
  phần Spark mới có bằng chứng gián tiếp.
- **Để làm gì:** trước khi merge, biết chắc bảng `gold.ml_features` do code mới ghi trùng bảng code cũ đã ghi, vì train,
  predict và monitor cùng đọc bảng này. CI build được image `vnstock/spark` nhưng không chạy job.
- **Kết luận:** bảng trùng từng bit. Trong lúc chạy tìm ra một chỗ code mới tốn RAM hơn code cũ, đã sửa: đỉnh RAM của job
  từ 3.280 còn 2.552 MiB.

## 1. Cách chạy

- Image `vnstock/spark` build từ nhánh `feat/ml-rebuild` đã gộp `main`. 175 file code, cấu hình, contract trong image trùng mã
  băm với repo.
- Dữ liệu: bản kéo ngày 10/12/2026 (`sha256:f1b50df1…`, 3.516.669 nến), gắn chỉ đọc. Bảng mới ghi ra thư mục riêng, nên bảng
  đang dùng và dữ liệu gốc không đổi.
- Lệnh và trần RAM như DAG hằng ngày (`features.job build --asof 2026-12-10`, 3.584 MiB), thêm giới hạn 4 CPU như
  [log T080](2026-12-22-ml-features-spark-t080.md) mục 2.10. Máy: laptop DS 16 GB, Docker Desktop.
- Gắn dữ liệu chỉ đọc thì phải trỏ `VNSTOCK__ML__DATA__LAST_GOOD` ra chỗ ghi được: gate ghi `ml_last_good.json` cạnh dữ liệu.

## 2. Kết quả

| Phép kiểm | Kết quả |
|---|---|
| `job self-check`, 1.310 dòng dữ liệu dựng | đạt; đủ ca biên; số ô lệch ở từng cột và lệch lớn nhất (8,9e-16) y hệt T080 |
| `job build` lần 1, chưa có bảng | exit 0, 134,8 giây (gate 7,6; Spark 65,4); 4.171.792 dòng, 235 mã universe; chỉ `enough_universe` (warn) không đạt, như T080 |
| `job build` lần 2, sau khi sửa RAM, ghi đè partition như DAG hằng ngày | exit 0, 129,8 giây (gate 8,8; Spark 63,0); cùng số dòng, cùng luật |
| So bảng của cả hai lần với bảng đang dùng (bản 3, code cũ ghi) | 27 cột × 4.171.792 dòng: không ô nào khác, so từng bit. Bỏ `computed_at` vì là giờ ghi |
| Phép so có bắt được lỗi không | sửa thử 1 ô ở mỗi cột: bắt đủ 23/23 |
| `modeling.spark_gbt --self-check` (T068) | đạt; 39 cây, c = 1,1889 (val0) và 1,1325 (test0), đúng số của log T068 |

## 3. RAM: một chỗ kém đi, đã sửa

Lần 1 có đỉnh RAM (`anon` của cgroup) 3.280 MiB, trong khi code cũ đo ở T080 là 2.878–2.993 MiB. Trần là 3.584 MiB và job chạy
ngay trước `predict`, nên hết RAM là mất dự báo ngày đó. Đo riêng từng tiến trình, cùng điều kiện, 70 giây đầu của job (tới hết
phần Spark tính):

| Bản | Đỉnh cả container | Python trong lúc Spark tính | JVM trong lúc Spark tính |
|---|---|---|---|
| Code cũ | 2.754 MiB | 770 MiB | 1.977 MiB |
| Code mới, trước khi sửa | 3.235 MiB | 1.252 MiB | 1.975 MiB |
| Code mới, sau khi sửa | **2.249 MiB** | **201 MiB** | 1.999 MiB |

- **Nguyên nhân:** không biến nào còn giữ bảng nến (đếm bảng lớn còn sống: 0). Sau `del`, bộ cấp phát của Arrow (mimalloc) và
  glibc giữ lại phần RAM đã giải phóng, nhiều hay ít tuỳ thứ tự cấp phát, nên sắp lại code làm con số này đổi. Code cũ cũng bị,
  chỉ nhẹ hơn.
- **Quyết định:** sau khi bỏ bảng nến, gọi `release_unused()` của Arrow và `malloc_trim(0)` (`release_memory` trong
  `features/build.py`). Chú thích cũ ở dòng này đã ghi mục đích là trả RAM trước khi Spark tính, nhưng `del` không làm được.
- **Vì sao không nâng trần:** nâng trần chỉ che chỗ giữ thừa, và máy chạy DAG còn các dịch vụ khác.
- **Kết quả cả lượt chạy:** đỉnh 2.552 MiB, dư 29 % so với trần 3.584 MiB (T080: 16 %). Giữ nguyên trần. Thời gian không tăng.

## 4. Chưa kiểm được

- Lake thật: đọc `gold.bars_1d` trên HDFS và ghi Delta lên HDFS. Cần stack staging.
